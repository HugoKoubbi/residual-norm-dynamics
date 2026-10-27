"""The huge tokens (massive activations): which tokens, where, made by what (``prenorm-huge``).

A token is **huge** when its norm exceeds HUGE × the median norm of the other tokens at some middle block input
(as in ``spread/`` and ``prompts/``, but position 0 is kept here: it is the main carrier). For every model:

* ratio(token, site) = ‖x‖ / median over the tokens at positions ≥ 1, at every site (block inputs and the
  inputs of the MLP sublayers, so the change across the attention and across the MLP of each block is visible);
* **census**: the peak ratio of every token over the middle block inputs; the huge tokens split into
  **persistent** ones (huge over at least half of the middle layers) and **transient** ones, each at position 0
  (the first token) or later;
* **depth profile**: the median ratio of each class at every site, the first and last site above HUGE;
* **absolute norm**: the persistent token's own norm against the median token's norm (the ratio falls when
  the other tokens grow);
* **which sublayer makes them**: the largest one-sublayer increase of the ratio made by an MLP and by an attention
  (or mixer) sublayer, and the block where the largest increase happens;
* **which tokens**: decoded strings, positions, and whether the token is the first occurrence of its id in the
  text: P(huge | first occurrence) against P(huge | later occurrence), over the ids that are huge at least once;
* **constancy**: the spread across prompts (standard deviation / mean) of the first token's norm, against that of
  ordinary tokens at the same depth (massive activations are reported to be nearly input-independent);
* **corpora**: the same counts on the six corpora of ``prenorm_probe.corpora``.

Reads the saved per-token arrays and the tokenizers only (no model is run). Writes ``huge/``.
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

import numpy as np

from .config import REPO_ROOT
from .corpora import CORPORA
from .results import read_json
from .spread import HUGE
from .stat import FAMILIES, family_of, select_model_dirs, size_label

PERSISTENT = 0.5     # huge over at least this share of the middle block inputs


def first_occurrence(ids: np.ndarray, text: np.ndarray) -> np.ndarray:
    """True where the token id appears for the first time in its text (tokens in reading order within a text)."""
    order = np.lexsort((np.arange(len(ids)), ids, text))
    o_ids, o_text = ids[order], text[order]
    new = np.r_[True, (o_ids[1:] != o_ids[:-1]) | (o_text[1:] != o_text[:-1])]
    out = np.empty(len(ids), bool)
    out[order] = new
    return out


def sublayer_jumps(log_ratio: np.ndarray) -> dict:
    """log_ratio [2L+1, n] at the sites pre_attn.0, pre_mlp.0, pre_attn.1, ... pre_final.

    Step 2l is the attention (mixer) sublayer of block l, step 2l+1 its MLP. Returns, per token, the largest
    increase across an MLP and across an attention sublayer (as factors), and the block and kind of the largest."""
    inc = np.diff(log_ratio, axis=0)
    best = inc.argmax(axis=0)
    return dict(mlp=np.exp(inc[1::2].max(axis=0)), attn=np.exp(inc[0::2].max(axis=0)),
                block=best // 2, by_mlp=best % 2 == 1)


def classify(ratio_blocks: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """ratio_blocks [L+1, n] at the block inputs -> 0 ordinary, 1 persistent first token, 2 persistent later
    token, 3 transient first token, 4 transient later token."""
    L = ratio_blocks.shape[0] - 1
    above = ratio_blocks[1:L] > HUGE
    persistent = above.mean(axis=0) >= PERSISTENT
    cls = np.where(persistent, 1, 3) + (pos > 0)
    cls[~above.any(axis=0)] = 0
    return cls


def load(model_dir: Path):
    with np.load(model_dir / "token_norms.npz", allow_pickle=False) as z:
        l2 = z["l2"].astype(np.float64)
        pos, text, ids = z["position"], z["sample_index"], z["input_ids"]
    _, text = np.unique(text, return_inverse=True)
    ratio = l2 / np.median(l2[:, pos > 0], axis=1, keepdims=True)
    return l2, ratio, pos, text, ids


def counts(model_dir: Path, decode) -> dict:
    """Per-prompt counts of the classes, and the persistent later tokens (for the corpus comparison)."""
    _, ratio, pos, text, ids = load(model_dir)
    cls = classify(ratio[0::2], pos)
    k = text.max() + 1
    return dict(n_prompts=int(k), **{f"n{c}": np.bincount(text, weights=cls == c, minlength=k) for c in (1, 2, 3, 4)},
                top_persistent=collections.Counter(decode(ids[cls == 2])).most_common())


def decoder(mid: str):
    """ids -> decoded strings, with the model's own tokenizer."""
    from transformers import AutoTokenizer

    from .load_models import read_lock

    tok = AutoTokenizer.from_pretrained(read_lock(REPO_ROOT / "models.lock.json")["models"][mid]["snapshot_path"])
    return lambda ids: [tok.decode([int(i)], clean_up_tokenization_spaces=False) for i in ids]


def analyse_model(mid: str, dirs_by_corpus: dict) -> dict:
    model_dir = dirs_by_corpus["wikitext"][mid]
    man = read_json(model_dir / "manifest.json")
    sites = read_json(model_dir / "sites.json")["sites"]
    l2, ratio, pos, text, ids = load(model_dir)
    S = ratio.shape[0]
    L = (S - 1) // 2
    blocks = ratio[0::2]
    cls = classify(blocks, pos)
    huge = cls > 0
    k = text.max() + 1
    lr = np.log(ratio)
    res = dict(model_id=mid, family=family_of(mid), size=size_label(man["model_loading"]["parameter_count_loaded"]),
               n_params=man["model_loading"]["parameter_count_loaded"], width=man["architecture"]["width"], L=L,
               mixer=sites[0]["site_type"].removeprefix("pre_"), n_prompts=int(k), n_tokens=len(pos),
               site_depth=np.arange(S) / (2 * L), cls=cls, pos=pos, text=text,
               peak=blocks[1:L].max(axis=0), duration=(blocks[1:L] > HUGE).mean(axis=0))
    # Depth profile: median ratio of each group of tokens at every site.
    groups = {"persistent": (cls == 1) | (cls == 2), "transient": (cls == 3) | (cls == 4), "first": pos == 0}
    res["profile"] = {g: np.median(ratio[:, sel], axis=1) if sel.any() else None for g, sel in groups.items()}
    # The same in absolute norm: the persistent token's own norm and the median token's norm.
    res["abs_persistent"] = np.median(l2[:, groups["persistent"]], axis=1) if groups["persistent"].any() else None
    res["median_norm"] = np.median(l2[:, pos > 0], axis=1)
    above = ratio[:, huge] > HUGE
    res["onset_site"] = above.argmax(axis=0)                     # first site above HUGE, per huge token
    res["end_site"] = S - 1 - above[::-1].argmax(axis=0)         # last site above HUGE
    res["jumps"] = sublayer_jumps(lr[:, huge])
    res["rise"] = lr[:, huge].max(axis=0) - lr[0, huge]          # total rise of log ratio from the embedding
    res["huge_cls"] = cls[huge]
    # Share of the sum of the norms carried by the huge tokens, at the middle block inputs.
    hb = blocks[1:L] > HUGE
    nb = l2[0::2][1:L]
    res["sum_share"] = (nb * hb).sum(axis=1) / nb.sum(axis=1)
    # Constancy across prompts: first token's norm vs ordinary tokens at the same depth (block inputs).
    nb_all = l2[0::2]
    first_huge = cls == 1
    ordinary = (cls == 0) & (pos > 0)
    res["cv_first"] = nb_all[:, first_huge].std(axis=1, ddof=1) / nb_all[:, first_huge].mean(axis=1) \
        if first_huge.sum() > 2 else None
    res["cv_ordinary"] = nb_all[:, ordinary].std(axis=1, ddof=1) / nb_all[:, ordinary].mean(axis=1)
    res["plateau"] = (np.median(blocks[:, first_huge], axis=1) > HUGE) if first_huge.any() else np.zeros(L + 1, bool)
    # Which tokens: first occurrence, positions, decoded strings.
    first = first_occurrence(ids, text)
    other = huge & (pos > 0)
    hid = np.unique(ids[other])
    cand = np.isin(ids, hid) & (pos > 0)
    res.update(first_occ=first, n_other=int(other.sum()),
               first_share=float(first[other].mean()) if other.any() else np.nan,
               p_first=float(huge[cand & first].mean()) if (cand & first).any() else np.nan,
               p_later=float(huge[cand & ~first].mean()) if (cand & ~first).any() else np.nan,
               n_first=int((cand & first).sum()), n_later=int((cand & ~first).sum()),
               other_pos=pos[other])
    decode = decoder(mid)
    strings = decode(ids[other | (pos == 0)])
    s_of = dict(zip(np.flatnonzero(other | (pos == 0)), strings))
    res["top_other"] = collections.Counter((s_of[i], int(cls[i])) for i in np.flatnonzero(other)).most_common()
    res["first_strings"] = [s_of[i] for i in np.flatnonzero(pos == 0)]     # same order as peak[pos == 0]
    # Prompts whose first token is not persistently huge: which token is, and where?
    first_cls = dict(zip(text[pos == 0], cls[pos == 0]))
    res["handover"] = [(s_of[i], int(pos[i]), s_of[np.flatnonzero((text == text[i]) & (pos == 0))[0]],
                        int(first_cls[text[i]])) for i in np.flatnonzero(cls == 2) if first_cls[text[i]] != 1]
    res["per_prompt"] = {c: np.bincount(text, weights=cls == c, minlength=k) for c in (1, 2, 3, 4)}
    res["corpora"] = {name: counts(dirs[mid], decode) for name, dirs in dirs_by_corpus.items() if mid in dirs}
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "huge")
    args = p.parse_args(argv)
    dirs = {name: select_model_dirs(args.runs_root, name) for name in CORPORA}
    models = []
    for mid in dirs["wikitext"]:
        m = analyse_model(mid, dirs)
        models.append(m)
        n = [int((m["cls"] == c).sum()) for c in (1, 2, 3, 4)]
        print(f"[{mid}] persistent: first token {n[0]}/{m['n_prompts']}, later {n[1]}; transient: first token "
              f"{n[2]}, later {n[3]}", flush=True)
    order = [f for f, _ in FAMILIES]
    models.sort(key=lambda m: (order.index(m["family"]), m["n_params"]))
    from .huge_report import report

    report(models, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
