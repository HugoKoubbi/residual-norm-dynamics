"""Which tokens have small embedding norms, and why (``prenorm-embedding-tokens``).

Uses the norms saved by ``prenorm-embeddings`` and each model's tokenizer (no model is loaded). Every token
of the vocabulary is put in one category:

* ``special/reserved``: tokens declared special or added by the tokenizer, Mistral's ``[control_N]``, ``<unk>``;
* ``byte fallback``: SentencePiece byte tokens ``<0xNN>``;
* ``partial character``: byte-level BPE tokens holding only part of a multi-byte character (decode to U+FFFD);
* otherwise the main Unicode script of its letters (Latin, CJK, Cyrillic, Thai, ...), ``Latin code-like``
  (camelCase, underscores, letters mixed with digits), ``digits``, ``punctuation/symbols`` or ``whitespace``.

Reachability (byte-level BPE tokenizers only): a token is *unreachable* when encoding its own text does
not give back that single token. Such a token never occurs in tokenized text, so the model never sees it
as an input or a target. For SentencePiece-style tokenizers (Mistral) decoding drops the word-boundary
marker, so the test is not applied.

The smallest norms are the 1% of the vocabulary with the lowest norm; "near zero" is below 5% of the median.
Writes ``embeddings/small_norms.md`` and figures ``embeddings/figures/small_norms_*``.
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import re
import unicodedata
from pathlib import Path

import numpy as np

from .config import REPO_ROOT, resolve_path

CODE = re.compile(r"[a-z][A-Z]|_|[A-Za-z]\d|\d[A-Za-z]")
SPM_RESERVED = re.compile(r"\[control_\d+\]|<unk>|<s>|</s>|<pad>")
SCRIPT = {"CJK": "CJK", "HIRAGANA": "Japanese kana", "KATAKANA": "Japanese kana", "HANGUL": "Korean",
          "LATIN": "Latin", "CYRILLIC": "Cyrillic", "ARABIC": "Arabic", "THAI": "Thai", "HEBREW": "Hebrew",
          "GREEK": "Greek", "DEVANAGARI": "Indic", "BENGALI": "Indic", "TAMIL": "Indic", "TELUGU": "Indic",
          "GUJARATI": "Indic", "KANNADA": "Indic", "MALAYALAM": "Indic", "GURMUKHI": "Indic"}
ORDER = ["special/reserved", "byte fallback", "partial character", "Thai", "Korean", "CJK", "Japanese kana",
         "Arabic", "Hebrew", "Cyrillic", "Greek", "Indic", "other script", "Latin", "Latin code-like", "digits",
         "punctuation/symbols", "whitespace"]
COLORS = {"special/reserved": "#e34948", "byte fallback": "#9c2223", "partial character": "#eda100",
          "Thai": "#4a3aa7", "Korean": "#e87ba4", "CJK": "#2a78d6", "Japanese kana": "#9ec5f4", "Arabic": "#1baf7a",
          "Hebrew": "#008300", "Cyrillic": "#eb6834", "Greek": "#c9a227", "Indic": "#7b5ea7", "other script": "#888888",
          "Latin": "#d4d2cc", "Latin code-like": "#a8a6a0", "digits": "#5b5a57", "punctuation/symbols": "#3a3936",
          "whitespace": "#000000"}


def script_of(ch: str) -> str | None:
    try:
        return SCRIPT.get(unicodedata.name(ch).split()[0], "other script")
    except ValueError:
        return None


def classify(text: str, raw: str, special: bool) -> str:
    if special:
        return "special/reserved"
    if re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", raw or ""):
        return "byte fallback"
    if "�" in text:
        return "partial character"
    t = text.strip()
    if not t:
        return "whitespace"
    letters = [c for c in t if c.isalpha()]
    if not letters:
        return "digits" if any(c.isdigit() for c in t) else "punctuation/symbols"
    sc = collections.Counter(s for s in map(script_of, letters) if s).most_common(1)
    sc = sc[0][0] if sc else "other script"
    return "Latin code-like" if sc == "Latin" and CODE.search(t) else sc


def analyse_model(npz: Path) -> dict:
    from transformers import AutoTokenizer

    from .load_models import read_lock

    with np.load(npz, allow_pickle=False) as z:
        mid = str(z["model_id"])
        norms = z["input_norms"].astype(float)
        pad = z["input_padding_norms"]
    lock = read_lock(resolve_path("models.lock.json"))
    tok = AutoTokenizer.from_pretrained(lock["models"][mid]["snapshot_path"])
    V = len(norms)
    raw = tok.convert_ids_to_tokens(list(range(V)))
    texts = [tok.decode([i], clean_up_tokenization_spaces=False) for i in range(V)]
    special_ids = set(tok.all_special_ids) | set(tok.added_tokens_decoder.keys())
    special = np.array([(i in special_ids) or bool(SPM_RESERVED.fullmatch(raw[i] or "")) for i in range(V)])
    cats = np.array([classify(texts[i], raw[i], bool(special[i])) for i in range(V)])
    spm = np.mean([bool(r) and r.startswith("▁") for r in raw]) > 0.1
    testable = ~special & ~np.isin(cats, ["partial character", "byte fallback"]) & (not spm)
    reach = np.ones(V, bool)
    if not spm:
        enc = tok(texts, add_special_tokens=False)["input_ids"]
        reach = np.array([e == [i] for i, e in enumerate(enc)])
    unreachable = testable & ~reach
    med = float(np.median(norms))
    k = max(int(0.01 * V), 50)
    low = np.zeros(V, bool)
    low[np.argsort(norms)[:k]] = True
    pad_norm = float(pad.mean()) if len(pad) else float("nan")
    untrained_like = np.abs(norms - pad_norm) < 0.005 * pad_norm if len(pad) and pad_norm > 0 else (
        norms < 0.05 * med if len(pad) else np.zeros(V, bool))
    return dict(model_id=mid, V=V, norms=norms, median=med, cats=cats, special=special, spm=bool(spm),
                unreachable=unreachable, testable=testable, low=low, near_zero=norms < 0.05 * med,
                pad_norm=pad_norm, untrained_like=untrained_like, texts=texts, raw=raw)


def model_rows(r: dict) -> list[dict]:
    out = []
    n, med, cats, low = r["norms"], r["median"], r["cats"], r["low"]
    for c in ORDER:
        sel = cats == c
        if not sel.any():
            continue
        out.append(dict(model_id=r["model_id"], category=c, n_vocab=int(sel.sum()), share_vocab=float(sel.mean()),
                        n_smallest=int((sel & low).sum()), share_smallest=float((sel & low).sum() / low.sum()),
                        enrichment=float(((sel & low).sum() / low.sum()) / sel.mean()),
                        median_norm_rel=float(np.median(n[sel]) / med), n_near_zero=int((sel & r["near_zero"]).sum()),
                        n_unreachable=int((sel & r["unreachable"]).sum())))
    return out


def id_runs(ids: np.ndarray, min_len: int = 50) -> list[tuple[int, int]]:
    """Contiguous runs of token ids (length >= min_len)."""
    ids = np.sort(ids)
    if not len(ids):
        return []
    breaks = np.nonzero(np.diff(ids) > 1)[0]
    starts = np.r_[ids[0], ids[breaks + 1]]
    ends = np.r_[ids[breaks], ids[-1]]
    return [(int(a), int(b)) for a, b in zip(starts, ends) if b - a + 1 >= min_len]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", type=Path, help="runs/*_embeddings directory (default: the latest)")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "embeddings")
    args = p.parse_args(argv)
    run = resolve_path(args.run) if args.run else Path(sorted(glob.glob(str(REPO_ROOT / "runs" / "*_embeddings_*")))[-1])
    results = []
    for f in sorted(run.glob("*.npz")):
        r = analyse_model(f)
        results.append(r)
        print(f"[{r['model_id']}] unreachable {int(r['unreachable'].sum())}, near zero {int(r['near_zero'].sum())}",
              flush=True)
    from .embedding_tokens_report import report

    report(results, run, args.out)
    rows = [row for r in results for row in model_rows(r)]
    with open(args.out / "small_norms_by_category.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in row.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
