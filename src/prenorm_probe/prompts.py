"""Does the norm curve depend on the prompt? (``prenorm-prompts``).

Treats each of the 64 texts of a corpus as one prompt (WikiText excerpts drawn at random from different
articles: approximately i.i.d. prompts). For every model, prompt i and block input t, as in ``stat/``:

    m_i(t) = median over the tokens of prompt i (position 0 excluded) of ‖x_t‖

and, to measure concentration relative to the size of the norm (Var/E², scale-free; Var/E keeps the unit of the
norm and grows with it):

    between(t) = Var_i(E_i) / (mean_i E_i)²   with E_i(t) the mean norm of the tokens of prompt i
    c_i(t)     = Var / E² of the norms of the tokens of prompt i             (concentration inside the prompt)

each once over all tokens and once without the huge tokens (norm > HUGE × the median at that depth, as in
``spread/``), which dominate a mean and a variance.

Prompts differ even if the prompt has no effect, because each has only a few hundred tokens. The null
comparison shuffles the tokens between prompts while keeping, for every prompt, exactly the same positions (the
prompt label is permuted among the tokens that share a position), and recomputes everything. Reported, at every
depth:

* the spread of the prompt curves: standard deviation over prompts of log m_i(t) (≈ relative difference);
* the **prompt effect**: variance over prompts of log m_i(t) divided by its mean under the null (1 = the prompt
  explains nothing beyond chance), with a permutation p-value; the same ratio for between(t), and for the
  variance over prompts of log c_i(t) (does the concentration inside a prompt depend on the prompt?);
* the three-regime fit of ``stat/`` (growth rate per block in three phases, breakpoints τ1, τ2) on every prompt's
  curve m_i(t), and on the null pseudo-prompts: how much the fitted parameters vary between prompts;
* across the six corpora of ``prenorm_probe.corpora``: the spread of the corpus-level curves, to compare the type
  of prompt with the individual prompt.

Reads the saved per-token arrays only (no model is run). Writes ``prompts/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .config import REPO_ROOT
from .corpora import CORPORA
from .results import read_json
from .spread import HUGE
from .stat import FAMILIES, family_of, select_model_dirs, size_label

N_PERM = 200
N_FIT_PERM = 20      # null permutations whose pseudo-prompt curves are also fitted (64 fits each)


def group_medians(values: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """values [S, N], labels [N] in 0..k-1 -> medians [S, k] (lower median)."""
    order = np.argsort(labels, kind="stable")
    lab = labels[order]
    counts = np.bincount(lab, minlength=k)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    v = values[:, order]
    out = np.empty((values.shape[0], k))
    for g in range(k):
        seg = v[:, starts[g]:starts[g] + counts[g]]
        out[:, g] = np.median(seg, axis=1)
    return out


def onehot(labels: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros((len(labels), k))
    out[np.arange(len(labels)), labels] = 1
    return out


def group_means(values: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """values [S, N], labels [N] in 0..k-1 -> means [S, k]."""
    return (values @ onehot(labels, k)) / np.bincount(labels, minlength=k)


def concentration(l2: np.ndarray, keep: np.ndarray, labels: np.ndarray, k: int) -> dict:
    """Var/E² (and Var/E) of the norms l2 [S, N] over the tokens kept by keep [S, N] (0/1), labels [N] in 0..k-1.

    between: over the k prompt means [S]; within: over the tokens of each prompt [S, k] (population variance)."""
    oh = onehot(labels, k)
    n = keep @ oh
    mean = (l2 * keep) @ oh / n
    var = (l2 * l2 * keep) @ oh / n - mean ** 2
    mbar = mean.mean(axis=1)
    return dict(between=mean.var(axis=1, ddof=1) / mbar ** 2, within=var / mean ** 2,
                between_vm=mean.var(axis=1, ddof=1) / mbar, within_vm=var / mean)


def fit_params(logm: np.ndarray, L: int) -> dict:
    """Three-regime fit of stat/ on every column of logm [L+1, n] (curves of log median norms)."""
    from .stat import fit_selected

    t = np.arange(L + 1)
    vals = np.exp(logm.T)                               # [n, L+1], one row per curve
    f = fit_selected(t, np.vstack([vals[:1], vals]), L)  # row 0 duplicated: fit_selected treats it as the point
    return {k: f[f"{k}_boot"][1:] for k in ("lam1", "lam2", "lam3", "tau1", "tau2")}


def position_matched_shuffle(labels: np.ndarray, pos: np.ndarray, rng) -> np.ndarray:
    """Permute prompt labels among the tokens that share a position (each prompt keeps exactly its positions)."""
    base = np.lexsort((labels, pos))                    # tokens sorted by position, then label
    rand = np.lexsort((rng.random(len(pos)), pos))      # tokens sorted by position, random order within
    out = np.empty_like(labels)
    out[rand] = labels[base]
    return out


def load(model_dir: Path):
    sites = read_json(model_dir / "sites.json")["sites"]
    first = sites[0]["site_type"]
    bidx = [i for i, s in enumerate(sites) if s["site_type"] in (first, "pre_final")]
    with np.load(model_dir / "token_norms.npz", allow_pickle=False) as z:
        keep = z["position"] > 0
        l2 = z["l2"][bidx][:, keep].astype(np.float64)
        text, pos = z["sample_index"][keep], z["position"][keep]
    _, text = np.unique(text, return_inverse=True)
    return np.log(np.clip(l2, 1e-30, None)), text, pos


def analyse_model(mid: str, dirs_by_corpus: dict, seed: int = 0) -> dict:
    man = read_json(dirs_by_corpus["wikitext"][mid] / "manifest.json")
    ln, text, pos = load(dirs_by_corpus["wikitext"][mid])
    k = text.max() + 1
    L = ln.shape[0] - 1
    logm = group_medians(ln, text, k)                  # log of the per-prompt median norm (median of the logs)
    l2 = np.exp(ln)
    keep = {"all": np.ones_like(l2),                   # "bulk": without the tokens above HUGE × the median there
            "bulk": (ln <= np.log(HUGE) + np.median(ln, axis=1, keepdims=True)).astype(float)}
    # Tokens that are huge at some middle layer: they dominate the mean norm of their prompt.
    huge = 1 - keep["bulk"][1:L].min(axis=0)
    rng = np.random.default_rng(seed)
    null_between = np.empty((N_PERM, L + 1))
    null_conc = {f"{w}_{q}": np.empty((N_PERM, L + 1)) for w in keep for q in ("between", "within_var", "within_med")}
    null_huge = np.empty(N_PERM)
    null_curves = []

    def conc_stats(lab):
        out = {}
        for w, kp in keep.items():
            c = concentration(l2, kp, lab, k)
            out[f"{w}_between"] = c["between"]
            out[f"{w}_within_var"] = np.log(c["within"]).var(axis=1, ddof=1)
            out[f"{w}_within_med"] = np.median(c["within"], axis=1)
        return out

    for b in range(N_PERM):
        lab = position_matched_shuffle(text, pos, rng)
        m = group_medians(ln, lab, k)
        null_between[b] = m.var(axis=1, ddof=1)
        for key, v in conc_stats(lab).items():
            null_conc[key][b] = v
        null_huge[b] = np.bincount(lab, weights=huge, minlength=k).var(ddof=1)
        if b < N_FIT_PERM:
            null_curves.append(m)
    obs_between = logm.var(axis=1, ddof=1)
    obs_conc = conc_stats(text)
    res = dict(model_id=mid, family=family_of(mid), size=size_label(man["model_loading"]["parameter_count_loaded"]),
               n_params=man["model_loading"]["parameter_count_loaded"], width=man["architecture"]["width"], L=L,
               depth=np.arange(L + 1) / L, n_prompts=int(k), tokens_per_prompt=np.bincount(text), logm=logm,
               null_curves=np.concatenate(null_curves, axis=1), sd_between=np.sqrt(obs_between),
               sd_null=np.sqrt(null_between.mean(0)),
               effect=obs_between / null_between.mean(0),
               p_effect=(1 + (null_between >= obs_between).sum(0)) / (1 + N_PERM),
               huge_per_prompt=np.bincount(text, weights=huge, minlength=k), huge_var_null=float(null_huge.mean()))
    for w in keep:
        c = concentration(l2, keep[w], text, k)
        res[f"conc_{w}"] = c                               # between [S], within [S, k], and the Var/E versions
        res[f"conc_{w}_null_between"] = null_conc[f"{w}_between"].mean(0)
        res[f"conc_{w}_null_within_med"] = null_conc[f"{w}_within_med"].mean(0)
        for q in ("between", "within_var"):
            obs, null = obs_conc[f"{w}_{q}"], null_conc[f"{w}_{q}"]
            res[f"effect_{w}_{q}"] = obs / null.mean(0)
            res[f"p_{w}_{q}"] = (1 + (null >= obs).sum(0)) / (1 + N_PERM)
    res["fit"] = fit_params(logm, L)
    res["fit_null"] = fit_params(res["null_curves"], L)         # N_FIT_PERM blocks of k pseudo-prompts
    res["fit_pooled"] = fit_params(np.median(ln, axis=1, keepdims=True), L)
    # Prompt types: per corpus, the median over its prompts of log m_i(t) and the spread across its prompts.
    res["corpus_curves"], res["corpus_sd"] = {}, {}
    for name, dirs in dirs_by_corpus.items():
        if mid not in dirs:
            continue
        c_ln, c_text, _ = load(dirs[mid])
        c_logm = group_medians(c_ln, c_text, c_text.max() + 1)
        if c_logm.shape[0] != L + 1:
            continue
        res["corpus_curves"][name] = np.median(c_logm, axis=1)
        res["corpus_sd"][name] = c_logm.std(axis=1, ddof=1)
    if len(res["corpus_curves"]) >= 2:
        cc = np.stack(list(res["corpus_curves"].values()))
        res["sd_between_corpora"] = cc.std(axis=0, ddof=1)
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "prompts")
    args = p.parse_args(argv)
    dirs = {name: select_model_dirs(args.runs_root, name) for name in CORPORA}
    models = []
    for mid in dirs["wikitext"]:
        models.append(analyse_model(mid, dirs))
        m = models[-1]
        mid_l = slice(1, m["L"])
        print(f"[{mid}] prompt spread {100 * np.median(m['sd_between'][mid_l]):.1f}% (null "
              f"{100 * np.median(m['sd_null'][mid_l]):.1f}%), effect x{np.median(m['effect'][mid_l]):.1f}", flush=True)
    order = [f for f, _ in FAMILIES]
    models.sort(key=lambda m: (order.index(m["family"]), m["n_params"]))
    from .prompts_report import report

    report(models, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
