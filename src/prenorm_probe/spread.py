"""How much do tokens differ from each other, layer by layer? (``prenorm-spread``).

Reads the per-token arrays of the latest complete 64-text WikiText run of every model (``token_norms.npz``;
nothing is re-run) and measures, at every block input t (position 0 excluded):

* the **variance of log‖x_t‖** across tokens, with a 95% interval from resampling whole texts. Norms grow
  10–1000× through depth, so the variance of the norm itself would mostly follow the growth of the median;
  the variance of its logarithm is scale-free (a standard deviation σ means a typical token is about
  e^σ − 1 above or below the typical norm);
* the **concentration** Var/E² of ‖x_t‖ (variance over the squared mean, i.e. (standard deviation / mean)²:
  scale-free, unlike Var/E, which keeps the unit of the norm), over all tokens and without the huge tokens, with
  95% intervals from resampling whole texts; 1/(2d) is its value for random isotropic Gaussian vectors of width d;
* the **bulk** (ratio of the 90th to the 10th percentile of ‖x_t‖) and the **tail** (largest norm / median,
  and the share of tokens above 10× the median), which separate a broad spread from a few huge tokens;
* the same variance of the logarithm for the per-block update size ‖Δx‖, the angle turned and the relative
  step ‖Δx‖/‖x‖;
* the **sources** of the variance of log‖x_t‖: the share explained by which token it is (token id; ids with at
  least 3 occurrences), by its position in the text (bins 1, 2–3, 4–7, ...) and by the text it is in, each as
  an ω² (unbiased share of variance explained by group, one-way analysis of variance).

Writes ``spread/`` (figures, ``summary.csv``, ``curves.csv``, README).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .config import REPO_ROOT
from .results import read_json
from .stat import FAMILIES, family_of, select_model_dirs, size_label

HUGE = 10.0          # a token is "huge" at a layer if its norm exceeds HUGE × the median norm there
N_BOOT = 400


def omega2(values: np.ndarray, groups: np.ndarray, min_size: int = 1) -> float:
    """Unbiased share of variance explained by a grouping (ω² of a one-way ANOVA)."""
    ids, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    keep = cnt[inv] >= min_size
    v, inv = values[keep], np.unique(groups[keep], return_inverse=True)[1]
    k, n = inv.max() + 1, len(v)
    if k < 2 or n <= k:
        return float("nan")
    means = np.bincount(inv, weights=v) / np.bincount(inv)
    sst = ((v - v.mean()) ** 2).sum()
    ssw = ((v - means[inv]) ** 2).sum()
    msw = ssw / (n - k)
    return float((sst - ssw - (k - 1) * msw) / (sst + msw))


def text_bootstrap_var(x: np.ndarray, text: np.ndarray, B: int = N_BOOT, seed: int = 0,
                       relative: bool = False) -> tuple[float, float]:
    """95% interval of the variance of x (of Var/E² if relative) when whole texts are resampled."""
    texts, inv = np.unique(text, return_inverse=True)
    n = np.bincount(inv).astype(float)
    s1 = np.bincount(inv, weights=x)
    s2 = np.bincount(inv, weights=x * x)
    draws = np.random.default_rng(seed).integers(0, len(texts), (B, len(texts)))
    N, S1, S2 = n[draws].sum(1), s1[draws].sum(1), s2[draws].sum(1)
    var = S2 / N - (S1 / N) ** 2
    if relative:
        var = var / (S1 / N) ** 2
    return tuple(np.percentile(var, [2.5, 97.5]))


def analyse(model_dir: Path) -> dict:
    man = read_json(model_dir / "manifest.json")
    sites = read_json(model_dir / "sites.json")["sites"]
    first = sites[0]["site_type"]
    bidx = [i for i, s in enumerate(sites) if s["site_type"] in (first, "pre_final")]
    L = len(bidx) - 1
    with np.load(model_dir / "token_norms.npz", allow_pickle=False) as z:
        keep = z["position"] > 0
        l2 = z["l2"][bidx][:, keep].astype(np.float64)
        dx = np.sqrt(np.clip(z["dx2_block"][:, keep].astype(np.float64), 0, None))
        du = np.sqrt(np.clip(z["du2_block"][:, keep].astype(np.float64), 0, None))
        pos, text, ids = z["position"][keep], z["sample_index"][keep], z["input_ids"][keep]
    ln = np.log(np.clip(l2, 1e-30, None))
    angle = np.degrees(2 * np.arcsin(np.clip(du / 2, 0, 1)))
    rel = dx / np.clip(l2[:-1], 1e-30, None)
    pos_bin = np.floor(np.log2(pos)).astype(int)
    out = dict(model_id=man["model_id"], family=family_of(man["model_id"]),
               size=size_label(man["model_loading"]["parameter_count_loaded"]),
               n_params=man["model_loading"]["parameter_count_loaded"], width=man["architecture"]["width"], L=L,
               n_tokens=int(keep.sum()),
               depth=np.arange(L + 1) / L, step_depth=np.arange(1, L + 1) / L, ids=ids, pos=pos)
    med = np.median(l2, axis=1)
    q10, q90 = np.percentile(l2, [10, 90], axis=1)
    out["var_log"] = ln.var(axis=1)
    out["var_ci"] = np.array([text_bootstrap_var(ln[t], text) for t in range(L + 1)])
    out["p90_p10"] = q90 / q10
    out["max_over_median"] = l2.max(axis=1) / med
    out["huge_share"] = (l2 > HUGE * med[:, None]).mean(axis=1)
    out["huge_mask"] = l2 > HUGE * med[:, None]
    out["huge_sum_share"] = (l2 * out["huge_mask"]).sum(axis=1) / l2.sum(axis=1)
    out["rel_var"] = l2.var(axis=1) / l2.mean(axis=1) ** 2
    out["var_over_mean"] = l2.var(axis=1) / l2.mean(axis=1)
    out["rel_var_ci"] = np.array([text_bootstrap_var(l2[t], text, relative=True) for t in range(L + 1)])
    bulk = np.where(out["huge_mask"], np.nan, l2)
    out["rel_var_bulk"] = np.nanvar(bulk, axis=1) / np.nanmean(bulk, axis=1) ** 2
    out["rel_var_bulk_ci"] = np.array([text_bootstrap_var(l2[t][~out["huge_mask"][t]], text[~out["huge_mask"][t]],
                                                          relative=True) for t in range(L + 1)])
    for name, arr in (("update", dx), ("angle", angle), ("relstep", rel)):
        out[f"var_log_{name}"] = np.log(np.clip(arr, 1e-30, None)).var(axis=1)
    out["src_token"] = np.array([omega2(ln[t], ids, 3) for t in range(L + 1)])
    out["src_position"] = np.array([omega2(ln[t], pos_bin) for t in range(L + 1)])
    out["src_text"] = np.array([omega2(ln[t], text) for t in range(L + 1)])
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "spread")
    args = p.parse_args(argv)
    models = []
    for mid, d in select_model_dirs(args.runs_root).items():
        models.append(analyse(d))
        print(f"[{mid}] done", flush=True)
    order = [f for f, _ in FAMILIES]
    models.sort(key=lambda m: (order.index(m["family"]), m["n_params"]))
    from .spread_report import report

    report(models, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
