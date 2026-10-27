"""How much does each (sub)layer change the residual? Figure 2 of Csordás et al. (2025) (``prenorm-contributions``).

Csordás, Manning and Potts, "Do Language Models Use Their Depth Efficiently?" (NeurIPS 2025), Figure 2, for every
block l with residual h_l, attention (mixer) output a_l and MLP output m_l (h_{l+1} = h_l + a_l + m_l):

    (a) relative contribution:  ‖a_l‖/‖h_l‖,  ‖m_l‖/‖h_l + a_l‖,  ‖a_l + m_l‖/‖h_l‖
    (b) cosine similarity:       cos(a_l, h_l), cos(m_l, h_l + a_l), cos(a_l + m_l, h_l)

each averaged over the tokens. The saved arrays hold the norms at every sublayer input and the squared norm of every
step, so the cosine follows from the norms alone: cos(u, x) = (‖x + u‖² − ‖x‖² − ‖u‖²) / (2 ‖x‖ ‖u‖). (Checked
against the direct computation on GPT-2: largest error 1.3e-4.)

Derived per model: where the relative contribution drops (two-segment fit of its logarithm over the blocks), where
the cosine changes level (two-segment fit), the means over the first and second half, and τ2/L of ``stat/`` (start
of the late growth of the norm) for comparison.

Reads the saved per-token arrays only (no model is run). Writes ``contributions/``.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .config import REPO_ROOT
from .results import read_json
from .stat import FAMILIES, family_of, select_model_dirs, size_label


def cos_from_norms(x: np.ndarray, u: np.ndarray, xu: np.ndarray) -> np.ndarray:
    """cos(u, x) from ‖x‖, ‖u‖ and ‖x + u‖ (polarization identity); NaN where a norm is 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        c = (xu ** 2 - x ** 2 - u ** 2) / (2 * x * u)
    return np.clip(c, -1, 1)


def contributions(l2: np.ndarray, dx2_step: np.ndarray, dx2_block: np.ndarray) -> dict:
    """l2 [2L+1, N] at pre_attn.0, pre_mlp.0, ..., pre_final; dx2_step [2L, N]; dx2_block [L, N].

    Returns per-token arrays [L, N] for the three relative norms and the three cosines of Figure 2."""
    h, hh, h1 = l2[0:-1:2], l2[1::2], l2[2::2]
    a, m, b = (np.sqrt(np.clip(v, 0, None)) for v in (dx2_step[0::2], dx2_step[1::2], dx2_block))
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(rel_attn=a / h, rel_mlp=m / hh, rel_both=b / h,
                    cos_attn=cos_from_norms(h, a, hh), cos_mlp=cos_from_norms(hh, m, h1),
                    cos_both=cos_from_norms(h, b, h1))


def two_segments(y: np.ndarray) -> tuple[int, float, float]:
    """Best split of y into two constant segments (least squares): (k, mean before, mean after), split before y[k]."""
    best = None
    for k in range(2, len(y) - 1):
        sse = ((y[:k] - y[:k].mean()) ** 2).sum() + ((y[k:] - y[k:].mean()) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, k)
    k = best[1]
    return k, float(y[:k].mean()), float(y[k:].mean())


def tau2_over_L(stat_dir: Path) -> dict:
    path = stat_dir / "depth_relation.csv"
    if not path.exists():
        return {}
    with open(path) as f:
        return {r["model_id"]: float(r["tau2_over_L"]) for r in csv.DictReader(f)}


def analyse(model_dir: Path, tau2: dict) -> dict:
    man = read_json(model_dir / "manifest.json")
    sites = read_json(model_dir / "sites.json")["sites"]
    with np.load(model_dir / "token_norms.npz", allow_pickle=False) as z:
        l2 = z["l2"].astype(np.float64)
        step, block = z["dx2_step"].astype(np.float64), z["dx2_block"].astype(np.float64)
        pos = z["position"]
    L = (l2.shape[0] - 1) // 2
    c = contributions(l2, step, block)
    mid = man["model_id"]
    res = dict(model_id=mid, family=family_of(mid), size=size_label(man["model_loading"]["parameter_count_loaded"]),
               n_params=man["model_loading"]["parameter_count_loaded"], L=L, n_tokens=len(pos),
               mixer=sites[0]["site_type"].removeprefix("pre_"), tau2_over_L=tau2.get(mid, np.nan))
    for k, v in c.items():
        res[k] = np.nanmean(v, axis=1)                         # mean over all tokens, as in the paper
        res[f"{k}_no_first"] = np.nanmean(v[:, pos > 0], axis=1)
    # Where the contribution drops and where the cosine changes, over blocks 1 .. L−3 (block 0 and the last blocks
    # are special in every model).
    inner = np.arange(1, L - 2)
    k, before, after = two_segments(np.log(res["rel_both"][inner]))
    res.update(drop_block=int(inner[k]), drop_factor=float(np.exp(before - after)))
    k, before, after = two_segments(res["cos_both"][inner])
    res.update(cos_block=int(inner[k]), cos_before=before, cos_after=after)
    half = L // 2
    res.update(rel_first=float(np.median(res["rel_both"][1:half])), rel_second=float(np.median(res["rel_both"][half:L - 2])),
               rel_last=float(res["rel_both"][L - 1]),
               cos_first=float(res["cos_both"][1:half].mean()), cos_second=float(res["cos_both"][half:L - 1].mean()))
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "contributions")
    args = p.parse_args(argv)
    tau2 = tau2_over_L(REPO_ROOT / "stat")
    models = []
    for mid, d in select_model_dirs(args.runs_root, "wikitext").items():
        m = analyse(d, tau2)
        models.append(m)
        print(f"[{mid}] drop ×{m['drop_factor']:.1f} at block {m['drop_block']}/{m['L']}; cosine "
              f"{m['cos_before']:+.2f} → {m['cos_after']:+.2f} at block {m['cos_block']}", flush=True)
    order = [f for f, _ in FAMILIES]
    models.sort(key=lambda m: (order.index(m["family"]), m["n_params"]))
    from .contributions_report import report

    report(models, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
