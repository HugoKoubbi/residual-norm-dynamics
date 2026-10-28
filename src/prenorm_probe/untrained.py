"""Trained checkpoints against untrained networks of the same architecture (``prenorm-untrained``).

The untrained networks are built from each checkpoint's configuration and initialised by Transformers' own
``_init_weights`` (``config.initializer_range``, seed 0), then measured exactly like the trained ones
(``configs/untrained.yaml``). For every architecture measured both ways, the same statistics as the norm pages:

* ``stat/``: the median norm ‖x_t‖ at every block input, the three-phase exponential fit, and the other per-block
  curves (squared velocity, direction change, relative step, alignment cos(x, Δx));
* a **random walk** for comparison: ‖x_t‖² = α + β t (each block adds an update of fixed size orthogonal to the
  residual, as expected at initialisation), scored like the forms of ``stat/`` (R² and AICc on log ‖x_t‖);
* ``contributions/``: ‖a_l + m_l‖/‖h_l‖ and cos(a_l + m_l, h_l) per block;
* ``spread/``: the variance of log‖x‖ across tokens and Var/E² without the huge tokens;
* ``huge/``: persistent and transient huge tokens;
* ``prompts/``: how much the median-norm curve depends on the prompt, against shuffled prompts.

Reads the saved per-token arrays only. Writes ``untrained/``.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from .config import REPO_ROOT
from .stat import FAMILIES, FORM_BY_KEY, SELECTED, fit_range, fit_selected, model_curves, score_form, select_model_dirs

KINDS = ("trained", "untrained")


def random_walk(t: np.ndarray, norm: np.ndarray, L: int) -> dict:
    """‖x_t‖² = α + β t by least squares over the fit range of stat/, scored on log ‖x_t‖ (R², AICc, p = 2)."""
    sel = fit_range(t, norm[None], L)
    tt, y = t[sel].astype(float), norm[sel]
    X = np.column_stack([np.ones_like(tt), tt])
    (alpha, beta), *_ = np.linalg.lstsq(X, y ** 2, rcond=None)
    if alpha < 0:                                  # α, β ≥ 0: a squared norm cannot start negative
        alpha, beta = 0.0, float(tt @ y ** 2 / (tt @ tt))
    if beta < 0:
        alpha, beta = float(np.mean(y ** 2)), 0.0
    pred = alpha + beta * tt
    ly = np.log(y)
    if np.any(pred <= 0):
        return {"alpha": alpha, "beta": beta, "r2": np.nan, "aicc": np.nan}
    res = 0.5 * np.log(pred) - ly
    n, p = len(tt), 2
    rss = float((res ** 2).sum())
    return {"alpha": float(alpha), "beta": float(beta), "r2": 1 - rss / float(((ly - ly.mean()) ** 2).sum()),
            "aicc": n * math.log(rss / n) + 2 * p + 2 * p * (p + 1) / (n - p - 1)}


def analyse_run(mid: str, model_dir: Path, B: int, device) -> dict:
    from .contributions import analyse as contributions
    from .huge import analyse_model as huge
    from .prompts import analyse_model as prompts
    from .spread import analyse as spread

    mc = model_curves(model_dir, B, 0, device)
    t, v = mc.curves["norm"]
    fit = fit_selected(t, v, mc.L)
    sel = fit_range(t, v, mc.L)
    exp3 = score_form(FORM_BY_KEY[SELECTED], t[sel].astype(float), np.log(v[0][sel]))
    out = dict(L=mc.L, d=mc.d, n_params=mc.n_params, size=mc.size, family=mc.family,
               curves={k: (c[0], c[1][0]) for k, c in mc.curves.items()},
               exp3={**fit["point"], "r2": exp3["r2"], "aicc": exp3["aicc"], "loo": exp3["loo"]},
               walk=random_walk(t, v[0], mc.L))
    c = contributions(model_dir, {})
    out["contrib"] = {k: c[k] for k in ("rel_both", "cos_both", "rel_both_no_first", "cos_both_no_first")}
    s = spread(model_dir)
    out["spread"] = {k: s[k] for k in ("var_log", "rel_var", "rel_var_bulk", "huge_share", "width", "depth")}
    h = huge(mid, {"wikitext": {mid: model_dir}})
    out["huge"] = {"counts": [int((h["cls"] == k).sum()) for k in (1, 2, 3, 4)],
                   "first_peak": float(np.median(h["peak"][h["pos"] == 0])),
                   "max_peak_other": float(h["peak"][h["pos"] > 0].max())}
    pr = prompts(mid, {"wikitext": {mid: model_dir}})
    mid_l = slice(1, pr["L"])
    out["prompts"] = {"effect": float(np.median(pr["effect"][mid_l])),
                      "sd_between": float(np.median(pr["sd_between"][mid_l])),
                      "sd_null": float(np.median(pr["sd_null"][mid_l])),
                      "sig_share": float((pr["p_effect"][mid_l] <= 0.05).mean())}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "untrained")
    p.add_argument("--bootstrap", type=int, default=200)
    args = p.parse_args(argv)
    import torch

    device = torch.device("cpu")
    dirs = {k: select_model_dirs(args.runs_root, "wikitext", init=i)
            for k, i in (("trained", "pretrained"), ("untrained", "random"))}
    models = []
    for mid in dirs["untrained"]:
        if mid not in dirs["trained"]:
            continue
        m = {"model_id": mid, **{k: analyse_run(mid, dirs[k][mid], args.bootstrap, device) for k in KINDS}}
        m.update(family=m["trained"]["family"], size=m["trained"]["size"], L=m["trained"]["L"],
                 n_params=m["trained"]["n_params"])
        models.append(m)
        g = {k: m[k]["curves"]["norm"][1][m["L"] - 1] / m[k]["curves"]["norm"][1][2] for k in KINDS}
        print(f"[{mid}] growth from layer 2 to L−1: trained ×{g['trained']:.1f}, untrained ×{g['untrained']:.2f}; "
              f"random-walk R² {m['trained']['walk']['r2']:.3f} / {m['untrained']['walk']['r2']:.3f}", flush=True)
    order = [f for f, _ in FAMILIES]
    models.sort(key=lambda m: (order.index(m["family"]), m["n_params"]))
    from .untrained_report import report

    report(models, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
