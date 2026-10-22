"""Depth statistics: which functional form describes each per-layer curve, and how it relates to depth.

``prenorm-stat`` reads the saved per-token arrays of every model (latest complete
64-sample run per model; nothing is re-run) and writes ``stat/``.

Curves (position-0 tokens excluded throughout; t = number of blocks applied,
block input x_t, step t goes x_{t-1} -> x_t):

    norm       median ||x_t||
    velocity   mean ||x_t - x_{t-1}||^2 / d
    direction  median ||x̂_t - x̂_{t-1}||
    relstep    median ||x_t - x_{t-1}|| / ||x_{t-1}||
    alignment  median cos(x_{t-1}, x_t - x_{t-1})   (not fitted: can be <= 0)

**Form comparison.** Fifteen candidate forms are fitted to each curve of each
model on the fixed range 2 <= t <= L-1 (embedding, first block and last block
excluded): power law, exponential, logarithmic, linear, power x exponential,
quadratic/cubic in log-log or semi-log, stretched exponential, and two- or
three-regime piecewise forms with breakpoints chosen by exhaustive search (each
regime keeps at least three points). All are scored on log y (relative error):
R², AICc (penalises parameters; breakpoints counted as parameters),
leave-one-layer-out prediction error, and extrapolation error (fit on the first
75% of the range, predict the rest). A floor for any smooth description is the
error of predicting each layer from the mean of its two neighbours.

**Selected form.** Three exponential regimes,

    log y = a + λ1 t + (λ2 - λ1) (t - τ1)_+ + (λ3 - λ2) (t - τ2)_+ ,

i.e. a constant per-block growth rate in each of three depth ranges. It has the
lowest AICc for every curve and the lowest leave-one-out error for norm,
velocity and relative step (for direction it ties with two regimes). Reported:
λ1, λ2, λ3 (per block; e^λ is the per-block factor), τ1, τ2 (also as τ/L).

**Uncertainty.** 95% percentile intervals from a bootstrap over the texts
(samples resampled with replacement, B replicates, seed 0); curves and fits,
including the breakpoint search, are recomputed per replicate. Token
medians/means are computed on MPS (weighted by the bootstrap counts; medians are
lower weighted medians); the least-squares fits run on the host on these
already-reduced curves.

**Across models.** Per-model scalars (final RMS, final/initial amplification,
total angle turned, path length / final norm, onset of the last norm regime
τ2/L, late norm rate λ3·L) against the model's depth L: log-log OLS within each
family having >= 3 distinct L and pooled, with Student-t intervals across models.

Caveats: the fits summarise finite checkpoints over their own layers; they are
not limits as L -> infinity, and an exponential regime is not evidence of
explosion. Across models, width, data, training and tokenizer change with L.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .config import REPO_ROOT
from .results import read_json, read_token_norms

CURVES = {
    # name: (symbol, y-label, kind)  kind: "input" (t = 0..L) or "step" (t = 1..L)
    "norm": ("α", "median ‖x_t‖", "input"),
    "norm_rms": ("α_rms", "RMS over tokens of ‖x_t‖", "input"),
    "velocity": ("β", "mean ‖x_t − x_(t−1)‖² / d", "step"),
    "velocity_median": ("β_med", "median ‖x_t − x_(t−1)‖² / d", "step"),
    "direction": ("γ", "median ‖x̂_t − x̂_(t−1)‖", "step"),
    "relstep": ("δ", "median ‖x_t − x_(t−1)‖ / ‖x_(t−1)‖", "step"),
    "alignment": (None, "median cos(x_(t−1), x_t − x_(t−1))", "step"),
}
FAMILIES = [
    ("GPT-2", "openai-community/gpt2"),
    ("SmolLM2", "HuggingFaceTB/SmolLM2-"),
    ("SmolLM3", "HuggingFaceTB/SmolLM3-"),
    ("Qwen2.5", "Qwen/Qwen2.5-"),
    ("Qwen3", "Qwen/Qwen3-"),
    ("Qwen3.5", "Qwen/Qwen3.5-"),
    ("Mistral", "mistralai/"),
]
PANELS = [("GPT-2",), ("SmolLM2", "SmolLM3"), ("Qwen2.5",), ("Qwen3",), ("Qwen3.5",), ("Mistral",)]


def family_of(model_id: str) -> str:
    for name, prefix in FAMILIES:
        if model_id.startswith(prefix):
            return name
    return "other"


def size_label(n_params: int) -> str:
    return f"{n_params / 1e9:.2g}B" if n_params >= 1e9 else f"{n_params / 1e6:.0f}M"


# ----------------------------------------------------------------------------
# Run selection
# ----------------------------------------------------------------------------

def select_model_dirs(runs_root: Path) -> dict[str, Path]:
    """Latest complete 64-sample run per model that has the finite-difference arrays."""
    best: dict[str, Path] = {}
    for m in sorted(glob.glob(str(runs_root / "*" / "models" / "*" / "manifest.json"))):
        p = Path(m).parent
        man = read_json(p / "manifest.json")
        if man.get("status") != "complete" or man.get("num_samples") != 64 or not (p / "token_norms.npz").exists():
            continue
        with np.load(p / "token_norms.npz", allow_pickle=False) as z:
            if "du2_block" not in z.files:
                continue
        best[man["model_id"]] = p  # run directories sort chronologically
    return best


# ----------------------------------------------------------------------------
# Weighted (bootstrap) reductions on MPS
# ----------------------------------------------------------------------------

def bootstrap_weights(sample_index: np.ndarray, n_samples: int, B: int, seed: int, device) -> torch.Tensor:
    """[B+1, N] token weights; row 0 = all ones (point estimate), rows 1.. = bootstrap over samples."""
    g = torch.Generator().manual_seed(seed)
    draws = torch.randint(0, n_samples, (B, n_samples), generator=g)
    counts = torch.zeros(B, n_samples).scatter_add_(1, draws, torch.ones(B, n_samples))
    w = torch.cat([torch.ones(1, n_samples), counts], 0)
    return w[:, torch.from_numpy(sample_index)].to(device=device, dtype=torch.float32)


def wmedian(values: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """values [R, N] (NaN = excluded), w [B1, N] -> lower weighted medians [B1, R]."""
    out = torch.full((w.shape[0], values.shape[0]), float("nan"), device=values.device)
    for r in range(values.shape[0]):
        ok = torch.isfinite(values[r])
        if not bool(ok.any()):
            continue
        vs, order = torch.sort(values[r][ok])
        cs = torch.cumsum(w[:, ok][:, order], dim=1)
        k = torch.searchsorted(cs, cs[:, -1:] * 0.5).clamp(max=vs.numel() - 1).squeeze(1)
        out[:, r] = vs[k]
    return out


def wmean(values: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    ok = torch.isfinite(values)
    v0 = torch.where(ok, values, torch.zeros_like(values))
    return torch.einsum("bn,rn->br", w, v0) / torch.einsum("bn,rn->br", w, ok.float()).clamp(min=1e-30)


# ----------------------------------------------------------------------------
# Per-model curves
# ----------------------------------------------------------------------------

@dataclass
class ModelCurves:
    model_id: str
    family: str
    size: str
    n_params: int
    L: int
    d: int
    dtype: str
    run: str
    curves: dict = field(default_factory=dict)   # name -> (t [T], values [B1, T])
    scalars: dict = field(default_factory=dict)  # name -> values [B1]


def model_curves(mdir: Path, B: int, seed: int, device) -> ModelCurves:
    man = read_json(mdir / "manifest.json")
    sites = read_json(mdir / "sites.json")
    arrs = read_token_norms(mdir / "token_norms.npz")
    site_rows = sites["sites"]
    first = site_rows[0]["site_type"]
    bidx = [i for i, s in enumerate(site_rows) if s["site_type"] in (first, "pre_final")]
    L, d = len(bidx) - 1, int(sites["width"])
    keep = torch.from_numpy(arrs["position"] != 0).to(device)  # position-0 tokens excluded
    nan = float("nan")

    def excl(x):
        return torch.where(keep[None, :] & torch.isfinite(x), x, torch.full_like(x, nan))

    n = torch.from_numpy(arrs["l2"][bidx]).to(device)                 # [L+1, N]
    dx2 = torch.from_numpy(arrs["dx2_block"]).to(device)               # [L, N]
    du2 = torch.from_numpy(arrs["du2_block"]).to(device)
    n0, n1 = n[:-1], n[1:]
    dxn = dx2.clamp(min=0).sqrt()
    cos = ((n1 ** 2 - n0 ** 2 - dx2) / (2 * n0 * dxn)).clamp(-1, 1)
    cos = torch.where((n0 > 0) & (dxn > 0), cos, torch.full_like(cos, nan))
    w = bootstrap_weights(arrs["sample_index"], len(read_json(mdir / "manifest.json")["corpus"]["selected_ids"]),
                          B, seed, device)

    t_in = np.arange(0, L + 1)
    t_st = np.arange(1, L + 1)
    mc = ModelCurves(man["model_id"], family_of(man["model_id"]),
                     size_label(man["model_loading"]["parameter_count_loaded"]),
                     man["model_loading"]["parameter_count_loaded"], L, d, man["model_dtype"], mdir.parent.parent.name)
    mc.curves["norm"] = (t_in, wmedian(excl(n), w).cpu().numpy())
    mc.curves["norm_rms"] = (t_in, wmean(excl(n ** 2), w).sqrt().cpu().numpy())
    mc.curves["velocity"] = (t_st, (wmean(excl(dx2), w) / d).cpu().numpy())
    mc.curves["velocity_median"] = (t_st, (wmedian(excl(dx2), w) / d).cpu().numpy())
    mc.curves["direction"] = (t_st, wmedian(excl(du2.clamp(min=0).sqrt()), w).cpu().numpy())
    mc.curves["relstep"] = (t_st, wmedian(excl(dxn / n0), w).cpu().numpy())
    mc.curves["alignment"] = (t_st, wmedian(excl(cos), w).cpu().numpy())

    # Per-token scalars along the whole depth, then weighted medians over tokens.
    theta = 2 * torch.asin((du2.clamp(min=0).sqrt() / 2).clamp(max=1.0))
    per_token = torch.stack([
        n[-1] / math.sqrt(d),                         # final RMS
        n[-1] / n[0],                                  # final / initial amplification
        torch.rad2deg(theta.sum(0)),                   # total angle turned
        dxn.sum(0) / n[-1],                            # path length / final norm
    ])
    sc = wmedian(excl(per_token), w).cpu().numpy()
    for i, name in enumerate(["final_rms", "amplification", "total_angle_deg", "path_over_final"]):
        mc.scalars[name] = sc[:, i]
    return mc



# ----------------------------------------------------------------------------
# Candidate functional forms
# ----------------------------------------------------------------------------

FIT_CURVES = ["norm", "velocity", "direction", "relstep"]
SELECTED = "exp_3"


def _one(t):
    return np.ones(len(t))


def _t(t):
    return np.asarray(t, dtype=float)


def _lt(t):
    return np.log(np.asarray(t, dtype=float))


@dataclass(frozen=True)
class Form:
    key: str
    label: str
    n_params: int            # including breakpoints / shape parameters (used by AICc)
    space: str               # "log": least squares on log y; "lin": on y (scored on log y)
    n_breaks: int = 0        # piecewise forms: breakpoints searched exhaustively
    kind: str = "basis"      # "basis" | "stretched" | "power_then_exp"
    basis: tuple = ()
    break_axis: str = "t"    # "t" or "log t"

    def candidates(self, t: np.ndarray) -> list[tuple]:
        if self.kind == "stretched":
            return [(c,) for c in np.linspace(0.1, 4.0, 79)]
        if self.n_breaks == 0:
            return [()]
        if len(t) < 6:
            return []
        # Integer depths between the 3rd and the 3rd-to-last layer (each regime keeps >= 3 layers); using the
        # integer grid rather than the given points keeps a left-out layer available as a breakpoint.
        pos = [float(x) for x in np.arange(int(t[2]), int(t[-3]) + 1)]
        if self.n_breaks == 1:
            return [(b,) for b in pos]
        return [(b1, b2) for i, b1 in enumerate(pos) for b2 in pos[i + 2:]]

    def design(self, t: np.ndarray, cand: tuple) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        if self.kind == "stretched":
            return np.column_stack([_one(t), t ** cand[0]])
        if self.kind == "power_then_exp":
            b = cand[0]
            return np.column_stack([_one(t), np.log(np.minimum(t, b)), np.maximum(0.0, t - b)])
        cols = [f(t) for f in self.basis]
        ax = t if self.break_axis == "t" else np.log(t)
        for b in cand:
            cols.append(np.maximum(0.0, ax - (b if self.break_axis == "t" else math.log(b))))
        return np.column_stack(cols)


FORMS = [
    Form("power", "power law  (log y ~ log t)", 2, "log", basis=(_one, _lt)),
    Form("exponential", "exponential  (log y ~ t)", 2, "log", basis=(_one, _t)),
    Form("logarithmic", "logarithmic  (y ~ log t)", 2, "lin", basis=(_one, _lt)),
    Form("linear", "linear  (y ~ t)", 2, "lin", basis=(_one, _t)),
    Form("power_x_exp", "power × exponential  (log y ~ log t + t)", 3, "log", basis=(_one, _lt, _t)),
    Form("quad_loglog", "quadratic in log-log", 3, "log", basis=(_one, _lt, lambda t: _lt(t) ** 2)),
    Form("quad_exp", "quadratic exponential  (log y ~ t + t²)", 3, "log", basis=(_one, _t, lambda t: _t(t) ** 2)),
    Form("stretched", "stretched exponential  (log y ~ t^c)", 3, "log", kind="stretched"),
    Form("cubic_logt", "cubic in log t", 4, "log", basis=(_one, _lt, lambda t: _lt(t) ** 2, lambda t: _lt(t) ** 3)),
    Form("cubic_t", "cubic in t", 4, "log", basis=(_one, _t, lambda t: _t(t) ** 2, lambda t: _t(t) ** 3)),
    Form("power_2", "2 power-law regimes (break in log t)", 4, "log", n_breaks=1, basis=(_one, _lt),
         break_axis="log t"),
    Form("exp_2", "2 exponential regimes (break in t)", 4, "log", n_breaks=1, basis=(_one, _t)),
    Form("power_then_exp", "power law, then exponential", 4, "log", n_breaks=1, kind="power_then_exp"),
    Form("power_3", "3 power-law regimes (2 breaks in log t)", 6, "log", n_breaks=2, basis=(_one, _lt),
         break_axis="log t"),
    Form("exp_3", "3 exponential regimes (2 breaks in t)", 6, "log", n_breaks=2, basis=(_one, _t)),
]
FORM_BY_KEY = {f.key: f for f in FORMS}


def solve_form(form: Form, t: np.ndarray, Y: np.ndarray):
    """Least squares for every row of Y [R, n] (log y, or y for "lin" forms), exhaustive over candidates.

    Returns (candidate per row, beta [R, q]). Batched normal equations in float64.
    """
    cands = form.candidates(t)
    X = np.stack([form.design(t, c) for c in cands])                     # [P, n, q]
    XtX = np.einsum("pni,pnj->pij", X, X)
    XtX += 1e-12 * np.eye(X.shape[2])[None]
    XtY = np.einsum("pni,rn->pir", X, Y)                                  # [P, q, R]
    beta = np.linalg.solve(XtX, XtY)                                     # [P, q, R]
    rss = (Y ** 2).sum(1)[None] - 2 * np.einsum("pir,pir->pr", beta, XtY) \
        + np.einsum("pir,pij,pjr->pr", beta, XtX, beta)
    best = np.argmin(rss, axis=0)
    r = np.arange(Y.shape[0])
    return [cands[k] for k in best], beta[best, :, r]


def predict_log(form: Form, cand: tuple, beta: np.ndarray, t: np.ndarray) -> np.ndarray:
    yh = form.design(t, cand) @ beta
    if form.space == "log":
        return yh
    return np.where(yh > 0, np.log(np.where(yh > 0, yh, 1.0)), np.nan)


def _target(form: Form, ly: np.ndarray) -> np.ndarray:
    return ly if form.space == "log" else np.exp(ly)


def score_form(form: Form, t: np.ndarray, ly: np.ndarray) -> dict:
    """R², AICc, leave-one-layer-out and extrapolation errors, all on log y."""
    n, p = len(t), form.n_params
    (cand,), (beta,) = solve_form(form, t, _target(form, ly)[None])
    res = predict_log(form, cand, beta, t) - ly
    out = {"valid": bool(np.all(np.isfinite(res)))}
    if not out["valid"]:
        return out | {"r2": np.nan, "aicc": np.nan, "loo": np.nan, "extrap": np.nan}
    rss = float((res ** 2).sum())
    out["r2"] = 1 - rss / float(((ly - ly.mean()) ** 2).sum())
    out["aicc"] = n * math.log(rss / n) + 2 * p + (2 * p * (p + 1) / (n - p - 1) if n - p - 1 > 0 else np.inf)
    loo = []
    for i in range(n):
        m = np.arange(n) != i
        if len(form.candidates(t[m])) == 0:
            continue
        (c_i,), (b_i,) = solve_form(form, t[m], _target(form, ly[m])[None])
        loo.append(float(predict_log(form, c_i, b_i, t[i:i + 1])[0] - ly[i]))
    out["loo"] = float(np.sqrt(np.nanmean(np.square(loo)))) if loo else np.nan
    k = int(math.floor(0.75 * n))
    if len(form.candidates(t[:k])) > 0 and k - p >= 1:
        (c_e,), (b_e,) = solve_form(form, t[:k], _target(form, ly[:k])[None])
        ex = predict_log(form, c_e, b_e, t[k:]) - ly[k:]
        out["extrap"] = float(np.sqrt(np.mean(ex ** 2))) if np.all(np.isfinite(ex)) else np.nan
    else:
        out["extrap"] = np.nan
    return out


def fit_range(t: np.ndarray, vals: np.ndarray, L: int):
    sel = (t >= 2) & (t <= L - 1)
    return sel


def neighbour_floor(ly: np.ndarray) -> float:
    """Error of predicting each interior layer from the mean of its two neighbours (smoothness floor)."""
    return float(np.sqrt(np.mean((0.5 * (ly[:-2] + ly[2:]) - ly[1:-1]) ** 2)))


def regime_params(cand: tuple, beta: np.ndarray) -> dict:
    """exp_3 parameters: per-block rates and breakpoints."""
    lam1 = beta[1]
    lam2 = beta[1] + beta[2]
    lam3 = beta[1] + beta[2] + beta[3]
    return {"lam1": lam1, "lam2": lam2, "lam3": lam3, "tau1": cand[0], "tau2": cand[1], "a": beta[0]}


def fit_selected(t: np.ndarray, vals: np.ndarray, L: int) -> dict:
    """Selected form on the point estimate and on every bootstrap replicate (rows 1..)."""
    form = FORM_BY_KEY[SELECTED]
    sel = fit_range(t, vals, L)
    tt = t[sel].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        LY = np.log(np.where(vals[:, sel] > 0, vals[:, sel], np.nan))
    ok_rows = np.all(np.isfinite(LY), axis=1)
    cands, betas = solve_form(form, tt, np.where(np.isfinite(LY), LY, 0.0))
    params = [regime_params(c, b) if ok else None for c, b, ok in zip(cands, betas, ok_rows)]
    point = params[0]
    boots = [p for p in params[1:] if p is not None]
    res = {"t": tt, "cand": cands[0], "beta": betas[0], "point": point, "L": L}
    for k in ("lam1", "lam2", "lam3", "tau1", "tau2"):
        bv = np.array([b[k] for b in boots], dtype=float)
        res[f"{k}_ci"] = (float(np.percentile(bv, 2.5)), float(np.percentile(bv, 97.5)))
        res[f"{k}_boot"] = np.concatenate([[point[k]], bv])
    sc = score_form(form, tt, LY[0])
    res.update({"r2": sc["r2"], "loo": sc["loo"], "extrap": sc["extrap"], "floor": neighbour_floor(LY[0])})
    return res


def compare_forms(models: list[ModelCurves]) -> list[dict]:
    rows = []
    for m in models:
        for c in FIT_CURVES:
            t, v = m.curves[c]
            sel = fit_range(t, v, m.L) & (v[0] > 0)
            tt, ly = t[sel].astype(float), np.log(v[0][sel])
            scores = {f.key: score_form(f, tt, ly) for f in FORMS}
            best = min(s["aicc"] for s in scores.values() if s["valid"])
            for f in FORMS:
                s = scores[f.key]
                rows.append({"model_id": m.model_id, "family": m.family, "L": m.L, "curve": c, "form": f.key,
                             "label": f.label, "n_params": f.n_params, "n_points": len(tt), "valid": s["valid"],
                             "r2_log": s["r2"], "aicc": s["aicc"], "delta_aicc": s["aicc"] - best if s["valid"] else np.nan,
                             "loo_rmse_log": s["loo"], "extrap_rmse_log": s["extrap"],
                             "neighbour_floor_log": neighbour_floor(ly)})
    return rows


# ----------------------------------------------------------------------------
# Plotting helpers
# ----------------------------------------------------------------------------

def _style():
    from . import plot as P  # shared palette and rcParams (no model imports)

    return P


def _ci(vals: np.ndarray):
    return np.nanpercentile(vals[1:], 2.5, axis=0), np.nanpercentile(vals[1:], 97.5, axis=0)


def _panel_grid(title: str):
    P = _style()
    fig, axes = P.plt.subplots(2, 3, figsize=(14.5, 9.4))
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.995)
    fig.subplots_adjust(hspace=0.34, wspace=0.24)
    return P, fig, axes.flatten()


def _legend(ax, **kw):
    return ax.legend(frameon=True, framealpha=0.88, facecolor="#fcfcfb", edgecolor="none", **kw)


def _models_in(panel, models):
    ms = [m for m in models if m.family in panel]
    return sorted(ms, key=lambda m: (panel.index(m.family), m.n_params))


def _ordered(models):
    return sorted(models, key=lambda m: ([f for f, _ in FAMILIES].index(m.family), m.n_params))


def _save(P, fig, out: Path, name: str, caption: str):
    P._caption(fig, caption)
    fig.savefig(out / f"{name}.png", dpi=170, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    P.plt.close(fig)


def _diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "blue_grey_red", ["#104281", "#3987e5", "#9ec5f4", "#f0efec", "#f3b0ad", "#e34948", "#9c2223"])


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def plot_form_comparison(rows: list[dict], out: Path) -> None:
    P = _style()
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

    fig, axes = P.plt.subplots(2, 2, figsize=(15.5, 9.6), sharey=True)
    axes = axes.flatten()
    order = [f.key for f in FORMS][::-1]
    for ax, c in zip(axes, FIT_CURVES):
        rs = [r for r in rows if r["curve"] == c]
        n_models = len({r["model_id"] for r in rs})
        floor = np.median([r["neighbour_floor_log"] for r in rs if r["form"] == SELECTED])
        for yi, key in enumerate(order):
            rr = [r for r in rs if r["form"] == key and r["valid"]]
            if not rr:
                continue
            loo = np.array([r["loo_rmse_log"] for r in rr])
            wins = sum(1 for r in rs if r["form"] == key and r["delta_aicc"] == 0)
            col = P.SERIES[0] if key == SELECTED else P.INK_2
            ax.plot(np.percentile(loo, [25, 75]), [yi, yi], color=col, lw=2.2, alpha=0.6)
            ax.plot([np.median(loo)], [yi], "o", ms=7, color=col, mec="#fcfcfb", mew=1.0)
            r2 = np.median([r["r2_log"] for r in rr])
            ax.annotate(f"R² {r2:.2f} · best AICc {wins}/{n_models}" + ("" if len(rr) == n_models else
                                                                         f" · valid {len(rr)}/{n_models}"),
                        (1.0, yi), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points",
                        fontsize=6.6, va="center", color=P.INK if key == SELECTED else P.INK_2)
        ax.axvline(floor, color=P.SERIES[1], lw=1.2, ls="--")
        ax.annotate("neighbour floor", (floor, len(order) - 0.4), fontsize=7, color=P.SERIES[1], ha="left",
                    xytext=(3, 0), textcoords="offset points")
        ax.set_xscale("log")
        lo_x, hi_x = ax.get_xlim()
        ticks = [v for v in (0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 3) if lo_x <= v <= hi_x]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(P.plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([FORM_BY_KEY[k].label + f"  [{FORM_BY_KEY[k].n_params}]" for k in order], fontsize=7.4)
        for lab, key in zip(ax.get_yticklabels(), order):
            if key == SELECTED:
                lab.set_fontweight("bold")
                lab.set_color(P.SERIES[0])
        ax.set_xlabel("leave-one-layer-out error in log y (median and IQR over models)")
        ax.set_title(f"{CURVES[c][1]}", fontsize=10)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Which functional form describes each curve along depth?", fontsize=12, fontweight="bold", y=0.995)
    fig.subplots_adjust(wspace=0.42, hspace=0.3, left=0.2, right=0.93)
    _save(P, fig, out, "form_comparison",
          "Fifteen forms fitted to every model's curve on 2 ≤ t ≤ L−1; [p] = number of parameters (breakpoints count). "
          "Dots: median over the 20 models of the leave-one-layer-out prediction error in log y (0.1 ≈ 10% relative "
          "error); bars: interquartile range. Right: median R² (log y) and number of models for which the form has the "
          "lowest AICc. Dashed line: error of predicting each layer from its two neighbours, a floor for any smooth "
          "description. Bold: the selected form (three exponential regimes).")


def plot_regime_fits(models: list[ModelCurves], fits: dict, curve: str, out: Path) -> None:
    sym, ylabel, _ = CURVES[curve]
    P, fig, axes = _panel_grid(f"{ylabel} along depth: three exponential regimes")
    for ax, panel in zip(axes, PANELS):
        ms = _models_in(panel, models)
        for i, m in enumerate(ms):
            t, vals = m.curves[curve]
            c = P.SERIES[i % len(P.SERIES)]
            f = fits[(m.model_id, curve)]
            pos = t >= 1
            lo, hi = _ci(vals)
            ax.fill_between(t[pos], lo[pos], hi[pos], color=c, alpha=0.18, lw=0)
            inside = pos & (t >= f["t"].min()) & (t <= f["t"].max())
            ax.plot(t[inside], vals[0][inside], "o", ms=3.4, color=c, mec="none")
            ax.plot(t[pos & ~inside], vals[0][pos & ~inside], "o", ms=3.6, mfc="none", mec=c, mew=1.0)
            tf = np.linspace(f["t"].min(), f["t"].max(), 200)
            yf = np.exp(FORM_BY_KEY[SELECTED].design(tf, f["cand"]) @ f["beta"])
            p_ = f["point"]
            ax.plot(tf, yf, color=c, lw=1.8,
                    label=f"{m.family} {m.size} (L={m.L}{', bf16' if m.dtype != 'float32' else ''}): "
                          f"λ = {p_['lam1']:.2f} | {p_['lam2']:.2f} | {p_['lam3']:.2f}, R² {f['r2']:.3f}")
            for tau in f["cand"]:
                yb = float(np.exp(FORM_BY_KEY[SELECTED].design(np.array([tau]), f["cand"]) @ f["beta"])[0])
                ax.plot([tau], [yb], marker="|", ms=12, mew=2.0, color=c)
        ax.set_yscale("log")
        ax.set_title(" / ".join(panel), fontsize=10)
        ax.set_xlabel("t (blocks applied)")
        ax.set_ylabel(ylabel, fontsize=8)
        if ms:
            _legend(ax, fontsize=6.2, loc="best")
    _save(P, fig, out, f"fit_{curve}",
          "Semi-log axes, so each regime of the fit is a straight line: log y = a + λ1 t + (λ2−λ1)(t−τ1)₊ + (λ3−λ2)(t−τ2)₊. "
          "Vertical ticks: breakpoints τ1, τ2 (searched exhaustively, ≥ 3 layers per regime). λ in the legend: growth "
          "rate per block in each regime (e^λ = per-block factor). Filled markers: layers used (2 ≤ t ≤ L−1); hollow: "
          "excluded. Bands: 95% bootstrap interval of each point over the 64 texts. Position-0 tokens excluded.")


def plot_regimes(models: list[ModelCurves], fits: dict, out: Path) -> None:
    """Regime map: each model's depth split into the three fitted regimes, coloured by rate per relative depth."""
    P = _style()
    from matplotlib.colors import TwoSlopeNorm

    order = _ordered(models)
    fig, axes = P.plt.subplots(1, len(FIT_CURVES), figsize=(15.5, 0.34 * len(order) + 2.2), sharey=True)
    cmap = _diverging_cmap()
    y = np.arange(len(order))[::-1]
    for ax, c in zip(axes, FIT_CURVES):
        rates = [fits[(m.model_id, c)]["point"][k] * m.L for m in order for k in ("lam1", "lam2", "lam3")]
        vmax = float(np.nanpercentile(np.abs(rates), 95))
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
        for yi, m in zip(y, order):
            f = fits[(m.model_id, c)]
            p_ = f["point"]
            edges = [f["t"].min(), p_["tau1"], p_["tau2"], f["t"].max()]
            for k, lam in enumerate((p_["lam1"], p_["lam2"], p_["lam3"])):
                x0, x1 = edges[k] / m.L, edges[k + 1] / m.L
                ax.barh(yi, x1 - x0, left=x0, height=0.72, color=cmap(norm(lam * m.L)), edgecolor="#fcfcfb", lw=1.2)
                if x1 - x0 > 0.13:
                    ax.text((x0 + x1) / 2, yi, f"{lam:+.2f}", ha="center", va="center", fontsize=6.2,
                            color=P.INK if abs(norm(lam * m.L) - 0.5) < 0.32 else "#fcfcfb")
        sm = P.plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=ax, orientation="horizontal", pad=0.09, fraction=0.04, aspect=30)
        cb.set_label("rate per unit relative depth, λ·L", fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
        ax.set_xlim(0, 1)
        ax.set_xlabel("relative depth t/L")
        ax.set_title(CURVES[c][1], fontsize=9)
        ax.grid(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{m.family} {m.size} (L={m.L}){' bf16' if m.dtype != 'float32' else ''}" for m in order],
                            fontsize=7.5)
    fig.suptitle("Three regimes along depth: where they start and how fast each grows", fontsize=12,
                 fontweight="bold")
    _save(P, fig, out, "regimes",
          "Each row is one model; its fitted range (2 ≤ t ≤ L−1) is split at the breakpoints τ1, τ2 of the three-regime "
          "exponential fit. Colour: growth rate per unit relative depth λ·L (red: increasing, blue: decreasing); "
          "numbers: rate per block λ (shown when the segment is wide enough). Breakpoint 95% bootstrap intervals are in "
          "regime_fits.csv.")


def plot_alignment(models: list[ModelCurves], out: Path) -> None:
    P, fig, axes = _panel_grid("Alignment of each update with the residual it is added to")
    for ax, panel in zip(axes, PANELS):
        ms = _models_in(panel, models)
        for i, m in enumerate(ms):
            t, vals = m.curves["alignment"]
            c = P.SERIES[i % len(P.SERIES)]
            x = (t - 0.5) / m.L
            lo, hi = _ci(vals)
            ax.fill_between(x, lo, hi, color=c, alpha=0.18, lw=0)
            ax.plot(x, vals[0], color=c, lw=1.7, label=f"{m.family} {m.size} (L={m.L})")
        ax.axhline(0, color=P.INK_2, lw=0.8)
        ax.set_ylim(-0.6, 1.0)
        ax.set_title(" / ".join(panel), fontsize=10)
        ax.set_xlabel("relative depth (t − ½)/L")
        ax.set_ylabel("median cos(x_(t−1), Δx_t)", fontsize=8)
        if ms:
            _legend(ax, fontsize=6.5, loc="lower right")
    _save(P, fig, out, "alignment",
          "cos between the residual x_(t−1) and the block update Δx_t = x_t − x_(t−1), from the exact identity "
          "⟨x, Δx⟩ = (‖x_t‖² − ‖x_(t−1)‖² − ‖Δx‖²)/2; median over tokens (position 0 excluded), 95% bootstrap band. "
          "> 0: the update lengthens the residual; ≈ 0: orthogonal (random-walk-like); < 0: it shortens it.")


def plot_local_rate(models: list[ModelCurves], out: Path) -> None:
    P, fig, axes = _panel_grid("Local growth rate of the norm per block,  d log ‖x_t‖ / dt")
    for ax, panel in zip(axes, PANELS):
        ms = _models_in(panel, models)
        for i, m in enumerate(ms):
            t, vals = m.curves["norm"]
            c = P.SERIES[i % len(P.SERIES)]
            with np.errstate(divide="ignore", invalid="ignore"):
                ly = np.log(vals)
                s = (ly[:, 2:] - ly[:, :-2]) / 2.0   # centred difference in t
            tc = t[1:-1]
            ok = (tc >= 2) & (tc <= m.L - 1)
            lo, hi = _ci(s)
            x = tc[ok] / m.L
            ax.fill_between(x, lo[ok], hi[ok], color=c, alpha=0.18, lw=0)
            ax.plot(x, s[0][ok], color=c, lw=1.6, label=f"{m.family} {m.size} (L={m.L})")
        ax.axhline(0, color=P.INK_2, lw=0.8)
        ax.set_title(" / ".join(panel), fontsize=10)
        ax.set_xlabel("relative depth t/L")
        ax.set_ylabel("d log ‖x_t‖ / dt", fontsize=8)
        if ms:
            _legend(ax, fontsize=6.5, loc="upper left")
    _save(P, fig, out, "local_rate_norm",
          "Centred finite difference of log(median ‖x_t‖) in t (2 ≤ t ≤ L−1), 95% bootstrap band. An exponential regime is "
          "a flat stretch of this curve; the three-regime fit replaces it by three constant levels.")


DEPTH_QUANTITIES = {
    "final_rms": "median final RMS ‖x_L‖/√d",
    "amplification": "median ‖x_L‖ / ‖x_0‖",
    "total_angle_deg": "median total angle Σθ_t (degrees)",
    "path_over_final": "median Σ‖Δx_t‖ / ‖x_L‖",
    "tau2_over_L": "onset of the last norm regime τ2/L",
    "lam3_L": "late norm growth λ3·L (per unit relative depth)",
}
LINEAR_Y = {"tau2_over_L", "lam3_L"}

# Two-sided 95% Student t quantiles by degrees of freedom.
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
        20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060}


def _ols(x, y):
    xm, ym = x.mean(), y.mean()
    k = ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()
    c = ym - k * xm
    ss_tot = ((y - ym) ** 2).sum()
    return k, c, (1 - ((y - c - k * x) ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan")


def depth_relation(models: list[ModelCurves], fits: dict) -> tuple[dict, list[dict]]:
    vals: dict[str, dict[str, np.ndarray]] = {}
    for m in models:
        v = dict(m.scalars)
        f = fits[(m.model_id, "norm")]
        v["tau2_over_L"] = f["tau2_boot"] / m.L
        v["lam3_L"] = f["lam3_boot"] * m.L
        vals[m.model_id] = v
    rows = []
    groups = [(f, [m for m in models if m.family == f]) for f, _ in FAMILIES] + [("all models", models)]
    for gname, ms in groups:
        if len({m.L for m in ms}) < 3:
            continue
        x = np.log([m.L for m in ms])
        for q in DEPTH_QUANTITIES:
            Y = np.array([vals[m.model_id][q][: min(len(vals[mm.model_id][q]) for mm in ms)] for m in ms])
            ly = Y if q in LINEAR_Y else np.log(Y)
            k, c, r2 = _ols(x, ly[:, 0])
            n = len(ms)
            resid = ly[:, 0] - (c + k * x)
            se = math.sqrt((resid ** 2).sum() / (n - 2) / ((x - x.mean()) ** 2).sum()) if n > 2 else float("nan")
            tq = T975.get(n - 2, 1.96)
            rows.append({"group": gname, "quantity": q, "y_scale": "linear" if q in LINEAR_Y else "log",
                         "n_models": n, "distinct_L": len({m.L for m in ms}), "slope_vs_logL": k,
                         "ci_low": k - tq * se, "ci_high": k + tq * se, "intercept": c, "r2": r2})
    return vals, rows


def plot_depth_relation(models: list[ModelCurves], vals: dict, rows: list[dict], out: Path) -> None:
    P = _style()
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter

    fam_color = {f: P.SERIES[i % len(P.SERIES)] for i, (f, _) in enumerate(FAMILIES)}
    fig, axes = P.plt.subplots(2, 4, figsize=(17.5, 8.4))
    axes = axes.flatten()
    fig.suptitle("How end-of-depth quantities and regime parameters relate to the model's depth L", fontsize=12,
                 fontweight="bold", y=0.995)
    fig.subplots_adjust(hspace=0.36, wspace=0.28)
    for ax, q in zip(axes, DEPTH_QUANTITIES):
        for m in models:
            v = vals[m.model_id][q]
            lo, hi = np.nanpercentile(v[1:], 2.5), np.nanpercentile(v[1:], 97.5)
            col = fam_color[m.family]
            ax.errorbar([m.L], [v[0]], yerr=[[max(v[0] - lo, 0)], [max(hi - v[0], 0)]], fmt="o", ms=6, color=col,
                        ecolor=col, elinewidth=1, capsize=2, mec="#fcfcfb", mew=0.8)
        Ls = np.array(sorted({m.L for m in models}), dtype=float)
        xl = np.linspace(Ls.min() * 0.95, Ls.max() * 1.05, 40)
        for r in rows:
            if r["quantity"] != q:
                continue
            col = fam_color.get(r["group"], P.INK_2)
            yfit = r["intercept"] + r["slope_vs_logL"] * np.log(xl)
            yfit = yfit if q in LINEAR_Y else np.exp(yfit)
            ms = [m for m in models if r["group"] == "all models" or m.family == r["group"]]
            sel = (xl >= min(m.L for m in ms) * 0.95) & (xl <= max(m.L for m in ms) * 1.05)
            ax.plot(xl[sel], yfit[sel], color=col, lw=1.5, ls="--" if r["group"] == "all models" else "-",
                    label=f"{r['group']}: {r['slope_vs_logL']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]")
        ax.set_xscale("log")
        if q not in LINEAR_Y:
            ax.set_yscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([12, 24, 36, 48])
        ax.set_xticklabels(["12", "24", "36", "48"])
        ax.set_xlabel("depth L (number of blocks)")
        ax.set_title(DEPTH_QUANTITIES[q], fontsize=9.5)
        _legend(ax, fontsize=6.2, loc="best", title="slope vs log L [95% CI]", title_fontsize=6.4)
    for ax in axes[len(DEPTH_QUANTITIES):]:
        ax.axis("off")
    present = [f for f, _ in FAMILIES if any(m.family == f for m in models)]
    handles = [Line2D([], [], marker="o", ls="none", color=fam_color[f], mec="#fcfcfb", ms=7, label=f) for f in present]
    handles.append(Line2D([], [], color=P.INK_2, ls="--", label="all models (pooled)"))
    axes[-2].legend(handles=handles, loc="upper left", fontsize=8.5, title="Families", title_fontsize=9, frameon=False)
    axes[-1].text(0.0, 0.98, "Σ‖Δx_t‖/‖x_L‖ vs L: slope 0 if updates add up in one\ndirection, ½ for a random walk of "
                  "equal steps.\n\nτ2/L and λ3·L: if the late norm regime starts at a\nfixed relative depth and has a "
                  "fixed growth per\nunit relative depth, both slopes are 0.\n\nWithin a family, width, data and compute "
                  "change\nwith L: descriptive associations only. Fits only\nfor groups with ≥ 3 distinct L; intervals: "
                  "Student t\nacross models.", fontsize=8.2, va="top", color=P.INK_2, transform=axes[-1].transAxes)
    _save(P, fig, out, "depth_relation",
          "One point per checkpoint (position 0 excluded; error bars: 95% bootstrap over the 64 texts, often smaller than "
          "the marker). Lines: OLS against log L within each family with ≥ 3 distinct depths (solid) and pooled over all "
          "models (dashed); log y except for τ2/L and λ3·L. Slope intervals: Student t with n−2 degrees of freedom.")


# ----------------------------------------------------------------------------
# Outputs
# ----------------------------------------------------------------------------

def write_outputs(models, fits, comparison, vals, rows, out: Path, B: int) -> None:
    def fmt(x, nd=2):
        return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"

    order = _ordered(models)
    with open(out / "form_comparison.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(comparison[0]))
        w.writeheader()
        for r in comparison:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(out / "regime_fits.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        head = ["model_id", "family", "size", "L", "d", "dtype", "run", "curve", "t_min", "t_max", "r2_log",
                "loo_rmse_log", "extrap_rmse_log", "neighbour_floor_log"]
        for k in ("lam1", "lam2", "lam3", "tau1", "tau2"):
            head += [k, f"{k}_ci_low", f"{k}_ci_high"]
        head += ["tau1_over_L", "tau2_over_L"]
        w.writerow(head)
        for m in order:
            for c in FIT_CURVES:
                f = fits[(m.model_id, c)]
                row = [m.model_id, m.family, m.size, m.L, m.d, m.dtype, m.run, c, int(f["t"].min()), int(f["t"].max()),
                       f"{f['r2']:.6g}", f"{f['loo']:.6g}", f"{f['extrap']:.6g}", f"{f['floor']:.6g}"]
                for k in ("lam1", "lam2", "lam3", "tau1", "tau2"):
                    row += [f"{f['point'][k]:.6g}", f"{f[k + '_ci'][0]:.6g}", f"{f[k + '_ci'][1]:.6g}"]
                row += [f"{f['point']['tau1'] / m.L:.4g}", f"{f['point']['tau2'] / m.L:.4g}"]
                w.writerow(row)
    with open(out / "curves.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model_id", "curve", "t", "value", "ci_low", "ci_high"])
        for m in order:
            for c in CURVES:
                t, v = m.curves[c]
                lo, hi = _ci(v)
                for j in range(len(t)):
                    w.writerow([m.model_id, c, int(t[j]), f"{v[0][j]:.6g}", f"{lo[j]:.6g}", f"{hi[j]:.6g}"])
    with open(out / "depth_relation.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model_id", "family", "L", "d", "dtype"] +
                   [f"{q}{s}" for q in DEPTH_QUANTITIES for s in ("", "_ci_low", "_ci_high")])
        for m in order:
            row = [m.model_id, m.family, m.L, m.d, m.dtype]
            for q in DEPTH_QUANTITIES:
                v = vals[m.model_id][q]
                row += [f"{v[0]:.6g}", f"{np.nanpercentile(v[1:], 2.5):.6g}", f"{np.nanpercentile(v[1:], 97.5):.6g}"]
            w.writerow(row)
    with open(out / "depth_relation_fits.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(out / "sources.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model_id", "run", "dtype", "L", "d", "n_params"])
        for m in order:
            w.writerow([m.model_id, m.run, m.dtype, m.L, m.d, m.n_params])

    # ---- README ----
    def comp_table(curve):
        rs = [r for r in comparison if r["curve"] == curve]
        nm = len({r["model_id"] for r in rs})
        out_l = ["| Form | params | median R² (log y) | best AICc | median ΔAICc | median leave-one-out error | "
                 "median extrapolation error |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for f in FORMS:
            rr = [r for r in rs if r["form"] == f.key and r["valid"]]
            if not rr:
                continue
            wins = sum(1 for r in rr if r["delta_aicc"] == 0)
            name = f"**{f.label}**" if f.key == SELECTED else f.label
            out_l.append(f"| {name} | {f.n_params} | {np.median([r['r2_log'] for r in rr]):.3f} | {wins}/{nm} | "
                         f"{np.median([r['delta_aicc'] for r in rr]):.1f} | "
                         f"{np.median([r['loo_rmse_log'] for r in rr]):.3f} | "
                         f"{fmt(stat_of(curve, f.key, 'extrap_rmse_log'), 3)} |")
        floor = np.median([r["neighbour_floor_log"] for r in rs if r["form"] == SELECTED])
        out_l.append(f"| *neighbour interpolation (floor)* | – | – | – | – | {floor:.3f} | – |")
        return out_l

    def summary(curve):
        fs = [fits[(m.model_id, curve)] for m in models]
        return (np.median([f["r2"] for f in fs]), np.median([f["loo"] for f in fs]),
                np.median([f["floor"] for f in fs]))

    lines = [
        "# Depth statistics",
        "",
        "Which functional form describes each per-layer curve, and how its parameters relate to depth, for the 20 "
        "checkpoints measured on the Mac. Produced by `prenorm-stat` from the saved per-token arrays; no model is re-run. "
        "The method is in the docstring of [`src/prenorm_probe/stat.py`](../src/prenorm_probe/stat.py).",
        "",
        "## Result in one paragraph",
        "",
    ]
    r2n, loon, flr = summary("norm")
    r2v, loov, _ = summary("velocity")
    r2d, lood, fld = summary("direction")
    r2s, loos, fls = summary("relstep")
    def stat_of(curve, key, field):
        v = [r[field] for r in comparison if r["curve"] == curve and r["form"] == key and r["valid"]]
        return float(np.nanmedian(v)) if v and np.any(np.isfinite(v)) else float("nan")

    def wins(curve, key):
        return sum(1 for r in comparison if r["curve"] == curve and r["form"] == key and r["delta_aicc"] == 0)

    def best_median(curve, field):
        meds = {f.key: stat_of(curve, f.key, field) for f in FORMS}
        return min(meds, key=lambda k: meds[k] if np.isfinite(meds[k]) else np.inf)

    lowest_aicc = all(best_median(c, "delta_aicc") == SELECTED for c in FIT_CURVES)
    most_wins = all(wins(c, SELECTED) == max(wins(c, f.key) for f in FORMS) for c in FIT_CURVES)
    loo_best = [c for c in FIT_CURVES if best_median(c, "loo_rmse_log") == SELECTED]
    n_models = len(models)
    win_txt = ", ".join(str(wins(c, SELECTED)) for c in FIT_CURVES)
    pow_r2 = ", ".join(f"{stat_of(c, 'power', 'r2_log'):.2f}" for c in FIT_CURVES)
    d_loo3, d_loo2 = stat_of("direction", SELECTED, "loo_rmse_log"), stat_of("direction", "exp_2", "loo_rmse_log")
    lines += [
        f"Fifteen candidate forms were compared on every curve of every model. The single power law (log-log) ranks "
        f"near the bottom: median R² {pow_r2} for norm, velocity, direction and relative step.",
        "",
        "The best form is **three exponential regimes**: log y piecewise linear in t with two breakpoints, i.e. a "
        "constant per-block growth rate λ in each of three depth ranges."
        + (" It has the lowest median ΔAICc for every curve" if lowest_aicc else "")
        + (f" and is the AICc-best form for more models than any other ({win_txt} of {n_models} for the four curves)."
           if most_wins else f" (AICc-best for {win_txt} of {n_models} models for the four curves).")
        + f" Its median leave-one-out error is the lowest for: {', '.join(loo_best) or 'none of the curves'}.",
        "",
        "Median results with this form:",
        "",
        f"- **Norm:** R² = {r2n:.3f}, leave-one-layer-out error {loon:.3f} in log y (~{100 * loon:.0f}% relative).",
        f"- **Squared velocity:** R² = {r2v:.3f}.",
        f"- **Direction change:** R² = {r2d:.3f}; error {lood:.3f}, against a neighbour-interpolation floor of {fld:.3f}.",
        f"- **Relative step:** R² = {r2s:.3f}; error {loos:.3f}, against a floor of {fls:.3f}.",
        "",
        "For direction change and relative step, the remaining error is layer-to-layer structure that no smooth form "
        f"captures. For direction, the leave-one-out error is {d_loo3:.3f} with three regimes and {d_loo2:.3f} with "
        "two, so the extra regime mainly raises R² rather than prediction.",
        "",
        f"- **Uncertainty.** 95% bootstrap intervals over the 64 texts (B = {B}, seed 0), with the breakpoint search "
        "redone in every replicate.",
        "- **Tokens.** Position-0 tokens are excluded.",
        "- **Interpretation.** These describe finite checkpoints over their own layers. They are not limits as L → ∞, "
        "and an exponential regime is not evidence of explosion.",
        "",
        "## Figures",
        "",
    ]
    gallery = [
        ("form_comparison", "Which functional form fits best (15 candidates, 4 curves)"),
        ("regimes", "The three regimes of every model, in relative depth"),
        ("fit_norm", "Token norm: three exponential regimes"),
        ("fit_velocity", "Mean squared velocity: three exponential regimes"),
        ("fit_direction", "Direction change: three exponential regimes"),
        ("fit_relstep", "Relative step size: three exponential regimes"),
        ("local_rate_norm", "Local growth rate of the norm per block"),
        ("alignment", "Alignment of each update with the residual"),
        ("depth_relation", "End-of-depth quantities and regime parameters against the model's depth L"),
    ]
    for name, title in gallery:
        lines += [f"### {title}", "", f"![{title}](figures/{name}.png)", "", f"[PDF](figures/{name}.pdf)", ""]
    for c in FIT_CURVES:
        lines += [f"## Form comparison: {CURVES[c][1]}", "", *comp_table(c), ""]
    lines += ["## Norm regimes per model (three exponential regimes; 95% bootstrap intervals)", "",
              "| Model | L | dtype | λ1 per block | λ2 per block | λ3 per block | τ1/L | τ2/L | R² | LOO error |",
              "| --- | ---: | --- | --- | --- | --- | --- | --- | ---: | ---: |"]
    for m in order:
        f = fits[(m.model_id, "norm")]
        p_ = f["point"]
        cell = lambda k: f"{p_[k]:+.3f} [{f[k + '_ci'][0]:+.3f}, {f[k + '_ci'][1]:+.3f}]"  # noqa: E731
        tl = lambda k: f"{p_[k] / m.L:.2f} [{f[k + '_ci'][0] / m.L:.2f}, {f[k + '_ci'][1] / m.L:.2f}]"  # noqa: E731
        lines.append(f"| {m.family} {m.size} | {m.L} | {m.dtype} | {cell('lam1')} | {cell('lam2')} | {cell('lam3')} | "
                     f"{tl('tau1')} | {tl('tau2')} | {f['r2']:.3f} | {f['loo']:.3f} |")
    lines += ["", "## Relation with the model's depth L (groups with ≥ 3 distinct L)", "",
              "| Group | Quantity | Models | Distinct L | Slope vs log L | 95% CI across models (t) | R² |",
              "| --- | --- | ---: | ---: | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['group']} | {DEPTH_QUANTITIES[r['quantity']]} | {r['n_models']} | {r['distinct_L']} | "
                     f"{fmt(r['slope_vs_logL'])} | [{fmt(r['ci_low'])}, {fmt(r['ci_high'])}] | {fmt(r['r2'])} |")
    lines += ["", "## Data", "",
              "- `form_comparison.csv`: every form × curve × model, with R², AICc, ΔAICc, leave-one-out and "
              "extrapolation errors, and the neighbour floor.",
              "- `regime_fits.csv`: the selected three-regime fit for every model and curve (λ1–λ3, τ1, τ2 with "
              "bootstrap intervals).",
              "- `curves.csv`: every curve point with its bootstrap interval.",
              "- `depth_relation.csv`, `depth_relation_fits.csv`: per-model end-of-depth quantities, and their "
              "slopes against log L.",
              "- `sources.csv`: the run directory used for each model.", ""]
    (out / "README.md").write_text("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    from .device import require_device

    parser = argparse.ArgumentParser(description="Depth statistics: form comparison, three-regime fits, relation with L.")
    parser.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "stat")
    parser.add_argument("--bootstrap", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="mps", choices=["mps", "cuda"])
    args = parser.parse_args(argv)
    device = require_device(args.device)
    dirs = select_model_dirs(args.runs_root)
    if not dirs:
        raise SystemExit("No complete 64-sample runs with finite-difference arrays found.")
    out_fig = args.out / "figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    models = []
    for mid, p in dirs.items():
        print(f"  {mid:40s} <- {p.parent.parent.name}", flush=True)
        models.append(model_curves(p, args.bootstrap, args.seed, device))
    print("comparing forms ...", flush=True)
    comparison = compare_forms(models)
    print("fitting the selected form on every bootstrap replicate ...", flush=True)
    fits = {(m.model_id, c): fit_selected(*m.curves[c], m.L) for m in models for c in FIT_CURVES}
    vals, rows = depth_relation(models, fits)
    for old in out_fig.glob("*"):
        old.unlink()  # figures are fully regenerated
    plot_form_comparison(comparison, out_fig)
    plot_regimes(models, fits, out_fig)
    for c in FIT_CURVES:
        plot_regime_fits(models, fits, c, out_fig)
    plot_local_rate(models, out_fig)
    plot_alignment(models, out_fig)
    plot_depth_relation(models, vals, rows, out_fig)
    for stale in ("fits_by_model.csv",):
        if (args.out / stale).exists():
            (args.out / stale).unlink()
    write_outputs(models, fits, comparison, vals, rows, args.out, args.bootstrap)
    print(f"Wrote {args.out / 'README.md'} and {len(list(out_fig.glob('*.png')))} figures in {out_fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
