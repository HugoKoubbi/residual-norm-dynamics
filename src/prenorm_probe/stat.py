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
    "angle_cum": (None, "median total angle turned since layer 2, Σθ (degrees)", "step"),
    "relstep_cum": (None, "median accumulated relative step since layer 2, Σ‖Δx‖/‖x‖", "step"),
    "path_over_norm": (None, "median path length since layer 2 / current norm, Σ‖Δx‖/‖x_t‖", "step"),
    "angle_mean": (None, "mean angle per layer θ (degrees)", "step"),
    "relstep_mean": (None, "mean ‖x_t − x_(t−1)‖ / ‖x_(t−1)‖", "step"),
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

def select_model_dirs(runs_root: Path, corpus: str = "wikitext", init: str = "pretrained") -> dict[str, Path]:
    """Latest complete 64-sample run per model on the given corpus that has the finite-difference arrays.

    init="pretrained" (default) keeps the trained checkpoints only; init="random" the untrained ones."""
    from .corpora import corpus_sha

    sha = corpus_sha(corpus)
    best: dict[str, Path] = {}
    for m in sorted(glob.glob(str(runs_root / "*" / "models" / "*" / "manifest.json"))):
        p = Path(m).parent
        man = read_json(p / "manifest.json")
        if man.get("status") != "complete" or man.get("num_samples") != 64 or not (p / "token_norms.npz").exists():
            continue
        if (man.get("init") or {}).get("weights", "pretrained") != init:
            continue
        if (man.get("corpus") or {}).get("sha256") != sha:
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
    # Accumulated along depth from step 2 (the first block's jump is excluded, as in every fit): per token, then
    # median over tokens. Summing removes most of the layer-to-layer jitter of the per-step quantities.
    theta_deg = torch.rad2deg(2 * torch.asin((du2.clamp(min=0).sqrt() / 2).clamp(max=1.0)))   # [L, N], step t
    rel = dxn / n0
    from_2 = torch.ones_like(theta_deg)
    from_2[0] = 0.0
    mc.curves["angle_cum"] = (t_st, wmedian(excl((theta_deg * from_2).cumsum(0)), w).cpu().numpy())
    mc.curves["relstep_cum"] = (t_st, wmedian(excl((rel * from_2).cumsum(0)), w).cpu().numpy())
    mc.curves["path_over_norm"] = (t_st, wmedian(excl((dxn * from_2).cumsum(0) / n1), w).cpu().numpy())
    mc.curves["angle_mean"] = (t_st, wmean(excl(theta_deg), w).cpu().numpy())
    mc.curves["relstep_mean"] = (t_st, wmean(excl(rel), w).cpu().numpy())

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
          f"Dots: median over the {len({r['model_id'] for r in rows})} models of the leave-one-layer-out prediction "
          "error in log y (0.1 ≈ 10% relative "
          "error); bars: interquartile range. Right: median R² (log y) and number of models for which the form has the "
          "lowest AICc. Dashed line: error of predicting each layer from its two neighbours, a floor for any smooth "
          "description. Bold: the selected form (three exponential regimes).")


def plot_regime_fits(models: list[ModelCurves], fits: dict, curve: str, out: Path) -> None:
    sym, ylabel, _ = CURVES[curve]
    P, fig, axes = _panel_grid(f"{ylabel} along depth: three exponential regimes")
    for ax, panel in zip(axes, PANELS):
        ms = _models_in(panel, models)
        if not ms:
            ax.set_visible(False)
            continue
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


def regime_summary(models: list[ModelCurves], fits: dict, curve: str) -> dict:
    """Median and range over models of the three-regime parameters of one curve (plain-language numbers)."""
    lam = np.array([[fits[(m.model_id, curve)]["point"][k] for k in ("lam1", "lam2", "lam3")] for m in models])
    tau = np.array([[fits[(m.model_id, curve)]["point"][k] / m.L for k in ("tau1", "tau2")] for m in models])
    pct = (np.exp(lam) - 1) * 100
    return {
        "pct_median": np.median(pct, 0), "pct_q25": np.percentile(pct, 25, 0), "pct_q75": np.percentile(pct, 75, 0),
        "tau_median": np.median(tau, 0), "tau_q25": np.percentile(tau, 25, 0), "tau_q75": np.percentile(tau, 75, 0),
        "middle_slowest": int(sum((x[1] < x[0]) and (x[1] < x[2]) for x in lam)), "n": len(models),
        "r2_median": float(np.median([fits[(m.model_id, curve)]["r2"] for m in models])),
        "loo_median": float(np.median([fits[(m.model_id, curve)]["loo"] for m in models])),
        "pct": pct,
    }


def plot_overview(models: list[ModelCurves], fits: dict, out: Path) -> None:
    """One picture: every model's norm in relative depth, the three phases, and the per-layer growth factors."""
    P = _style()
    from matplotlib.lines import Line2D

    fam_color = {f: P.SERIES[i % len(P.SERIES)] for i, (f, _) in enumerate(FAMILIES)}
    rs = regime_summary(models, fits, "norm")
    t1, t2 = rs["tau_median"]
    fig, (ax, axr) = P.plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.22})
    fast_slow_fast = rs["middle_slowest"] > rs["n"] / 2
    names = ("① fast start", "② slow middle", "③ fast end") if fast_slow_fast else ("① start", "② middle", "③ end")
    bands = [(0.0, t1, names[0]), (t1, t2, names[1]), (t2, 1.0, names[2])]
    shades = ["#e8f0fb", "#f4f3f0", "#fbe9e8"]
    for (a, b, lab), sh, pct in zip(bands, shades, rs["pct_median"]):
        ax.axvspan(a, b, color=sh, lw=0, zorder=0)
        ax.text((a + b) / 2, 0.985, f"{lab}\n+{pct:.0f}% per layer", transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=10.5, fontweight="bold", color=P.INK)
    for m in _ordered(models):
        t, v = m.curves["norm"]
        sel = (t >= 2) & (t <= m.L - 1)
        ax.plot(t[sel] / m.L, v[0][sel] / v[0][t == 2][0], color=fam_color[m.family], lw=1.5, alpha=0.85)
    ax.set_yscale("log")
    ax.set_ylim(top=ax.get_ylim()[1] * 6)
    ax.yaxis.set_major_formatter(P.plt.FuncFormatter(lambda v, _: f"×{v:g}"))
    ax.set_xlim(0, 1)
    ax.set_xlabel("position in the network (fraction of the layers)", fontsize=10)
    ax.set_ylabel("how much the token's norm has grown since layer 2", fontsize=10)
    ax.set_title(f"All {rs['n']} models: the token norm " + ("grows in three phases" if fast_slow_fast else
                 "and the three phases of the fit"), fontsize=11.5)
    present = [f for f, _ in FAMILIES if any(m.family == f for m in models)]
    ax.legend(handles=[Line2D([], [], color=fam_color[f], lw=2, label=f) for f in present], loc="lower right",
              fontsize=8.5, frameon=True, framealpha=0.9, facecolor="#fcfcfb", edgecolor="none")

    order = _ordered(models)
    pct = np.array([(np.exp([fits[(m.model_id, "norm")]["point"][k] for k in ("lam1", "lam2", "lam3")]) - 1) * 100
                    for m in order])
    rng = np.random.default_rng(0)
    jit = rng.uniform(-0.12, 0.12, len(order))
    for i, m in enumerate(order):
        axr.plot(np.arange(3) + jit[i], pct[i], color=P.GRID, lw=0.9, zorder=1)
        axr.plot(np.arange(3) + jit[i], pct[i], "o", ms=6.5, color=fam_color[m.family], mec="#fcfcfb", mew=0.8, zorder=2)
    for k in range(3):
        med = np.median(pct[:, k])
        axr.plot([k - 0.3, k + 0.3], [med, med], color=P.INK, lw=2.6, zorder=3)
        axr.annotate(f"median +{med:.0f}%", (k + 0.32, med), fontsize=9, va="center", color=P.INK)
    axr.set_xticks(range(3))
    axr.set_xticklabels(["① start", "② middle", "③ end"], fontsize=10)
    axr.set_xlim(-0.5, 2.95)
    axr.set_ylabel("growth of the norm per layer (%)", fontsize=10)
    axr.set_title(f"Per-layer growth in each phase (one dot per model;\nmiddle is the slowest in "
                  f"{rs['middle_slowest']} of {rs['n']} models)", fontsize=11)
    axr.grid(axis="x", visible=False)
    fig.suptitle("Inside a transformer, the length of each token's vector grows by a constant factor per layer, "
                 "and that factor changes twice" if fast_slow_fast else
                 "The length of each token's vector along depth, fitted by three phases of constant growth per layer",
                 fontsize=12.5, fontweight="bold", y=1.0)
    _save(P, fig, out, "overview",
          "Left: median norm of the token vectors (position 0 excluded) at each layer, divided by its value at layer 2, "
          f"against the position in the network; shaded phases use the median breakpoints over the {rs['n']} models. "
          "Right: "
          "per-layer growth (e^λ − 1) in each phase of the three-regime fit, one dot per model (grey lines join a "
          "model's three phases). The first layer (×11 in median) and the last layer are not included.")


def plot_alignment(models: list[ModelCurves], out: Path) -> None:
    P, fig, axes = _panel_grid("Alignment of each update with the residual it is added to")
    for ax, panel in zip(axes, PANELS):
        ms = _models_in(panel, models)
        if not ms:
            ax.set_visible(False)
            continue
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
        _legend(ax, fontsize=6.5, loc="lower right")
    _save(P, fig, out, "alignment",
          "cos between the residual x_(t−1) and the block update Δx_t = x_t − x_(t−1), from the exact identity "
          "⟨x, Δx⟩ = (‖x_t‖² − ‖x_(t−1)‖² − ‖Δx‖²)/2; median over tokens (position 0 excluded), 95% bootstrap band. "
          "> 0: the update lengthens the residual; ≈ 0: orthogonal (random-walk-like); < 0: it shortens it.")


def plot_local_rate(models: list[ModelCurves], out: Path) -> None:
    P, fig, axes = _panel_grid("Local growth rate of the norm per block,  d log ‖x_t‖ / dt")
    for ax, panel in zip(axes, PANELS):
        ms = _models_in(panel, models)
        if not ms:
            ax.set_visible(False)
            continue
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
        _legend(ax, fontsize=6.5, loc="upper left")
    _save(P, fig, out, "local_rate_norm",
          "Centred finite difference of log(median ‖x_t‖) in t (2 ≤ t ≤ L−1), 95% bootstrap band. An exponential regime is "
          "a flat stretch of this curve; the three-regime fit replaces it by three constant levels.")


# ----------------------------------------------------------------------------
# Universality in relative depth s = t / L
# ----------------------------------------------------------------------------

UNIV_CURVES = {"norm": True, "velocity": True, "direction": True, "relstep": True, "alignment": False}  # log scale?


def _univ_series(models: list[ModelCurves], curve: str, mode: str, use_log: bool | None = None):
    """Per model: (x, y) on the fit range, x = t/L ("relative") or t ("absolute"), y = log value (or raw)."""
    use_log = UNIV_CURVES[curve] if use_log is None else use_log
    out = []
    for m in models:
        t, v = m.curves[curve]
        sel = (t >= 2) & (t <= m.L - 1)
        t, y = t[sel].astype(float), v[0][sel]
        if use_log:
            ok = y > 0
            t, y = t[ok], np.log(y[ok])
        out.append((t / m.L if mode == "relative" else t, y, t))
    return out


def _univ_grid(mode: str, models: list[ModelCurves]) -> np.ndarray:
    if mode == "relative":
        return np.linspace(0.08, 0.95, 88)
    return np.arange(2, max(m.L for m in models)).astype(float)


def _on_grid(x, y, g, mode):
    if mode == "relative":
        return np.interp(g, x, y, left=np.nan, right=np.nan)
    v = np.full(g.shape, np.nan)
    v[(x - g[0]).astype(int)] = y
    return v


def _eval_on(G, g, x, mode):
    ok = np.isfinite(G)
    if mode == "relative":
        return np.interp(x, g[ok], G[ok], left=np.nan, right=np.nan)
    idx = (x - g[0]).astype(int)
    return np.where((idx >= 0) & (idx < len(G)), G[np.clip(idx, 0, len(G) - 1)], np.nan)


def universal_curve(series, g, mode, scale: bool, iters: int = 15):
    """Shared curve G on the grid with per-model level a_m (and amplitude c_m): y_m ≈ a_m + c_m G, by alternating
    least squares with a median over models for G. Returns G, a, c."""
    import warnings

    warnings.filterwarnings("ignore", message="All-NaN slice encountered")
    Y = np.array([_on_grid(x, y, g, mode) for x, y, *_ in series])
    a = np.nanmean(Y, 1)
    c = np.ones(len(Y))
    with np.errstate(all="ignore"):
        G = np.nanmedian(Y - a[:, None], 0)
        for _ in range(iters):
            for k in range(len(Y)):
                ok = np.isfinite(Y[k]) & np.isfinite(G)
                if scale:
                    a[k], c[k] = np.linalg.lstsq(np.column_stack([np.ones(ok.sum()), G[ok]]), Y[k, ok], rcond=None)[0]
                else:
                    a[k] = np.mean(Y[k, ok] - G[ok])
            G = np.nanmedian((Y - a[:, None]) / c[:, None], 0)
            if scale:
                G = (G - np.nanmean(G)) / np.nanstd(G)
    return G, a, c


def _r2_heldout(G, g, x, y, t, mode, scale, beyond_line: bool = False, null: str = "line"):
    """Held-out R² of y ≈ a + G (or a + c·G). With beyond_line, the share of the residual variance of the simplest
    trend (same number of parameters as a + c·G) that the shared curve explains: 1 − SS(G) / SS(null).
    null "line": a + b·x; null "steady": a + b·log(t − 1), i.e. a steady accumulation Σ ∝ (t − 1)^b."""
    Gx = _eval_on(G, g, x, mode)
    ok = np.isfinite(Gx)
    if ok.sum() < 5:
        return float("nan")
    X = np.column_stack([np.ones(ok.sum()), Gx[ok]]) if scale else None
    pred = X @ np.linalg.lstsq(X, y[ok], rcond=None)[0] if scale else Gx[ok] + np.mean(y[ok] - Gx[ok])
    ss = ((y[ok] - pred) ** 2).sum()
    if beyond_line:
        reg = x[ok] if null == "line" else np.log(np.maximum(t[ok] - 1, 1e-9))
        XL = np.column_stack([np.ones(ok.sum()), reg])
        ss_line = ((y[ok] - XL @ np.linalg.lstsq(XL, y[ok], rcond=None)[0]) ** 2).sum()
        return float(1 - ss / ss_line) if ss_line > 0 else float("nan")
    return float(1 - ss / ((y[ok] - y[ok].mean()) ** 2).sum())


def _sign_test(diff: np.ndarray) -> tuple[int, int, float]:
    d = diff[np.isfinite(diff) & (diff != 0)]
    n, k = len(d), int((d > 0).sum())
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n if n else 1.0
    return k, n, min(1.0, 2 * tail)


def universality(models: list[ModelCurves], spec: dict | None = None) -> dict:
    """Leave-one-model-out test: does a curve shared by the other models predict a held-out model's curve better
    when layers are rescaled to relative depth t/L than when aligned by absolute layer index t?
    spec: {curve key: use log scale}; default UNIV_CURVES."""
    spec = spec or UNIV_CURVES
    res = {}
    for name, val in spec.items():
        curve, use_log, null = (name, val, "line") if isinstance(val, bool) else (val + ("line",))[:3]
        entry = {}
        for mode in ("relative", "absolute"):
            ser = _univ_series(models, curve, mode, use_log)
            g = _univ_grid(mode, models)
            for scale in (False, True):
                r2, r2b = [], []
                for k in range(len(models)):
                    G, _, _ = universal_curve(ser[:k] + ser[k + 1:], g, mode, scale)
                    r2.append(_r2_heldout(G, g, *ser[k], mode, scale))
                    if scale:
                        r2b.append(_r2_heldout(G, g, *ser[k], mode, scale, beyond_line=True, null=null))
                entry[(mode, scale)] = np.array(r2)
                if scale:
                    entry[(mode, "beyond_line")] = np.array(r2b)
            G, a, c = universal_curve(ser, g, mode, True)
            entry[(mode, "curve")] = (g, G, a, c, ser)
        for scale in (False, True):
            entry[("sign", scale)] = _sign_test(entry[("relative", scale)] - entry[("absolute", scale)])
        res[name] = entry
    return res


# ----------------------------------------------------------------------------
# Within-family analysis: one shared shape per family, each size adds its level and amplitude
# ----------------------------------------------------------------------------

FAMILY_CURVES = ["norm", "velocity"]
BREAK_MODES = [("rel", "rel"), ("abs", "rel"), ("rel", "abs"), ("abs", "abs")]
BREAK_MODE_LABEL = {("rel", "rel"): "both at fixed fractions of depth",
                    ("abs", "rel"): "τ1 at a fixed layer, τ2 at a fixed fraction",
                    ("rel", "abs"): "τ1 at a fixed fraction, τ2 at a fixed layer",
                    ("abs", "abs"): "both at fixed layers"}


def _fam_series(ms: list[ModelCurves], curve: str):
    out = []
    for m in ms:
        t, v = m.curves[curve]
        sel = (t >= 2) & (t <= m.L - 1) & (v[0] > 0)
        out.append((m, m.L, t[sel].astype(float), np.log(v[0][sel])))
    return out


def _fam_bpos(b, L, modes):
    return [b[i] * L if modes[i] == "rel" else b[i] for i in range(2)]


def _fam_basis(t, L, b, modes):
    b1, b2 = _fam_bpos(b, L, modes)
    return np.column_stack([t / L, np.maximum(0, t - b1) / L, np.maximum(0, t - b2) / L])


def _fam_grid(series, mode):
    if mode == "rel":
        return [float(x) for x in np.round(np.arange(0.10, 0.92, 0.02), 2)]
    return [float(x) for x in np.arange(3, min(L for _, L, _, _ in series) - 2)]


def fit_family_shape(series, modes, iters: int = 20):
    """Shared three-regime shape in relative depth s = t/L, with breakpoints at fixed fractions ("rel") or fixed
    layers ("abs"); each model m has its own level a_m and amplitude c_m:  log y_m(t) ≈ a_m + c_m · g(t; β, τ).
    Breakpoints by exhaustive search (each regime keeps >= 2 layers in every model); β, a, c by alternating least
    squares. Returns rss, breakpoints, β (normalised to sum|β| = 1), a, c."""
    best = None
    for b1 in _fam_grid(series, modes[0]):
        for b2 in _fam_grid(series, modes[1]):
            pos = [_fam_bpos((b1, b2), L, modes) for _, L, _, _ in series]
            if not all(p2 - p1 >= 2 and p1 >= 3 and p2 <= L - 3 for (p1, p2), (_, L, _, _) in zip(pos, series)):
                continue
            Xs = [_fam_basis(t, L, (b1, b2), modes) for _, L, t, _ in series]
            # Initialise from free per-model fits y_m ≈ a_m + X_m γ_m and the best rank-1 approximation γ_m ≈ c_m β
            # (SVD); the alternating least squares below then only refines it.
            gam = np.array([np.linalg.lstsq(np.column_stack([np.ones(len(y)), X]), y, rcond=None)[0][1:]
                            for X, (*_, y) in zip(Xs, series)]).T                      # [3, M]
            U_, S_, Vt = np.linalg.svd(gam, full_matrices=False)
            beta, c = U_[:, 0], S_[0] * Vt[0]
            a = np.array([np.mean(y - c[k] * (Xs[k] @ beta)) for k, (*_, y) in enumerate(series)])
            for _ in range(iters):
                A = np.vstack([c[k] * Xs[k] for k in range(len(series))])
                Y = np.concatenate([y - a[k] for k, (*_, y) in enumerate(series)])
                beta = np.linalg.lstsq(A, Y, rcond=None)[0]
                for k, (*_, y) in enumerate(series):
                    gk = Xs[k] @ beta
                    a[k], c[k] = np.linalg.lstsq(np.column_stack([np.ones_like(gk), gk]), y, rcond=None)[0]
                nrm = np.abs(beta).sum()
                beta, c = beta / nrm, c * nrm
            rss = float(sum(((y - a[k] - c[k] * (Xs[k] @ beta)) ** 2).sum() for k, (*_, y) in enumerate(series)))
            if best is None or rss < best[0]:
                best = (rss, (b1, b2), beta.copy(), a.copy(), c.copy())
    return best


def _fam_heldout(series, k, modes):
    fit = fit_family_shape(series[:k] + series[k + 1:], modes)
    if fit is None:
        return float("nan"), None
    rss, b, beta, a, c = fit
    _, L, t, y = series[k]
    g = _fam_basis(t, L, b, modes) @ beta
    D = np.column_stack([np.ones_like(g), g])
    pred = D @ np.linalg.lstsq(D, y, rcond=None)[0]
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()), b


def family_analysis(models: list[ModelCurves]) -> dict:
    """For every family with >= 2 sizes and curve: the four breakpoint scalings compared by AICc and by predicting
    each size from the others (leave-one-size-out), plus the per-size amplitudes of the best description."""
    out = {}
    fams = [(f, [m for m in models if m.family == f]) for f, _ in FAMILIES]
    for curve in FAMILY_CURVES:
        for fam, ms in fams:
            if len(ms) < 2:
                continue
            ser = _fam_series(sorted(ms, key=lambda m: m.n_params), curve)
            n = sum(len(t) for _, _, t, _ in ser)
            M = len(ser)
            variants = {}
            for modes in BREAK_MODES:
                fit = fit_family_shape(ser, modes)
                if fit is None:
                    # Impossible for this family's range of depths (e.g. a fixed fraction of 48 layers lies beyond
                    # every admissible fixed layer of the 12-layer model): not applicable.
                    variants[modes] = {"aicc": np.inf, "feasible": False, "heldout_r2": np.array([np.nan])}
                    continue
                rss, b, beta, a, c = fit
                p = 2 * M + 3 + 2
                aicc = n * math.log(rss / n) + 2 * p + (2 * p * (p + 1) / (n - p - 1) if n - p - 1 > 0 else np.inf)
                ho = [_fam_heldout(ser, k, modes) for k in range(M)]
                variants[modes] = {"rss": rss, "aicc": aicc, "breaks": b, "beta": beta, "a": a, "c": c,
                                   "heldout_r2": np.array([h[0] for h in ho]), "fold_breaks": [h[1] for h in ho],
                                   "feasible": True}
            best = min(variants, key=lambda k: variants[k]["aicc"])
            for v in variants.values():
                v["delta_aicc"] = v["aicc"] - variants[best]["aicc"]
            out[(curve, fam)] = {"series": ser, "variants": variants, "best": best, "n_points": n}
    return out


def amplitude_scaling(FA: dict, curve: str = "norm", B: int = 2000, seed: int = 0) -> dict:
    """Within-family (fixed-effects) slope of log c_m on log L for the best shared shape of each family:
    0 = the same growth per unit of relative depth for every size; 1 = the same growth per layer."""
    rows = []
    for (c_, fam), r in FA.items():
        if c_ != curve:
            continue
        v = r["variants"][r["best"]]
        # The shared shape g is only defined up to its sign, so c_m can come out negative for a whole family; the
        # total growth is |c_m| times the range of g.
        for (m, L, _, _), cm in zip(r["series"], v["c"]):
            rows.append((fam, float(L), abs(float(cm)), m))
    fams = sorted({f for f, *_ in rows})
    keep = [f for f in fams if len({L for g, L, *_ in rows if g == f}) >= 2]

    def slope(rs):
        x, y = [], []
        for f in keep:
            rf = [(math.log(L), math.log(c)) for g, L, c, _ in rs if g == f and c > 0]
            if len(rf) < 2:
                continue
            xf, yf = np.array(rf).T
            x += list(xf - xf.mean())
            y += list(yf - yf.mean())
        x, y = np.array(x), np.array(y)
        return float((x * y).sum() / (x * x).sum()) if (x * x).sum() > 0 else float("nan")

    k = slope(rows)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(B):
        rs = []
        for f in keep:
            rf = [r for r in rows if r[0] == f]
            rs += [rf[i] for i in rng.integers(0, len(rf), len(rf))]
        boots.append(slope(rs))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"rows": rows, "families": keep, "slope": k, "ci_low": float(lo), "ci_high": float(hi)}


PARAM_SCALING = [("tau1", "end of the start phase τ1", +1), ("tau2", "start of the end phase τ2", +1),
                 ("lam1", "start-phase rate λ1", -1), ("lam2", "middle-phase rate λ2", -1),
                 ("lam3", "end-phase rate λ3", -1)]


def parameter_scaling(models: list[ModelCurves], fits: dict, curve: str = "norm", B: int = 2000, seed: int = 0):
    """log(parameter) against log L over all models: slope 0 = same value in layers for every model; slope +1
    (breakpoints) or -1 (rates) = same value in relative depth. Bootstrap over models for the interval."""
    L = np.array([m.L for m in models], dtype=float)
    rng = np.random.default_rng(seed)
    out = []
    for key, label, rel_slope in PARAM_SCALING:
        v = np.array([fits[(m.model_id, curve)]["point"][key] for m in models], dtype=float)
        ok = v > 0
        x, y = np.log(L[ok]), np.log(v[ok])
        k = np.polyfit(x, y, 1)[0]
        boots = []
        for _ in range(B):
            idx = rng.integers(0, len(x), len(x))
            if np.ptp(x[idx]) > 0:
                boots.append(np.polyfit(x[idx], y[idx], 1)[0])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rel = y + (np.log(1 / L[ok]) if rel_slope == +1 else np.log(L[ok]))  # value in relative-depth units
        out.append({"param": key, "label": label, "n": int(ok.sum()), "slope_vs_logL": float(k),
                    "families": [m.family for m, o in zip(models, ok) if o],
                    "ci_low": float(lo), "ci_high": float(hi), "slope_if_relative_universal": rel_slope,
                    "spread_log_layers": float(np.std(y)), "spread_log_relative": float(np.std(rel)),
                    "x": x, "y": y})
    return out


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


# Alternatives to the two noisy per-step curves (direction change, relative step). Every variant tried is scored
# and listed in the README; the figure shows the originals next to the accumulated versions (log scale).
ALT_SPEC_ALL = {
    "direction": ("direction", True), "angle_mean": ("angle_mean", True),
    "angle_cum": ("angle_cum", True, "steady"), "angle_cum_raw": ("angle_cum", False),
    "relstep": ("relstep", True), "relstep_mean": ("relstep_mean", True),
    "relstep_cum": ("relstep_cum", True, "steady"), "relstep_cum_raw": ("relstep_cum", False),
    "path_over_norm": ("path_over_norm", True), "path_over_norm_raw": ("path_over_norm", False),
}
ALT_SHOWN = ["direction", "angle_cum", "relstep", "relstep_cum", "path_over_norm"]
ALT_LABEL = {
    "direction": "log median ‖Δx̂‖ per layer\n(original)", "angle_mean": "log mean angle per layer",
    "angle_cum": "log total angle turned since layer 2\nΣθ (median over tokens)",
    "angle_cum_raw": "total angle turned Σθ (linear)",
    "relstep": "log median ‖Δx‖/‖x‖ per layer\n(original)", "relstep_mean": "log mean ‖Δx‖/‖x‖",
    "relstep_cum": "log accumulated relative step\nΣ‖Δx‖/‖x‖ since layer 2",
    "relstep_cum_raw": "accumulated relative step (linear)",
    "path_over_norm": "log path length / current norm\nΣ‖Δx‖ / ‖x_t‖",
    "path_over_norm_raw": "path length / current norm (linear)",
}

UNIV_LABEL = {"norm": "log median ‖x_t‖", "velocity": "log mean ‖Δx‖²/d", "direction": "log median ‖Δx̂‖",
              "relstep": "log median ‖Δx‖/‖x‖", "alignment": "median cos(x, Δx)"}


def plot_universality(models: list[ModelCurves], U: dict, out: Path, keys: list | None = None,
                      labels: dict | None = None, name: str = "universality",
                      title: str = "Do all models follow the same curve once depth is rescaled to [0, 1]?",
                      extra_caption: str = "") -> None:
    P = _style()
    fam_color = {f: P.SERIES[i % len(P.SERIES)] for i, (f, _) in enumerate(FAMILIES)}
    curves = keys or list(UNIV_CURVES)
    labels = labels or UNIV_LABEL
    fig, axes = P.plt.subplots(2, len(curves), figsize=(19 if not keys else 22, 8.2 if not keys else 8.8))
    fig.subplots_adjust(hspace=0.48 if keys else 0.42, wspace=0.28)
    for j, c in enumerate(curves):
        for i, mode in enumerate(("relative", "absolute")):
            ax = axes[i, j]
            g, G, a, cc, ser = U[c][(mode, "curve")]
            # Common, readable scale: 0 = lowest and 1 = highest value of the shared curve G.
            g_lo, g_hi = np.nanmin(G), np.nanmax(G)
            span = g_hi - g_lo if g_hi > g_lo else 1.0
            allz = []
            for m, (x, y, *_), am, cm in zip(models, ser, a, cc):
                z = ((y - am) / cm - g_lo) / span
                allz.append(z)
                ax.plot(x, z, color=fam_color[m.family], lw=1.0, alpha=0.65)
            G = (G - g_lo) / span
            ax.plot(g, G, color=P.INK, lw=2.6)
            # Models with a tiny fitted amplitude c_m produce large normalised excursions; keep the view on the bulk.
            zz = np.concatenate(allz)
            lo, hi = np.nanpercentile(zz, [2, 98])
            pad = 0.15 * (hi - lo)
            ax.set_ylim(min(lo, np.nanmin(G)) - pad, max(hi, np.nanmax(G)) + pad)
            r2 = U[c][(mode, True)]
            beyond = U[c].get((mode, "beyond_line"))
            extra = f"\nbeyond the simplest trend {np.nanmedian(beyond):.2f}" if beyond is not None and keys else ""
            ax.set_title(f"{labels[c]}\nheld-out R² {np.nanmedian(r2):.3f}{extra}", fontsize=8.6 if keys else 9)
            ax.set_xlabel("relative depth s = t/L" if mode == "relative" else "layer t (absolute)", fontsize=9)
            if j == 0:
                ax.set_ylabel(("RESCALED: s = t/L" if mode == "relative" else "NOT RESCALED: layer t")
                              + "\nposition on the shared curve\n(0 = its lowest value, 1 = its highest)",
                              fontsize=9, fontweight="bold")
    from matplotlib.lines import Line2D

    present = [f for f, _ in FAMILIES if any(m.family == f for m in models)]
    handles = [Line2D([], [], color=fam_color[f], lw=2, label=f) for f in present]
    handles.append(Line2D([], [], color=P.INK, lw=2.6, label="universal curve (median over models)"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=8.5, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.03)
    _save(P, fig, out, name, extra_caption +
          "How to read the y-axis: each model's curve (log scale, except cos) is shifted and stretched, with only those "
          "two adjustments, to best match the shared curve G (thick line); the axis then puts every model on G's scale, "
          "0 = G's lowest value and 1 = its highest. For the norm, 0 is the start and 1 the end of the growth, so "
          "0.5 means half of the total (log) growth has happened. Top: layers rescaled to s = t/L; bottom: aligned by "
          "absolute layer t. "
          "'Held-out R²': G is rebuilt without each model in turn and used to predict that model (median over the "
          f"{len(models)} models); a better collapse in the top row means the shape is more universal in relative depth. The y-range "
          "shows the 2–98% range of all curves (a few models with a tiny fitted amplitude spike outside it).")


def plot_universality_scores(models: list[ModelCurves], U: dict, out: Path, keys: list | None = None,
                             short: dict | None = None, name: str = "universality_scores") -> None:
    P = _style()
    curves = keys or list(UNIV_CURVES)
    fig, axes = P.plt.subplots(1, 2, figsize=(14, 5.4), sharey=True)
    for ax, scale, title in zip(axes, (False, True), ("only the level fitted per model (y ≈ a + G)",
                                                       "level and amplitude fitted per model (y ≈ a + c·G)")):
        for j, c in enumerate(curves):
            r_rel, r_abs = U[c][("relative", scale)], U[c][("absolute", scale)]
            for a_, b_ in zip(r_abs, r_rel):
                ax.plot([j - 0.17, j + 0.17], [a_, b_], color=P.GRID, lw=0.9, zorder=1)
            ax.plot(np.full(len(r_abs), j - 0.17), r_abs, "o", ms=4.5, color=P.INK_2, alpha=0.7, mec="none", zorder=2)
            ax.plot(np.full(len(r_rel), j + 0.17), r_rel, "o", ms=4.5, color=P.SERIES[0], alpha=0.8, mec="none",
                    zorder=2)
            for x0, r, col in ((j - 0.17, r_abs, P.INK_2), (j + 0.17, r_rel, P.SERIES[0])):
                ax.plot([x0 - 0.12, x0 + 0.12], [np.nanmedian(r)] * 2, color=col, lw=3, zorder=3)
            k, n, pval = U[c][("sign", scale)]
            ax.annotate(f"rescaled better\nin {k}/{n}\np = {pval:.2g}", (j, 1.02), xycoords=("data", "data"),
                        ha="center", va="bottom", fontsize=7.5, color=P.INK)
        ax.set_xticks(range(len(curves)))
        sh = short or {"norm": "norm ‖x_t‖", "velocity": "velocity ‖Δx‖²", "direction": "direction ‖Δx̂‖",
                       "relstep": "rel. step ‖Δx‖/‖x‖", "alignment": "alignment cos"}
        ax.set_xticklabels([sh[c] for c in curves], fontsize=8)
        ax.set_ylim(-0.6, 1.25)
        ax.axhline(1.0, color=P.GRID, lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(f"held-out R² (each model predicted from the other {len(models) - 1})")
    from matplotlib.lines import Line2D

    fig.legend(handles=[Line2D([], [], marker="o", ls="none", color=P.INK_2, label="aligned by absolute layer t"),
                        Line2D([], [], marker="o", ls="none", color=P.SERIES[0], label="rescaled to s = t/L")],
               loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Rescaled depth vs absolute layer: which alignment makes models agree?", fontsize=12,
                 fontweight="bold", y=1.08)
    _save(P, fig, out, name,
          "One pair of dots per model (grey: absolute layer, blue: rescaled depth), joined by a line; bars: medians. "
          "p: two-sided sign test over models of 'rescaled better than absolute'.")


# ----------------------------------------------------------------------------
# Universality in plain units: no fitted level or amplitude, y-axes with a direct meaning
# ----------------------------------------------------------------------------

def _fit_range(m: ModelCurves, curve: str):
    t, v = m.curves[curve]
    sel = (t >= 2) & (t <= m.L - 1)
    return t[sel].astype(float), v[0][sel].astype(float)


def _norm_share(m):
    t, v = _fit_range(m, "norm")
    lv = np.log(v)
    return t, 100 * (lv - lv[0]) / (lv[-1] - lv[0])


def _velocity_rel(m):
    t, v = _fit_range(m, "velocity")
    return t, v / np.exp(np.mean(np.log(v)))


def _angle_deg(m):
    t, v = _fit_range(m, "direction")
    return t, np.degrees(2 * np.arcsin(np.clip(v / 2, 0, 1)))


def _share(curve):
    def f(m):
        t, v = _fit_range(m, curve)
        return t, 100 * v / v[-1]
    return f


READABLE = {
    "norm_share": ("Norm: share of the total growth already done",
                   "% of the total norm growth\n(0% at block 2, 100% at block L−1)", _norm_share, False, "points"),
    "velocity_rel": ("Squared speed of the update ‖Δx‖²/d",
                     "× the model's own average over its layers", _velocity_rel, True, "×"),
    "angle": ("Angle turned in one layer",
              "degrees (typical token)", _angle_deg, False, "°"),
    "relstep_pct": ("Size of one layer's update",
                    "% of the token's own length", lambda m: (lambda t, v: (t, 100 * v))(*_fit_range(m, "relstep")),
                    False, "points"),
    "alignment": ("Direction of the update",
                  "cos(x, Δx)\n(0: perpendicular to the token, > 0: lengthens it)", lambda m: _fit_range(m, "alignment"),
                  False, ""),
    "angle_total": ("Total angle turned since block 2",
                    "degrees (typical token)", lambda m: _fit_range(m, "angle_cum"), False, "°"),
    "angle_share": ("Share of the total turning already done",
                    "% of the total angle\n(100% at block L−1)", _share("angle_cum"), False, "points"),
    "relstep_total": ("All the updates added up, relative to the token",
                      "Σ ‖Δx‖/‖x‖ since block 2\n(1 = one token length in total)",
                      lambda m: _fit_range(m, "relstep_cum"), False, ""),
    "relstep_share": ("Share of all the updates already done",
                      "% of Σ ‖Δx‖/‖x‖\n(100% at block L−1)", _share("relstep_cum"), False, "points"),
    "path_over_norm": ("Distance travelled / current length",
                       "Σ‖Δx‖ / ‖x_t‖ (path since block 2,\nin units of the current length)",
                       lambda m: _fit_range(m, "path_over_norm"), False, ""),
}
READABLE_MAIN = ["norm_share", "velocity_rel", "angle", "relstep_pct", "alignment"]
READABLE_ACC = ["angle_total", "angle_share", "relstep_total", "relstep_share", "path_over_norm"]


def readable_spread(models: list[ModelCurves], key: str, mode: str, log: bool):
    """Grid, per-model values on it, median and IQR across models (for the band, where at least half the models are
    present), and the typical gap between a model and the others: for each model, the median over its own points of
    |its value − median of the other models there| (points where at least 3 other models are present), then the
    median over models. In log10 units for log-scale quantities, reported back as a factor."""
    f = READABLE[key][2]
    g = _univ_grid(mode, models)
    vals = []
    for m in models:
        t, y = f(m)
        x = t / m.L if mode == "relative" else t
        vals.append(_on_grid(x, np.log10(y) if log else y, g, mode))
    V = np.array(vals)
    enough = np.isfinite(V).sum(0) >= max(3, len(models) // 2)
    import warnings

    with np.errstate(all="ignore"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            q25, q50, q75 = (np.nanpercentile(V, q, axis=0) for q in (25, 50, 75))
    for q in (q25, q50, q75):
        q[~enough] = np.nan
    gaps = []
    for k in range(len(V)):
        others = np.delete(V, k, axis=0)
        ok = np.isfinite(V[k]) & (np.isfinite(others).sum(0) >= 3)
        if ok.any():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                gaps.append(np.median(np.abs(V[k, ok] - np.nanmedian(others[:, ok], axis=0))))
    gap = float(np.median(gaps))
    return g, V, q25, q50, q75, (10 ** gap if log else gap)


def fmt_spread(key: str, s: float) -> str:
    unit = READABLE[key][4]
    if unit == "×":
        return f"×{s:.2f}"
    if unit == "°":
        return f"{s:.1f}°"
    if unit == "points":
        return f"{s:.1f} points"
    return f"{s:.3f}"


def plot_universality_readable(models: list[ModelCurves], out: Path, keys: list[str], name: str, title: str,
                               caption: str) -> dict:
    P = _style()
    fam_color = {f: P.SERIES[i % len(P.SERIES)] for i, (f, _) in enumerate(FAMILIES)}
    fig, axes = P.plt.subplots(2, len(keys), figsize=(4.5 * len(keys), 9.0))
    fig.subplots_adjust(hspace=0.5, wspace=0.5)
    spreads = {}
    for j, key in enumerate(keys):
        head, ylab, f, log, _ = READABLE[key]
        ylims = []
        for i, mode in enumerate(("relative", "absolute")):
            ax = axes[i, j]
            g, V, q25, q50, q75, s = readable_spread(models, key, mode, log)
            spreads[(key, mode)] = s
            for m in models:
                t, y = f(m)
                ax.plot(t / m.L if mode == "relative" else t, y, color=fam_color[m.family], lw=1.0, alpha=0.6)
            tr = (lambda a: 10 ** a) if log else (lambda a: a)
            ax.fill_between(g, tr(q25), tr(q75), color=P.INK, alpha=0.12, lw=0)
            ax.plot(g, tr(q50), color=P.INK, lw=2.4)
            if log:
                ax.set_yscale("log")
                from matplotlib.ticker import FuncFormatter, NullFormatter

                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_formatter(NullFormatter())
            ylims.append(ax.get_ylim())
            ax.set_title(f"{head}\ngap to the other models: {fmt_spread(key, s)}", fontsize=8.8)
            ax.set_xlabel("relative depth s = t/L" if mode == "relative" else "layer t (absolute)", fontsize=9)
            ax.set_ylabel(ylab, fontsize=8.3)
        lo, hi = min(a for a, _ in ylims), max(b for _, b in ylims)
        for i in range(2):
            axes[i, j].set_ylim(lo, hi)
    for i, txt in enumerate(("RESCALED DEPTH  s = t/L", "ABSOLUTE LAYER  t")):
        fig.text(0.004, 0.73 - 0.44 * i, txt, rotation=90, fontsize=11, fontweight="bold", va="center")
    from matplotlib.lines import Line2D

    present = [f for f, _ in FAMILIES if any(m.family == f for m in models)]
    handles = [Line2D([], [], color=fam_color[f], lw=2, label=f) for f in present]
    handles.append(Line2D([], [], color=P.INK, lw=2.4, label="median over models (band: middle half of the models)"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=8.5, bbox_to_anchor=(0.5, 0.975))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    _save(P, fig, out, name, caption)
    return spreads


def plot_readable_figures(models: list[ModelCurves], out: Path) -> dict:
    common = ("Nothing is fitted: every curve is the measured median over tokens (position 0 excluded), on blocks 2 "
              f"to L−1, in the units written on the axis. Thin lines: the {len(models)} models (colour = family); "
              "thick line and "
              "grey band: median and middle half of the models at each depth. Top: layers rescaled to s = t/L; "
              "bottom: aligned by absolute layer t (same y-range in both rows). 'Typical gap': for each model, the median "
              "over its own layers of the distance between its value and the median of the other models at the same "
              "depth (where at least 3 others are present), then the median over models; smaller in the top row = the "
              "models agree better in relative depth.")
    S = plot_universality_readable(
        models, out, READABLE_MAIN, "universality_readable",
        "Universality in plain units: what each quantity looks like when depth is rescaled to [0, 1]",
        common + " Norm: share of the log-growth between block 2 and block L−1 already done. Squared speed: divided "
                 "by the model's own geometric mean over its layers (1 = its typical value). Angle: 2·arcsin(‖Δx̂‖/2) "
                 "of the median direction change.")
    S.update(plot_universality_readable(
        models, out, READABLE_ACC, "universality_alt_readable",
        "Accumulated rotation and change, in plain units",
        common + " Accumulated quantities start at block 2 (the first block's jump is excluded). Shares divide each "
                 "model's curve by its own value at block L−1."))
    return S


def plot_family_fits(FA: dict, out: Path, curve: str = "norm") -> None:
    P = _style()
    fams = [f for f, _ in FAMILIES if (curve, f) in FA]
    fig, axes = P.plt.subplots(2, 3, figsize=(15.5, 9.4))
    fig.subplots_adjust(hspace=0.36, wspace=0.24)
    axes = axes.flatten()
    for ax, fam in zip(axes, fams):
        r = FA[(curve, fam)]
        modes = r["best"]
        v = r["variants"][modes]
        for i, ((m, L, t, y), am, cm, ho) in enumerate(zip(r["series"], v["a"], v["c"], v["heldout_r2"])):
            col = P.SERIES[i % len(P.SERIES)]
            s_ = t / L
            ax.plot(s_, np.exp(y), "o", ms=3.3, color=col, mec="none", alpha=0.85)
            tf = np.linspace(t.min(), t.max(), 200)
            ax.plot(tf / L, np.exp(am + cm * (_fam_basis(tf, L, v["breaks"], modes) @ v["beta"])), color=col, lw=1.8,
                    label=f"{m.size} (L={L}): held-out R² {ho:.3f}")
            for j, bm in enumerate(modes):
                if bm == "abs":
                    xb = v["breaks"][j] / L
                    ax.plot([xb], [np.exp(am + cm * (_fam_basis(np.array([v['breaks'][j]]), L, v['breaks'], modes) @ v['beta'])[0])],
                            marker="|", ms=14, mew=2, color=col)
        for j, bm in enumerate(modes):
            if bm == "rel":
                ax.axvline(v["breaks"][j], color=P.INK_2, lw=1.0, ls="--")
                ax.annotate(f"τ{j + 1} = {100 * v['breaks'][j]:.0f}%", (v["breaks"][j], 0.02),
                            xycoords=("data", "axes fraction"), fontsize=8, color=P.INK_2, xytext=(3, 0),
                            textcoords="offset points")
            else:
                ax.annotate(f"τ{j + 1} = layer {v['breaks'][j]:.0f} (ticks)", (0.02, 0.02 + 0.06 * j),
                            xycoords="axes fraction", fontsize=8, color=P.INK_2)
        ax.set_yscale("log")
        ax.set_xlim(0, 1)
        ax.set_xlabel("relative depth s = t/L")
        ax.set_ylabel(CURVES[curve][1], fontsize=8.5)
        ax.set_title(f"{fam}: {BREAK_MODE_LABEL[modes]}", fontsize=10)
        _legend(ax, fontsize=7, loc="upper left")
    for ax in axes[len(fams):]:
        ax.axis("off")
    axes[-1].text(0.0, 0.95, "How to read", fontsize=10.5, fontweight="bold", va="top", transform=axes[-1].transAxes)
    axes[-1].text(0.0, 0.85, "Within a family, all sizes share ONE three-phase\nshape on the relative-depth axis. "
                  "Each size only\nadds its own level (vertical shift) and amplitude\n(how much it grows in total).\n\n"
                  "Dots: measured median norm per layer.\nLines: the shared-shape fit for that size.\n"
                  "Dashed lines: breakpoints at fixed fractions of depth.\n\n"
                  "Held-out R²: the shape is refitted WITHOUT that size\nand then used to predict it (only its level and\n"
                  "amplitude are adjusted). 1 = perfect prediction.", fontsize=8.6, va="top", color=P.INK_2,
                  transform=axes[-1].transAxes)
    fig.suptitle(f"Within each family: one shared shape in relative depth ({CURVES[curve][1]})", fontsize=12.5,
                 fontweight="bold", y=0.995)
    _save(P, fig, out, f"family_fits_{curve}",
          "Families with ≥ 2 sizes. Model: log y_m(t) = a_m + c_m·g(t/L), g three straight segments; the breakpoint "
          "scaling shown is the best of four by AICc (both breakpoints at fixed fractions of depth, both at fixed "
          "layers, or one of each). Fit range 2 ≤ t ≤ L−1, position-0 tokens excluded.")


def plot_family_variants(FA: dict, out: Path) -> None:
    P = _style()
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("best", ["#104281", "#3987e5", "#9ec5f4", "#e6eef9", "#fcfcfb"])
    fig, axes = P.plt.subplots(1, len(FAMILY_CURVES), figsize=(15, 4.4))
    for ax, curve in zip(axes, FAMILY_CURVES):
        fams = [f for f, _ in FAMILIES if (curve, f) in FA]
        Z = np.array([[min(FA[(curve, f)]["variants"][mo]["delta_aicc"], 60) for mo in BREAK_MODES] for f in fams])
        Z = np.where(np.isfinite(Z), Z, 60)
        ax.imshow(Z, cmap=cmap, vmin=0, vmax=60, aspect="auto")
        for i, f in enumerate(fams):
            for j, mo in enumerate(BREAK_MODES):
                v = FA[(curve, f)]["variants"][mo]
                best = FA[(curve, f)]["best"] == mo
                if not v["feasible"]:
                    ax.text(j, i, "not possible\nfor these depths", ha="center", va="center", fontsize=7.2,
                            color=P.INK_2)
                    continue
                ax.text(j, i, f"{'BEST' if best else 'ΔAICc ' + format(v['delta_aicc'], '.0f')}\nheld-out R² "
                              f"{np.median(v['heldout_r2']):.3f}", ha="center", va="center", fontsize=7.6,
                        color="#fcfcfb" if Z[i, j] < 15 else P.INK, fontweight="bold" if best else "normal")
        ax.set_xticks(range(len(BREAK_MODES)))
        two_lines = {("rel", "rel"): "both at fixed\nfractions of depth", ("abs", "rel"): "τ1 at a fixed layer,\nτ2 at a fixed fraction",
                     ("rel", "abs"): "τ1 at a fixed fraction,\nτ2 at a fixed layer", ("abs", "abs"): "both at\nfixed layers"}
        ax.set_xticklabels([two_lines[mo] for mo in BREAK_MODES], fontsize=7.5)
        ax.set_yticks(range(len(fams)))
        ax.set_yticklabels(fams, fontsize=9)
        ax.set_title(CURVES[curve][1], fontsize=10)
        ax.grid(False)
    fig.suptitle("Within each family: do the phase boundaries sit at fixed fractions of depth or at fixed layers?",
                 fontsize=12, fontweight="bold", y=1.03)
    _save(P, fig, out, "family_variants",
          "Each cell: one way of placing the two breakpoints, shared by all sizes of the family (each size keeps its "
          "own level and amplitude). ΔAICc: difference to the best description of that family (0 = best; > 10 = "
          "clearly worse). Held-out R²: median over sizes when each size is predicted from the others. 'Not possible': "
          "the depths in the family are too different for that combination (each phase must keep ≥ 2 layers).")


def plot_family_amplitude(AS: dict, out: Path) -> None:
    P = _style()
    fam_color = {f: P.SERIES[i % len(P.SERIES)] for i, (f, _) in enumerate(FAMILIES)}
    fig, ax = P.plt.subplots(figsize=(7.6, 5.4))
    for f in AS["families"]:
        rf = sorted([(L, c, m) for g, L, c, m in AS["rows"] if g == f])
        Ls = np.array([r[0] for r in rf])
        cs = np.array([r[1] for r in rf])
        ax.plot(Ls, cs, "-o", color=fam_color[f], lw=1.5, ms=6, mec="#fcfcfb", label=f)
        for L, c, m in rf:
            ax.annotate(m.size, (L, c), fontsize=6.5, color=P.INK_2, xytext=(4, 2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_yscale("log")
    from matplotlib.ticker import NullFormatter

    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([12, 24, 36, 48])
    ax.set_xticklabels(["12", "24", "36", "48"])
    ax.set_xlabel("number of layers L")
    ax.set_ylabel("amplitude c_m: total log-growth of the norm\nper unit of relative depth")
    ax.set_title(f"Within families, total growth vs depth: slope {AS['slope']:+.2f} "
                 f"[{AS['ci_low']:+.2f}, {AS['ci_high']:+.2f}]\n(0 = same growth per unit of relative depth, "
                 f"1 = same growth per layer)", fontsize=10)
    _legend(ax, fontsize=8, loc="upper left")
    _save(P, fig, out, "family_amplitude",
          "Amplitude c_m of each size in its family's shared-shape fit of the median norm. The slope is the common "
          "within-family slope of log c_m on log L (family-specific intercepts; 95% bootstrap over sizes within "
          "families); families with ≥ 2 distinct depths. Sizes with equal L differ in width.")


def plot_parameter_scaling(models: list[ModelCurves], ps: list[dict], out: Path) -> None:
    P = _style()
    fam_color = {f: P.SERIES[i % len(P.SERIES)] for i, (f, _) in enumerate(FAMILIES)}
    fig, axes = P.plt.subplots(1, len(ps), figsize=(19, 4.6))
    fig.subplots_adjust(wspace=0.32)
    for ax, r in zip(axes, ps):
        key = r["param"]
        x, y = r["x"], r["y"]
        vals, Ls, fams = np.exp(y), np.exp(x), r["families"]
        for xi, yi, f in zip(Ls, vals, fams):
            ax.plot([xi], [yi], "o", ms=6.5, color=fam_color[f], mec="#fcfcfb", mew=0.8)
        xm, ym = x.mean(), y.mean()
        xl = np.linspace(np.log(11), np.log(50), 20)
        ax.plot(np.exp(xl), np.exp(ym + r["slope_vs_logL"] * (xl - xm)), color=P.INK, lw=2,
                label=f"fit: slope {r['slope_vs_logL']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]")
        ax.plot(np.exp(xl), np.exp(ym + 0 * (xl - xm)), color=P.INK_2, lw=1.1, ls=":", label="slope 0: same in layers")
        ax.plot(np.exp(xl), np.exp(ym + r["slope_if_relative_universal"] * (xl - xm)), color=P.SERIES[0], lw=1.3,
                ls="--", label=f"slope {r['slope_if_relative_universal']:+d}: same in relative depth")
        ax.set_xscale("log")
        ax.set_yscale("log")
        from matplotlib.ticker import NullFormatter

        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([12, 24, 36, 48])
        ax.set_xticklabels(["12", "24", "36", "48"])
        ax.set_xlabel("number of layers L")
        unit = "layers" if key.startswith("tau") else "per layer"
        ax.set_title(f"{r['label']} ({unit})", fontsize=9.5)
        _legend(ax, fontsize=6.6, loc="best")
    present = [f for f, _ in FAMILIES if any(m.family == f for m in models)]
    from matplotlib.lines import Line2D

    fig.legend(handles=[Line2D([], [], marker="o", ls="none", color=fam_color[f], label=f) for f in present],
               loc="lower center", ncol=len(present), fontsize=8.5, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Norm regimes: which parameters are the same in relative depth, which in layers?", fontsize=12,
                 fontweight="bold", y=1.04)
    _save(P, fig, out, "parameter_scaling",
          "One dot per model: three-regime parameters of the median norm against the number of layers L (log-log). "
          f"Black: OLS over the {len(models)} models, interval from a bootstrap over models. Dotted: slope 0 (the "
          "parameter is the "
          "same number of layers / the same rate per layer in every model). Dashed: slope +1 for breakpoints, −1 for "
          "rates (the parameter is the same in relative depth t/L). Models also differ in width and training.")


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

def readable_section(models) -> list[str]:
    """README text for the plain-unit universality figures; every number computed here."""
    rows, verdict, gaps = [], {"rescaled depth": [], "absolute layer": [], "about the same": []}, {}
    for key in READABLE_MAIN + READABLE_ACC:
        log = READABLE[key][3]
        rel = readable_spread(models, key, "relative", log)[-1]
        ab = readable_spread(models, key, "absolute", log)[-1]
        r = np.log(rel) / np.log(ab) if log else rel / ab        # log-scale gaps are factors: compare their logs
        better = "about the same" if 0.9 <= r <= 1.1 else ("rescaled depth" if r < 1 else "absolute layer")
        verdict[better].append(READABLE[key][0][0].lower() + READABLE[key][0][1:])
        gaps[key] = (rel, ab)
        rows.append(f"| {READABLE[key][0]} | {fmt_spread(key, rel)} | {fmt_spread(key, ab)} | {better} |")
    return [
        "### The same comparison in plain units",
        "",
        "The figures above put every model on the scale of the shared curve, which requires fitting a level and an "
        "amplitude for each model. The next two figures fit **nothing**: each curve is the measured quantity, in "
        "units that can be read directly.",
        "",
        "![universality_readable](figures/universality_readable.png)",
        "",
        "**How to read the y-axes.**",
        "",
        "- **Norm:** the share of the model's total norm growth already done at that depth (in log, between block 2 "
        "and block L−1). 50% means half of the growth has happened. This is the idea of 'position on the shared "
        "curve', but computed from each model alone.",
        "- **Squared speed:** the size of the update ‖Δx‖²/d divided by its typical value in the same model; 2 means "
        "twice as large as usual for that model. Log scale.",
        "- **Angle:** how many degrees a typical token turns in one layer.",
        "- **Update size:** the length of one layer's update as a percentage of the token's own length.",
        "- **Direction of the update:** cos(x, Δx). At 0 the update is perpendicular to the token, so it only rotates "
        "it; when positive, the update also makes it longer.",
        "- **Thick line and grey band:** the median and the middle half of the models at each depth.",
        "- **The panel title** gives the 'gap to the other models', in the units of the axis. For each model, it is "
        "the median distance between its curve and the median of the other models at the same depth; the title shows "
        "the median of that gap over the models. The smaller it is, the more the models agree.",
        "",
        "![universality_alt_readable](figures/universality_alt_readable.png)",
        "",
        "**How to read the y-axes.**",
        "",
        "- **Total angle:** in degrees, since block 2, and as a share of the model's own total (100% at block L−1).",
        "- **All the updates added up:** relative to the token's length (1 = updates totalling one token length), and "
        "as a share of the total.",
        "- **Distance travelled:** divided by the token's current length.",
        "",
        "**How much do the models agree?** Typical gap between a model and the other models, in the units of each "
        "axis (×: a factor, for the log-scale quantity):",
        "",
        "| Quantity | Rescaled depth s = t/L | Absolute layer t | Models agree better in |",
        "| --- | --- | --- | --- |",
        *rows,
        "",
        "**What the table says.**",
        "",
        f"- **Better in rescaled depth:** {'; '.join(verdict['rescaled depth']) or 'none'}.",
        f"- **Better in absolute layers:** {'; '.join(verdict['absolute layer']) or 'none'}.",
        f"- **About the same (within 10%):** {'; '.join(verdict['about the same']) or 'none'}.",
        "- **Neither alignment wins across the board without fitting.**",
        f"- **One clear case: the total angle turned.** It agrees better by absolute layer "
        f"({fmt_spread('angle_total', gaps['angle_total'][1])} vs {fmt_spread('angle_total', gaps['angle_total'][0])}). "
        f"A layer turns a typical token by a similar number of degrees in models of different depths (typical "
        f"gap {fmt_spread('angle', gaps['angle'][0])} around a median of about "
        f"{np.median([np.median(_angle_deg(m)[1]) for m in models]):.0f}° per layer; lower in GPT-2, about "
        f"{np.median([np.median(_angle_deg(m)[1]) for m in models if m.family == 'GPT-2'] or [np.nan]):.0f}°, for "
        "all its sizes). So the total depends on how many layers have been applied, not on the fraction of the "
        "depth.",
        "- **Shape versus level.** These raw comparisons mix the *shape* of a curve with its *level*, which differs "
        "between families (for example, GPT-2 turns tokens by fewer degrees per layer than the other families). The "
        "fitted comparison above removes each model's level and amplitude, so it is the test of whether the "
        "*shapes* are universal.",
        "",
        "**Read the 'share' rows mainly for their shape.** Shares end at 100% at each model's own last block, so in "
        "absolute layers the end points of models of different depths differ by construction. The informative part "
        "of those rows is the *shape* in the top row: where along the relative depth the growth or the turning "
        "happens.",
        "",
    ]


def explainer(models, fits, comparison, rows, U, ps, FA, AS, UA) -> list[str]:
    """Plain-language summary at the top of stat/README.md; every number is computed from the fits."""
    n = len(models)
    nm = regime_summary(models, fits, "norm")
    ve = regime_summary(models, fits, "velocity")
    di = regime_summary(models, fits, "direction")
    rl = regime_summary(models, fits, "relstep")
    p1, p2, p3 = nm["pct_median"]
    t1, t2 = nm["tau_median"]
    first = [m.curves["norm"][1][0][1] / m.curves["norm"][1][0][0] for m in models]

    def med(curve, key, field):
        v = [r[field] for r in comparison if r["curve"] == curve and r["form"] == key and r["valid"]]
        return float(np.nanmedian(v))

    pow_loo, sel_loo = med("norm", "power", "loo_rmse_log"), med("norm", SELECTED, "loo_rmse_log")
    pow_r2 = med("norm", "power", "r2_log")
    total = [m.curves["norm"][1][0][m.L - 1] / m.curves["norm"][1][0][2] for m in models]

    def pct_word(x):
        if abs(x) < 0.5:
            return "≈0%"
        return f"+{x:.0f}%" if x >= 0 else f"−{abs(x):.0f}%"

    signif = [r for r in rows if r["ci_low"] > 0 or r["ci_high"] < 0]
    L = [
        "# What happens to a token's vector as it goes through the layers",
        "",
        "Each word piece (token) is represented inside a language model by a vector, which every layer modifies. "
        f"We measured how long that vector is, ‖x_t‖, after each layer t, in **{n} open models** (GPT-2, SmolLM2/3, "
        "Qwen2.5, Qwen3, Qwen3.5, Mistral; 124M to 9B parameters) on the same 64 Wikipedia texts. This page says, as "
        "simply as possible, what pattern these lengths follow.",
        "",
        "![overview](figures/overview.png)",
        "",
        "## The main result",
        "",
        "> ### Inside every model, each layer multiplies the length of a token's vector by a roughly constant "
        "factor, and that factor changes twice: **fast at the start, slow in the middle, fast again at the end.**",
        "",
        "In a formula, with t the layer and λ the growth rate of the current phase:",
        "",
        "$$\\Large \\|x_{t+1}\\| \\;\\approx\\; e^{\\lambda}\\,\\|x_t\\|$$",
        "",
        "$$\\Large \\lambda = \\begin{cases} \\lambda_1 & \\text{start (before } \\tau_1) \\\\ \\lambda_2 & "
        "\\text{middle (between } \\tau_1 \\text{ and } \\tau_2) \\\\ \\lambda_3 & \\text{end (after } \\tau_2) "
        "\\end{cases}$$",
        "",
        "Equivalently, log ‖x_t‖ is made of **three straight line segments** when plotted against t.",
        "",
        "## Typical values (median over the 20 models)",
        "",
        "| | ① start | ② middle | ③ end |",
        "| --- | :---: | :---: | :---: |",
        f"| **growth per layer** | **{pct_word(p1)}** | **{pct_word(p2)}** | **{pct_word(p3)}** |",
        f"| half of the models are between | {pct_word(nm['pct_q25'][0])} and {pct_word(nm['pct_q75'][0])} | "
        f"{pct_word(nm['pct_q25'][1])} and {pct_word(nm['pct_q75'][1])} | {pct_word(nm['pct_q25'][2])} and "
        f"{pct_word(nm['pct_q75'][2])} |",
        f"| where in the network | first {100 * t1:.0f}% of the layers | {100 * t1:.0f}% → {100 * t2:.0f}% | "
        f"last {100 * (1 - t2):.0f}% |",
        "",
        "In plain words:",
        "",
        f"- **The first layer is special.** It multiplies the length by **×{np.median(first):.0f}** in median (from "
        f"×{min(first):.1f} to ×{max(first):.0f} depending on the model), and is left out of the fit.",
        f"- **Then come three phases.** A fast start, a long, slow middle that covers about {100 * (t2 - t1):.0f}% of "
        "the network, and a fast end.",
        f"- **The pattern is common.** In **{nm['middle_slowest']} of {n} models** the middle phase is the slowest.",
        f"- **The growth adds up.** Between layer 2 and the second-to-last layer, the length grows by **×"
        f"{np.median(total):.0f}** in median (×{min(total):.0f} to ×{max(total):.0f}).",
        "",
        "## Within each model family: one shared shape",
        "",
    ]
    fam_keys = [f for f, _ in FAMILIES if ("norm", f) in FA]
    best_fr = [FA[("norm", f)] for f in fam_keys]
    ho_all = np.concatenate([r["variants"][r["best"]]["heldout_r2"] for r in best_fr])
    n_tau2_rel = sum(r["best"][1] == "rel" for r in best_fr)
    n_tau1_rel = sum(r["best"][0] == "rel" for r in best_fr)
    # Same models, same level+amplitude freedom, but the shared curve taken from all other models (any family).
    in_fam = {m.model_id for f in fam_keys for m in models if m.family == f}
    glob = np.array([r2 for m, r2 in zip(models, U["norm"][("relative", True)]) if m.model_id in in_fam])
    L += [
        "Implementations differ between families (normalisation details, attention variants, training data), so a "
        "single law for all models is a lot to ask. Within a family only the size changes, which makes it possible to "
        "ask a sharper question: how does the shape change when the same recipe is made deeper?",
        "",
        "> ### Within a family, every size follows the same three-phase shape on the relative-depth axis s = t/L. A "
        "size only adds its own level and its own amount of growth:",
        "",
        "$$\\Large \\log\\|x_t\\| \\;\\approx\\; a_m + c_m \\, g_{\\text{family}}\\!\\left(\\frac{t}{L}\\right)$$",
        "",
        "Here g_family is made of three straight segments (the three phases), with its breakpoints shared by all sizes "
        "of the family.",
        "",
        f"**The test:** for each family, the shape was refitted without one size and used to predict that size, "
        f"adjusting only its level and amplitude. Over the {len(ho_all)} sizes in {len(fam_keys)} families, the "
        f"held-out R² is **{np.median(ho_all):.3f}** in median (worst size: {np.min(ho_all):.3f})."
        + (f" This is better than using the curve shared by all other models of any family ({np.median(glob):.3f})."
           if np.median(ho_all) > np.median(glob) + 0.005 else
           f" This is about as good as using the curve shared by all other models of any family "
           f"({np.median(glob):.3f}), so the family description is not more accurate. Its value is that it is "
           f"simple (three segments with shared breakpoints) and shows how the phases scale with depth."),
        "",
        "| Family | sizes (layers L) | where the phases change | held-out R² (median, worst size) |",
        "| --- | --- | --- | :---: |",
    ]
    for f in fam_keys:
        r = FA[("norm", f)]
        v = r["variants"][r["best"]]
        where = ", ".join((f"{100 * b:.0f}% of the depth" if mo == "rel" else f"layer {b:.0f}")
                          for b, mo in zip(v["breaks"], r["best"]))
        sizes = ", ".join(f"{m.size} ({L_})" for m, L_, *_ in r["series"])
        L.append(f"| {f} | {sizes} | {where} | **{np.median(v['heldout_r2']):.3f}**, {np.min(v['heldout_r2']):.3f} |")
    kA, loA, hiA = AS["slope"], AS["ci_low"], AS["ci_high"]
    amp_txt = ("the **same growth per unit of relative depth** for every size (slope 0)" if loA <= 0 <= hiA and not loA <= 1 <= hiA
               else "the **same growth per layer** (slope 1)" if loA <= 1 <= hiA and not loA <= 0 <= hiA
               else ("something in between the two simple cases: deeper sizes grow somewhat more in total, but much "
                     "less than in proportion to their number of layers (slope 0 would be the same growth per unit of "
                     "relative depth, slope 1 the same growth per layer)") if loA >= -0.01 and hiA < 1
               else "neither of the two simple cases (slope 0: same growth per unit of relative depth; slope 1: same growth per layer)")
    ve_fr = [FA[("velocity", f)] for f in fam_keys if ("velocity", f) in FA]
    ho_v = np.concatenate([r["variants"][r["best"]]["heldout_r2"] for r in ve_fr]) if ve_fr else np.array([np.nan])
    def margin_tau2_layer(r):
        """How much worse (ΔAICc) the best description with τ2 at a fixed layer is, for one family."""
        vals = [v["delta_aicc"] for mo, v in r["variants"].items() if mo[1] == "abs" and v["feasible"]]
        return min(vals) if vals else float("inf")

    margins = [margin_tau2_layer(r) for r in best_fr if r["best"][1] == "rel"]
    L += [
        "",
        "What the families agree on:",
        "",
        f"- **The fast end phase starts at a fixed fraction of the depth** in **{n_tau2_rel} of {len(fam_keys)} "
        f"families**. Putting it at a fixed layer number instead is clearly worse in every one of them (ΔAICc ≥ "
        f"{min(margins):.0f}; above 10 counts as strong evidence). The fraction differs between families, but within "
        f"a family it does not change with size (`family_variants.png`).",
        f"- **The end of the fast start phase is less regular.** It sits at a fixed fraction of the depth in "
        f"{n_tau1_rel} families and at a fixed layer number in the other {len(fam_keys) - n_tau1_rel}.",
        f"- **Total growth against depth.** Across sizes of the same family, the amplitude c_m grows with depth with a "
        f"slope of {kA:+.2f} [{loA:+.2f}, {hiA:+.2f}] (log-log). This is consistent with {amp_txt}. See "
        "`family_amplitude.png`.",
        f"- **The squared velocity (update size) behaves the same way.** One shared shape per family predicts each "
        f"held-out size with R² = {np.nanmedian(ho_v):.3f} in median.",
        "",
        "## Across all families: a universal curve? (layer index rescaled to between 0 and 1)",
        "",
    ]
    nu = U["norm"]
    r_rel, r_abs = np.nanmedian(nu[("relative", True)]), np.nanmedian(nu[("absolute", True)])
    r_rel0, r_abs0 = np.nanmedian(nu[("relative", False)]), np.nanmedian(nu[("absolute", False)])
    k, nn, pv = nu[("sign", True)]
    k0, nn0, pv0 = nu[("sign", False)]

    def kind(r):
        in_rel = r["ci_low"] <= r["slope_if_relative_universal"] <= r["ci_high"]
        in_zero = r["ci_low"] <= 0 <= r["ci_high"]
        return "relative" if (in_rel and not in_zero) else "layers" if (in_zero and not in_rel) else "undetermined"

    def verdict(r):
        k_ = kind(r)
        if r["param"].startswith("tau"):
            return {"relative": "grows ∝ L → about the same **fraction of the depth**",
                    "layers": "no trend with L → about the same **layer number**",
                    "undetermined": "undetermined (compatible with both or neither)"}[k_]
        return {"relative": "falls ∝ 1/L → about the same growth **per unit of relative depth**",
                "layers": "no trend with L in per-layer units (values still vary between models)",
                "undetermined": "undetermined (compatible with both or neither)"}[k_]
        return {"relative": "same growth **per unit of relative depth** (rate ∝ 1/L)",
                "layers": "same growth **per layer** in every model",
                "undetermined": "undetermined (compatible with both or neither)"}[k_]

    pmap = {r["param"]: r for r in ps}
    tau1_layers = float(np.median([fits[(m.model_id, "norm")]["point"]["tau1"] for m in models]))
    L += [
        "Instead of the layer number t, use the position in the network **s = t / L**, which goes from 0 (input) "
        "to 1 (output). If models of different depths then follow the same curve, the pattern is *universal in "
        "relative depth*.",
        "",
        "> ### After rescaling depth to [0, 1], the norm curves of all 20 models nearly coincide, up to their "
        "overall level and their total amount of growth:",
        "",
        "$$\\Large \\log\\|x_t\\| \\;\\approx\\; a_m + c_m \\, G\\!\\left(\\frac{t}{L}\\right)$$",
        "",
        "- **One curve G for all models.** It is learned from the data.",
        "- **Two numbers per model:** a_m is the model's overall level and c_m its total amount of growth.",
        "",
        f"**How we tested it:** G was rebuilt from 19 models and used to predict the 20th, for each model in turn. "
        f"With depth rescaled, the held-out model's norm curve is predicted with **R² = {r_rel:.3f}**; aligning "
        f"layers by their absolute number instead gives R² = {r_abs:.3f}.",
        "",
        f"- **Rescaling helps for most models.** It does better for {k} of {nn} models (sign test p = {pv:.2g}).",
        f"- **The gap is largest when only the level is fitted:** R² {r_rel0:.2f} rescaled vs {r_abs0:.2f} "
        f"absolute; rescaling does better for {k0} of {nn0} models (p = {pv0:.2g}).",
        "",
        "| Curve | held-out R², rescaled s = t/L | held-out R², absolute layer t | rescaled better in |",
        "| --- | :---: | :---: | :---: |",
    ]
    for c in UNIV_CURVES:
        kk, n2, p2 = U[c][("sign", True)]
        rr, ra = np.nanmedian(U[c][("relative", True)]), np.nanmedian(U[c][("absolute", True)])
        b1, b2 = ("**", "") if rr > ra else ("", "**")
        L.append(f"| {UNIV_LABEL[c]} | {b1}{rr:.2f}{b1} | {b2}{ra:.2f}{b2} | {kk}/{n2} (p = {p2:.2g}) |")
    sig = [c for c in UNIV_CURVES if U[c][("sign", True)][2] < 0.05 and
           np.nanmedian(U[c][("relative", True)]) > np.nanmedian(U[c][("absolute", True)])]
    L += ["", f"Rescaling depth makes models agree significantly better (sign test p < 0.05) for: "
              f"{', '.join(UNIV_LABEL[c] for c in sig) or 'none of the curves'}. For the others, both alignments "
              "do about equally well."]
    L += [
        "",
        "**How to read the y-axis of the universality figure.** Each model's curve is shifted and stretched, and only "
        "that, so that it best matches the shared curve G (the thick black line). All models then sit on G's scale: "
        "**0 is G's lowest value and 1 its highest**. For the norm this reads as the *fraction of the total "
        "(log-)growth already done*: 0.5 means half of the growth between the start and the end of the network has "
        "happened. If a model's thin line lies on the thick line, that model follows the shared shape.",
        "",
        "![universality](figures/universality.png)",
        "",
        "**Which parts of the three phases are universal across families?** For each fitted parameter, we check how "
        "it changes with "
        "the number of layers L across the 20 models:",
        "",
        "| Parameter | slope against L (log-log) | 95% interval | reading |",
        "| --- | :---: | :---: | --- |",
    ]
    for r in ps:
        L.append(f"| {r['label']} | {r['slope_vs_logL']:+.2f} | [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] | "
                 f"{verdict(r)} |")
    bullets = []
    if kind(pmap["tau2"]) == "relative":
        bullets.append(f"- **Start of the end phase (τ2).** It sits at a fixed fraction of the depth: about "
                       f"{100 * nm['tau_median'][1]:.0f}% of the layers (slope {pmap['tau2']['slope_vs_logL']:+.2f}).")
    if kind(pmap["tau1"]) == "layers":
        bullets.append(f"- **End of the start phase (τ1).** It does not move with L: the start phase lasts about "
                       f"{tau1_layers:.0f} layers whatever the depth.")
    if kind(pmap["lam3"]) == "relative":
        bullets.append(f"- **End-phase rate (λ3).** It shrinks roughly like 1/L (slope {pmap['lam3']['slope_vs_logL']:+.2f}), "
                       "so the growth accumulated per unit of relative depth is similar across models.")
    L += ["", *bullets, ""]
    if kind(pmap["tau2"]) == "relative" and kind(pmap["tau1"]) == "layers":
        L += ["In short:", "",
              f"> ### On a depth axis rescaled to [0, 1], the models share one picture: a short start of fixed length "
              f"(about {tau1_layers:.0f} layers), a slow middle, and a fast end that begins at a fixed fraction "
              f"(about {100 * nm['tau_median'][1]:.0f}%) of the network.", ""]
    L += [
        "The models also differ in width, data and training, so this is a regularity across these 20 checkpoints, not "
        "a controlled scaling law.",
        "",
    ]

    def ua(k, key):
        return float(np.nanmedian(UA[k][key]))

    L += [
        "### Direction change and relative step: accumulate them along depth",
        "",
        f"Per layer, the rotation ‖Δx̂‖ and the relative step ‖Δx‖/‖x‖ jump up and down from one layer to the "
        f"next, differently in every model, so no shared curve predicts them well (held-out R² "
        f"{ua('direction', ('relative', True)):.2f} and {ua('relstep', ('relative', True)):.2f}). Adding them up "
        "along depth keeps the trend and averages out the jumps:",
        "",
        "> ### Accumulated along depth, the total angle a token's vector has turned and the total relative change it "
        "has accumulated follow one shared trend in relative depth. Part of this agreement is mechanical; see the "
        "last column of the table.",
        "",
        "$$\\Large \\log \\sum_{k=2}^{t} \\theta_k \\;\\approx\\; a_m + c_m\\, G_\\theta\\!\\left(\\frac{t}{L}\\right), "
        "\\qquad \\log \\sum_{k=2}^{t} \\frac{\\|\\Delta x_k\\|}{\\|x_{k-1}\\|} \\;\\approx\\; a'_m + c'_m\\, "
        "G_{\\mathrm{rel}}\\!\\left(\\frac{t}{L}\\right)$$",
        "",
        "Here θ_k is the angle between x_(k−1) and x_k, computed per token and then taken as the median over tokens.",
        "",
        "| Quantity | held-out R², rescaled | held-out R², absolute layer | beyond the simplest trend (rescaled) | "
        "rescaled better in |",
        "| --- | :---: | :---: | :---: | :---: |",
    ]
    for k in ALT_SPEC_ALL:
        kk, nn, pv = UA[k][("sign", True)]
        L.append(f"| {ALT_LABEL[k].replace(chr(10), ' ')} | {ua(k, ('relative', True)):.3f} | "
                 f"{ua(k, ('absolute', True)):.3f} | {ua(k, ('relative', 'beyond_line')):.2f} | {kk}/{nn} "
                 f"(p = {pv:.2g}) |")
    sig_alt = [k for k in ALT_SHOWN if UA[k][("sign", True)][2] < 0.05 and
               ua(k, ("relative", True)) > ua(k, ("absolute", True))]
    L += [
        "",
        f"- **Accumulating reveals a shared trend.** The total angle Σθ (log) reaches held-out R² "
        f"**{ua('angle_cum', ('relative', True)):.3f}** and the accumulated relative step "
        f"**{ua('relstep_cum', ('relative', True)):.3f}**, against {ua('direction', ('relative', True)):.2f} and "
        f"{ua('relstep', ('relative', True)):.2f} per layer.",
        f"- **How much of the shape is really shared?** Beyond a steady accumulation, the shared curve explains "
        f"{100 * ua('angle_cum', ('relative', 'beyond_line')):.0f}% of what is left for the total angle and "
        f"{100 * ua('relstep_cum', ('relative', 'beyond_line')):.0f}% for the accumulated relative step: the rate "
        f"of rotation does change along depth in a common way, but only partly."
        + (f" Aligned by absolute layer instead, the shared curve explains nothing beyond steady accumulation "
           f"({ua('angle_cum', ('absolute', 'beyond_line')):+.2f} and {ua('relstep_cum', ('absolute', 'beyond_line')):+.2f}), "
           f"so this shared curvature only exists on the relative-depth axis."
           if max(ua('angle_cum', ('absolute', 'beyond_line')), ua('relstep_cum', ('absolute', 'beyond_line'))) < 0.05
           else ""),
        f"- **The most genuinely shared shape is path length divided by the current norm,** Σ‖Δx‖/‖x_t‖. It "
        f"would stay near 1 if all updates pointed the same way, and grows when they zigzag. Its shared curve "
        f"explains {100 * ua('path_over_norm', ('relative', 'beyond_line')):.0f}% of what a straight line misses "
        f"(held-out R² {ua('path_over_norm', ('relative', True)):.3f})."
        + (" Rescaled depth is not significantly better than absolute layers for it." if
           UA["path_over_norm"][("sign", True)][2] >= 0.05 else " Rescaled depth is significantly better for it."),
        f"- **Relative depth matters here too.** Rescaling depth makes models agree significantly better for: "
        f"{', '.join(ALT_LABEL[k].split(chr(10))[0] for k in sig_alt) or 'none'}.",
        "- **Part of that R² is mechanical.** Adding up roughly constant steps gives smooth curves that are easy to match "
        "once level and amplitude are fitted. The 'beyond the simplest trend' column is the honest test: the share of "
        "what the simplest trend misses that the shared curve explains (1 = all of it, 0 = nothing). The simplest "
        "trend is a straight line for per-layer and linear-scale quantities, and a steady accumulation Σ ∝ (t − 1)^c "
        "for the log-scale accumulated ones.",
        "- **Means do not help.** Mean instead of median per layer is about as noisy as the original.",
        "",
        "![universality_alt](figures/universality_alt.png)",
        "",
        *readable_section(models),
        "## How good is this description?",
        "",
        f"- **The three phases predict the curve well.** Leaving one layer out, refitting and predicting it, the "
        f"error is about **{100 * sel_loo:.0f}%** of the length in median (R² = {nm['r2_median']:.3f}).",
        f"- **A single power law fits poorly.** ‖x_t‖ ∝ t^α, a straight line in log-log, gets about "
        f"{100 * pow_loo:.0f}% error (R² = {pow_r2:.2f}).",
        "- **Fifteen shapes were compared.** They include power laws, exponentials, logarithms, polynomials and "
        "stretched exponentials. Three exponential phases came out best: lowest AICc, a score that penalises "
        "extra parameters. See `form_comparison.png` below.",
        "",
        "## The other quantities",
        "",
        "| Quantity | What it measures | Same three-phase description | Typical change per layer: start / middle / end |",
        "| --- | --- | --- | --- |",
        f"| squared velocity ‖x_(t+1) − x_t‖² | how big each layer's update is | yes, R² = {ve['r2_median']:.2f} | "
        f"{pct_word(ve['pct_median'][0])} / {pct_word(ve['pct_median'][1])} / **{pct_word(ve['pct_median'][2])}** |",
        f"| direction change ‖x̂_(t+1) − x̂_t‖ | how much each layer rotates the vector | roughly, R² = "
        f"{di['r2_median']:.2f} | {pct_word(di['pct_median'][0])} / {pct_word(di['pct_median'][1])} / "
        f"{pct_word(di['pct_median'][2])} |",
        f"| relative step ‖Δx‖/‖x‖ | update size compared with the vector's length | roughly, R² = {rl['r2_median']:.2f} | "
        f"{pct_word(rl['pct_median'][0])} / {pct_word(rl['pct_median'][1])} / {pct_word(rl['pct_median'][2])} |",
        "",
        "- **Updates grow along the network, fastest at the end.** This is consistent with the norm speeding up "
        "in its last phase.",
        "- **Rotation and relative step stay nearly constant.** They change by only a few percent per layer, in "
        "either direction. Their layer-to-layer ups and downs are larger than any smooth trend, so their curves are "
        "best read directly in `fit_direction.png` and `fit_relstep.png`.",
        "",
        "## End-of-network quantities across models of different depths",
        "",
        "- **These comparisons are weak evidence.** For quantities measured once per model (final norm, total "
        "growth, total angle turned), there are only 3–4 sizes per family, and width, data and training also change "
        "with depth.",
        f"  - Most slopes against L are compatible with zero; {len(signif)} of {len(rows)} family/quantity fits "
        "exclude zero.",
        "  - See `depth_relation.png` and its table below.",
        "",
        "## What this does *not* say",
        "",
        "- **It is not a law for infinitely deep networks.** It describes these trained models over their own "
        "layers.",
        "- **Exponential phases are not instability.** Normalisation layers rescale the vector before every "
        "sub-layer, so a long residual vector is not by itself a problem.",
        "- **The typical token, not the outliers.** The first token of each text, which has a much larger norm, "
        "is excluded. The statistics are medians over all the other tokens.",
        "",
        "## Glossary",
        "",
        "| Term | Meaning |",
        "| --- | --- |",
        "| token vector x_t | the hidden representation of one token after t layers (the residual stream) |",
        "| norm ‖x_t‖ | the length of that vector |",
        "| L | number of layers of the model |",
        "| λ (growth rate) | in a phase, each layer multiplies the norm by e^λ; λ = 0.05 means +5% per layer |",
        "| τ1, τ2 (breakpoints) | the layers where the growth rate changes |",
        "| R² | share of the curve's variation captured by the fit (1 = perfect) |",
        "| leave-one-out error | refit without one layer and predict it; the typical relative error |",
        "| AICc | a fit score that rewards accuracy and penalises extra parameters (lower is better) |",
        "| s = t/L (relative depth) | position in the network, from 0 (input) to 1 (output) |",
        "| universal curve G | the shape shared by all models once depth is rescaled; each model only adds its "
        "own level and amplitude |",
        "| held-out R² | how well G, built without a model, predicts that model's curve |",
        "| sign test | counts the models for which rescaling does better; p < 0.05 means unlikely to be chance |",
        "",
    ]
    return L


def write_outputs(models, fits, comparison, vals, rows, out: Path, B: int, U: dict, ps: list[dict], FA: dict,
                  AS: dict, UA: dict, readme: bool = True) -> None:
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

    with open(out / "universality.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["curve", "alignment", "fitted_per_model", "heldout_r2_median", "heldout_r2_q25", "heldout_r2_q75",
                    "rescaled_better_models", "models_compared", "sign_test_p"])
        for c in UNIV_CURVES:
            for scale in (False, True):
                k, n, pv = U[c][("sign", scale)]
                for mode in ("relative", "absolute"):
                    r = U[c][(mode, scale)]
                    w.writerow([c, "rescaled t/L" if mode == "relative" else "absolute t",
                                "level+amplitude" if scale else "level", f"{np.nanmedian(r):.4f}",
                                f"{np.nanpercentile(r, 25):.4f}", f"{np.nanpercentile(r, 75):.4f}", k, n, f"{pv:.3g}"])
    with open(out / "parameter_scaling.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["curve", "param", "n_models", "slope_log_param_vs_log_L", "ci_low", "ci_high",
                    "slope_if_same_in_relative_depth", "spread_log_in_layer_units", "spread_log_in_relative_units"])
        for r in ps:
            w.writerow(["norm", r["param"], r["n"], f"{r['slope_vs_logL']:.4f}", f"{r['ci_low']:.4f}",
                        f"{r['ci_high']:.4f}", r["slope_if_relative_universal"], f"{r['spread_log_layers']:.4f}",
                        f"{r['spread_log_relative']:.4f}"])
    with open(out / "family_fits.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["curve", "family", "breakpoints", "is_best", "delta_aicc", "heldout_r2_median", "heldout_r2_min",
                    "tau1", "tau2", "tau_units", "rates_per_unit_relative_depth_normalised", "sizes", "L", "amplitudes"])
        for (curve, fam), r in FA.items():
            for mo, v in r["variants"].items():
                if not v["feasible"]:
                    w.writerow([curve, fam, BREAK_MODE_LABEL[mo], False, "not possible for these depths"] + [""] * 9)
                    continue
                w.writerow([curve, fam, BREAK_MODE_LABEL[mo], mo == r["best"], f"{v['delta_aicc']:.2f}",
                             f"{np.median(v['heldout_r2']):.4f}", f"{np.min(v['heldout_r2']):.4f}",
                             v["breaks"][0], v["breaks"][1], "/".join("fraction" if x == "rel" else "layer" for x in mo),
                             " ".join(f"{x:.4f}" for x in np.cumsum(v["beta"])),
                             " ".join(m.size for m, *_ in r["series"]), " ".join(str(L) for _, L, *_ in r["series"]),
                             " ".join(f"{c:.4f}" for c in v["c"])])
    with open(out / "universality_alternatives.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["quantity", "curve", "log_scale", "heldout_r2_rescaled", "heldout_r2_absolute",
                    "beyond_line_rescaled", "beyond_line_absolute", "level_only_heldout_r2_rescaled",
                    "rescaled_better_models", "models_compared", "sign_test_p"])
        for k, (curve, lg, *_) in ALT_SPEC_ALL.items():
            kk, nn, pv = UA[k][("sign", True)]
            w.writerow([k, curve, lg, f"{np.nanmedian(UA[k][('relative', True)]):.4f}",
                        f"{np.nanmedian(UA[k][('absolute', True)]):.4f}",
                        f"{np.nanmedian(UA[k][('relative', 'beyond_line')]):.4f}",
                        f"{np.nanmedian(UA[k][('absolute', 'beyond_line')]):.4f}",
                        f"{np.nanmedian(UA[k][('relative', False)]):.4f}", kk, nn, f"{pv:.3g}"])
    lines = explainer(models, fits, comparison, rows, U, ps, FA, AS, UA) + [
        "---",
        "",
        "# Technical details",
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
        ("overview", "Overview: three phases of norm growth in all models"),
        ("family_fits_norm", "Within each family: one shared shape in relative depth (norm)"),
        ("family_variants", "Within each family: fixed fractions of depth or fixed layers?"),
        ("family_amplitude", "Within each family: total growth against depth"),
        ("family_fits_velocity", "Within each family: one shared shape in relative depth (squared velocity)"),
        ("universality", "Universality across all models: curves after rescaling depth to [0, 1]"),
        ("universality_scores", "Universality: rescaled depth vs absolute layer, model by model"),
        ("universality_alt", "Universality of accumulated direction change and relative step"),
        ("universality_alt_scores", "Accumulated quantities: rescaled depth vs absolute layer, model by model"),
        ("parameter_scaling", "Which regime parameters are the same in relative depth"),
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
    if readme:
        (out / "README.md").write_text("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    from .device import require_device

    parser = argparse.ArgumentParser(description="Depth statistics: form comparison, three-regime fits, relation with L.")
    parser.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "stat")
    parser.add_argument("--bootstrap", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="mps", choices=["mps", "cuda"])
    parser.add_argument("--corpus", default="wikitext",
                        help="Use the runs on this corpus (name in prenorm_probe.corpora.CORPORA or JSONL path).")
    parser.add_argument("--tables-only", action="store_true", help="Write the CSV tables only (no figures, no README).")
    args = parser.parse_args(argv)
    device = require_device(args.device)
    dirs = select_model_dirs(args.runs_root, args.corpus)
    if not dirs:
        raise SystemExit("No complete 64-sample runs with finite-difference arrays found.")
    out_fig = args.out / "figures"
    if not args.tables_only:
        out_fig.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    r = analyse_all(dirs, args.bootstrap, args.seed, device)
    models, fits, comparison, vals, rows = r["models"], r["fits"], r["comparison"], r["vals"], r["rows"]
    U, UA, ps, FA, AS = r["U"], r["UA"], r["ps"], r["FA"], r["AS"]
    if args.tables_only:
        write_outputs(models, fits, comparison, vals, rows, args.out, args.bootstrap, U, ps, FA, AS, UA, readme=False)
        print(f"Wrote the tables in {args.out}")
        return 0
    for old in out_fig.glob("*"):
        if not old.name.startswith("note_"):    # note_* belong to prenorm-stat-note
            old.unlink()  # figures are fully regenerated
    plot_all(r, out_fig)
    for stale in ("fits_by_model.csv",):
        if (args.out / stale).exists():
            (args.out / stale).unlink()
    write_outputs(models, fits, comparison, vals, rows, args.out, args.bootstrap, U, ps, FA, AS, UA)
    print(f"Wrote {args.out / 'README.md'} and {len(list(out_fig.glob('*.png')))} figures in {out_fig}")
    return 0


def analyse_all(dirs: dict[str, Path], B: int, seed: int, device) -> dict:
    """Curves, form comparison, fits and every across-model analysis of this page, for the given run directories."""
    models = []
    for mid, p in dirs.items():
        print(f"  {mid:40s} <- {p.parent.parent.name}", flush=True)
        models.append(model_curves(p, B, seed, device))
    print("comparing forms ...", flush=True)
    comparison = compare_forms(models)
    print("fitting the selected form on every bootstrap replicate ...", flush=True)
    fits = {(m.model_id, c): fit_selected(*m.curves[c], m.L) for m in models for c in FIT_CURVES}
    vals, rows = depth_relation(models, fits)
    print("universality test (leave one model out) ...", flush=True)
    U = universality(models)
    print("alternative quantities for direction change and relative step ...", flush=True)
    UA = universality(models, ALT_SPEC_ALL)
    ps = parameter_scaling(models, fits)
    print("within-family shared shapes ...", flush=True)
    FA = family_analysis(models)
    AS = amplitude_scaling(FA)
    return dict(models=models, fits=fits, comparison=comparison, vals=vals, rows=rows, U=U, UA=UA, ps=ps, FA=FA,
                AS=AS)


def plot_all(r: dict, out_fig: Path) -> None:
    """Every figure of this page from the output of analyse_all."""
    models, fits, U, UA = r["models"], r["fits"], r["U"], r["UA"]
    plot_overview(models, fits, out_fig)
    plot_form_comparison(r["comparison"], out_fig)
    plot_regimes(models, fits, out_fig)
    for c in FIT_CURVES:
        plot_regime_fits(models, fits, c, out_fig)
    plot_local_rate(models, out_fig)
    plot_alignment(models, out_fig)
    plot_depth_relation(models, r["vals"], r["rows"], out_fig)
    plot_universality(models, U, out_fig)
    plot_universality_scores(models, U, out_fig)
    plot_universality(models, UA, out_fig, keys=ALT_SHOWN, labels=ALT_LABEL, name="universality_alt",
                      title="Direction change and relative step: per layer (columns 1, 3) and accumulated along depth",
                      extra_caption="Columns 1 and 3 are the original per-layer curves; the others accumulate them "
                                    "per token from layer 2 (or divide the accumulated path by the current norm). "
                                    "'Beyond simplest trend': share of what the simplest trend misses that the shared "
                                    "curve explains (straight line for per-layer curves; steady accumulation "
                                    "Σ ∝ (t − 1)^c for the accumulated ones), because accumulating gives smooth "
                                    "curves and the plain R² is partly mechanical. ")
    plot_universality_scores(models, UA, out_fig, keys=ALT_SHOWN, name="universality_alt_scores",
                             short={"direction": "‖Δx̂‖ (original)", "angle_cum": "total angle Σθ",
                                    "relstep": "‖Δx‖/‖x‖ (original)", "relstep_cum": "Σ‖Δx‖/‖x‖",
                                    "path_over_norm": "Σ‖Δx‖/‖x_t‖"})
    plot_readable_figures(models, out_fig)
    plot_parameter_scaling(models, r["ps"], out_fig)
    for c in FAMILY_CURVES:
        plot_family_fits(r["FA"], out_fig, c)
    plot_family_variants(r["FA"], out_fig)
    plot_family_amplitude(r["AS"], out_fig)


if __name__ == "__main__":
    raise SystemExit(main())
