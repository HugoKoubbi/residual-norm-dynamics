"""Depth statistics: how each per-layer curve relates to depth.

``prenorm-stat`` reads the saved per-token arrays of every model (latest complete
64-sample run per model; nothing is re-run) and writes ``stat/``:

* **Within a model** - each per-layer curve y(t) is fitted as a power law
  y ~ C t^k by ordinary least squares on (log t, log y), where t is the number
  of blocks applied (block input x_t; step t goes x_{t-1} -> x_t). The fit range
  is fixed in advance: 2 <= t <= L-1, i.e. the embedding, the first block's jump
  and the last block are excluded. An exponential fit (log y vs t) is reported
  next to it for comparison. Curves (position-0 tokens excluded throughout):

    norm      median ||x_t||                      exponent alpha
    norm_rms  sqrt(mean ||x_t||^2)                exponent alpha_rms
    velocity  mean ||x_t - x_{t-1}||^2 / d        exponent beta
    velocity_median  median of the same            exponent beta_med
    direction median ||x̂_t - x̂_{t-1}||            exponent gamma
    relstep   median ||x_t - x_{t-1}|| / ||x_{t-1}||   exponent delta
    alignment median cos(x_{t-1}, x_t - x_{t-1})  (not fitted: can be <= 0)

  Uncertainty: 95% percentile intervals from a bootstrap over the texts
  (samples resampled with replacement, B replicates, seed 0); every curve and
  fit is recomputed per replicate. Token medians/means over the resampled tokens
  are computed on MPS (weighted by the bootstrap counts; medians are lower
  weighted medians).

* **Across models** - per-model scalars (final RMS, final/initial
  amplification, total angle turned, path length / final norm, alpha) against
  the model's depth L, log-log OLS within each family having >= 3 distinct L,
  and pooled. The bootstrap propagates within-model sampling uncertainty only.

Two reference relations for alpha_rms vs beta: if successive updates were
uncorrelated with the residual, ||x_t||^2 ~ sum ||Δx||^2, so alpha_rms = (beta+1)/2;
if they were perfectly aligned, ||x_t|| ~ sum ||Δx||, so alpha_rms = beta/2 + 1.

Caveats: a fitted exponent summarises a finite checkpoint's curve over its own
layers; it is not a limit as L -> infinity, and an exponential fit is not
evidence of explosion. Across models, width, data, training and tokenizer
change together with L.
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
FITTED = [c for c, v in CURVES.items() if v[0] is not None]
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
# Fits
# ----------------------------------------------------------------------------

def ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Slope, intercept, R^2 of y on x (rows with nonfinite y dropped)."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3:
        return nan3()
    xm, ym = x.mean(), y.mean()
    sxx = ((x - xm) ** 2).sum()
    slope = ((x - xm) * (y - ym)).sum() / sxx
    icpt = ym - slope * xm
    ss_res = ((y - icpt - slope * x) ** 2).sum()
    ss_tot = ((y - ym) ** 2).sum()
    return float(slope), float(icpt), float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def nan3():
    return float("nan"), float("nan"), float("nan")


def fit_curve(t: np.ndarray, vals: np.ndarray, L: int) -> dict:
    """Power-law and exponential fits on 2 <= t <= L-1; bootstrap CI over replicates (rows 1..)."""
    sel = (t >= 2) & (t <= L - 1)
    tt = t[sel].astype(np.float64)
    res = {"t_min": int(tt.min()), "t_max": int(tt.max()), "n_points": int(sel.sum())}
    with np.errstate(divide="ignore", invalid="ignore"):
        logy = np.log(np.where(vals[:, sel] > 0, vals[:, sel], np.nan).astype(np.float64))
    k, c, r2 = ols(np.log(tt), logy[0])
    lam, c2, r2e = ols(tt, logy[0])
    boots_k = np.array([ols(np.log(tt), logy[b])[0] for b in range(1, logy.shape[0])])
    boots_l = np.array([ols(tt, logy[b])[0] for b in range(1, logy.shape[0])])
    res.update({
        "exponent": k, "exponent_ci_low": float(np.nanpercentile(boots_k, 2.5)),
        "exponent_ci_high": float(np.nanpercentile(boots_k, 97.5)), "log_prefactor": c, "r2_loglog": r2,
        "exp_rate": lam, "exp_rate_ci_low": float(np.nanpercentile(boots_l, 2.5)),
        "exp_rate_ci_high": float(np.nanpercentile(boots_l, 97.5)), "r2_semilog": r2e,
        "_boot_exponent": boots_k,
    })
    # Sensitivity to the fit range: the same power-law fit on the first and second half of 2..L-1.
    # A single power law would give equal exponents; a larger second-half exponent means the curve
    # steepens with depth (faster than any one power law).
    mid = (2 + (L - 1)) / 2
    for half, hsel in (("first_half", tt <= math.floor(mid)), ("second_half", tt >= math.ceil(mid))):
        if hsel.sum() >= 3:
            kh = ols(np.log(tt[hsel]), logy[0][hsel])[0]
            bh = np.array([ols(np.log(tt[hsel]), logy[b][hsel])[0] for b in range(1, logy.shape[0])])
            res.update({f"exponent_{half}": kh, f"exponent_{half}_ci_low": float(np.nanpercentile(bh, 2.5)),
                        f"exponent_{half}_ci_high": float(np.nanpercentile(bh, 97.5)),
                        f"{half}_t_range": f"{int(tt[hsel].min())}-{int(tt[hsel].max())}"})
        else:
            res.update({f"exponent_{half}": float("nan"), f"exponent_{half}_ci_low": float("nan"),
                        f"exponent_{half}_ci_high": float("nan"), f"{half}_t_range": ""})
    return res


# ----------------------------------------------------------------------------
# Plotting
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
    leg = ax.legend(frameon=True, framealpha=0.88, facecolor="#fcfcfb", edgecolor="none", **kw)
    return leg


def _models_in(panel, models):
    ms = [m for m in models if m.family in panel]
    return sorted(ms, key=lambda m: (panel.index(m.family), m.n_params))


def _save(P, fig, out: Path, name: str, caption: str):
    P._caption(fig, caption)
    fig.savefig(out / f"{name}.png", dpi=170, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    P.plt.close(fig)


def plot_fits(models: list[ModelCurves], fits: dict, curve: str, out: Path) -> None:
    sym, ylabel, _ = CURVES[curve]
    P, fig, axes = _panel_grid(f"{ylabel} along depth, with power-law fits  y ∝ t^{sym}")
    for ax, panel in zip(axes, PANELS):
        ms = _models_in(panel, models)
        for i, m in enumerate(ms):
            t, vals = m.curves[curve]
            c = P.SERIES[i % len(P.SERIES)]
            pos = t >= 1
            lo, hi = _ci(vals)
            ax.fill_between(t[pos], lo[pos], hi[pos], color=c, alpha=0.18, lw=0)
            f = fits[(m.model_id, curve)]
            inside = pos & (t >= f["t_min"]) & (t <= f["t_max"])
            outside = pos & ~inside
            ax.plot(t[inside], vals[0][inside], "o", ms=3.4, color=c, mec="none")
            ax.plot(t[outside], vals[0][outside], "o", ms=3.6, mfc="none", mec=c, mew=1.0)
            tf = np.linspace(f["t_min"], f["t_max"], 50)
            ax.plot(tf, np.exp(f["log_prefactor"]) * tf ** f["exponent"], color=c, lw=1.8,
                    label=f"{m.family} {m.size} (L={m.L}{', bf16' if m.dtype != 'float32' else ''}): "
                          f"{sym} = {f['exponent']:.2f} [{f['exponent_ci_low']:.2f}, {f['exponent_ci_high']:.2f}], "
                          f"R² {f['r2_loglog']:.2f}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(" / ".join(panel), fontsize=10)
        ax.set_xlabel("t (blocks applied)")
        ax.set_ylabel(ylabel, fontsize=8)
        if ms:
            _legend(ax, fontsize=6.3, loc="best")
    _save(P, fig, out, f"fit_{curve}",
          "Filled markers: points used in the fit (2 ≤ t ≤ L−1); hollow: excluded (embedding/first block, last block). "
          "Lines: OLS fit of log y on log t; bracket: 95% bootstrap interval over the 64 texts; bands: bootstrap interval "
          "of each point. Position-0 tokens excluded. A fitted exponent summarises each checkpoint's own layers; it is "
          "not a limit as L → ∞.")


def plot_forest(models: list[ModelCurves], fits: dict, out: Path) -> None:
    P = _style()
    order = sorted(models, key=lambda m: ([f for f, _ in FAMILIES].index(m.family), m.n_params))
    fam_color = {f: P.SERIES[i % len(P.SERIES)] for i, (f, _) in enumerate(FAMILIES)}
    cols = ["norm", "velocity", "direction", "relstep"]
    refs = {"norm": [(0.5, "random walk, fixed step"), (1.0, "aligned, fixed step")], "velocity": [(0.0, "")],
            "direction": [(0.0, "")], "relstep": [(-0.5, "random walk, fixed step"), (-1.0, "aligned, fixed step")]}
    fig, axes = P.plt.subplots(1, 4, figsize=(14, 0.36 * len(order) + 1.6), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, cname in zip(axes, cols):
        sym, ylabel, _ = CURVES[cname]
        for yi, m in zip(y, order):
            f = fits[(m.model_id, cname)]
            c = fam_color[m.family]
            good = f["r2_loglog"] >= 0.9
            lo_h, hi_h = f["exponent_first_half"], f["exponent_second_half"]
            ax.plot([lo_h, hi_h], [yi, yi], color=c, lw=0.9, alpha=0.55)
            ax.plot([lo_h], [yi], "<", ms=5, color=c, mec="none", alpha=0.85)
            ax.plot([hi_h], [yi], ">", ms=5, color=c, mec="none", alpha=0.85)
            ax.plot([f["exponent_ci_low"], f["exponent_ci_high"]], [yi, yi], color=c, lw=2.4)
            ax.plot([f["exponent"]], [yi], "o", ms=6.5, color=c if good else "#fcfcfb", mec=c, mew=1.5)
        for v, lab in refs[cname]:
            ax.axvline(v, color=P.INK_2, lw=0.8, ls=":")
            if lab:
                ax.text(v, -0.9, lab, rotation=90, fontsize=6.3, color=P.INK_2, ha="right", va="bottom")
        ax.set_title(f"{sym}:  {ylabel} ∝ t^{sym}", fontsize=9)
        ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], marker="o", ls="none", color=P.INK, ms=6.5, label="full-range fit, R² ≥ 0.9"),
               Line2D([], [], marker="o", ls="none", mfc="#fcfcfb", mec=P.INK, mew=1.5, ms=6.5,
                      label="full-range fit, R² < 0.9"),
               Line2D([], [], marker="<", ls="none", color=P.INK_2, ms=5, label="fit on first half of depth"),
               Line2D([], [], marker=">", ls="none", color=P.INK_2, ms=5, label="fit on second half of depth")]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(top=1 - 0.75 / (0.36 * len(order) + 1.6))
    axes[0].set_ylim(-1.2, len(order) - 0.4)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{m.family} {m.size} (L={m.L}){' bf16' if m.dtype != 'float32' else ''}" for m in order],
                            fontsize=7.5)
    _save(P, fig, out, "exponents_forest",
          "Circles: exponent of the power-law fit over 2 ≤ t ≤ L−1, with its 95% bootstrap interval over the 64 texts "
          "(thick bar; often narrower than the marker: text sampling is not the limiting uncertainty). Hollow: R² < 0.9 "
          "in log-log. Triangles: the same fit on the first (◀) and second (▶) half of the range; the gap between them "
          "shows how far the curve is from a single power law. Colours: model family. Reference lines: fixed-size "
          "updates uncorrelated with (random walk) or aligned with the residual.")


def plot_alpha_beta(models: list[ModelCurves], fits: dict, out: Path) -> None:
    P = _style()
    fam_color = {f: P.SERIES[i % len(P.SERIES)] for i, (f, _) in enumerate(FAMILIES)}
    fig, axes = P.plt.subplots(1, 2, figsize=(13.2, 5.8))
    variants = [("norm_rms", "velocity", "Means over tokens (dominated by the largest tokens)",
                 "α_rms  (RMS over tokens of ‖x_t‖ ∝ t^α)", "β  (mean ‖Δx‖²/d ∝ t^β)"),
                ("norm", "velocity_median", "Medians over tokens (the typical token)",
                 "α  (median ‖x_t‖ ∝ t^α)", "β_med  (median ‖Δx‖²/d ∝ t^β)")]
    for ax, (ca, cb, title, ylab, xlab) in zip(axes, variants):
        bs, seen = [], set()
        for m in models:
            fa, fb = fits[(m.model_id, ca)], fits[(m.model_id, cb)]
            c = fam_color[m.family]
            ax.errorbar(fb["exponent"], fa["exponent"],
                        xerr=[[fb["exponent"] - fb["exponent_ci_low"]], [fb["exponent_ci_high"] - fb["exponent"]]],
                        yerr=[[fa["exponent"] - fa["exponent_ci_low"]], [fa["exponent_ci_high"] - fa["exponent"]]],
                        fmt="o", ms=6.5, color=c, ecolor=c, elinewidth=1, capsize=2, mec="#fcfcfb", mew=1.0,
                        label=m.family if m.family not in seen else None)
            seen.add(m.family)
            ax.annotate(m.size, (fb["exponent"], fa["exponent"]), fontsize=6, color=P.INK_2, xytext=(4, 3),
                        textcoords="offset points")
            bs.append(fb["exponent"])
        lo, hi = min(bs + [0]) - 0.3, max(bs) + 0.3
        xb = np.linspace(lo, hi, 50)
        ax.plot(xb, (xb + 1) / 2, color=P.INK, lw=1.2, ls="--", label="uncorrelated updates: α = (β+1)/2")
        ax.plot(xb, xb / 2 + 1, color=P.INK, lw=1.2, ls=":", label="aligned updates: α = β/2 + 1")
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=10)
        _legend(ax, fontsize=7, loc="upper left")
    fig.suptitle("Does the norm grow like a random walk or like aligned steps?", fontsize=12, fontweight="bold")
    _save(P, fig, out, "alpha_vs_beta",
          "Each point is one model: fitted exponents of the norm (α) and of the squared velocity (β) over 2 ≤ t ≤ L−1, "
          "position 0 excluded, 95% bootstrap intervals. For means the relations are exact identities in the limiting "
          "cases: uncorrelated updates give ‖x_t‖² ≈ Σ‖Δx‖², i.e. α = (β+1)/2; aligned updates give ‖x_t‖ ≈ Σ‖Δx‖, "
          "i.e. α = β/2 + 1. Means are dominated by a few tokens with very large norms (left); medians describe the "
          "typical token (right), for which the relations are approximate. Both reference lines assume pure power laws "
          "starting from zero norm; the large norm already present after the first block lowers the fitted α, so points "
          "below the dashed line do not by themselves mean that updates shorten the residual. The alignment figure "
          "measures that directly (per-token cosine between x and Δx).")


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


def plot_local_slope(models: list[ModelCurves], out: Path) -> None:
    P, fig, axes = _panel_grid("Local growth exponent of the norm  d log ‖x_t‖ / d log t")
    for ax, panel in zip(axes, PANELS):
        ms = _models_in(panel, models)
        for i, m in enumerate(ms):
            t, vals = m.curves["norm"]
            c = P.SERIES[i % len(P.SERIES)]
            with np.errstate(divide="ignore", invalid="ignore"):
                ly, lt = np.log(vals), np.log(t.astype(float))
                # centred differences on 1 <= t <= L (t = 0 has no log)
                s = (ly[:, 2:] - ly[:, :-2]) / (lt[2:] - lt[:-2])
            tc = t[1:-1]
            ok = tc >= 2
            lo, hi = _ci(s)
            x = tc[ok] / m.L
            ax.fill_between(x, lo[ok], hi[ok], color=c, alpha=0.18, lw=0)
            ax.plot(x, s[0][ok], color=c, lw=1.6, label=f"{m.family} {m.size} (L={m.L})")
        for v in (0.5, 1.0):
            ax.axhline(v, color=P.INK_2, lw=0.8, ls=":")
        ax.axhline(0, color=P.INK_2, lw=0.8)
        ax.set_title(" / ".join(panel), fontsize=10)
        ax.set_xlabel("relative depth t/L")
        ax.set_ylabel("local exponent", fontsize=8)
        ax.set_ylim(-2, 6)
        if ms:
            _legend(ax, fontsize=6.5, loc="upper left")
    _save(P, fig, out, "local_slope_norm",
          "Centred finite difference of log(median ‖x_t‖) against log t (2 ≤ t ≤ L−1), with 95% bootstrap band. A single "
          "power law would be a flat line; dotted lines at 0.5 and 1 (random-walk and aligned fixed-size steps).")


def plot_r2(models: list[ModelCurves], fits: dict, out: Path) -> None:
    P = _style()
    fig, ax = P.plt.subplots(figsize=(6.4, 5.8))
    markers = {"norm": "o", "velocity": "s", "direction": "^", "relstep": "D"}
    for j, cname in enumerate(markers):
        xs = [fits[(m.model_id, cname)]["r2_semilog"] for m in models]
        ys = [fits[(m.model_id, cname)]["r2_loglog"] for m in models]
        ax.plot(xs, ys, markers[cname], ms=6, color=P.SERIES[j], mec="#fcfcfb", mew=0.8, ls="none",
                label=f"{CURVES[cname][1]} ({CURVES[cname][0]})")
    ax.plot([0, 1], [0, 1], color=P.INK_2, lw=0.8, ls=":")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("R² of the exponential fit  (log y vs t)")
    ax.set_ylabel("R² of the power-law fit  (log y vs log t)")
    ax.set_title("Power law or exponential along depth?")
    ax.legend(fontsize=7, loc="lower right")
    _save(P, fig, out, "powerlaw_vs_exponential",
          "One point per model and curve, fits on 2 ≤ t ≤ L−1. Above the diagonal the power law describes the curve "
          "better, below it the exponential. Descriptive only: neither is evidence about L → ∞.")


# Two-sided 95% Student t quantiles by degrees of freedom.
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
        20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060}

DEPTH_QUANTITIES = {
    "final_rms": "median final RMS ‖x_L‖/√d",
    "amplification": "median ‖x_L‖ / ‖x_0‖",
    "total_angle_deg": "median total angle Σθ_t (degrees)",
    "path_over_final": "median Σ‖Δx_t‖ / ‖x_L‖",
    "alpha": "α (norm exponent within the model)",
}


def depth_relation(models: list[ModelCurves], fits: dict) -> tuple[dict, list[dict]]:
    """Per-model scalars (with bootstrap replicates) and log-log fits against L."""
    vals: dict[str, dict[str, np.ndarray]] = {}
    for m in models:
        v = dict(m.scalars)
        boot_a = fits[(m.model_id, "norm")]["_boot_exponent"]
        v["alpha"] = np.concatenate([[fits[(m.model_id, "norm")]["exponent"]], boot_a])
        vals[m.model_id] = v
    rows = []
    groups = [(f, [m for m in models if m.family == f]) for f, _ in FAMILIES] + [("all models", models)]
    for gname, ms in groups:
        if len({m.L for m in ms}) < 3:
            continue
        x = np.log([m.L for m in ms])
        for q in DEPTH_QUANTITIES:
            Y = np.array([vals[m.model_id][q] for m in ms])  # [M, B1]
            with np.errstate(divide="ignore", invalid="ignore"):
                ly = np.log(Y) if q != "alpha" else Y
            k, c, r2 = ols(x, ly[:, 0])
            boots = np.array([ols(x, ly[:, b])[0] for b in range(1, ly.shape[1])])
            # Across-model uncertainty: OLS standard error with n-2 degrees of freedom (Student t).
            n = len(ms)
            resid = ly[:, 0] - (c + k * x)
            se = math.sqrt((resid ** 2).sum() / (n - 2) / ((x - x.mean()) ** 2).sum()) if n > 2 else float("nan")
            tq = T975.get(n - 2, 1.96)
            rows.append({"group": gname, "quantity": q, "y_scale": "linear" if q == "alpha" else "log",
                         "n_models": n, "distinct_L": len({m.L for m in ms}),
                         "slope_vs_logL": k, "ci_low": k - tq * se, "ci_high": k + tq * se,
                         "within_model_boot_ci_low": float(np.nanpercentile(boots, 2.5)),
                         "within_model_boot_ci_high": float(np.nanpercentile(boots, 97.5)),
                         "intercept": c, "r2": r2})
    return vals, rows


def plot_depth_relation(models: list[ModelCurves], vals: dict, rows: list[dict], out: Path) -> None:
    P = _style()
    fam_color = {f: P.SERIES[i % len(P.SERIES)] for i, (f, _) in enumerate(FAMILIES)}
    fig, axes = P.plt.subplots(2, 3, figsize=(13.5, 8.2))
    axes = axes.flatten()
    fig.suptitle("How end-of-depth quantities relate to the model's depth L (across checkpoints)", fontsize=12,
                 fontweight="bold", y=0.995)
    for ax, q in zip(axes, DEPTH_QUANTITIES):
        seen = set()
        for m in models:
            v = vals[m.model_id][q]
            lo, hi = np.nanpercentile(v[1:], 2.5), np.nanpercentile(v[1:], 97.5)
            c = fam_color[m.family]
            ax.errorbar([m.L], [v[0]], yerr=[[v[0] - lo], [hi - v[0]]], fmt="o", ms=6, color=c, ecolor=c,
                        elinewidth=1, capsize=2, mec="#fcfcfb", mew=0.8)
            seen.add(m.family)
        Ls = np.array(sorted({m.L for m in models}), dtype=float)
        xl = np.linspace(Ls.min() * 0.95, Ls.max() * 1.05, 40)
        for r in rows:
            if r["quantity"] != q:
                continue
            col = fam_color.get(r["group"], P.INK_2)
            yfit = (r["intercept"] + r["slope_vs_logL"] * np.log(xl))
            yfit = yfit if q == "alpha" else np.exp(yfit)
            ms = [m for m in models if r["group"] == "all models" or m.family == r["group"]]
            sel = (xl >= min(m.L for m in ms) * 0.95) & (xl <= max(m.L for m in ms) * 1.05)
            ax.plot(xl[sel], yfit[sel], color=col, lw=1.5, ls="--" if r["group"] == "all models" else "-",
                    label=f"{r['group']}: {r['slope_vs_logL']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]")
        ax.set_xscale("log")
        if q != "alpha":
            ax.set_yscale("log")
        from matplotlib.ticker import NullFormatter

        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([12, 24, 36, 48])
        ax.set_xticklabels(["12", "24", "36", "48"])
        ax.set_xlabel("depth L (number of blocks)")
        ax.set_title(DEPTH_QUANTITIES[q], fontsize=9.5)
        _legend(ax, fontsize=6.3, loc="best", title="slope vs log L [95% CI]", title_fontsize=6.5)
    axes[-1].axis("off")
    from matplotlib.lines import Line2D

    present = [f for f, _ in FAMILIES if any(m.family == f for m in models)]
    handles = [Line2D([], [], marker="o", ls="none", color=fam_color[f], mec="#fcfcfb", ms=7, label=f) for f in present]
    handles.append(Line2D([], [], color=P.INK_2, ls="--", label="all models (pooled)"))
    axes[-1].legend(handles=handles, loc="upper left", fontsize=8.5, title="Families", title_fontsize=9,
                    frameon=False)
    axes[-1].text(0.0, 0.40, "Σ‖Δx_t‖/‖x_L‖ vs L: slope 0 if updates add up in one\ndirection, ½ for a random walk "
                  "of equal steps.\n\nWithin a family, width, data and compute change\ntogether with L: descriptive "
                  "associations, not a\ncontrolled depth scaling. Fits only for groups with\n≥ 3 distinct L; intervals: "
                  "Student t across models.", fontsize=8.3, va="top", color=P.INK_2, transform=axes[-1].transAxes)
    _save(P, fig, out, "depth_relation",
          "One point per checkpoint (position 0 excluded; error bars: 95% bootstrap over the 64 texts, mostly smaller than "
          "the marker). Lines: log-log OLS against L within each family with ≥ 3 distinct depths (solid) and pooled over "
          "all models (dashed); α is fitted on a linear y-axis against log L. Slope intervals: Student t with n−2 degrees "
          "of freedom across models (3–4 models per family, so they are wide).")


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------

def write_outputs(models, fits, vals, rows, out: Path, B: int) -> None:
    def fmt(x, nd=2):
        return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"

    order = sorted(models, key=lambda m: ([f for f, _ in FAMILIES].index(m.family), m.n_params))
    with open(out / "fits_by_model.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model_id", "family", "size", "L", "d", "dtype", "run", "curve", "symbol", "t_min", "t_max",
                    "n_points", "exponent", "exponent_ci_low", "exponent_ci_high", "r2_loglog", "exp_rate",
                    "exp_rate_ci_low", "exp_rate_ci_high", "r2_semilog", "first_half_t_range", "exponent_first_half",
                    "exponent_first_half_ci_low", "exponent_first_half_ci_high", "second_half_t_range",
                    "exponent_second_half", "exponent_second_half_ci_low", "exponent_second_half_ci_high"])
        for m in order:
            for c in FITTED:
                f = fits[(m.model_id, c)]
                w.writerow([m.model_id, m.family, m.size, m.L, m.d, m.dtype, m.run, c, CURVES[c][0], f["t_min"],
                            f["t_max"], f["n_points"]] + [f"{f[k]:.6g}" for k in (
                                "exponent", "exponent_ci_low", "exponent_ci_high", "r2_loglog", "exp_rate",
                                "exp_rate_ci_low", "exp_rate_ci_high", "r2_semilog")]
                           + [f["first_half_t_range"]] + [f"{f[k]:.6g}" for k in (
                               "exponent_first_half", "exponent_first_half_ci_low", "exponent_first_half_ci_high")]
                           + [f["second_half_t_range"]] + [f"{f[k]:.6g}" for k in (
                               "exponent_second_half", "exponent_second_half_ci_low", "exponent_second_half_ci_high")])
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

    lines = [
        "# Depth statistics",
        "",
        "How each per-layer curve relates to depth, for the 20 checkpoints measured on the Mac. Produced by "
        "`prenorm-stat` from the saved per-token arrays; no model is re-run. The method is in the docstring of "
        "[`src/prenorm_probe/stat.py`](../src/prenorm_probe/stat.py).",
        "",
        f"- **Fits.** Power law `y ∝ t^k` by OLS on (log t, log y). `t` is the number of blocks applied. Fit range "
        f"`2 ≤ t ≤ L−1`, which excludes the embedding, the first block's jump and the last block. An exponential fit "
        f"is reported for comparison.",
        f"- **Uncertainty.** 95% bootstrap intervals over the 64 texts (B = {B}, seed 0). They are narrow because "
        f"token norms are concentrated and there are about 11k tokens per model. The limiting uncertainty is the shape "
        f"of the curve: most log-log R² are below 0.9. Exponents fitted separately on the first and second halves of "
        f"the depth show the curvature.",
        "- **Tokens.** Position-0 tokens are excluded everywhere.",
        "- **Interpretation.** These are descriptive summaries of finite checkpoints, not limits as L → ∞. Across "
        "models, width, data and training change together with L.",
        "",
        "## Figures",
        "",
    ]
    gallery = [
        ("exponents_forest", "Every fitted exponent, with intervals"),
        ("fit_norm", "Token norm along depth, with power-law fits (α)"),
        ("fit_velocity", "Mean squared velocity (β)"),
        ("fit_direction", "Direction change per block (γ)"),
        ("fit_relstep", "Relative step size ‖Δx‖/‖x‖ (δ)"),
        ("alpha_vs_beta", "Random walk or aligned updates? (α_rms vs β)"),
        ("alignment", "Alignment of each update with the residual"),
        ("local_slope_norm", "Local growth exponent of the norm"),
        ("powerlaw_vs_exponential", "Power law or exponential?"),
        ("depth_relation", "End-of-depth quantities against the model's depth L"),
    ]
    for name, title in gallery:
        lines += [f"### {title}", "", f"![{title}](figures/{name}.png)", "", f"[PDF](figures/{name}.pdf)", ""]
    lines += ["## Exponents per model (fit on 2 ≤ t ≤ L−1, 95% bootstrap intervals; R² of the log-log fit)", "",
              "| Model | L | dtype | α norm | α: 1st half → 2nd half | norm, exponential: λ per block (R²) | "
              "β velocity | γ direction | δ rel. step | α_rms |",
              "| --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m in order:
        cells = []
        for c in ("norm", "half", "velocity", "direction", "relstep", "norm_rms"):
            if c == "half":
                f = fits[(m.model_id, "norm")]
                cells.append(f"{fmt(f['exponent_first_half'])} → {fmt(f['exponent_second_half'])}")
                cells.append(f"{fmt(f['exp_rate'], 3)} (R² {fmt(f['r2_semilog'])})")
                continue
            f = fits[(m.model_id, c)]
            cells.append(f"{fmt(f['exponent'])} [{fmt(f['exponent_ci_low'])}, {fmt(f['exponent_ci_high'])}] "
                         f"(R² {fmt(f['r2_loglog'])})")
        lines.append(f"| {m.family} {m.size} | {m.L} | {m.dtype} | " + " | ".join(cells) + " |")
    nm = [fits[(m.model_id, "norm")] for m in order]
    better = sum(f["r2_semilog"] > f["r2_loglog"] for f in nm)
    steeper = sum(f["exponent_second_half"] > f["exponent_first_half"] for f in nm)
    lines += ["", "## Summary of the fits", "",
              f"- **Norm, exponential vs power law.** For {better} of {len(nm)} models, the exponential fit (log ‖x_t‖ "
              f"linear in t) describes the median norm better than the power law: R² "
              f"{min(f['r2_semilog'] for f in nm):.2f}–{max(f['r2_semilog'] for f in nm):.2f}, against "
              f"{min(f['r2_loglog'] for f in nm):.2f}–{max(f['r2_loglog'] for f in nm):.2f} in log-log.",
              f"- **Curvature.** For {steeper} of {len(nm)} models, the power-law exponent is larger on the second half of "
              f"the depth than on the first: the growth steepens with depth (see `local_slope_norm`).",
              "- **Caveat.** These describe each checkpoint over its own layers only. They are not evidence of divergence "
              "or explosion as L → ∞."]
    lines += ["", "## Relation with the model's depth L (log-log, groups with ≥ 3 distinct L)", "",
              "| Group | Quantity | Models | Distinct L | Slope vs log L | 95% CI across models (t) | "
              "95% CI, text bootstrap only | R² |",
              "| --- | --- | ---: | ---: | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['group']} | {DEPTH_QUANTITIES[r['quantity']]} | {r['n_models']} | {r['distinct_L']} | "
                     f"{fmt(r['slope_vs_logL'])} | [{fmt(r['ci_low'])}, {fmt(r['ci_high'])}] | "
                     f"[{fmt(r['within_model_boot_ci_low'])}, {fmt(r['within_model_boot_ci_high'])}] | {fmt(r['r2'])} |")
    lines += ["", "## Data", "",
              "- `fits_by_model.csv`: every fit, with its exponent, interval, R², and exponential rate.",
              "- `curves.csv`: every curve point with its bootstrap interval.",
              "- `depth_relation.csv`: per-model end-of-depth quantities.",
              "- `depth_relation_fits.csv`: slopes against log L.",
              "- `sources.csv`: the run directory used for each model.", ""]
    (out / "README.md").write_text("\n".join(lines))
    with open(out / "sources.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model_id", "run", "dtype", "L", "d", "n_params"])
        for m in order:
            w.writerow([m.model_id, m.run, m.dtype, m.L, m.d, m.n_params])


def main(argv: list[str] | None = None) -> int:
    from .device import require_device

    parser = argparse.ArgumentParser(description="Depth statistics (power-law fits, relation with L) and figures.")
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
    (args.out / "figures").mkdir(parents=True, exist_ok=True)
    models = []
    for mid, p in dirs.items():
        print(f"  {mid:40s} <- {p.parent.parent.name}", flush=True)
        models.append(model_curves(p, args.bootstrap, args.seed, device))
    fits = {(m.model_id, c): fit_curve(*m.curves[c], m.L) for m in models for c in FITTED}
    vals, rows = depth_relation(models, fits)
    out_fig = args.out / "figures"
    for c in ("norm", "velocity", "direction", "relstep"):
        plot_fits(models, fits, c, out_fig)
    plot_forest(models, fits, out_fig)
    plot_alpha_beta(models, fits, out_fig)
    plot_alignment(models, out_fig)
    plot_local_slope(models, out_fig)
    plot_r2(models, fits, out_fig)
    plot_depth_relation(models, vals, rows, out_fig)
    write_outputs(models, fits, vals, rows, args.out, args.bootstrap)
    print(f"Wrote {args.out / 'README.md'} and {len(list(out_fig.glob('*.png')))} figures in {out_fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
