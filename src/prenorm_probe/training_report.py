"""How the norm profile forms during training: statistics and figures (``prenorm-training-report``).

Reads the arrays saved by ``prenorm-training`` (one directory per suite) and, for every checkpoint, the same
statistics as the norm pages, all on the median norm R_t = median over tokens of ‖x_t‖, t = 0..L:

* the three-phase exponential fit of ``stat/`` (rates λ1, λ2, λ3 per block, breakpoints τ1, τ2), with 95% bootstrap
  intervals over the 64 texts;
* the random walk R_t² = α + βt of ``untrained/`` and the law dR/dt = c R^γ of ``growth/`` (γ = −1: random walk,
  0: constant increments, 1: exponential);
* the **share of growth at mid-depth** h = (log R_m − log R_2)/(log R_{L−1} − log R_2), m = middle of [2, L−1]
  (0.5 for a straight line on a log scale; above 0.5 concave, the random walk; below 0.5 convex, the trained shape);
* the exact split of the growth of the squared norm, ‖x_{t+1}‖² − ‖x_t‖² = 2‖x_t‖⟨x̂_t, a_t⟩ + 2‖x_t‖⟨x̂_t, m_t⟩
  + ‖Δx_t‖², averaged over tokens: the part along the token from attention and from the MLP, and the part a random
  walk would give;
* the median update size ‖Δx_t‖ along depth and the norms of the blocks' output matrices.

Writes ``training/`` (figures, ``training_summary.csv``). Optionally adds the untrained network of ``untrained/``
(Transformers' own initialisation, not the one used for training) for a suite that has no step-0 checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from .config import REPO_ROOT
from .growth import gamma_laws
from .stat import FORM_BY_KEY, _diverging_cmap, bootstrap_weights, fit_range, fit_selected, score_form, wmedian
from .untrained import random_walk

OUT = REPO_ROOT / "training"
INIT_X = 3e5           # where step 0 sits on the token axis (log scale has no 0)


def _share_mid(R: np.ndarray, L: int) -> float:
    m = (2 + L - 1) / 2
    lr = np.log(R)
    lm = np.interp(m, np.arange(L + 1), lr)
    return float((lm - lr[2]) / (lr[L - 1] - lr[2]))


def analyse_checkpoint(arrays: dict, meta: dict, B: int, device) -> dict:
    import torch

    r = arrays["r"].astype(np.float64)
    L = r.shape[0] - 1
    t = np.arange(L + 1)
    n_samples = int(arrays["sample_index"].max()) + 1
    w = bootstrap_weights(arrays["sample_index"], n_samples, B, 0, device)
    Rb = wmedian(torch.from_numpy(arrays["r"]).to(device), w).cpu().numpy().astype(np.float64)   # [B+1, L+1]
    R = Rb[0]
    fit = fit_selected(t, Rb, L)
    sel = fit_range(t, R[None], L)
    ly = np.log(R[sel])
    exp3 = score_form(FORM_BY_KEY["exp_3"], t[sel].astype(float), ly)
    exp1 = score_form(FORM_BY_KEY["exponential"], t[sel].astype(float), ly)
    rw = random_walk(t, R, L)
    laws = gamma_laws(t[sel].astype(float), R[sel])
    share_b = np.array([_share_mid(row, L) for row in Rb])
    out = {"L": L, "t": t, "R": R, "fit": fit, "rw": rw, "exp3": exp3, "exp1": exp1, "gamma": laws["free"]["gamma"],
           "gamma_r2": laws["free"]["r2"], "share": share_b[0],
           "share_ci": (float(np.percentile(share_b[1:], 2.5)), float(np.percentile(share_b[1:], 97.5))),
           "growth": float(R[L - 1] / R[2]), "first_gain": float(R[1] / R[0]), "R0": float(R[0])}
    if "dx2" in arrays:
        dx2 = np.clip(arrays["dx2"].astype(np.float64), 0, None)
        out["P"] = np.median(np.sqrt(dx2), 1)                                       # median ‖Δx_t‖, t = 0..L−1
        out["update_ratio"] = float(out["P"][L - 2] / out["P"][2])
    if "ar" in arrays:
        rr = r[:-1]
        parts = np.stack([(2 * rr * arrays["ar"]).mean(1), (2 * rr * arrays["mr"]).mean(1), dx2.mean(1)])  # [3, L]
        out["parts"] = parts
        total = (r[1:] ** 2 - r[:-1] ** 2).mean(1)
        out["parts_err"] = float(np.max(np.abs(parts.sum(0) - total) / np.abs(total).clip(min=1e-30)))
        for name, sl in (("mid", slice(L // 3, (2 * L) // 3)), ("late", slice((2 * L) // 3, L - 1))):
            p = parts[:, sl].sum(1)
            out[f"parts_{name}"] = p / p.sum()
        a2, m2 = arrays["a2"].astype(np.float64), arrays["m2"].astype(np.float64)
        out["A"] = np.median(np.sqrt(a2), 1)
        out["M"] = np.median(np.sqrt(m2), 1)
    if "mbar" in arrays:
        def cos(u, v):
            return (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
        xb, ab, mb = (arrays[k].astype(np.float64) for k in ("xbar", "abar", "mbar"))
        out["cos_m_x"] = cos(mb, xb[:-1])                                   # [L] block ℓ: m̄_ℓ against x̄_ℓ
        out["cos_a_x"] = cos(ab, xb[:-1])
        out["cos_m_prev"] = np.concatenate([[np.nan], cos(mb[1:], mb[:-1])])
        out["frac_m"] = np.linalg.norm(mb, axis=1) / out["M"]               # shared part of the MLP output
        out["frac_x"] = np.linalg.norm(xb, axis=1) / R                      # shared part of the residual
        half = slice(L // 2, L)
        out["late_cos_m_x"] = float(np.mean(out["cos_m_x"][half]))
        out["late_cos_a_x"] = float(np.mean(out["cos_a_x"][half]))
        out["late_cos_m_prev"] = float(np.mean(out["cos_m_prev"][half]))
    if "weights" in meta:
        out["w_attn"] = np.array(meta["weights"]["w_attn_fro"])
        out["w_mlp"] = np.array(meta["weights"]["w_mlp_fro"])
    return out


def load_suite(run_dir: Path, B: int, device) -> dict:
    suite = json.loads((run_dir / "suite.json").read_text())
    cps = []
    for js in sorted(run_dir.glob("*.json")):
        if js.name == "suite.json":
            continue
        meta = json.loads(js.read_text())
        with np.load(js.with_suffix(".npz"), allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        st = analyse_checkpoint(arrays, meta, B, device)
        st.update(revision=meta["revision"], step=meta["step"], tokens=meta["tokens"], kind="checkpoint",
                  n_params=meta["n_params"], d=meta["d"], parallel=meta["parallel_residual"])
        cps.append(st)
        print(f"  {suite['suite']} {meta['revision']}: share {st['share']:.2f}, γ {st['gamma']:+.2f}", flush=True)
    cps.sort(key=lambda c: c["step"])
    return {"suite": suite, "checkpoints": cps}


def add_untrained(S: dict, model_id: str, B: int, device) -> None:
    """The untrained network of untrained/ as a step-0 stand-in (marked as such everywhere)."""
    from .growth import load_run
    from .stat import select_model_dirs

    d = select_model_dirs(REPO_ROOT / "runs", init="random").get(model_id)
    if d is None:
        return
    r, p2 = load_run(d)
    with np.load(d / "token_norms.npz", allow_pickle=False) as z:
        sidx = z["sample_index"][z["position"] > 0]
    st = analyse_checkpoint({"r": r.astype(np.float32), "dx2": p2, "sample_index": sidx}, {}, B, device)
    st.update(revision="untrained (Transformers init)", step=0, tokens=0, kind="untrained")
    S["checkpoints"].insert(0, st)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def _P():
    from . import plot as P

    return P


def _x(c):
    return c["tokens"] if c["tokens"] > 0 else INIT_X


def _token_axis(ax, xs):
    ax.set_xscale("log")
    ax.set_xlabel("training tokens")
    init = any(x == INIT_X for x in xs)
    pos = [x for x in xs if x != INIT_X]
    lo, hi = min(pos), max(pos)
    ticks = [10 ** k for k in range(6, 14) if lo / 1.5 <= 10 ** k <= hi * 1.5]
    if len(ticks) < 2:                      # a narrow range (SmolLM): the first and last checkpoints
        ticks = [lo, hi]
    if init:
        ax.axvline(INIT_X * 3, color="#d4d3cf", lw=0.8, zorder=0)
        ticks = [INIT_X] + ticks
    ax.set_xticks(ticks)
    ax.set_xticklabels((["init"] if init else []) + [_tok(v) for v in ticks[int(init):]])
    ax.minorticks_off()


def _tok(v: float) -> str:
    for unit, s in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if v >= unit:
            return f"{v / unit:.3g}{s}"
    return f"{v:g}"


def _subset(cps: list[dict], k: int = 8) -> list[dict]:
    """At most k checkpoints for the along-depth panels: step 0 / the untrained network, then checkpoints evenly
    spaced in log tokens, always with the first and the last."""
    zero = [c for c in cps if c["tokens"] == 0]
    tr = [c for c in cps if c["tokens"] > 0]
    if len(tr) <= k - len(zero):
        return cps
    lt = np.log10([c["tokens"] for c in tr])
    targets = np.linspace(lt[0], lt[-1], k - len(zero))
    idx = sorted({int(np.argmin(np.abs(lt - x))) for x in targets})
    return zero + [tr[i] for i in idx]


def _colors(S):
    """Sequential blue by log tokens; the step-0 network in grey."""
    P = _P()
    cps = S["checkpoints"]
    lx = np.log10([_x(c) for c in cps if c["tokens"] > 0])
    lo, hi = (lx.min(), lx.max()) if len(lx) else (0, 1)
    out = []
    for c in cps:
        if c["tokens"] == 0:
            out.append("#8a8984")
        else:
            out.append(P.SEQ_CMAP(0.15 + 0.85 * (math.log10(c["tokens"]) - lo) / max(hi - lo, 1e-9)))
    return out


def _series(ax, cps, vals, color, label=None, lo=None, hi=None):
    """Checkpoints with tokens > 0 joined by a line; step 0 as a separate marker (filled: the training
    initialisation; hollow: the untrained network built by Transformers), never joined: it is not on the token axis."""
    vals = np.asarray(vals, dtype=float)
    tr = np.array([c["tokens"] > 0 for c in cps])
    xs = np.array([_x(c) for c in cps])
    if lo is not None:
        ax.fill_between(xs[tr], np.asarray(lo)[tr], np.asarray(hi)[tr], color=color, alpha=0.18, lw=0)
    ax.plot(xs[tr], vals[tr], color=color, lw=2, marker="o", ms=4, label=label)
    for k in np.flatnonzero(~tr):
        hollow = cps[k]["kind"] == "untrained"
        if lo is not None and not hollow:
            ax.errorbar([xs[k]], [vals[k]], yerr=[[vals[k] - lo[k]], [hi[k] - vals[k]]], color=color, lw=1.2)
        ax.plot([xs[k]], [vals[k]], marker="o", ms=7 if hollow else 5.5, mfc="#fcfcfb" if hollow else color,
                mec=color, mew=1.6, ls="none", zorder=5)


def plot_profiles(suites: list[dict], out: Path) -> None:
    P = _P()
    n = len(suites)
    fig, axes = P.plt.subplots(2, n, figsize=(4.3 * n + 0.6, 7.6), squeeze=False)
    for j, S in enumerate(suites):
        sub = _subset(S["checkpoints"])
        cols = _colors({"checkpoints": sub})
        ax, bx = axes[0, j], axes[1, j]
        for c, col in zip(sub, cols):
            L, R = c["L"], c["R"]
            ls = "--" if c["tokens"] == 0 else "-"
            ax.plot(c["t"], R, color=col, lw=1.4, ls=ls)
            s = np.arange(2, L)
            lr = np.log(R[s])
            bx.plot(s / L, (lr - lr[0]) / (lr[-1] - lr[0]), color=col, lw=1.4, ls=ls)
        ax.set_yscale("log")
        ax.set_title(f"{S['suite']['label']} (L = {S['checkpoints'][-1]['L']})", fontsize=10)
        ax.set_xlabel("block t")
        bx.plot([2 / L, (L - 1) / L], [0, 1], color=P.INK, lw=0.8, ls=":")
        bx.set_xlabel("relative depth t/L")
        if j == 0:
            ax.set_ylabel("median ‖x_t‖")
            bx.set_ylabel("share of the growth from block 2\n(log R_t − log R_2)/(log R_{L−1} − log R_2)")
        cps = [c for c in S["checkpoints"] if c["tokens"] > 0]
        from matplotlib.colors import LogNorm

        sm = P.plt.cm.ScalarMappable(cmap=P.SEQ_CMAP, norm=LogNorm(
            min(c["tokens"] for c in cps), max(c["tokens"] for c in cps)))
        cb = fig.colorbar(sm, ax=[ax, bx], orientation="horizontal", pad=0.08, fraction=0.03, aspect=30)
        cb.set_label("training tokens (dashed grey: step 0)", fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
        from matplotlib.ticker import NullLocator

        tv = sorted({c["tokens"] for c in cps})
        tv = [tv[i] for i in sorted({0, len(tv) // 2, len(tv) - 1})]      # first, middle and last checkpoint
        cb.ax.xaxis.set_minor_locator(NullLocator())
        cb.set_ticks(tv)
        cb.set_ticklabels([_tok(v) for v in tv])
    fig.suptitle("The median token norm along depth, at every checkpoint", fontsize=12, fontweight="bold")
    P._caption(fig, "At most 8 checkpoints per suite, evenly spaced in log tokens (all are in training_summary.csv). "
               "Top: median over tokens of ‖x_t‖ at each block input (t = 0 embedding, t = L input of the final "
               "norm), log scale. Bottom: the same curve from block 2 to L−1, rescaled so that it goes from 0 to 1; "
               "the dotted diagonal is a constant rate (one exponential). Above the diagonal: concave (fast then "
               "slow, a random walk); below: convex (slow then fast).")
    fig.savefig(out / "profiles.png", dpi=170, bbox_inches="tight")
    P.plt.close(fig)


def plot_rates(suites: list[dict], out: Path) -> None:
    P = _P()
    n = len(suites)
    fig, axes = P.plt.subplots(2, n, figsize=(4.3 * n + 0.6, 7.2), squeeze=False)
    names = [("lam1", "λ1 start"), ("lam2", "λ2 middle"), ("lam3", "λ3 end")]
    for j, S in enumerate(suites):
        cps = S["checkpoints"]
        xs = [_x(c) for c in cps]
        ax, bx = axes[0, j], axes[1, j]
        for k, (key, lab) in enumerate(names):
            v = np.array([100 * (math.exp(c["fit"]["point"][key]) - 1) for c in cps])
            lo = np.array([100 * (math.exp(c["fit"][f"{key}_ci"][0]) - 1) for c in cps])
            hi = np.array([100 * (math.exp(c["fit"][f"{key}_ci"][1]) - 1) for c in cps])
            _series(ax, cps, v, P.SERIES[k], lab, lo, hi)
        ax.axhline(0, color="#d4d3cf", lw=0.8)
        ax.set_title(S["suite"]["label"], fontsize=10)
        _token_axis(ax, xs)
        for k, key in enumerate(("tau1", "tau2")):
            L = np.array([c["L"] for c in cps])
            v = np.array([c["fit"]["point"][key] for c in cps]) / L
            lo = np.array([c["fit"][f"{key}_ci"][0] for c in cps]) / L
            hi = np.array([c["fit"][f"{key}_ci"][1] for c in cps]) / L
            _series(bx, cps, v, P.SERIES[3 + k], ["τ1/L end of start phase", "τ2/L start of end phase"][k], lo, hi)
        bx.set_ylim(0, 1)
        _token_axis(bx, xs)
        if j == 0:
            ax.set_ylabel("growth per block (%)")
            bx.set_ylabel("breakpoint / L")
            ax.legend(fontsize=7.5, frameon=False)
            bx.legend(fontsize=7.5, frameon=False)
    fig.suptitle("The three-phase fit at every checkpoint", fontsize=12, fontweight="bold")
    P._caption(fig, "Three-phase exponential fit of stat/ (blocks 2 to L−1) on the median norm of each checkpoint. Top: "
               "growth per block e^λ − 1 in each phase; bottom: the breakpoints as fractions of the depth. Bands: 95% "
               "bootstrap intervals over the 64 texts. 'init' is step 0.")
    fig.savefig(out / "rates.png", dpi=170, bbox_inches="tight")
    P.plt.close(fig)


def plot_shape(suites: list[dict], out: Path) -> None:
    P = _P()
    fig, axes = P.plt.subplots(1, 3, figsize=(14.5, 4.3))
    allx = []
    for j, S in enumerate(suites):
        cps = S["checkpoints"]
        xs = [_x(c) for c in cps]
        allx += xs
        col = P.SERIES[j]
        lab = S["suite"]["label"]
        sh = np.array([c["share"] for c in cps])
        lo = np.array([c["share_ci"][0] for c in cps])
        hi = np.array([c["share_ci"][1] for c in cps])
        _series(axes[0], cps, sh, col, lab, lo, hi)
        _series(axes[1], cps, [c["gamma"] for c in cps], col, lab)
        _series(axes[2], cps, [c["rw"]["aicc"] - c["exp3"]["aicc"] for c in cps], col, lab)
    axes[0].axhline(0.5, color=P.INK, lw=0.8, ls=":")
    axes[0].set_ylabel("share of the growth done at mid-depth")
    axes[0].set_title("(a) shape: 0.5 = one exponential", fontsize=10)
    for g, lab in ((-1, "random walk"), (0, "constant increments"), (1, "exponential")):
        axes[1].axhline(g, color="#b5b4ae", lw=0.8, ls=":")
        axes[1].text(0.99, g, lab, transform=axes[1].get_yaxis_transform(), ha="right", va="bottom", fontsize=7,
                     color=P.INK_2)
    axes[1].set_ylabel("γ in dR/dt = c R^γ")
    axes[1].set_title("(b) growth law", fontsize=10)
    axes[2].axhline(0, color=P.INK, lw=0.8, ls=":")
    axes[2].set_yscale("symlog", linthresh=10)
    axes[2].set_ylabel("AICc(random walk) − AICc(three phases)")
    axes[2].set_title("(c) evidence for three phases over a random walk", fontsize=10)
    for ax in axes:
        _token_axis(ax, allx)
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.suptitle("From a random walk to three phases", fontsize=12, fontweight="bold")
    P._caption(fig, "(a) (log R_m − log R_2)/(log R_{L−1} − log R_2) with m the middle of [2, L−1]; band: 95% bootstrap "
               "interval. (b) best exponent γ of dR/dt = c R^γ fitted on blocks 2 to L−1 (growth/). (c) above 0: the "
               "three-phase fit (6 parameters) beats a random walk R² = α + βt (2 parameters); above 10: strong "
               "evidence. 'init', not joined to the curves: filled, step 0 of the training run; hollow, an untrained "
               "network of the same architecture built by Transformers (not the initialisation used for training).")
    fig.savefig(out / "shape.png", dpi=170, bbox_inches="tight")
    P.plt.close(fig)


def plot_updates(suites: list[dict], out: Path) -> None:
    P = _P()
    S_ = [S for S in suites if any("parts" in c for c in S["checkpoints"])]
    n = len(S_)
    if not n:
        return
    fig, axes = P.plt.subplots(2, n, figsize=(4.3 * n + 0.6, 7.6), squeeze=False)
    for j, S in enumerate(S_):
        cps = [c for c in S["checkpoints"] if "parts" in c]
        sub = _subset(cps)
        ax, bx = axes[0, j], axes[1, j]
        for c, col in zip(sub, _colors({"checkpoints": sub})):
            ax.plot(np.arange(c["L"]) / c["L"], c["P"], color=col, lw=1.4, ls="--" if c["tokens"] == 0 else "-")
        ax.set_yscale("log")
        ax.set_xlabel("relative depth t/L")
        ax.set_title(S["suite"]["label"], fontsize=10)
        xs = [_x(c) for c in cps]
        labs = ["along x̂_t, attention", "along x̂_t, MLP", "‖Δx‖² (random-walk part)"]
        for k in range(3):
            _series(bx, cps, [c["parts_late"][k] for c in cps], P.SERIES[k], labs[k])
        bx.axhline(0, color="#d4d3cf", lw=0.8)
        _token_axis(bx, xs)
        if j == 0:
            ax.set_ylabel("median update size ‖x_{t+1} − x_t‖")
            bx.set_ylabel("share of the growth of ‖x‖²\nin the last third of the depth")
            bx.legend(fontsize=7.5, frameon=False)
    fig.suptitle("Where the growth comes from", fontsize=12, fontweight="bold")
    P._caption(fig, "Top: median update size per block along relative depth, coloured by training tokens (dashed: step 0; at most "
               "8 checkpoints, evenly spaced in log tokens). "
               "Bottom: ‖x_{t+1}‖² − ‖x_t‖² = 2‖x_t‖⟨x̂_t, a_t⟩ + 2‖x_t‖⟨x̂_t, m_t⟩ + ‖Δx_t‖² (exact), averaged over tokens "
               "and summed over blocks 2L/3 ≤ t < L−1; each term as a share of the total. For a random walk only the "
               "last term is non-zero on average.")
    fig.savefig(out / "updates.png", dpi=170, bbox_inches="tight")
    P.plt.close(fig)


def plot_shared(suites: list[dict], out: Path) -> None:
    P = _P()
    S_ = [S for S in suites if any("cos_m_x" in c for c in S["checkpoints"])]
    if not S_:
        return
    n = len(S_)
    fig, axes = P.plt.subplots(2, n, figsize=(4.3 * n + 0.6, 7.6), squeeze=False)
    for j, S in enumerate(S_):
        cps = [c for c in S["checkpoints"] if "cos_m_x" in c]
        sub = _subset(cps)
        ax, bx = axes[0, j], axes[1, j]
        for c, col in zip(sub, _colors({"checkpoints": sub})):
            ax.plot((np.arange(c["L"]) + 0.5) / c["L"], c["cos_m_x"], color=col, lw=1.4,
                    ls="--" if c["tokens"] == 0 else "-")
        ax.axhline(0, color="#d4d3cf", lw=0.8)
        ax.set_ylim(-0.3, 1)
        ax.set_xlabel("relative depth t/L")
        ax.set_title(S["suite"]["label"], fontsize=10)
        labs = [("late_cos_m_x", "cos(m̄_ℓ, x̄_ℓ), MLP"), ("late_cos_a_x", "cos(ā_ℓ, x̄_ℓ), attention"),
                ("late_cos_m_prev", "cos(m̄_ℓ, m̄_(ℓ−1)), MLP block to block")]
        for k, (key, lab) in enumerate(labs):
            _series(bx, cps, [c[key] for c in cps], P.SERIES[k], lab)
        bx.axhline(0, color="#d4d3cf", lw=0.8)
        bx.set_ylim(-0.3, 1)
        _token_axis(bx, [_x(c) for c in cps])
        if j == 0:
            ax.set_ylabel("cos(m̄_ℓ, x̄_ℓ): shared MLP output\nagainst the mean residual")
            bx.set_ylabel("mean over the second half of the blocks")
            bx.legend(fontsize=7.5, frameon=False)
    fig.suptitle("Do the blocks write a common component in a common direction?", fontsize=12, fontweight="bold")
    P._caption(fig, "x̄_ℓ, ā_ℓ, m̄_ℓ: means over all tokens of the block input and of the attention and MLP outputs of "
               "block ℓ (the part common to all tokens). Top: cosine of m̄_ℓ with x̄_ℓ along depth (dashed: step 0; at most 8 "
               "checkpoints, evenly spaced in log tokens). Bottom: every checkpoint: three cosines averaged over blocks L/2 ≤ ℓ < L. Near 0: each block writes its "
               "common component in its own direction (orthogonal steps); near 1: along the residual's common direction, "
               "coherently from block to block.")
    fig.savefig(out / "shared.png", dpi=170, bbox_inches="tight")
    P.plt.close(fig)


def plot_weights(suites: list[dict], out: Path) -> None:
    P = _P()
    S_ = [S for S in suites if any("w_attn" in c for c in S["checkpoints"])]
    if not S_:
        return
    n = len(S_)
    fig, axes = P.plt.subplots(2, n, figsize=(4.3 * n + 0.6, 7.2), squeeze=False)
    for j, S in enumerate(S_):
        cps = _subset([c for c in S["checkpoints"] if "w_attn" in c])
        cols = _colors({"checkpoints": cps})
        for c, col in zip(cps, cols):
            s = (np.arange(c["L"]) + 0.5) / c["L"]
            ls = "--" if c["tokens"] == 0 else "-"
            axes[0, j].plot(s, c["w_attn"], color=col, lw=1.4, ls=ls)
            axes[1, j].plot(s, c["w_mlp"], color=col, lw=1.4, ls=ls)
        axes[0, j].set_title(S["suite"]["label"], fontsize=10)
        for ax in axes[:, j]:
            ax.set_yscale("log")
            ax.set_xlabel("relative depth t/L")
        if j == 0:
            axes[0, j].set_ylabel("‖W‖_F, attention output projection")
            axes[1, j].set_ylabel("‖W‖_F, MLP output (down) projection")
    fig.suptitle("Norms of the matrices that write into the residual stream", fontsize=12, fontweight="bold")
    P._caption(fig, "Frobenius norm of each block's attention output projection (top) and MLP output projection "
               "(bottom), coloured by training tokens from light to dark (dashed grey: step 0; at most 8 checkpoints, evenly "
               "spaced in log tokens). These two matrices set "
               "the size of the update a block adds to x_t for a given normalised input.")
    fig.savefig(out / "weights.png", dpi=170, bbox_inches="tight")
    P.plt.close(fig)


# ----------------------------------------------------------------------------
# The five stages of the Pythia runs
# ----------------------------------------------------------------------------

# Stages read off the growth exponent γ of the Pythia runs (shape.png, README): first and last checkpoint of each.
PYTHIA_STAGES = [("I", 0, 4), ("II", 8, 128), ("III", 256, 3000), ("IV", 4000, 66000), ("V", 99000, 143000)]
STAGE_NOTE = ("Stages I–V: read off the growth exponent γ of the two Pythia runs (see README); band edges halfway "
              "(in log tokens) between the last checkpoint of a stage and the first of the next.")


def _pythia(suites):
    return [S for S in suites if S["suite"]["suite"].startswith("pythia")]


def _stage_edges(tps: int) -> list[tuple[str, float, float]]:
    out = []
    for k, (name, a, b) in enumerate(PYTHIA_STAGES):
        lo = INIT_X / 2 if a == 0 else math.sqrt(PYTHIA_STAGES[k - 1][2] * a) * tps
        hi = (math.sqrt(b * PYTHIA_STAGES[k + 1][1]) * tps if k + 1 < len(PYTHIA_STAGES) else b * tps * 1.4)
        out.append((name, lo, hi))
    return out


def _bands(ax, tps: int, label: bool = False):
    for k, (name, lo, hi) in enumerate(_stage_edges(tps)):
        if k % 2 == 0:
            ax.axvspan(lo, hi, color="#efeeea", lw=0, zorder=0)
        if label:                                 # inside the panel, at the top (the panel keeps headroom for it)
            ax.text(math.sqrt(lo * hi), 0.97, name, transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=10, fontweight="bold", color=_P().INK_2)


def _stage_of(step: int) -> str | None:
    for name, a, b in PYTHIA_STAGES:
        if a <= step <= b:
            return name
    return None


def plot_stages(suites: list[dict], out: Path) -> None:
    """Timeline: every statistic of the page against training tokens, with the five stages shaded."""
    P = _P()
    PS = _pythia(suites)
    if not PS:
        return
    tps = PS[0]["suite"]["tokens_per_step"]
    rows = [("gamma", "γ in dR/dt = c R^γ", "(a) growth law: −1 random walk, 1 exponential"),
            ("share", "share of the growth\nat mid-depth", "(b) shape: above 0.5 concave, below 0.5 convex"),
            ("mlp", "MLP, along x̂_t", "(c) share of the growth of ‖x‖² in the last third written along x̂_t by the MLP"),
            ("attn", "attention, along x̂_t", "(d) the same for attention"),
            ("coh", "cos(m̄_ℓ, m̄_(ℓ−1))", "(e) block-to-block coherence of the common MLP output (second half of the blocks)")]
    fig, axes = P.plt.subplots(len(rows), 1, figsize=(10.5, 12.5), sharex=True)
    get = {"gamma": lambda c: c["gamma"], "share": lambda c: c["share"], "mlp": lambda c: c.get("parts_late", [np.nan] * 3)[1],
           "attn": lambda c: c.get("parts_late", [np.nan] * 3)[0], "coh": lambda c: c.get("late_cos_m_prev", np.nan)}
    for ax, (key, ylab, title) in zip(axes, rows):
        _bands(ax, tps, label=(ax is axes[0]))
        for j, S in enumerate(PS):
            cps = S["checkpoints"]
            _series(ax, cps, [get[key](c) for c in cps], P.SERIES[j], S["suite"]["label"])
        ax.set_ylabel(ylab, fontsize=8.5)
        ax.set_title(title, fontsize=9, loc="left")
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(lo, hi + 0.22 * (hi - lo))      # headroom for the stage numerals
    axes[0].axhline(-1, color="#b5b4ae", lw=0.8, ls=":")
    axes[0].axhline(1, color="#b5b4ae", lw=0.8, ls=":")
    axes[1].axhline(0.5, color="#b5b4ae", lw=0.8, ls=":")
    for ax in axes[2:]:
        ax.axhline(0, color="#b5b4ae", lw=0.8, ls=":")
    axes[2].set_ylim(-0.2, 1.0)
    axes[3].set_ylim(-0.2, 1.0)
    _token_axis(axes[-1], [_x(c) for S in PS for c in S["checkpoints"]])
    axes[0].legend(fontsize=8, frameon=False, loc="center left")
    fig.suptitle("Five stages of the Pythia runs: every statistic on one token axis", fontsize=12, fontweight="bold")
    for ax in axes[:-1]:                             # the init separator on every panel, not only the last
        ax.axvline(INIT_X * 3, color="#d4d3cf", lw=0.8, zorder=0)
    fig.subplots_adjust(hspace=0.36, top=0.95, bottom=0.05)
    P._caption(fig, STAGE_NOTE + " (c, d) Shares of the exact split of ‖x_(t+1)‖² − ‖x_t‖² summed over blocks "
               "2L/3 ≤ t < L−1; (c) for Pythia 160M leaves the axis in stage V (−0.63, −2.80: the MLPs shrink the norm). "
               "(e) cosine between the means over tokens of consecutive MLP outputs.")
    fig.savefig(out / "stages.png", dpi=170, bbox_inches="tight")
    P.plt.close(fig)


def plot_maps(suites: list[dict], out: Path) -> None:
    """Depth × training maps: where along depth the norm grows fastest, and where the common components align."""
    P = _P()
    from matplotlib.colors import TwoSlopeNorm

    PS = [S for S in _pythia(suites) if all("cos_m_x" in c for c in S["checkpoints"])]
    if not PS:
        return
    cmap = _diverging_cmap()
    fig, axes = P.plt.subplots(3, len(PS), figsize=(6.2 * len(PS), 11.5), squeeze=False)
    for j, S in enumerate(PS):
        cps = S["checkpoints"]
        L = cps[0]["L"]
        n = len(cps)
        # (1) local growth per block relative to the mean over blocks 2..L−1
        g = np.array([c["R"][1:] / c["R"][:-1] - 1 for c in cps]).T                  # [L, n], block t: t -> t+1
        rel = g / np.mean(g[2:L - 1], axis=0, keepdims=True)
        maps = [(rel[1:], "growth per block / its mean over blocks 2..L−1", TwoSlopeNorm(vcenter=1.0, vmin=0.0, vmax=3.0), 1),
                (np.array([c["cos_m_x"] for c in cps]).T, "cos(m̄_ℓ, x̄_ℓ): common MLP output vs common residual",
                 TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=1.0), 0),
                (np.array([c["cos_a_x"] for c in cps]).T, "cos(ā_ℓ, x̄_ℓ): common attention output vs common residual",
                 TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=1.0), 0)]
        for i, (M, lab, norm, t0) in enumerate(maps):
            ax = axes[i, j]
            im = ax.imshow(M, aspect="auto", origin="lower", cmap=cmap, norm=norm, interpolation="nearest",
                           extent=(-0.5, n - 0.5, t0 - 0.5, t0 + M.shape[0] - 0.5))
            # stage boundaries between consecutive checkpoints of different stages
            st = [_stage_of(c["step"]) for c in cps]
            for k in range(1, n):
                if st[k] != st[k - 1]:
                    ax.axvline(k - 0.5, color=P.INK, lw=0.9)
            if i == 0:
                bounds = [-0.5] + [k - 0.5 for k in range(1, n) if st[k] != st[k - 1]] + [n - 0.5]
                names = [st[0]] + [st[k] for k in range(1, n) if st[k] != st[k - 1]]
                for a, b, nm in zip(bounds, bounds[1:], names):
                    ax.text((a + b) / 2, 1.01, nm, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                            fontsize=9, fontweight="bold", color=P.INK_2)
                ax.set_title(f"{S['suite']['label']} (L = {L})", fontsize=10, pad=16)
            ticks = [k for k, c in enumerate(cps) if c["step"] in (0, 8, 128, 1000, 8000, 66000, 143000)]
            ax.set_xticks(ticks)
            ax.set_xticklabels(["init" if cps[k]["tokens"] == 0 else _tok(cps[k]["tokens"]) for k in ticks], fontsize=7.5)
            ax.set_ylabel("block" if j == 0 else "")
            ax.grid(False)
            cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
            cb.ax.tick_params(labelsize=7)
            if j == len(PS) - 1:
                cb.set_label(lab, fontsize=7.5)
        axes[-1, j].set_xlabel("checkpoint (training tokens; evenly spaced, one column each)")
    fig.suptitle("Along depth and through training", fontsize=12, fontweight="bold")
    P._caption(fig, "One column per checkpoint, one row per block. Top: growth of the median norm in block t, "
               "R_(t+1)/R_t − 1, divided by its mean over blocks 2..L−1 (red: faster than average for that checkpoint, "
               "blue: slower; block 0, the embedding jump, is left out). Middle and bottom: cosine of the mean over "
               "tokens of the MLP (attention) output of block ℓ with the mean block input (red: along the common "
               "direction, blue: against it). Black lines: stage boundaries. The colour scale of the top row is clipped "
               "at 0: in Pythia 410M the median norm decreases slightly in block 11 from step 1000 to 12000 and from "
               "48000 on, in block 5 from 48000 on, and at step 143000 also in blocks 14, 22 and 23 (at most 5% per block). " + STAGE_NOTE)
    fig.subplots_adjust(top=0.93, bottom=0.06)
    fig.savefig(out / "maps.png", dpi=170, bbox_inches="tight")
    P.plt.close(fig)


def plot_stage_shapes(suites: list[dict], out: Path) -> None:
    """One panel per stage: the rescaled profile of every checkpoint in it."""
    P = _P()
    PS = _pythia(suites)
    if not PS:
        return
    fig, axes = P.plt.subplots(1, len(PYTHIA_STAGES), figsize=(16, 4.0), sharey=True)
    for ax, (name, a, b) in zip(axes, PYTHIA_STAGES):
        for j, S in enumerate(PS):
            cps = [c for c in S["checkpoints"] if a <= c["step"] <= b]
            for k, c in enumerate(cps):
                L, R = c["L"], c["R"]
                s = np.arange(2, L)
                lr = np.log(R[s])
                ax.plot(s / L, (lr - lr[0]) / (lr[-1] - lr[0]), color=P.SERIES[j], lw=1.1, alpha=0.75,
                        label=S["suite"]["label"] if k == 0 else None)
        ax.plot([0.1, 0.95], [0, 1], color=P.INK, lw=0.8, ls=":")
        tok = lambda st: "init" if st == 0 else _tok(st * PS[0]["suite"]["tokens_per_step"])   # noqa: E731
        ax.set_title(f"stage {name}: steps {a}–{b}\n({tok(a)} – {tok(b)} tokens)", fontsize=9)
        ax.set_xlabel("relative depth t/L")
    axes[0].set_ylabel("share of the growth from block 2\n(log R_t − log R_2)/(log R_{L−1} − log R_2)")
    axes[0].legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.suptitle("The shape of the norm profile in each stage", fontsize=12, fontweight="bold", y=1.04)
    P._caption(fig, "Every checkpoint of each stage, both Pythia sizes. Each curve goes from 0 at block 2 to 1 at block "
                    "L−1. Dotted diagonal: a constant rate (one exponential); above: concave (a random walk); below: "
                    "convex (slow, then fast, as in stat/). " + STAGE_NOTE)
    fig.savefig(out / "stage_shapes.png", dpi=170, bbox_inches="tight")
    P.plt.close(fig)


# ----------------------------------------------------------------------------
# Table
# ----------------------------------------------------------------------------

def write_summary(suites: list[dict], out: Path) -> None:
    keys = ["suite", "revision", "kind", "step", "tokens", "L", "R0", "first_gain", "growth", "share", "share_lo",
            "share_hi", "gamma", "lam1_pct", "lam2_pct", "lam3_pct", "lam1_lo", "lam1_hi", "lam2_lo", "lam2_hi",
            "lam3_lo", "lam3_hi", "tau1", "tau2", "r2_exp3", "r2_rw", "daicc_rw_minus_exp3", "daicc_exp1_minus_exp3",
            "update_ratio", "late_attn", "late_mlp", "late_orth", "mid_attn", "mid_mlp", "mid_orth", "late_cos_m_x",
            "late_cos_a_x", "late_cos_m_prev"]
    pct = lambda lam: 100 * (math.exp(lam) - 1)                                           # noqa: E731
    with open(out / "training_summary.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(keys)
        for S in suites:
            for c in S["checkpoints"]:
                f, p = c["fit"], c["fit"]["point"]
                row = {"suite": S["suite"]["suite"], "revision": c["revision"], "kind": c["kind"], "step": c["step"],
                       "tokens": c["tokens"], "L": c["L"], "R0": c["R0"], "first_gain": c["first_gain"],
                       "growth": c["growth"], "share": c["share"], "share_lo": c["share_ci"][0],
                       "share_hi": c["share_ci"][1], "gamma": c["gamma"], "tau1": p["tau1"], "tau2": p["tau2"],
                       "r2_exp3": c["exp3"]["r2"], "r2_rw": c["rw"]["r2"],
                       "daicc_rw_minus_exp3": c["rw"]["aicc"] - c["exp3"]["aicc"],
                       "daicc_exp1_minus_exp3": c["exp1"]["aicc"] - c["exp3"]["aicc"],
                       "update_ratio": c.get("update_ratio"), "late_cos_m_x": c.get("late_cos_m_x"),
                       "late_cos_a_x": c.get("late_cos_a_x"), "late_cos_m_prev": c.get("late_cos_m_prev")}
                for k in ("lam1", "lam2", "lam3"):
                    row[f"{k}_pct"] = pct(p[k])
                    row[f"{k}_lo"], row[f"{k}_hi"] = pct(f[f"{k}_ci"][0]), pct(f[f"{k}_ci"][1])
                for ph in ("late", "mid"):
                    if f"parts_{ph}" in c:
                        row[f"{ph}_attn"], row[f"{ph}_mlp"], row[f"{ph}_orth"] = c[f"parts_{ph}"]
                wr.writerow([("" if row.get(k) is None else (f"{row[k]:.6g}" if isinstance(row[k], float) else row[k]))
                             for k in keys])


UNTRAINED_FOR = {"smollm2-135m": "HuggingFaceTB/SmolLM2-135M", "smollm2-360m": "HuggingFaceTB/SmolLM2-360M",
                 "smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-dirs", nargs="+", required=True, help="runs/<stamp>_training_<suite> directories")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--device", default="mps", choices=["mps", "cuda", "cpu"])
    args = ap.parse_args(argv)

    import torch

    from .device import require_device

    device = torch.device("cpu") if args.device == "cpu" else require_device(args.device)
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    suites = []
    for d in args.run_dirs:
        S = load_suite(Path(d), args.bootstrap, device)
        key = S["suite"]["suite"]
        if key in UNTRAINED_FOR and not any(c["step"] == 0 for c in S["checkpoints"]):
            add_untrained(S, UNTRAINED_FOR[key], args.bootstrap, device)
        suites.append(S)
    fig = out / "figures"
    plot_profiles(suites, fig)
    plot_rates(suites, fig)
    plot_shape(suites, fig)
    plot_updates(suites, fig)
    plot_weights(suites, fig)
    plot_shared(suites, fig)
    plot_stages(suites, fig)
    plot_maps(suites, fig)
    plot_stage_shapes(suites, fig)
    write_summary(suites, out)
    print(f"wrote {out}", flush=True)
    return 0
