"""Figures from saved summaries and scalar arrays (PNG + vector PDF).

Does not import or load any model and performs no aggregation: every plotted
number was computed on MPS by prenorm-analyze and read back from
``summary.csv``, ``position_summary.csv`` and ``trajectories.npz``.
"""

from __future__ import annotations

import argparse
import csv
import math
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .results import is_complete, model_dirs, read_json  # noqa: E402

# Validated reference palette (categorical slots 1-8, fixed order; sequential blue ramp).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SITE_COLOR = {"pre_attn": SERIES[0], "pre_mixer": SERIES[0], "pre_mlp": SERIES[1], "pre_final": SERIES[2]}
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "text.color": INK, "legend.frameon": False, "lines.linewidth": 2.0, "pdf.fonttype": 42,
})


def _read_csv(path: Path) -> list[dict]:
    with open(path) as fh:
        return list(csv.DictReader(fh))


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _caption(fig, text: str) -> None:
    """Caption below the axes (outside the figure box; bbox_inches='tight' keeps it)."""
    fig.text(0.01, -0.01, textwrap.fill(text, 150), fontsize=6.5, color=INK_2, ha="left", va="top")


class ModelFigures:
    def __init__(self, model_dir: Path, log_l2: bool = True):
        self.dir = model_dir
        self.fig_dir = model_dir / "figures"
        self.fig_dir.mkdir(exist_ok=True)
        self.m = read_json(model_dir / "manifest.json")
        self.sites = read_json(model_dir / "sites.json")
        self.rows = [r for r in _read_csv(model_dir / "summary.csv") if r["group"] == "all_nonpad"]
        self.pos_rows = _read_csv(model_dir / "position_summary.csv")
        with np.load(model_dir / "trajectories.npz", allow_pickle=False) as z:
            self.traj = {k: z[k] for k in z.files}
        self.log_l2 = log_l2
        a = self.m["architecture"]
        self.L = a["num_layers"]
        self.hybrid = a["hybrid"]
        self.first = "pre_mixer" if self.hybrid else "pre_attn"
        self.caption = (
            f"{self.m['model_id']} @ {self.m['model_revision']['resolved_sha'][:10]} · {a['norm_kind']} · "
            f"{self.m['model_dtype']} on MPS · {self.m['num_samples']} samples / {self.m['num_tokens']} tokens · "
            f"{self.first} = input of block ℓ's first norm, pre_mlp = input of its second norm "
            f"(after the mixer update), pre_final = input of the final norm at ℓ = L = {self.L}."
        )

    # -- helpers ------------------------------------------------------------
    def _series(self, site_type: str, key: str):
        rs = [r for r in self.rows if r["site_type"] == site_type]
        return np.array([int(r["layer"]) for r in rs]), np.array([_f(r[key]) for r in rs])

    def _depth(self, r: dict) -> float:
        # Position of a site along the residual stream: block input ℓ, pre-MLP ℓ + 0.5, final L.
        return int(r["layer"]) + (0.5 if r["site_type"] == "pre_mlp" else 0.0)

    def _finish(self, fig, name: str, note: str = "") -> None:
        _caption(fig, self.caption + (f" {note}" if note else ""))
        fig.savefig(self.fig_dir / f"{name}.png", dpi=180, bbox_inches="tight")
        fig.savefig(self.fig_dir / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    def _mark_full_attention(self, ax) -> None:
        if not self.hybrid:
            return
        for ell, bt in enumerate(self.m["architecture"]["block_types"]):
            if bt == "full_attention":
                ax.axvspan(ell - 0.25, ell + 0.75, color=GRID, alpha=0.6, lw=0, zorder=0)

    # -- figures ------------------------------------------------------------
    def norm_vs_depth(self, prefix: str, name: str, ylabel: str, log: bool) -> None:
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        self._mark_full_attention(ax)
        dropped = 0
        for st, offset in ((self.first, 0.0), ("pre_mlp", 0.5)):
            x, med = self._series(st, f"{prefix}_median")
            _, mean = self._series(st, f"{prefix}_mean_token_weighted")
            _, lo = self._series(st, f"{prefix}_p05")
            _, hi = self._series(st, f"{prefix}_p95")
            if log:
                bad = ~(lo > 0) | ~(hi > 0) | ~(med > 0) | ~(mean > 0)
                dropped += int(bad.sum())
                lo, hi, med, mean = (np.where(bad, np.nan, v) for v in (lo, hi, med, mean))
            c = SITE_COLOR[st]
            xs = x + offset
            ax.fill_between(xs, lo, hi, color=c, alpha=0.14, lw=0)
            ax.plot(xs, med, color=c, label=f"{st} median")
            ax.plot(xs, mean, color=c, ls="--", lw=1.4, label=f"{st} mean (token-weighted)")
        fin = [r for r in self.rows if r["site_type"] == "pre_final"][0]
        c = SITE_COLOR["pre_final"]
        lo, hi = _f(fin[f"{prefix}_p05"]), _f(fin[f"{prefix}_p95"])
        ax.errorbar([self.L], [_f(fin[f"{prefix}_median"])], yerr=[[_f(fin[f"{prefix}_median"]) - lo],
                    [hi - _f(fin[f"{prefix}_median"])]], fmt="o", ms=7, color=c, capsize=3,
                    mec="#fcfcfb", mew=1.5, label="pre_final median (bar: p05–p95)")
        ax.plot([self.L], [_f(fin[f"{prefix}_mean_token_weighted"])], marker="D", ms=6, color=c,
                ls="none", mec="#fcfcfb", mew=1.5, label="pre_final mean")
        ax.axvline(self.L, color=INK_2, lw=0.8, ls=":")
        ax.annotate("final norm input (ℓ = L)", (self.L, 0.0), xycoords=("data", "axes fraction"), fontsize=7,
                    color=INK_2, ha="right", va="bottom", xytext=(-4, 4), textcoords="offset points")
        if log:
            ax.set_yscale("log")
        ax.set_xlabel("block index ℓ (pre_mlp drawn at ℓ + 0.5)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} before normalization vs depth — {self.m['model_id']}")
        ax.legend(fontsize=7, ncol=2, loc="upper left")
        note = "Shaded bands: p05–p95 of the token distribution (not a confidence interval)."
        if self.hybrid:
            note += " Grey columns: full_attention blocks; others are Gated DeltaNet (linear_attention)."
        if log and dropped:
            note += f" {dropped} nonpositive/invalid summary values omitted on the log axis."
        self._finish(fig, name, note)

    def amplification(self) -> None:
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        self._mark_full_attention(ax)
        for st in (self.first, "pre_mlp"):
            rs = [r for r in self.rows if r["site_type"] == st]
            xs = [self._depth(r) for r in rs]
            ax.plot(xs, [_f(r["amp_median"]) for r in rs], color=SITE_COLOR[st], label=f"{st} median")
            ax.plot(xs, [_f(r["amp_p95"]) for r in rs], color=SITE_COLOR[st], ls="--", lw=1.4, label=f"{st} p95")
        fin = [r for r in self.rows if r["site_type"] == "pre_final"][0]
        med, p95 = _f(fin["amp_median"]), _f(fin["amp_p95"])
        ax.plot([self.L], [med], "o", ms=7, color=SITE_COLOR["pre_final"], mec="#fcfcfb", mew=1.5,
                label="pre_final median")
        ax.plot([self.L], [p95], "D", ms=6, color=SITE_COLOR["pre_final"], mec="#fcfcfb", mew=1.5,
                label="pre_final p95")
        ax.annotate(f"final/initial: median ×{med:.3g}, p95 ×{p95:.3g}", (self.L, med), fontsize=7.5,
                    color=INK, ha="right", va="bottom", xytext=(-8, 6), textcoords="offset points")
        ax.set_yscale("log")
        ax.axhline(1.0, color=INK_2, lw=0.8)
        ax.set_xlabel("residual-stream depth (block ℓ; pre_mlp at ℓ + 0.5; pre_final at L)")
        ax.set_ylabel(f"per-token ‖h‖ / ‖h at {self.first}.00‖")
        ax.set_title(f"Per-token amplification — {self.m['model_id']}")
        ax.legend(fontsize=7, ncol=2, loc="upper left")
        n_bad = int(fin["n_invalid_amp_ratio"])
        self._finish(fig, "amplification",
                     "Quantiles of per-token ratios (a ratio of medians would differ). "
                     f"Ratios with a nonfinite value or denominator ≤ {self.m['ratio_denominator_min']:g} are "
                     f"missing, not regularised ({n_bad} at pre_final).")

    def position_heatmap(self) -> None:
        keep = [s["site_id"] for s in self.sites["sites"] if s["site_type"] in (self.first, "pre_final")]
        T = max(int(r["position"]) for r in self.pos_rows) + 1
        grid = np.full((len(keep), T), np.nan)
        counts = np.zeros(T, dtype=int)
        index = {sid: i for i, sid in enumerate(keep)}
        for r in self.pos_rows:
            if r["site_id"] in index:
                v = _f(r["rms_mean"])
                grid[index[r["site_id"]], int(r["position"])] = v if int(r["n_samples_finite"]) > 0 else np.nan
            if r["site_id"] == keep[0]:
                counts[int(r["position"])] = int(r["n_samples_present"])
        fig, (ax, axc) = plt.subplots(2, 1, figsize=(8.0, 5.4), sharex=True,
                                      gridspec_kw={"height_ratios": [4, 1], "hspace": 0.08})
        positive = grid[np.isfinite(grid) & (grid > 0)]
        from matplotlib.colors import LogNorm

        norm = LogNorm(vmin=positive.min(), vmax=positive.max()) if positive.size else None
        cmap = SEQ_CMAP.copy()
        cmap.set_bad("#f0efec")
        im = ax.imshow(np.ma.masked_invalid(grid), aspect="auto", origin="lower", cmap=cmap, norm=norm,
                       interpolation="nearest", extent=(-0.5, T - 0.5, -0.5, len(keep) - 0.5))
        ax.set_yticks(range(len(keep)))
        ax.set_yticklabels([k if (i % max(1, len(keep) // 8) == 0 or k == "pre_final") else "" for i, k in enumerate(keep)],
                           fontsize=7)
        ax.grid(False)
        ax.set_ylabel(f"{self.first} sites (+ pre_final)")
        ax.set_title(f"Mean token RMS by depth and position — {self.m['model_id']}")
        cb = fig.colorbar(im, ax=[ax, axc], fraction=0.03, pad=0.01)
        cb.set_label("mean RMS (log colour scale)")
        axc.bar(np.arange(T), counts, width=1.0, color=SERIES[0], lw=0)
        axc.set_ylabel("samples", fontsize=7)
        axc.set_xlabel("token position")
        self._finish(fig, "position_heatmap",
                     "Grey cells: no sample has a token at that position. Lower panel: number of samples "
                     "contributing to each position (later positions have fewer).")

    def trajectories(self) -> None:
        site_rows = self.sites["sites"]
        depth = np.array([int(s["layer"]) + (0.5 if s["site_type"] == "pre_mlp" else 0.0) for s in site_rows])
        rms = self.traj["rms"]
        kind = self.traj["kind"]
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        self._mark_full_attention(ax)
        for j in np.nonzero(kind == "random")[0]:
            ax.plot(depth, rms[:, j], color=SERIES[0], lw=0.9, alpha=0.45)
        fl = np.nonzero(kind == "first_or_last")[0]
        for n, j in enumerate(fl):
            is_first = int(self.traj["position"][j]) == 0
            ax.plot(depth, rms[:, j], color=SERIES[1] if is_first else SERIES[2], lw=1.6,
                    label=("first token (position 0)" if is_first else "last token") if n < 2 else None)
        ax.plot([], [], color=SERIES[0], lw=0.9, alpha=0.6, label=f"{int((kind == 'random').sum())} seeded random tokens")
        ax.set_yscale("log")
        ax.set_xlabel("residual-stream depth (block ℓ; pre_mlp at ℓ + 0.5; pre_final at L)")
        ax.set_ylabel("token RMS")
        ax.set_title(f"Individual token trajectories — {self.m['model_id']}")
        ax.legend(fontsize=7, loc="upper left")
        n_ex = len(fl) // 2
        self._finish(fig, "trajectories",
                     f"Random tokens drawn with the run seed, independently of their norms; first/last tokens of the "
                     f"first {n_ex} samples highlighted.")

    def velocity(self) -> None:
        path = self.dir / "velocity_summary.csv"
        if not path.exists():
            return
        all_rows = _read_csv(path)
        rows = [r for r in all_rows if r["group"] == "all_nonpad"]
        ex_rows = [r for r in all_rows if r["group"] == "excl_position0" and r["kind"] == "block"]
        mixer_kind = "mixer_update" if self.hybrid else "attn_update"
        by = {k: [r for r in rows if r["kind"] == k] for k in ("block", mixer_kind, "mlp_update")}
        fig, (ax, axr) = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12})
        for a in (ax, axr):
            self._mark_full_attention(a)
        styles = {
            "block": (SERIES[2], "-", 2.2, "block step  x_(ℓ+1) − x_ℓ"),
            mixer_kind: (SERIES[0], "--", 1.5, ("mixer" if self.hybrid else "attention") + " update  u_ℓ − x_ℓ"),
            "mlp_update": (SERIES[1], "--", 1.5, "MLP update  x_(ℓ+1) − u_ℓ"),
        }
        for kind, (c, ls, lw, label) in styles.items():
            rs = by[kind]
            x = np.array([int(r["layer"]) for r in rs])
            ax.plot(x, [_f(r["mean_sq_velocity_per_coord"]) for r in rs], color=c, ls=ls, lw=lw, label=label)
            axr.plot(x, [_f(r["mean_relative_sq_velocity"]) for r in rs], color=c, ls=ls, lw=lw, label=label)
            if kind == "block":
                lo = np.array([_f(r["sq_velocity_per_coord_p05"]) for r in rs])
                hi = np.array([_f(r["sq_velocity_per_coord_p95"]) for r in rs])
                ok = (lo > 0) & (hi > 0)
                ax.fill_between(x[ok], lo[ok], hi[ok], color=c, alpha=0.14, lw=0, label="block step p05–p95 (tokens)")
                ax.plot(x, [_f(r["mean_sq_velocity_per_coord"]) for r in ex_rows], color=INK_2, ls=":", lw=1.6,
                        label="block step, excluding position 0")
                axr.plot(x, [_f(r["mean_relative_sq_velocity"]) for r in ex_rows], color=INK_2, ls=":", lw=1.6,
                         label="block step, excluding position 0")
        ax.set_yscale("log")
        axr.set_yscale("log")
        ax.set_ylabel("⟨‖Δx‖²⟩ / d")
        axr.set_ylabel("⟨‖Δx‖² / ‖x_start‖²⟩")
        axr.set_xlabel("block index ℓ (Δℓ = 1)")
        ax.set_title(f"Mean squared velocity of tokens along depth — {self.m['model_id']}")
        ax.legend(fontsize=7, loc="upper left")
        note = ("Finite differences of each token's residual vector between consecutive block inputs (x_L = pre_final "
                "input), split into the two residual updates; computed on MPS in float32. Top: token mean of ‖Δx‖²/d "
                "(band: p05–p95 of per-token values, not a CI). Bottom: token mean of ‖Δx‖² relative to the "
                "starting state of that step.")
        if self.hybrid:
            note += " Grey columns: full_attention blocks."
        self._finish(fig, "velocity", note)

    def direction(self) -> None:
        path = self.dir / "direction_summary.csv"
        if not path.exists():
            return
        all_rows = _read_csv(path)
        rows = [r for r in all_rows if r["group"] == "all_nonpad"]
        mixer_kind = "mixer_update" if self.hybrid else "attn_update"
        blk = [r for r in rows if r["kind"] == "block"]
        ex = [r for r in all_rows if r["group"] == "excl_position0" and r["kind"] == "block"]
        x = np.array([int(r["layer"]) for r in blk])
        with np.load(self.dir / "direction_hist.npz", allow_pickle=False) as z:
            edges, frac = z["edges"], z["fraction"]

        fig, (ax, axh) = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=True,
                                      gridspec_kw={"height_ratios": [1, 1], "hspace": 0.12})
        self._mark_full_attention(ax)
        c = SERIES[2]
        g = lambda rs, k: np.array([_f(r[k]) for r in rs])  # noqa: E731
        ax.fill_between(x, g(blk, "dir_change_p05"), g(blk, "dir_change_p95"), color=c, alpha=0.12, lw=0,
                        label="block step p05–p95 (tokens)")
        ax.fill_between(x, g(blk, "dir_change_p25"), g(blk, "dir_change_p75"), color=c, alpha=0.25, lw=0,
                        label="block step p25–p75")
        ax.plot(x, g(blk, "dir_change_median"), color=c, lw=2.2, label="block step median")
        ax.plot(x, g(blk, "dir_change_mean"), color=c, lw=1.3, ls="--", label="block step mean")
        ax.plot(x, g(ex, "dir_change_median"), color=INK_2, lw=1.5, ls=":", label="block step median, excl. position 0")
        for kind, col, name in ((mixer_kind, SERIES[0], "mixer" if self.hybrid else "attention"),
                                ("mlp_update", SERIES[1], "MLP")):
            rs = [r for r in rows if r["kind"] == kind]
            ax.plot([int(r["layer"]) for r in rs], g(rs, "dir_change_median"), color=col, lw=1.4, ls="--",
                    label=f"{name} update median")
        ax.set_yscale("log")
        ax.set_ylabel("‖x̂_(ℓ+1) − x̂_ℓ‖,  x̂ = x/‖x‖")
        ax.set_title(f"Change of token direction per layer — {self.m['model_id']}")
        ax.legend(fontsize=6.8, ncol=2, loc="upper right")

        cmap = SEQ_CMAP.copy()
        cmap.set_bad("#fcfcfb")
        lo_edge = edges[1]  # first edge is 0; the lowest bin collects [0, 1e-3)
        y_edges = np.concatenate([[lo_edge / 1.5], edges[1:]])
        data = np.ma.masked_where(frac.T <= 0, frac.T)
        mesh = axh.pcolormesh(np.arange(len(x) + 1) - 0.5, y_edges, data, cmap=cmap, shading="flat")
        axh.plot(x, g(blk, "dir_change_median"), color=INK, lw=1.2, label="median")
        axh.set_yscale("log")
        axh.set_ylim(y_edges[0], 2.0)
        axh.grid(False)
        axh.set_ylabel("‖Δx̂‖ (block step)")
        axh.set_xlabel("block index ℓ (step x_ℓ → x_(ℓ+1); last step ends at pre_final)")
        axh.legend(fontsize=7, loc="upper right")
        cb = fig.colorbar(mesh, ax=[ax, axh], fraction=0.03, pad=0.01)
        cb.set_label("fraction of tokens in bin (per layer)")
        note = ("‖x̂_(ℓ+1) − x̂_ℓ‖ = 2 sin(θ/2) for the angle θ between consecutive residual states; it ignores norm "
                "changes and lies in [0, 2] (√2 = orthogonal, 2 = reversed). Computed per token on MPS in float32. "
                "Bands are token distributions, not CIs. Bottom: per-layer distribution of the block-step change "
                "(each column sums to 1; the lowest bin collects values below 1e-3).")
        if self.hybrid:
            note += " Grey columns: full_attention blocks."
        self._finish(fig, "direction", note)

    def norm_evolution(self) -> None:
        pin, pst = self.dir / "norm_evolution_inputs.csv", self.dir / "norm_evolution_steps.csv"
        if not (pin.exists() and pst.exists()):
            return
        g = lambda rs, k: np.array([_f(r[k]) for r in rs])  # noqa: E731
        inp = _read_csv(pin)
        stp = _read_csv(pst)
        ia = [r for r in inp if r["group"] == "all_nonpad"]
        i0 = [r for r in inp if r["group"] == "position0"]
        sa = [r for r in stp if r["group"] == "all_nonpad"]
        se = [r for r in stp if r["group"] == "excl_position0"]
        xi = np.array([int(r["layer"]) for r in ia])
        xs = np.array([int(r["layer"]) for r in sa])
        with np.load(self.dir / "norm_hist.npz", allow_pickle=False) as z:
            edges, frac = z["edges"], z["fraction"]
        has_split = "radial_share" in sa[0]
        n_rows = 3 if has_split else 2
        fig, axes = plt.subplots(n_rows, 1, figsize=(7.2, 2.7 * n_rows + 0.8), sharex=True,
                                 gridspec_kw={"height_ratios": [1.3, 1, 0.8][:n_rows], "hspace": 0.12})
        ax, axg = axes[0], axes[1]

        # (a) per-layer distribution of ||x_l|| (all tokens), median, p05/p95, position-0 median
        cmap = SEQ_CMAP.copy()
        cmap.set_bad("#fcfcfb")
        mesh = ax.pcolormesh(np.arange(len(xi) + 1) - 0.5, edges, np.ma.masked_where(frac.T <= 0, frac.T),
                             cmap=cmap, shading="flat")
        ax.plot(xi, g(ia, "l2_median"), color=INK, lw=1.8, label="median, all tokens")
        ax.plot(xi, g(ia, "l2_p05"), color=INK, lw=0.9, ls="--", label="p05 / p95")
        ax.plot(xi, g(ia, "l2_p95"), color=INK, lw=0.9, ls="--")
        if i0 and int(i0[0]["n_finite"]) > 0:
            ax.plot(xi, g(i0, "l2_median"), color=SERIES[1], lw=1.8, label="median, position-0 tokens")
        ax.set_yscale("log")
        ax.grid(False)
        ax.set_ylabel("token norm ‖x_ℓ‖")
        ax.set_title(f"Evolution of token norms along depth — {self.m['model_id']}")
        ax.legend(fontsize=7, loc="upper left")
        cb = fig.colorbar(mesh, ax=list(axes), fraction=0.03, pad=0.01)
        cb.set_label("fraction of tokens in bin (panel a, per layer)")

        # (b) per-block log growth of the norm
        self._mark_full_attention(axg)
        c = SERIES[2]
        axg.fill_between(xs, g(sa, "log_growth_p05"), g(sa, "log_growth_p95"), color=c, alpha=0.12, lw=0,
                         label="p05–p95 (tokens)")
        axg.fill_between(xs, g(sa, "log_growth_p25"), g(sa, "log_growth_p75"), color=c, alpha=0.25, lw=0,
                         label="p25–p75")
        axg.plot(xs, g(sa, "log_growth_median"), color=c, lw=2.0, label="median")
        axg.plot(xs, g(se, "log_growth_median"), color=INK_2, lw=1.4, ls=":", label="median, excl. position 0")
        axg.axhline(0.0, color=INK_2, lw=0.8)
        axg.set_ylabel("log(‖x_(ℓ+1)‖ / ‖x_ℓ‖)")
        axg.legend(fontsize=7, ncol=2, loc="upper right")

        if has_split:
            axr = axes[2]
            self._mark_full_attention(axr)
            axr.fill_between(xs, g(se, "radial_fraction_p25"), g(se, "radial_fraction_p75"), color=SERIES[0],
                             alpha=0.2, lw=0, label="per-token p25–p75")
            axr.plot(xs, g(se, "radial_fraction_median"), color=SERIES[0], lw=1.8, label="per-token median")
            axr.plot(xs, g(se, "radial_share"), color=INK_2, lw=1.2, ls="--", label="ratio of sums (largest moves dominate)")
            axr.set_ylim(0, 1)
            axr.set_ylabel("radial fraction of ‖Δx‖²\n(excl. position 0)")
            axr.legend(fontsize=7, loc="upper right")
        axes[-1].set_xlabel("block index ℓ (a: block inputs x_0 … x_L, x_L = pre_final input; b, c: step x_ℓ → x_(ℓ+1))")
        note = ("(a) per-layer distribution of the token norm ‖x_ℓ‖ at each block input (each column sums to 1). "
                "Position-0 tokens are shown separately because their norms are far larger. "
                "(b) per-block log growth of each token's norm; below 0 the norm shrinks; bands are token "
                "distributions, not CIs.")
        if has_split:
            note += (" (c) exact split ‖x_(ℓ+1) − x_ℓ‖² = (‖x_(ℓ+1)‖ − ‖x_ℓ‖)² + ‖x_(ℓ+1)‖‖x_ℓ‖‖x̂_(ℓ+1) − x̂_ℓ‖²: "
                     "radial fraction (‖x_(ℓ+1)‖ − ‖x_ℓ‖)²/‖Δx‖² per token (median, IQR) and as a ratio of sums over "
                     "tokens (dashed), which a few tokens with very large jumps can dominate; the rest is rotation.")
        if self.hybrid:
            note += " Grey columns: full_attention blocks."
        self._finish(fig, "norm_evolution", note)

    def all(self) -> None:
        self.norm_vs_depth("rms", "rms_vs_depth", "token RMS ‖h‖/√d", log=False)
        self.norm_vs_depth("l2", "l2_vs_depth", "token L2 norm ‖h‖", log=self.log_l2)
        self.amplification()
        self.position_heatmap()
        self.trajectories()
        self.velocity()
        self.direction()
        self.norm_evolution()


def cross_model(run_dir: Path, mdirs: list[Path]) -> None:
    if not mdirs:
        return
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    captions, ends = [], []
    for i, mdir in enumerate(mdirs):
        m = read_json(mdir / "manifest.json")
        a = m["architecture"]
        first = a["first_site_type"]
        rows = [r for r in _read_csv(mdir / "summary.csv")
                if r["group"] == "all_nonpad" and r["site_type"] in (first, "pre_final")]
        x = [int(r["layer"]) / a["num_layers"] for r in rows]
        y = [_f(r["rms_median"]) for r in rows]
        c = SERIES[i % len(SERIES)] if i < len(SERIES) else INK_2
        ax.plot(x, y, color=c, marker="o", ms=3.5, lw=1.8, label=_legend_label(m))
        ends.append([m["model_id"].split("/")[-1], x[-1], y[-1]])
        captions.append(f"{m['model_id']}@{m['model_revision']['resolved_sha'][:8]} ({m['num_tokens']} tokens)")
    ax.set_yscale("log")
    # Direct end labels, nudged apart in log space so they never collide.
    ends.sort(key=lambda e: e[2])
    placed = []
    for name, xe, ye in ends:
        ly = math.log10(ye) if ye > 0 else -12
        if placed and ly - placed[-1] < 0.09:
            ly = placed[-1] + 0.09
        placed.append(ly)
        ax.annotate(name, (xe, ye), xytext=(xe + 0.015, 10 ** ly), fontsize=7, color=INK, va="center",
                    textcoords="data", annotation_clip=False)
    ax.set_xlabel("relative depth ℓ / L (block inputs; 1.0 = pre_final)")
    ax.set_ylabel("median token RMS ‖h‖/√d")
    ax.set_title("Median residual RMS before normalization, across models")
    ax.legend(fontsize=7, loc="upper left")
    _caption(fig, "Per-model medians over each model's own tokens (tokenizers differ; tokens are not matched). "
             "Width, training, tokenizer and architecture all differ: descriptive only. " + _exec_note(mdirs)
             + "; ".join(captions))
    fig.savefig(fig_dir / "cross_model_rms.png", dpi=180, bbox_inches="tight")
    fig.savefig(fig_dir / "cross_model_rms.pdf", bbox_inches="tight")
    plt.close(fig)


def cross_model_velocity(run_dir: Path, mdirs: list[Path], group: str = "all_nonpad") -> None:
    mdirs = [m for m in mdirs if (m / "velocity_summary.csv").exists()]
    if not mdirs:
        return
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True,
                                  gridspec_kw={"height_ratios": [1, 1], "hspace": 0.12})
    captions = []
    for i, mdir in enumerate(mdirs):
        m = read_json(mdir / "manifest.json")
        a = m["architecture"]
        rows = [r for r in _read_csv(mdir / "velocity_summary.csv") if r["kind"] == "block" and r["group"] == group]
        x = [(int(r["layer"]) + 0.5) / a["num_layers"] for r in rows]
        c = SERIES[i % len(SERIES)]
        label = _legend_label(m)
        ax.plot(x, [_f(r["mean_sq_velocity_per_coord"]) for r in rows], color=c, marker="o", ms=3, lw=1.8, label=label)
        axr.plot(x, [_f(r["mean_relative_sq_velocity"]) for r in rows], color=c, marker="o", ms=3, lw=1.8)
        captions.append(f"{m['model_id']}@{m['model_revision']['resolved_sha'][:8]}")
    for a_ in (ax, axr):
        a_.set_yscale("log")
    ax.set_ylabel("⟨‖x_(ℓ+1) − x_ℓ‖²⟩ / d")
    axr.set_ylabel("⟨‖Δx‖² / ‖x_ℓ‖²⟩")
    axr.set_xlabel("relative depth (ℓ + ½) / L of each block step")
    ax.set_title("Mean squared token velocity along depth, across models"
                 + (" (excluding position 0)" if group == "excl_position0" else ""))
    ax.legend(fontsize=7, loc="upper left")
    _caption(fig, "Block-step finite differences, token means over each model's own tokens (tokenizers differ; "
             "tokens are not matched). Width, training, tokenizer and architecture all differ: descriptive only. "
             + _exec_note(mdirs) + "; ".join(captions))
    name = "cross_model_velocity" + ("_excl_pos0" if group == "excl_position0" else "")
    fig.savefig(run_dir / "figures" / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(run_dir / "figures" / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def cross_model_direction(run_dir: Path, mdirs: list[Path]) -> None:
    mdirs = [m for m in mdirs if (m / "direction_summary.csv").exists()]
    if not mdirs:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    captions = []
    for i, mdir in enumerate(mdirs):
        m = read_json(mdir / "manifest.json")
        a = m["architecture"]
        rows = [r for r in _read_csv(mdir / "direction_summary.csv") if r["group"] == "all_nonpad" and r["kind"] == "block"]
        x = [(int(r["layer"]) + 0.5) / a["num_layers"] for r in rows]
        c = SERIES[i % len(SERIES)]
        ax.plot(x, [_f(r["dir_change_median"]) for r in rows], color=c, marker="o", ms=3, lw=1.8,
                label=_legend_label(m))
        captions.append(f"{m['model_id']}@{m['model_revision']['resolved_sha'][:8]}")
    ax.set_yscale("log")
    ax.set_xlabel("relative depth (ℓ + ½) / L of each block step")
    ax.set_ylabel("median ‖x̂_(ℓ+1) − x̂_ℓ‖")
    ax.set_title("Per-layer change of token direction, across models")
    ax.legend(fontsize=7, loc="upper right")
    _caption(fig, "Median over each model's own tokens of the change of the unit vector x/‖x‖ across one block "
             "(= 2 sin(θ/2)). Tokenizers differ (tokens not matched); width, training and architecture differ: "
             "descriptive only. " + _exec_note(mdirs) + "; ".join(captions))
    fig.savefig(run_dir / "figures" / "cross_model_direction.png", dpi=180, bbox_inches="tight")
    fig.savefig(run_dir / "figures" / "cross_model_direction.pdf", bbox_inches="tight")
    plt.close(fig)


def _exec_note(mdirs: list[Path]) -> str:
    """Execution dtype/device actually used, from the manifests (never assumed)."""
    combos = sorted({(read_json(d / "manifest.json").get("model_dtype", "float32"),
                      read_json(d / "manifest.json").get("device", "mps")) for d in mdirs})
    if len(combos) == 1:
        return f"Executed in {combos[0][0]} on {combos[0][1].upper()}; measured in float32. "
    return ("Execution dtype/device differ between models (marked in the legend when not float32 on MPS); "
            "all measurements in float32. ")


def _legend_label(m: dict) -> str:
    a = m["architecture"]
    label = f"{m['model_id']} ({a['norm_kind']}, L={a['num_layers']})"
    if m.get("model_dtype", "float32") != "float32":
        label += f" [{m['model_dtype']}]"
    if m.get("device", "mps") != "mps":
        label += f" [{m['device']}]"
    return label


def cross_model_norm_growth(run_dir: Path, mdirs: list[Path]) -> None:
    mdirs = [m for m in mdirs if (m / "norm_evolution_steps.csv").exists()]
    if not mdirs:
        return
    has_split = all("radial_share" in _read_csv(m / "norm_evolution_steps.csv")[0] for m in mdirs)
    n_rows = 2 if has_split else 1
    fig, axes = plt.subplots(n_rows, 1, figsize=(7.2, 3.4 * n_rows + 0.6), sharex=True, squeeze=False,
                             gridspec_kw={"hspace": 0.12})
    axes = axes[:, 0]
    captions = []
    for i, mdir in enumerate(mdirs):
        m = read_json(mdir / "manifest.json")
        a = m["architecture"]
        rows = _read_csv(mdir / "norm_evolution_steps.csv")
        ra = [r for r in rows if r["group"] == "all_nonpad"]
        re_ = [r for r in rows if r["group"] == "excl_position0"]
        x = [(int(r["layer"]) + 0.5) / a["num_layers"] for r in ra]
        c = SERIES[i % len(SERIES)]
        axes[0].plot(x, [_f(r["log_growth_median"]) for r in ra], color=c, marker="o", ms=3, lw=1.8,
                     label=_legend_label(m))
        if has_split:
            axes[1].plot(x, [_f(r["radial_fraction_median"]) for r in re_], color=c, marker="o", ms=3, lw=1.8)
        captions.append(f"{m['model_id']}@{m['model_revision']['resolved_sha'][:8]} ({m['model_dtype']}, {m['device']})")
    axes[0].axhline(0.0, color=INK_2, lw=0.8)
    axes[0].set_ylabel("median log(‖x_(ℓ+1)‖/‖x_ℓ‖)")
    axes[0].set_title("Per-block growth of token norms, across models")
    axes[0].legend(fontsize=7, loc="upper right")
    if has_split:
        axes[1].set_ylim(0, 1)
        axes[1].set_ylabel("median per-token radial\nfraction of ‖Δx‖² (excl. pos. 0)")
    axes[-1].set_xlabel("relative depth (ℓ + ½) / L of each block step")
    _caption(fig, "Median over each model's own tokens of the per-block log growth of the residual norm; bottom: median "
             "over tokens (position 0 excluded) of the fraction of the squared velocity due to the change of length, "
             "(‖x_(ℓ+1)‖ − ‖x_ℓ‖)² / ‖x_(ℓ+1) − x_ℓ‖²; the rest is rotation. "
             "Tokenizers differ (tokens not matched); descriptive only. " + "; ".join(captions))
    (run_dir / "figures").mkdir(exist_ok=True)
    fig.savefig(run_dir / "figures" / "cross_model_norm_growth.png", dpi=180, bbox_inches="tight")
    fig.savefig(run_dir / "figures" / "cross_model_norm_growth.pdf", bbox_inches="tight")
    plt.close(fig)


def main_compare(argv: list[str] | None = None) -> int:
    """Cross-model figures over models taken from several runs (e.g. Mac + Colab)."""
    parser = argparse.ArgumentParser(description="Cross-model figures across several analysed runs.")
    parser.add_argument("--run-dirs", nargs="+", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="Output directory (created; must not exist).")
    parser.add_argument("--models", nargs="*", default=None, help="Optional model ids to keep, in plot order.")
    args = parser.parse_args(argv)
    found: dict[str, Path] = {}
    for rd in args.run_dirs:
        for mdir in model_dirs(rd):
            if is_complete(mdir) and (mdir / "summary.csv").exists():
                mid = read_json(mdir / "manifest.json")["model_id"]
                if mid in found:
                    print(f"note: {mid} appears in several runs; using {found[mid]}")
                    continue
                found[mid] = mdir
    order = args.models or list(found)
    missing = [m for m in order if m not in found]
    if missing:
        raise SystemExit(f"Not found among complete, analysed models: {missing}")
    mdirs = [found[m] for m in order]
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "figures").mkdir()
    cross_model(args.out, mdirs)
    cross_model_velocity(args.out, mdirs)
    cross_model_velocity(args.out, mdirs, group="excl_position0")
    cross_model_direction(args.out, mdirs)
    cross_model_norm_growth(args.out, mdirs)
    lines = ["# Cross-run comparison", "", "| Model | Run | Device |", "| --- | --- | --- |"]
    for m, d in zip(order, mdirs):
        man = read_json(d / "manifest.json")
        lines.append(f"| {m} | {d.parent.parent.name} | {man.get('device')} |")
    (args.out / "sources.md").write_text("\n".join(lines) + "\n")
    print(f"figures: {args.out / 'figures'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render figures from a run's saved summaries.")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--linear-l2", action="store_true", help="Linear instead of log y-axis for the L2 plot.")
    args = parser.parse_args(argv)
    done = []
    for mdir in model_dirs(args.run_dir):
        if not is_complete(mdir) or not (mdir / "summary.csv").exists():
            print(f"skip {mdir.name}: not complete or not analysed (run prenorm-analyze first)")
            continue
        ModelFigures(mdir, log_l2=not args.linear_l2).all()
        done.append(mdir)
        print(f"figures: {mdir / 'figures'}")
    order = list(read_json(args.run_dir / "run_manifest.json").get("models", {}))
    rank = {mid: i for i, mid in enumerate(order)}
    done.sort(key=lambda d: rank.get(read_json(d / "manifest.json")["model_id"], len(rank)))
    cross_model(args.run_dir, done)
    cross_model_velocity(args.run_dir, done)
    cross_model_velocity(args.run_dir, done, group="excl_position0")
    cross_model_direction(args.run_dir, done)
    cross_model_norm_growth(args.run_dir, done)
    return 0 if done else 1


if __name__ == "__main__":
    raise SystemExit(main())
