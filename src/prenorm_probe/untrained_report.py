"""Figures and plain-language page for ``prenorm-untrained`` (``untrained/``)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .collapse_report import _P, _fam_color, _legend, _panels, _plain_log, _save
from .spread_report import _rng
from .stat import PANELS

KINDS = ("trained", "untrained")
LS = {"trained": "-", "untrained": "--"}


def _label(m):
    return f"{m['family']} {m['size']}"


def _norm(m, k):
    return m[k]["curves"]["norm"][1]


def growth(m, k):
    """Median norm at block input L−1 over block input 2 (the fit range of stat/)."""
    n = _norm(m, k)
    return float(n[m["L"] - 1] / n[2])


def mean_cos(m, k):
    c = m[k]["contrib"]["cos_both"]
    return float(np.mean(c[1:m["L"] - 1]))


def conc(m, k):
    """Var/E² of the norms without huge tokens, in units of 1/(2d), median over the middle layers."""
    s = m[k]["spread"]
    return float(np.median(s["rel_var_bulk"][1:m["L"]]) * 2 * s["width"])


def rel_slope(m, k):
    """Slope of log ‖a_l + m_l‖/‖h_l‖ against log l over blocks 2..L−2 (a random walk gives −1/2)."""
    r = m[k]["contrib"]["rel_both"]
    l = np.arange(2, m["L"] - 1)
    return float(np.polyfit(np.log(l), np.log(r[l]), 1)[0])


def _style_handles(P):
    from matplotlib.lines import Line2D

    return [Line2D([], [], color=P.INK_2, lw=1.6, ls="-", label="trained"),
            Line2D([], [], color=P.INK_2, lw=1.6, ls="--", label="untrained (random init)")]


def fig_norms(models, out):
    P = _P()
    fig, axes = _panels(P, "The median token norm through depth: trained checkpoints (solid) and untrained networks of the "
                           "same architecture (dashed)")
    from matplotlib.lines import Line2D

    for ax, panel in zip(axes, PANELS):
        ms = [m for m in models if m["family"] in panel]
        if not ms:
            ax.set_visible(False)
            continue
        handles = []
        for i, m in enumerate(ms):
            col = P.SERIES[i % len(P.SERIES)]
            for k in KINDS:
                t = m[k]["curves"]["norm"][0]
                ax.plot(t / m["L"], _norm(m, k), color=col, lw=1.6, ls=LS[k])
            handles.append(Line2D([], [], color=col, lw=1.6, label=_label(m)))
        _plain_log(ax)
        ax.set_title(" / ".join(panel), fontsize=10)
        ax.set_xlabel("relative depth t/L")
        ax.set_ylabel("median ‖x_t‖ (log scale)", fontsize=8.5)
        _legend(ax, handles=handles + _style_handles(P), loc="upper left", fontsize=7)
    _save(P, fig, out, "norm_curves",
          "Median norm over tokens (position 0 excluded) at every block input, on the 64 WikiText texts. Solid: the "
          "trained checkpoint. Dashed: the same architecture with random weights (Transformers' default "
          "initialisation for that class, seed 0), measured the same way. Same colour = same architecture.")


def fig_growth(models, out):
    P = _P()
    fc = _fam_color(P)
    fig, axes = P.plt.subplots(1, 3, figsize=(16, 5), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    fig.suptitle("Random walk or exponential phases? The shape of the norm growth", fontsize=12.5,
                 fontweight="bold", y=1.0)
    fig.subplots_adjust(wspace=0.35, top=0.84)
    for ax, k in zip(axes[:2], ("untrained", "trained")):
        for m in models:
            t, n = m[k]["curves"]["norm"]
            sel = (t >= 2) & (t <= m["L"] - 1)
            x = (t[sel] - 2) / (m["L"] - 3)
            y2 = n[sel] ** 2
            ax.plot(x, (y2 - y2[0]) / (y2[-1] - y2[0]), color=fc[m["family"]], lw=1.2)
        ax.plot([0, 1], [0, 1], color=P.INK, ls=":", lw=1)
        ax.set_xlabel("depth from block 2 to block L−1 (rescaled)")
        ax.set_ylabel("‖x_t‖², rescaled between its two ends")
        ax.set_title(f"({'a' if k == 'untrained' else 'b'}) {k}: ‖x_t‖² against t", fontsize=10)
    from matplotlib.lines import Line2D

    _legend(axes[0], handles=[Line2D([], [], color=c, lw=1.4, label=f) for f, c in fc.items()
                              if any(m["family"] == f for m in models)]
            + [Line2D([], [], color=P.INK, ls=":", label="random walk: ‖x_t‖² linear in t")], loc="upper left",
            fontsize=7.5)
    ax = axes[2]
    n = len(models)
    for row, m in enumerate(models):
        y = n - 1 - row
        for k, mk in (("trained", "o"), ("untrained", "D")):
            d = m[k]["walk"]["aicc"] - m[k]["exp3"]["aicc"]
            ax.scatter(d, y, marker=mk, s=34, color=fc[m["family"]] if k == "trained" else "white",
                       edgecolor=fc[m["family"]], lw=1.2, zorder=3)
    ax.axvline(0, color=P.INK, lw=0.8)
    ax.set_xscale("symlog", linthresh=10)
    d_all = [m[k]["walk"]["aicc"] - m[k]["exp3"]["aicc"] for m in models for k in KINDS]
    ax.set_xlim(-2.5 * max(10, -min(d_all)), 2.5 * max(d_all))
    ax.set_yticks(range(n))
    ax.set_yticklabels([_label(m) for m in models][::-1], fontsize=8)
    ax.set_xlabel("AICc(random walk) − AICc(three phases)\n< 0: random walk better, > 0: three phases better")
    ax.set_title("(c) which description wins, model by model", fontsize=10)
    _legend(ax, handles=[Line2D([], [], marker="o", ls="", color=P.INK_2, label="trained"),
                         Line2D([], [], marker="D", ls="", mfc="white", mec=P.INK_2, label="untrained")],
            loc="upper left", fontsize=7.5)
    _save(P, fig, out, "growth_law",
          "(a, b) ‖x_t‖² of the median token, rescaled to go from 0 at block 2 to 1 at block L−1, against the depth "
          "rescaled the same way. A random walk (each block adds a fixed-size update orthogonal to the residual) "
          "gives the dotted diagonal; exponential growth bends below it. (c) AICc of the random walk ‖x_t‖² = α + βt "
          "(2 parameters) minus AICc of the three exponential phases of stat/ (6 parameters), both on log ‖x_t‖ over "
          "blocks 2 to L−1; symmetric log scale.")


def fig_updates(models, out):
    P = _P()
    fc = _fam_color(P)
    fig, (a, b) = P.plt.subplots(1, 2, figsize=(15, 5.2))
    fig.suptitle("What each block adds: its direction and its size, trained (solid) and untrained (dashed)",
                 fontsize=12.5, fontweight="bold", y=1.0)
    fig.subplots_adjust(wspace=0.25, top=0.8)
    for m in models:
        for k in KINDS:
            c = m[k]["contrib"]
            depth = np.arange(m["L"]) / m["L"]
            a.plot(depth[1:], c["cos_both"][1:], color=fc[m["family"]], lw=1.1, ls=LS[k], alpha=0.9)
            b.plot(depth[1:], c["rel_both"][1:], color=fc[m["family"]], lw=1.1, ls=LS[k], alpha=0.9)
    a.axhline(0, color=P.INK, lw=0.8)
    a.set_xlabel("relative depth l/L")
    a.set_ylabel("cos(a_l + m_l, h_l), mean over tokens")
    a.set_title("(a) cosine between the block's update and the residual", fontsize=10)
    b.set_yscale("log")
    b.set_xlabel("relative depth l/L")
    b.set_ylabel("‖a_l + m_l‖ / ‖h_l‖, mean over tokens (log)")
    b.set_title("(b) size of the update relative to the residual", fontsize=10)
    from matplotlib.lines import Line2D

    fig.legend(handles=[Line2D([], [], color=c, lw=1.4, label=f) for f, c in fc.items()
                        if any(m["family"] == f for m in models)] + _style_handles(P), loc="upper center", ncol=7,
               bbox_to_anchor=(0.5, 0.95), fontsize=8, frameon=False)
    _save(P, fig, out, "updates",
          "The quantities of contributions/ (Figure 2 of Csordás et al., 2025) for the whole block, from block 1 on: "
          "a_l + m_l is what block l adds to its input h_l. One line per architecture, coloured by family.")


def fig_stat(models, out):
    P = _P()
    fc = _fam_color(P)
    keys = [("velocity", "squared update ‖Δx‖²/d (mean)", True), ("direction", "direction change ‖Δx̂‖ (median)", True),
            ("relstep", "relative step ‖Δx‖/‖x‖ (median)", True), ("alignment", "alignment cos(x, Δx) (median)", False)]
    fig, axes = P.plt.subplots(1, 4, figsize=(18, 4.6))
    fig.suptitle("The other per-block curves of stat/: trained (solid) and untrained (dashed)", fontsize=12.5,
                 fontweight="bold", y=1.0)
    fig.subplots_adjust(wspace=0.32, top=0.76)
    for ax, (key, title, log) in zip(axes, keys):
        for m in models:
            for k in KINDS:
                t, v = m[k]["curves"][key]
                ax.plot(t[1:] / m["L"], v[1:], color=fc[m["family"]], lw=1.0, ls=LS[k], alpha=0.9)
        if log:
            ax.set_yscale("log")
        else:
            ax.axhline(0, color=P.INK, lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("relative depth t/L")
    from matplotlib.lines import Line2D

    fig.legend(handles=[Line2D([], [], color=c, lw=1.4, label=f) for f, c in fc.items()
                        if any(m["family"] == f for m in models)] + _style_handles(P), loc="upper center", ncol=7,
               bbox_to_anchor=(0.5, 0.95), fontsize=8, frameon=False)
    _save(P, fig, out, "stat_curves",
          "Per-block curves of stat/ for the step from block input t−1 to t (block 1 on), medians or means over tokens "
          "(position 0 excluded). Δx = x_t − x_{t−1}; x̂ = x/‖x‖; d = width.")


def fig_summary(models, out):
    P = _P()
    fc = _fam_color(P)
    cols = [("growth", "norm growth, block 2 → L−1 (×, log)", growth, True),
            ("cos", "mean cos(update, residual)", mean_cos, False),
            ("conc", "Var/E² across tokens, in units of 1/(2d)", conc, True),
            ("huge", "first token: largest norm / median", lambda m, k: m[k]["huge"]["first_peak"], True),
            ("prompt", "prompt effect (× chance)", lambda m, k: m[k]["prompts"]["effect"], False)]
    n = len(models)
    fig, axes = P.plt.subplots(1, len(cols), figsize=(19, 0.38 * n + 1.8), sharey=True)
    fig.suptitle("Trained (filled) against untrained (open), model by model", fontsize=12.5, fontweight="bold",
                 y=0.995)
    fig.subplots_adjust(wspace=0.12, top=1 - 0.75 / (0.38 * n + 1.8))
    for ax, (_, title, fn, log) in zip(axes, cols):
        for row, m in enumerate(models):
            y = n - 1 - row
            vt, vu = fn(m, "trained"), fn(m, "untrained")
            ax.plot([vt, vu], [y, y], color=P.GRID, lw=1.5, zorder=1)
            ax.scatter(vt, y, s=36, color=fc[m["family"]], zorder=3)
            ax.scatter(vu, y, s=36, facecolor="white", edgecolor=fc[m["family"]], lw=1.3, zorder=3)
        if log:
            ax.set_xscale("log")
        ax.set_title(title, fontsize=9.5)
        ax.set_yticks(range(n))
        ax.set_yticklabels([_label(m) for m in models][::-1], fontsize=8)
    axes[1].axvline(0, color=P.INK, lw=0.8)
    axes[2].axvline(1, color=P.INK, lw=0.8, ls=":")
    axes[3].axvline(10, color=P.INK, lw=0.8, ls=":")
    axes[4].axvline(1, color=P.INK, lw=0.8, ls=":")
    _save(P, fig, out, "summary",
          "One row per architecture; filled: trained, open: untrained. Growth: median norm at block input L−1 over block "
          "input 2. Cosine: mean over blocks 1 to L−2 of cos(a_l + m_l, h_l). Concentration: Var/E² of the norms without "
          "the huge tokens, median over the middle layers, divided by 1/(2d), its value for random Gaussian vectors "
          "(dotted: 1). First token: its largest ratio to the median over the middle layers (dotted: the huge "
          "threshold 10). Prompt effect: variance of the per-prompt median-norm curves over its value for shuffled "
          "prompts, median over the middle layers (dotted: chance).")


def write_csv(models, out):
    with open(out / "untrained_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        keys = ["growth_2_to_Lm1", "lam1", "lam2", "lam3", "tau1", "tau2", "exp3_r2", "exp3_aicc", "walk_r2",
                "walk_aicc", "mean_cos_update_residual", "rel_update_slope_vs_log_l", "var_over_e2_times_2d",
                "first_token_peak", "persistent_huge", "transient_huge", "prompt_effect", "prompt_sig_share"]
        w.writerow(["model_id", "family", "size", "L", "weights"] + keys)
        for m in models:
            for k in KINDS:
                r = m[k]
                h = r["huge"]["counts"]
                w.writerow([m["model_id"], m["family"], m["size"], m["L"], k, f"{growth(m, k):.4f}",
                            *(f"{r['exp3'][p]:.4f}" for p in ("lam1", "lam2", "lam3")), r["exp3"]["tau1"],
                            r["exp3"]["tau2"], f"{r['exp3']['r2']:.5f}", f"{r['exp3']['aicc']:.2f}",
                            f"{r['walk']['r2']:.5f}", f"{r['walk']['aicc']:.2f}", f"{mean_cos(m, k):.4f}",
                            f"{rel_slope(m, k):.3f}", f"{conc(m, k):.3f}", f"{r['huge']['first_peak']:.2f}",
                            h[0] + h[1], h[2] + h[3], f"{r['prompts']['effect']:.3f}",
                            f"{r['prompts']['sig_share']:.3f}"])


def write_readme(models, out):
    n = len(models)
    g = {k: [growth(m, k) for m in models] for k in KINDS}
    walk_wins = {k: [m for m in models if m[k]["walk"]["aicc"] < m[k]["exp3"]["aicc"]] for k in KINDS}
    walk_r2 = {k: [m[k]["walk"]["r2"] for m in models] for k in KINDS}
    exp_r2 = {k: [m[k]["exp3"]["r2"] for m in models] for k in KINDS}
    cos = {k: [mean_cos(m, k) for m in models] for k in KINDS}
    cos_max_u = max(float(np.max(np.abs(m["untrained"]["contrib"]["cos_both"][1:m["L"] - 1]))) for m in models)
    slope = {k: [rel_slope(m, k) for m in models] for k in KINDS}
    cc = {k: [conc(m, k) for m in models] for k in KINDS}
    peak = {k: [m[k]["huge"]["first_peak"] for m in models] for k in KINDS}
    huge_u = sum(sum(m["untrained"]["huge"]["counts"]) for m in models)
    huge_t = sum(1 for m in models if sum(m["trained"]["huge"]["counts"]))
    eff = {k: [m[k]["prompts"]["effect"] for m in models] for k in KINDS}
    slow_mid = {k: sum(m[k]["exp3"]["lam2"] < min(m[k]["exp3"]["lam1"], m[k]["exp3"]["lam3"]) for m in models)
                for k in KINDS}
    decel = sum(m["untrained"]["exp3"]["lam1"] > m["untrained"]["exp3"]["lam2"] > m["untrained"]["exp3"]["lam3"]
                for m in models)
    d_aicc = {k: [m[k]["walk"]["aicc"] - m[k]["exp3"]["aicc"] for m in models] for k in KINDS}
    walk_good = sum(r >= 0.98 for r in walk_r2["untrained"])
    fast_end = sum(m["trained"]["exp3"]["lam3"] > m["trained"]["exp3"]["lam2"] for m in models)
    mid_larger = [m for m in models if _norm(m, "untrained")[m["L"] // 2] > _norm(m, "trained")[m["L"] // 2]]
    hybrid = [m for m in models if m["family"] == "Qwen3.5"]
    softmax = [m for m in models if m["family"] != "Qwen3.5"]
    eff_soft = [m["untrained"]["prompts"]["effect"] for m in softmax]
    eff_hyb = [m["untrained"]["prompts"]["effect"] for m in hybrid]
    sig_hyb = [100 * m["untrained"]["prompts"]["sig_share"] for m in hybrid]
    sig_soft = [100 * m["untrained"]["prompts"]["sig_share"] for m in softmax]
    larger_eff = [m for m in softmax if m["untrained"]["prompts"]["effect"] > m["trained"]["prompts"]["effect"]]

    def names(ms):
        return ", ".join(_label(m) for m in ms) if ms else "none"

    lines = [
        "# Trained against untrained: which norm patterns come from training?",
        "",
        "Every page on norms in this repository measures trained checkpoints. Some of their patterns could come from "
        "the architecture alone (residual connections, normalisation, depth) rather than from training. To separate "
        f"the two, the {n} architectures with at most 2B parameters were also built **with random weights** and "
        "measured exactly the same way.",
        "",
        "**The untrained networks.** Same configuration and tokenizer as each checkpoint; the weights are drawn by "
        "Transformers' own initialisation for that class (`_init_weights`: normal with standard deviation "
        "`config.initializer_range`, 0.02 for most of these models; GPT-2 also scales its output projections by "
        "1/√(2L)); seed 0. Same 64 WikiText texts, float32 on MPS, all three sites (`configs/untrained.yaml`).",
        "",
        "**What to expect at initialisation.** In a pre-norm block, x_{t+1} = x_t + f(Norm(x_t)): the input of f is "
        "normalised, so the size of the update does not depend on ‖x_t‖, and with random weights its direction is "
        "unrelated to x_t (cosine ≈ 0). Then ‖x_{t+1}‖² ≈ ‖x_t‖² + ‖f‖², so ‖x_t‖² grows linearly in t: a **random "
        "walk**, ‖x_t‖ ∝ √t, with relative updates shrinking like 1/√t.",
        "",
        "> ### Main findings",
        ">",
        f"> 1. **Untrained networks grow like a random walk; trained ones in exponential phases.** At initialisation "
        f"‖x_t‖² is close to linear in t: the random walk ‖x_t‖² = α + βt has R² = "
        f"{_rng(walk_r2['untrained'], '{:.3f}')} (≥ 0.98 in {walk_good} of {n}), and with 2 parameters against 6 it "
        f"beats the three phases of stat/ on AICc in {len(walk_wins['untrained'])} of {n} (difference "
        f"{_rng(d_aicc['untrained'], '{:+.0f}')}). After training it fails: R² {_rng(walk_r2['trained'], '{:+.2f}')}, "
        f"and the three phases win by {_rng(d_aicc['trained'], '{:.0f}')} in every architecture.",
        f"> 2. **Training makes the norm grow much more.** From block 2 to block L−1 the median norm grows "
        f"×{_rng(g['trained'], '{:.1f}')} in the trained checkpoints and ×{_rng(g['untrained'])} at initialisation. "
        f"The untrained norms are flatter, not always smaller: at mid-depth they exceed the trained ones in "
        f"{len(mid_larger)} of {n} architectures ({names(mid_larger)}).",
        f"> 3. **The three phases are learned.** Fitted to the untrained curves, the three phases slow down "
        f"monotonically (λ1 > λ2 > λ3) in {decel} of {n} architectures, as a random walk does. After training the end "
        f"is faster than the middle in {fast_end} of {n}, and the middle is the slowest phase in "
        f"{slow_mid['trained']} of {n}.",
        f"> 4. **At initialisation the blocks write orthogonally to the residual.** The mean cosine between a block's "
        f"update and the residual is {_rng(cos['untrained'], '{:+.3f}')} (never beyond ±{cos_max_u:.2f} at any "
        f"block), against {_rng(cos['trained'], '{:+.2f}')} after training. The relative update shrinks with depth "
        f"like l^{{{np.median(slope['untrained']):.2f}}} (median; −0.5 for a random walk); after training the slope "
        f"is {_rng(slope['trained'], '{:+.2f}')}.",
        f"> 5. **Norms are concentrated at initialisation.** Var/E² across tokens is {_rng(cc['untrained'], '{:.1f}')} "
        f"times the value for random Gaussian vectors, against {_rng(cc['trained'], '{:.0f}')} times after training.",
        f"> 6. **No huge tokens at initialisation.** The untrained networks have {huge_u} huge tokens; the first token "
        f"peaks at {_rng(peak['untrained'], '{:.1f}')} times the median, against {_rng(peak['trained'], '{:.0f}')} "
        f"in the trained checkpoints ({huge_t} of {n} have huge tokens).",
        f"> 7. **A prompt effect exists without training,** except in Qwen3.5. In the {len(softmax)} softmax-attention "
        f"architectures the per-prompt norm curves differ by {_rng(eff_soft, '{:.1f}')} times the shuffled-prompt "
        f"level at initialisation (significant at {_rng(sig_soft, '{:.0f}')}% of the middle layers), more than after "
        f"training in {len(larger_eff)} of them (trained: {_rng(eff['trained'], '{:.1f}')}). The untrained Qwen3.5 "
        f"models show none ({_rng(eff_hyb, '{:.1f}')}, significant at {_rng(sig_hyb, '{:.0f}')}%). So the prompt "
        "effect of prompts/ is not by itself a sign of learned processing.",
        "",
        "**Every figure of the norm pages, redrawn untrained.** The figures below summarise the comparison. The "
        "figures of each page, drawn by that page's own code for the trained and the untrained networks with shared "
        "axes, are in [`stat/`](stat/README.md), [`contributions/`](contributions/README.md), "
        "[`spread/`](spread/README.md), [`huge/`](huge/README.md) and [`prompts/`](prompts/README.md) of this folder "
        "(`prenorm-untrained-pages`).",
        "",
        "## 1. The norm curves",
        "",
        "![norms](figures/norm_curves.png)",
        "",
        "**How to read it.**",
        "",
        "- **Panels.** One per family, one colour per size.",
        "- **Solid:** the trained checkpoint (the curve of stat/). **Dashed:** the same architecture with random "
        "weights.",
        "- **Axes.** Relative depth t/L; median norm over tokens, log scale.",
        "",
        "**What we see.**",
        "",
        f"- **Flatter at initialisation.** The untrained norms grow ×{_rng(g['untrained'])} from block 2 to L−1, the "
        f"trained ones ×{_rng(g['trained'], '{:.1f}')}.",
        f"- **Not always smaller.** The level depends on the initialisation scale and the width: at mid-depth the "
        f"untrained norm is the larger one in {len(mid_larger)} of {n} architectures ({names(mid_larger)}).",
        f"- **Opposite curvature.** On the log scale the untrained curves bend down everywhere (decreasing rates in "
        f"{decel} of {n}); the trained ones bend up in the last third (end faster than middle in {fast_end} of {n}).",
        "",
        "## 2. Random walk or exponential phases?",
        "",
        "![growth](figures/growth_law.png)",
        "",
        "**How to read it.**",
        "",
        "- **(a, b)** ‖x_t‖² of the median token against depth, both rescaled to [0, 1] between block 2 and block "
        "L−1. A random walk is the dotted diagonal; exponential growth bends below it.",
        "- **(c)** For each architecture, the AICc of the random walk minus that of the three phases (lower AICc is "
        "better; AICc penalises the three phases for their 6 parameters against 2). Filled: trained; open: untrained.",
        "",
        "**What we see.**",
        "",
        f"- **Untrained: on the diagonal.** R² of the random walk {_rng(walk_r2['untrained'], '{:.3f}')}; it wins on "
        f"AICc in {len(walk_wins['untrained'])} of {n} architectures.",
        f"- **Trained: far below it,** the late growth dominates. R² of the random walk "
        f"{_rng(walk_r2['trained'], '{:.2f}')}, of the three phases {_rng(exp_r2['trained'], '{:.3f}')}.",
        f"- **Three phases fit everything,** also the untrained curves (R² {_rng(exp_r2['untrained'], '{:.3f}')}): with "
        "6 parameters they can follow a √t curve too. What separates the two cases is the shape of the phases: at "
        f"initialisation they slow down one after the other ({decel} of {n}), after training the end is fast.",
        "",
        "## 3. What each block adds",
        "",
        "![updates](figures/updates.png)",
        "",
        "**How to read it.**",
        "",
        "- **(a)** The cosine between what block l adds, a_l + m_l, and its input h_l (the green bars of "
        "[contributions/](../contributions/README.md)). **(b)** The size of that update relative to h_l, log scale.",
        "- **Solid:** trained; **dashed:** untrained; colour = family.",
        "",
        "**What we see.**",
        "",
        f"- **Orthogonal at initialisation.** The untrained cosines stay within ±{cos_max_u:.2f} of 0 at every block "
        f"(means {_rng(cos['untrained'], '{:+.3f}')}). After training they are positive on average "
        f"({_rng(cos['trained'], '{:+.2f}')}) and rise in the second half: the alignment that contributions/ links "
        "to the late norm growth is learned.",
        f"- **Relative updates shrink like a random walk at initialisation:** log-log slope against l "
        f"{_rng(slope['untrained'])} (−0.5 expected). After training: {_rng(slope['trained'], '{:+.2f}')} (median "
        f"{np.median(slope['trained']):.2f}): relative updates shrink much less with depth, and grow again near the "
        "end, as exponential growth requires.",
        "",
        "## 4. The other per-block curves of stat/",
        "",
        "![stat](figures/stat_curves.png)",
        "",
        "**How to read it.** Per-block quantities of [stat/](../stat/README.md): the size of the update per dimension, "
        "how much the direction turns, the update relative to the norm, and the median cosine between x and the "
        "update. Solid: trained; dashed: untrained.",
        "",
        "**What we see.**",
        "",
        "- **Constant updates at initialisation.** The squared update per dimension is nearly flat with depth for the "
        "untrained networks: each block adds about the same amount, as the random walk assumes. After training it "
        "grows, fastest at the end.",
        "- **Direction change and relative step decrease steadily at initialisation** (a growing vector turned by "
        "fixed-size updates). Trained networks keep them roughly level after the first blocks and raise them at the "
        "very end.",
        "",
        "## 5. Model by model",
        "",
        "![summary](figures/summary.png)",
        "",
        "**How to read it.** One row per architecture; filled: trained, open: untrained. Five summary numbers: total "
        "growth, mean cosine between update and residual, concentration of the norms across tokens (Var/E² in units "
        "of its value for random Gaussian vectors), the first token's peak ratio (huge above 10), and the prompt "
        "effect against shuffled prompts.",
        "",
        "**What we see.**",
        "",
        f"- **Concentration** ([spread/](../spread/README.md)): Var/E² is {_rng(cc['untrained'], '{:.1f}')} × 1/(2d) at "
        f"initialisation and {_rng(cc['trained'], '{:.0f}')} × after training: training spreads the token norms.",
        f"- **Huge tokens** ([huge/](../huge/README.md)): none at initialisation (first token at "
        f"{_rng(peak['untrained'], '{:.1f}')}× the median); they are learned.",
        f"- **Prompt effect** ([prompts/](../prompts/README.md)): {_rng(eff_soft, '{:.1f}')}× chance untrained in the "
        f"softmax-attention architectures, {_rng(eff_hyb, '{:.1f}')}× in Qwen3.5; {_rng(eff['trained'], '{:.1f}')}× "
        "trained. A plausible mechanism, not tested here: with random weights the attention is nearly uniform, so "
        "every token receives roughly the average of its context, a component shared inside a prompt and different "
        "between prompts. Qwen3.5 mixes with linear attention in 3 of 4 blocks and gates its attention output.",
        "",
        "## Caveats",
        "",
        "- **One initialisation.** Transformers' default `_init_weights` with seed 0. The labs may have trained with "
        "other schemes or scales (the config records only `initializer_range`); another seed changes the details, "
        "not the random-walk picture.",
        f"- **{n} architectures, up to 2B parameters.** The 7 larger ones (3–9B) were not run, to keep the computer "
        "usable; adding them to `configs/untrained.yaml` measures them.",
        "- **The comparison is per architecture,** with the same tokenizer and texts; only the weights differ.",
        "- **Absolute levels depend on the initialisation scale** (`initializer_range`, width); shapes, cosines and "
        "ratios do not.",
        "",
        "## Data",
        "",
        "- `untrained_summary.csv`: per architecture and weights (trained / untrained): growth, the three-phase "
        "parameters and fit, the random-walk fit, mean cosine, slope of the relative update, concentration, huge "
        "tokens, prompt effect.",
        "- Raw arrays (local, not versioned): `runs/*_untrained_*/models/*/token_norms.npz`, tagged "
        "`\"init\": {\"weights\": \"random\"}` in their manifests; every other page ignores them.",
        "- Reproduce with `prenorm-run --config configs/untrained.yaml` (about 5 minutes), then `prenorm-untrained`.",
    ]
    (out / "README.md").write_text("\n".join(l for l in lines if l is not None) + "\n")


def report(models, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    fig_out = out / "figures"
    fig_out.mkdir(exist_ok=True)
    fig_norms(models, fig_out)
    fig_growth(models, fig_out)
    fig_updates(models, fig_out)
    fig_stat(models, fig_out)
    fig_summary(models, fig_out)
    write_csv(models, out)
    write_readme(models, out)
