"""Figures and plain-language page for ``prenorm-prompts`` (``prompts/``)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .collapse_report import _P, _fam_color, _legend, _panels, _plain_log, _save
from .corpora import CORPORA
from .prompts import N_FIT_PERM, N_PERM
from .spread import HUGE
from .spread_report import _cv_axis
from .stat import FAMILIES, PANELS


def _label(m):
    return f"{m['family']} {m['size']}"


def pct(sd):
    """A standard deviation of log values as a typical relative difference (%)."""
    return 100 * (np.exp(sd) - 1)


def _rng(vals, fmt="{:.1f}"):
    vals = [v for v in vals if np.isfinite(v)]
    a, b = fmt.format(min(vals)), fmt.format(max(vals))
    return a if a == b else (f"{a}–{b}" if min(vals) >= 0 else f"{a} to {b}")


def representatives(models, n=6):
    out = []
    for f, _ in FAMILIES:
        fm = [m for m in models if m["family"] == f]
        if fm:
            out.append(max(fm, key=lambda m: m["n_params"]))
    return out[:n]


def fig_curves(models, out):
    P = _P()
    ms = representatives(models)
    fig, axes = P.plt.subplots(2, 3, figsize=(15.5, 9.2), squeeze=False)
    fig.subplots_adjust(hspace=0.4, wspace=0.28)
    for ax, m in zip(axes.flat, ms):
        for i in range(m["n_prompts"]):
            ax.plot(m["depth"], np.exp(m["logm"][:, i]), color=P.SERIES[0], lw=0.5, alpha=0.25)
        ax.plot(m["depth"], np.exp(np.median(m["logm"], axis=1)), color=P.INK, lw=2, label="median over prompts")
        _plain_log(ax)
        ax.set_title(f"{_label(m)} (L={m['L']})", fontsize=10)
        ax.set_xlabel("relative depth (fraction of the layers)")
        ax.set_ylabel("median ‖x‖ of the prompt's tokens", fontsize=8.5)
        ax.set_xlim(0, 1)
    for ax in list(axes.flat)[len(ms):]:
        ax.set_visible(False)
    _legend(axes.flat[0], fontsize=8, loc="lower right")
    fig.suptitle("The norm curve of each prompt, as in stat/: one thin line per prompt", fontsize=12.5,
                 fontweight="bold", y=0.995)
    _save(P, fig, out, "prompt_curves",
          "Largest model of each family. Each thin line is one of the 64 WikiText excerpts: at every block input, the "
          "median norm of that excerpt's tokens (position 0 excluded). Black: median over the 64 prompts. Log scale.")


def fig_deviation(models, out):
    P = _P()
    ms = representatives(models)
    fig, axes = P.plt.subplots(2, 3, figsize=(15.5, 9.2), squeeze=False)
    fig.subplots_adjust(hspace=0.4, wspace=0.28)
    for ax, m in zip(axes.flat, ms):
        center = np.median(m["logm"], axis=1, keepdims=True)
        dev = pct(m["logm"] - center)
        ndev = pct(m["null_curves"] - np.median(m["null_curves"], axis=1, keepdims=True))
        lo, hi = np.percentile(ndev, [5, 95], axis=1)
        for i in range(m["n_prompts"]):
            ax.plot(m["depth"], dev[:, i], color=P.SERIES[0], lw=0.5, alpha=0.3,
                    label="one real prompt" if i == 0 else None)
        ax.fill_between(m["depth"], lo, hi, color=P.GRID, alpha=0.75, lw=0, zorder=3)
        ax.plot(m["depth"], lo, color=P.INK, lw=1.2, ls="--", zorder=4, label="shuffled prompts (5% and 95%)")
        ax.plot(m["depth"], hi, color=P.INK, lw=1.2, ls="--", zorder=4)
        rlo, rhi = np.percentile(dev, [5, 95], axis=1)
        ax.plot(m["depth"], rlo, color=P.SERIES[0], lw=2, zorder=5, label="real prompts (5% and 95%)")
        ax.plot(m["depth"], rhi, color=P.SERIES[0], lw=2, zorder=5)
        ax.axhline(0, color=P.INK_2, lw=0.8)
        ax.set_title(f"{_label(m)} (L={m['L']})", fontsize=10)
        ax.set_xlabel("relative depth (fraction of the layers)")
        ax.set_ylabel("prompt's median norm vs the median prompt (%)", fontsize=8.5)
        ax.set_xlim(0, 1)
    for ax in list(axes.flat)[len(ms):]:
        ax.set_visible(False)
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=3, fontsize=9, frameon=False)
    fig.suptitle("How much does the prompt change the norm? Each prompt's curve relative to the median prompt",
                 fontsize=12.5, fontweight="bold", y=0.995)
    _save(P, fig, out, "prompt_deviation",
          "Thin lines: each prompt's median norm divided by the median over prompts at the same depth, in %. Thick blue: "
          "5th and 95th percentiles of the 64 prompts. Grey band (dashed edges): the same range when the tokens are "
          "shuffled between "
          "prompts, each prompt keeping exactly its positions: how much prompts differ by chance alone, from having a "
          "few hundred tokens each. Real prompts outside the grey band differ because of what they say.")


def fig_effect(models, out):
    P = _P()
    fig, axes = _panels(P, "Does the prompt change the norm curve beyond chance? Variance between prompts / chance")
    for ax, panel in zip(axes, PANELS):
        ms = [m for m in models if m["family"] in panel]
        if not ms:
            ax.set_visible(False)
            continue
        for i, m in enumerate(ms):
            col = P.SERIES[i % len(P.SERIES)]
            ax.plot(m["depth"], m["effect"], color=col, lw=2, label=f"{_label(m)} (L={m['L']})")
            ns = m["p_effect"] > 0.05
            ax.plot(m["depth"][ns], m["effect"][ns], "o", color=col, mfc="white", ms=4)
        ax.axhline(1, color=P.INK, lw=1, ls=":")
        _plain_log(ax)
        ax.set_title(" / ".join(panel), fontsize=10)
        ax.set_xlabel("relative depth (fraction of the layers)")
        ax.set_ylabel("variance of log m_i between prompts\n÷ the same with shuffled prompts", fontsize=8.5)
        ax.set_xlim(0, 1)
        _legend(ax, fontsize=7, loc="upper left")
    _save(P, fig, out, "prompt_effect_by_depth",
          f"m_i: median norm of prompt i at that depth. Ratio of the variance of log m_i over the 64 real prompts to its "
          f"mean over {N_PERM} position-matched shuffles of the tokens between prompts. 1 (dotted) = prompts differ only by "
          "chance; 4 = the real differences are twice as large (in standard deviation) as chance. Open circles: not "
          "significant (permutation p > 0.05). Log scale.")


def fig_fits(models, out):
    P = _P()
    n = len(models)
    fig, axes = P.plt.subplots(1, 3, figsize=(17, 0.36 * n + 2.4), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    specs = [("lam2", lambda v, L: 100 * (np.exp(v) - 1), "A. Middle-phase growth (% per block)"),
             ("lam3", lambda v, L: 100 * (np.exp(v) - 1), "B. Late-phase growth (% per block)"),
             ("tau2", lambda v, L: v / L, "C. Start of the late phase (τ2 / L)")]
    for ax, (key, tr, title) in zip(axes, specs):
        for r, m in enumerate(models):
            y = n - 1 - r
            real = tr(m["fit"][key], m["L"])
            null = tr(m["fit_null"][key], m["L"])
            nlo, nhi = np.percentile(null, [5, 95])
            ax.plot([nlo, nhi], [y - 0.3, y - 0.3], color=P.INK_2, lw=3, solid_capstyle="butt",
                    label="shuffled prompts (5–95%)" if r == 0 else None)
            jit = (np.random.default_rng(r).random(len(real)) - 0.5) * 0.3 + 0.05
            ax.scatter(real, y + jit, s=6, color=P.SERIES[0], alpha=0.5, lw=0, label="one prompt" if r == 0 else None)
            ax.plot([tr(m["fit_pooled"][key], m["L"])[0]], [y], "|", color=P.INK, ms=12, mew=2,
                    label="all prompts pooled (stat/)" if r == 0 else None)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(n), [f"{_label(m)} (L={m['L']})" for m in reversed(models)], fontsize=8)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, fontsize=9, frameon=False)
    fig.suptitle("The three phases of stat/, fitted prompt by prompt", fontsize=12.5, fontweight="bold", y=1.03)
    _save(P, fig, out, "prompt_fit_parameters",
          f"The three-regime exponential fit of stat/ (growth rate per block in three phases, breakpoints τ1 < τ2) fitted "
          f"to each prompt's median-norm curve (blue dots: the 64 prompts), to the pooled curve of all prompts (black "
          f"tick) and to the {N_FIT_PERM} × 64 pseudo-prompts of {N_FIT_PERM} shuffles (grey bar under each row: their "
          "5–95% range). Growth rates as % per block (e^λ − 1).")


def fig_concentration(models, out):
    from matplotlib.lines import Line2D

    P = _P()
    ms = representatives(models, 7)
    fig, axes = P.plt.subplots(2, 4, figsize=(20, 9.6), squeeze=False)
    fig.subplots_adjust(hspace=0.42, wspace=0.55)
    green, blue, orange = P.SERIES[2], P.SERIES[0], P.SERIES[1]
    for ax, m in zip(axes.flat, ms):
        for w, ls in (("all", "-"), ("bulk", "--")):
            c = m[f"conc_{w}"]
            ax.plot(m["depth"], np.median(c["within"], axis=1), color=green, lw=2, ls=ls)
            ax.plot(m["depth"], c["between"], color=blue, lw=2, ls=ls)
        ax.plot(m["depth"], m["conc_bulk_null_between"], color=P.INK_2, lw=1.3, ls=":")
        ax.axhline(1 / (2 * m["width"]), color=orange, lw=1.2, ls="-.")
        _plain_log(ax, subs=(1.0,))
        _cv_axis(ax)
        ax.set_title(f"{_label(m)} (L={m['L']}, d={m['width']})", fontsize=10)
        ax.set_xlabel("relative depth (fraction of the layers)")
        ax.set_ylabel("Var / E² of the norms", fontsize=8.5)
        ax.set_xlim(0, 1)
    leg = axes.flat[len(ms)]
    leg.axis("off")
    handles = [Line2D([], [], color=green, lw=2), Line2D([], [], color=blue, lw=2),
               Line2D([], [], color=P.INK_2, lw=1.3, ls=":"), Line2D([], [], color=orange, lw=1.2, ls="-."),
               Line2D([], [], color=P.INK, lw=2), Line2D([], [], color=P.INK, lw=2, ls="--")]
    labels = ["inside a prompt: Var/E² of its tokens' norms\n(median over the 64 prompts)",
              "between prompts: Var/E² of the 64\nprompts' mean norms",
              "between shuffled prompts (chance),\nwithout the huge tokens",
              "random isotropic Gaussian vectors\nof the same width d: 1/(2d)",
              "all tokens",
              f"without the huge tokens\n(norm > {HUGE:g}× the median at that depth)"]
    leg.legend(handles, labels, loc="center left", fontsize=9.5, frameon=False, labelspacing=1.3)
    for ax in list(axes.flat)[len(ms) + 1:]:
        ax.set_visible(False)
    fig.suptitle("How concentrated are the norms? Variance relative to the squared mean, inside and between prompts",
                 fontsize=12.5, fontweight="bold", y=0.995)
    _save(P, fig, out, "prompt_concentration",
          "Var/E² = (standard deviation / mean)²: concentration relative to the size of the norm (unchanged if all norms "
          "are multiplied by the same factor). Green: over the tokens of each prompt, median over the 64 prompts. Blue: "
          "over the 64 prompts' mean norms. Dotted grey: the blue quantity for shuffled prompts (chance). Dash-dot "
          "orange: 1/(2d), the value for random vectors with independent Gaussian coordinates. Solid: all tokens; "
          "dashed: without the huge tokens (they coincide when there is none). Largest model of each family. Log scale; "
          "right axis: the same as standard deviation / mean.")


def fig_summary(models, out):
    P = _P()
    n = len(models)
    fig, axes = P.plt.subplots(1, 4, figsize=(22, 0.36 * n + 2.6), sharey=True)
    fig.subplots_adjust(wspace=0.1)
    for r, m in enumerate(models):
        y = n - 1 - r
        first = r == 0

        def med(a):
            return float(np.median(a[1:m["L"]]))

        ax = axes[0]
        ax.plot([pct(med(m["sd_null"]))], [y], "o", color=P.GRID, mec=P.INK_2, ms=7,
                label="shuffled prompts (chance)" if first else None)
        ax.plot([pct(med(m["sd_between"]))], [y], "o", color=P.SERIES[0], ms=7,
                label="real WikiText prompts" if first else None)
        if "sd_between_corpora" in m:
            ax.plot([pct(med(m["sd_between_corpora"]))], [y], "s", color=P.SERIES[1], ms=6,
                    label="between the six kinds of text" if first else None)
        ax = axes[1]
        ax.plot([med(m["effect"])], [y], "o", color=P.SERIES[0], ms=7,
                label="median norm of the prompt (as in stat/)" if first else None)
        ax.plot([med(m["effect_bulk_between"])], [y], "s", color=P.SERIES[6], ms=5,
                label="mean norm, without the huge tokens" if first else None)
        ax.plot([med(m["effect_all_between"])], [y], "D", color=P.SERIES[3], ms=5,
                label="mean norm, all tokens" if first else None)
        ax = axes[2]
        ax.plot([med(m["effect_bulk_within_var"])], [y], "s", color=P.SERIES[6], ms=5,
                label="without the huge tokens" if first else None)
        ax.plot([med(m["effect_all_within_var"])], [y], "D", color=P.SERIES[3], ms=5,
                label="all tokens" if first else None)
        ax = axes[3]
        ax.plot([med(np.median(m["conc_all"]["within"], axis=1))], [y], "D", color=P.SERIES[2], mfc="white", ms=6,
                label="inside a prompt, all tokens" if first else None)
        ax.plot([med(np.median(m["conc_bulk"]["within"], axis=1))], [y], "o", color=P.SERIES[2], ms=7,
                label="inside a prompt, without the huge tokens" if first else None)
        ax.plot([med(m["conc_bulk"]["between"])], [y], "o", color=P.SERIES[0], ms=7,
                label="between prompts, without the huge tokens" if first else None)
        ax.plot([med(m["conc_bulk_null_between"])], [y], "o", color=P.GRID, mec=P.INK_2, ms=6,
                label="between shuffled prompts (chance)" if first else None)
        ax.plot([1 / (2 * m["width"])], [y], "|", color=P.SERIES[1], ms=12, mew=2,
                label="random isotropic vectors, 1/(2d)" if first else None)
    axes[0].set_xlabel("typical difference of the norm curve (%)\n(median over the middle layers)")
    axes[0].set_title("A. How much the norm curves differ", fontsize=10.5)
    axes[1].set_title("B. Prompt effect on the norm curve", fontsize=10.5)
    axes[2].set_title("C. Does the concentration inside a\nprompt depend on the prompt?", fontsize=10.5)
    axes[3].set_title("D. Concentration: Var/E² of the norms", fontsize=10.5)
    axes[1].set_xlabel("variance between real prompts ÷ between\nshuffled prompts (1 = chance)")
    axes[2].set_xlabel("variance of log(Var/E²) between real prompts\n÷ between shuffled prompts (1 = chance)")
    axes[3].set_xlabel("Var / E² (median over the middle layers)")
    for ax in axes[1:3]:
        ax.axvline(1, color=P.INK, ls=":", lw=1)
        ax.set_xlim(left=0)
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    axes[3].set_xscale("log")
    axes[3].xaxis.set_major_locator(LogLocator(base=10))
    axes[3].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[3].xaxis.set_minor_formatter(NullFormatter())
    for ax in axes:
        ax.grid(axis="y", visible=False)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), fontsize=8.5, frameon=False, ncol=1)
    axes[0].set_yticks(range(n), [f"{_label(m)}" for m in reversed(models)], fontsize=8)
    fig.suptitle("Prompt by prompt, model by model", fontsize=12.5, fontweight="bold", y=1.13)
    _save(P, fig, out, "prompt_summary",
          "Every value is the median over the middle layers (every block input except the embedding output and the last "
          "one). A: standard deviation over prompts of log m_i (m_i: median norm of prompt i) as a typical relative "
          "difference. B: the prompt effect of figure 3 with the median norm of the prompt's tokens, their mean norm, or "
          "their mean norm without the huge tokens (norm > 10× the median at that depth). C: the same ratio for the "
          "logarithm of Var/E² inside each prompt. D: the concentration levels of figure 4, and 1/(2d) for random "
          "isotropic Gaussian vectors of width d.")


def write_readme(models, out):
    n = len(models)

    def mm(a, m):
        return float(np.median(a[1:m["L"]]))

    def mid_med(m, key):
        return mm(m[key], m)

    def cv(v):
        return 100 * np.sqrt(v)

    real = [pct(mid_med(m, "sd_between")) for m in models]
    null = [pct(mid_med(m, "sd_null")) for m in models]
    eff = [mid_med(m, "effect") for m in models]
    all_above = sum(bool((m["effect"][1:m["L"]] > 1).all()) for m in models)
    sig_share = [float((m["p_effect"][1:m["L"]] <= 0.05).mean()) for m in models]
    late = [float(np.median(m["effect"][int(0.66 * m["L"]):m["L"]])) / float(np.median(m["effect"][1:int(0.66 * m["L"])]))
            for m in models]
    cm = [m for m in models if "sd_between_corpora" in m]
    corp = [pct(mid_med(m, "sd_between_corpora")) for m in cm]
    corp_vs = sum(c > pct(mid_med(m, "sd_between")) for m, c in zip(cm, corp))
    growth = [float(np.exp(np.median(m["logm"][-1]) - np.median(m["logm"][0]))) for m in models]
    lengths = np.concatenate([m["tokens_per_prompt"] for m in models])
    wider = []
    for m in models:
        dev = m["logm"] - np.median(m["logm"], axis=1, keepdims=True)
        ndev = m["null_curves"] - np.median(m["null_curves"], axis=1, keepdims=True)
        rw = np.subtract(*np.percentile(dev, [95, 5], axis=1))
        nw = np.subtract(*np.percentile(ndev, [95, 5], axis=1))
        wider.append(float((rw > nw).mean()))

    def late_rate(f):
        return 100 * (np.exp(f["lam3"]) - 1)

    lam3_rel = [100 * np.std(late_rate(m["fit"]), ddof=1) / late_rate(m["fit_pooled"])[0] for m in models]
    lam3_more = sum(np.std(late_rate(m["fit"])) > np.std(late_rate(m["fit_null"])) for m in models)
    tau2_dev = [np.abs(m["fit"]["tau2"] - m["fit_pooled"]["tau2"][0]) for m in models]
    tau2_null_dev = [np.abs(m["fit_null"]["tau2"] - m["fit_pooled"]["tau2"][0]) for m in models]
    near = [float((d <= 1).mean()) for d in tau2_dev]
    moved_real = [float((d > 0).mean()) for d in tau2_dev]
    moved_null = [float((d > 0).mean()) for d in tau2_null_dev]
    far = [f"{_label(m)} ({100 * (1 - s):.0f}%)" for m, s in zip(models, near) if 1 - s > 0.05]
    tau2_pooled = [m["fit_pooled"]["tau2"][0] / m["L"] for m in models]
    tau2_p1090 = [float(np.subtract(*np.percentile(m["fit"]["tau2"] / m["L"], [90, 10]))) for m in models]
    moving = [i for i in range(n) if moved_real[i] > 0.1]
    # Concentration, Var/E²: inside a prompt (median over prompts), between prompts, with and without huge tokens.
    w_bulk = [mm(np.median(m["conc_bulk"]["within"], axis=1), m) for m in models]
    w_all = [mm(np.median(m["conc_all"]["within"], axis=1), m) for m in models]
    b_bulk = [mm(m["conc_bulk"]["between"], m) for m in models]
    b_all = [mm(m["conc_all"]["between"], m) for m in models]
    gauss = [w / (1 / (2 * m["width"])) for m, w in zip(models, w_bulk)]
    w_over_b = [w / b for w, b in zip(w_bulk, b_bulk)]
    eff_bb = [mid_med(m, "effect_bulk_between") for m in models]
    eff_ba = [mid_med(m, "effect_all_between") for m in models]
    eff_wb = [mid_med(m, "effect_bulk_within_var") for m in models]
    eff_wa = [mid_med(m, "effect_all_within_var") for m in models]
    trend = {}
    for m in models:
        q = max(1, m["L"] // 4)
        wb = np.median(m["conc_bulk"]["within"], axis=1)
        r = np.median(wb[m["L"] - q:m["L"]]) / np.median(wb[1:1 + q])
        trend[_label(m)] = "down" if r < 0.9 else ("up" if r > 1.1 else "flat")
    rising = [k for k, v in trend.items() if v == "up"]
    flat = [k for k, v in trend.items() if v == "flat"]
    clean = [i for i, m in enumerate(models) if m["huge_per_prompt"].sum() == 0]
    dirty = [i for i in range(n) if i not in clean]
    infl = {i: b_all[i] / b_bulk[i] for i in dirty}
    top = max(infl, key=infl.get)
    below = [i for i in dirty if eff_ba[i] < 1]
    low = models[min(range(n), key=lambda i: eff_ba[i])]
    one_each = bool((low["huge_per_prompt"] == 1).all())
    jumps = []                                         # depths where the huge tokens at least double Var/E² inside
    for i in dirty:
        m = models[i]
        wa, wb = (np.median(m[f"conc_{k}"]["within"], axis=1)[1:m["L"]] for k in ("all", "bulk"))
        if (wa > 2 * wb).any():
            top_v = f"{wa.max():.2g}" if wa.max() < 10 else f"{wa.max():.0f}"
            jumps.append(f"    - **{_label(m)}:** at {100 * (wa > 2 * wb).mean():.0f}% of the middle layers, up to "
                         f"Var/E² = {top_v} (a standard deviation of {cv(wa.max()):,.0f}% of the mean);")
    flat_within = [i for i in dirty if eff_wa[i] < 1.2]
    lines = [
        "# Does the norm curve depend on the prompt?",
        "",
        "[stat/](../stat/README.md) pools the tokens of 64 texts into one median-norm curve per model. Here each text "
        "is treated as a **prompt** of its own. We compute its curve exactly as in stat/ (at every block input, the "
        "median norm of the prompt's tokens) and ask whether the curves of different prompts really differ. We also "
        "measure how **concentrated** the norms are, relative to their size, inside a prompt and between prompts.",
        "",
        "**The prompts.** The 64 WikiText excerpts are drawn at random from different articles, which approximates "
        f"i.i.d. prompts. They have {lengths.min()} to {lengths.max()} tokens (median {np.median(lengths):.0f}).",
        "",
        "**Chance alone makes prompts differ.** Each prompt has only a few hundred tokens, so its median would wobble "
        "even if the prompt had no effect. Every comparison is therefore made against **shuffled prompts**: the tokens "
        "are reassigned at random between prompts, each prompt keeping exactly the same positions (position "
        f"matters, and prompts differ in length). This is repeated {N_PERM} times. Real prompts that differ more than "
        "shuffled ones differ because of their content.",
        "",
        "**Concentration** is measured by **Var/E²**, the variance of the norms divided by the square of their mean, "
        "i.e. (standard deviation / mean)². It does not change when all norms are multiplied by the same factor, so it "
        "can be compared across depths although the norm grows 10–2,000× (Var/E would grow with the norm). By "
        "Chebyshev's inequality it bounds how far a norm strays from the mean: P(|‖x‖/E − 1| > ε) ≤ Var/(E²ε²).",
        "",
        "**Middle layers** below means every block input except the embedding output and the last one. **Huge "
        f"tokens** are tokens whose norm exceeds {HUGE:g}× the median at that depth (the massive activations of "
        f"[spread/](../spread/README.md)); {len(dirty)} of the {n} models have some.",
        "",
        "> ### Main findings",
        ">",
        f"> 1. **The prompt matters, but little.** In the middle layers, a prompt's median norm typically differs from "
        f"the median prompt by {_rng(real)}%, against {_rng(null)}% for shuffled prompts.",
        f">    - **Beyond chance:** the variance between real prompts is {_rng(eff)} times the chance level (median over "
        "the middle layers).",
        f">    - **Significant at most depths:** p ≤ 0.05 at {_rng([100 * s for s in sig_share], '{:.0f}')}% of the "
        "middle layers, depending on the model.",
        f"> 2. **The effect is strongest near the output.** In {sum(l > 1.5 for l in late)} of {n} models, the ratio to "
        "chance is more than 1.5 times larger in the last third of the layers than before.",
        f"> 3. **The type of text matters at least as much as the individual prompt.** The curves of the six kinds of "
        f"text of [corpora/](../corpora/README.md) differ by {_rng(corp)}%. This is more than the WikiText prompts "
        f"differ among themselves in {corp_vs} of {len(cm)} models.",
        "> 4. **The three phases of stat/ hold prompt by prompt.** Fitted to each prompt separately:",
        f">    - **The start of the late phase** (τ2) is within one layer of the pooled value for "
        f"{_rng([100 * v for v in near], '{:.0f}')}% of prompts. Across models, the pooled τ2/L ranges over "
        f"{_rng(tau2_pooled, '{:.2f}')}; within a model, the prompts spread over at most {max(tau2_p1090):.2f} "
        "(10th to 90th percentile).",
        f">    - **The late growth rate** varies by {_rng(lam3_rel, '{:.0f}')}% between prompts (standard deviation / "
        f"pooled value). That is more than between shuffled prompts in {lam3_more} of {n} models.",
        ">",
        ">    The phase structure is a property of the model; the prompt only nudges it.",
        "> 5. **Concentration (Var/E²), without the huge tokens:**",
        f">    - **Inside a prompt:** Var/E² = {_rng(w_bulk, '{:.3f}')}, a standard deviation of "
        f"{_rng([cv(v) for v in w_bulk], '{:.0f}')}% of the mean. That is {_rng(gauss, '{:.0f}')} times the value "
        "for random vectors of the same width: token norms are much less concentrated than random vectors' norms.",
        f">    - **Between prompts:** the prompts' mean norms are {_rng(w_over_b, '{:.0f}')} times more concentrated "
        f"(Var/E² = {_rng(b_bulk, '{:.1e}')}), but still {_rng(eff_bb)} times less concentrated than chance alone would make them.",
        f">    - **The concentration inside a prompt depends on the prompt:** the variance of log(Var/E²) between "
        f"prompts is {_rng(eff_wb)} times the chance level.",
        f"> 6. **The huge tokens break the concentration.** One huge token dominates the mean and the variance of its "
        f"prompt. In the {len(dirty)} models that have them, including them multiplies Var/E² between prompts by up to "
        f"{infl[top]:.0f} ({_label(models[top])}).",
        "",
        "## 1. The curves, prompt by prompt",
        "",
        "![curves](figures/prompt_curves.png)",
        "",
        "**How to read it.**",
        "",
        "- **Panels.** One panel per family, showing its largest model.",
        "- **Thin lines.** Each is one prompt: the median norm of its tokens at every depth, exactly the statistic "
        "of stat/ restricted to that prompt.",
        "- **Black line.** The median over prompts. Log scale.",
        "",
        "**What we see.**",
        "",
        "- **The curves of all prompts are nearly on top of each other.** Between the embedding and the last layer, "
        f"the median norm grows by a factor of {_rng(growth, '{:,.0f}')} depending on the model. At that scale, the "
        "prompt hardly matters.",
        "- **Every prompt follows the shape of the pooled curve.** The differences are only visible when zoomed in "
        "(next figure).",
        "",
        "## 2. Zooming in on the differences",
        "",
        "![deviation](figures/prompt_deviation.png)",
        "",
        "**How to read it.**",
        "",
        "- **What is plotted.** Each prompt's curve is divided by the median prompt's curve at the same depth, in %. "
        "0 = like the median prompt.",
        "- **Thin blue lines:** the 64 real prompts. **Thick blue lines:** their 5th and 95th percentiles.",
        "- **Grey band (dashed edges):** the same 5–95% range for shuffled prompts, i.e. what chance alone gives.",
        "- **Interpretation.** Thick blue lines outside the grey band mean the real prompts differ more than chance.",
        "",
        "**What we see.**",
        "",
        "- **The real range is wider than the shuffled one** "
        + (f"at every depth, in all {n} models" if min(wider) == 1 else
           f"at {_rng([100 * w for w in wider], '{:.0f}')}% of the depths, depending on the model")
        + " (not only the six shown).",
        f"- **The real spread is a few percent:** {_rng(real)}% typical difference in the middle layers.",
        "- **Individual prompts can be further away:** the thin lines reach 10–20% in some layers.",
        "",
        "## 3. The prompt effect, depth by depth",
        "",
        "![effect](figures/prompt_effect_by_depth.png)",
        "",
        "**How to read it.**",
        "",
        "- **The y-axis** is the variance between real prompts divided by the variance between shuffled prompts.",
        "  - **1** (dotted line) means the prompt changes nothing.",
        "  - **4** means the real differences are twice as large as chance (in standard deviation).",
        "- **Open circles** are depths where the difference is not significant (p > 0.05).",
        "- **One line per model,** one panel per family. Log scale.",
        "",
        "**What we see.**",
        "",
        f"- **Above 1 everywhere:** at every middle layer in {all_above} of {n} models. The median ratio over the "
        f"middle layers is {_rng(eff)}.",
        f"- **The ratio rises in the last part of the network.** In {sum(l > 1.5 for l in late)} of {n} models it is "
        "more than 1.5 times larger in the last third than before. The late layers, which prepare the prediction, "
        "depend more on what the prompt says.",
        "",
        "## 4. How concentrated are the norms? Variance relative to the size",
        "",
        "![concentration](figures/prompt_concentration.png)",
        "",
        "**How to read it.**",
        "",
        "- **The y-axis is Var/E²** = (standard deviation / mean)². The right axis gives the same as standard "
        "deviation / mean: 0.01 means the norms typically differ from their mean by 10%. Log scale.",
        "- **Green: inside a prompt.** Var/E² over the prompt's tokens, median over the 64 prompts.",
        "- **Blue: between prompts.** Var/E² over the 64 prompts' mean norms.",
        "- **Grey dotted: chance.** The blue quantity for shuffled prompts.",
        "- **Orange dash-dot: random vectors.** A vector of d independent Gaussian coordinates has Var/E² ≈ 1/(2d) for "
        "its norm. This is the textbook concentration of measure: the reference for the norms of random vectors.",
        "- **Solid: all tokens. Dashed: without the huge tokens.** They coincide in models without huge tokens.",
        "- **Panels.** The largest model of each family; all 20 models are in figure 6, panel D.",
        "",
        "**What we see.**",
        "",
        f"- **Inside a prompt, the norms vary by about a tenth of their size.** Without the huge tokens, Var/E² = "
        f"{_rng(w_bulk, '{:.3f}')} in the middle layers (standard deviation {_rng([cv(v) for v in w_bulk], '{:.0f}')}% "
        "of the mean).",
        f"  - **Far above random vectors:** {_rng(gauss, '{:.0f}')} times 1/(2d). [spread/](../spread/README.md) "
        "shows that a large part of the differences comes from which token it is.",
        f"- **Between prompts, the mean norms are {_rng(w_over_b, '{:.0f}')} times more concentrated.** Var/E² = "
        f"{_rng(b_bulk, '{:.1e}')}, i.e. a standard deviation of {_rng([cv(v) for v in b_bulk], '{:.1f}')}% of the "
        "mean. Averaging a few hundred tokens makes the mean norm of a prompt stable.",
        f"  - **Still above chance:** {_rng(eff_bb)} times the shuffled level (blue above dotted grey).",
        "- **Along depth** (inside a prompt, without the huge tokens, last quarter of the layers vs first quarter):",
        f"  - **lower**, i.e. more concentrated, in {sum(v == 'down' for v in trend.values())} of {n} models;",
        f"  - **higher** in {', '.join(rising) if rising else 'none'};",
        f"  - **within 10%** in {', '.join(flat) if flat else 'none'}.",
        f"- **With the huge tokens (solid lines), concentration breaks down** in the {len(dirty)} models that have them:",
        f"  - **Between prompts:** Var/E² is up to {infl[top]:.0f} times larger ({_label(models[top])}), because it "
        "then mostly counts which prompts contain a huge token.",
        "  - **Inside a prompt:** the median prompt's Var/E² at least doubles wherever most prompts contain a huge "
        "token:",
        *jumps,
        "",
        "## 5. The three phases, prompt by prompt",
        "",
        "![fits](figures/prompt_fit_parameters.png)",
        "",
        "**How to read it.**",
        "",
        "- **The fit.** The three-phase fit of stat/ is applied to every prompt's curve. It finds a growth rate in "
        "each phase and the two phase boundaries.",
        "- **One row per model:**",
        "  - **blue dots:** the 64 prompts;",
        "  - **black tick:** the fit of the pooled curve (the stat/ result);",
        "  - **grey bar under the row:** the 5–95% range of shuffled pseudo-prompts.",
        "- **Panels.** A: growth per block in the middle phase. B: growth per block in the late phase. C: where the "
        "late phase starts.",
        "",
        "**What we see.**",
        "",
        "- **C: the late phase starts at the same layer for almost every prompt.**",
        f"  - **Within one layer:** {_rng([100 * v for v in near], '{:.0f}')}% of prompts land within one layer of the "
        f"pooled τ2.",
        f"  - **Moves of one layer are partly chance.** In the {len(moving)} models where τ2 moves for more than 10% "
        f"of real prompts ({_rng([100 * moved_real[i] for i in moving], '{:.0f}')}% of them), it also moves for "
        f"{_rng([100 * moved_null[i] for i in moving], '{:.0f}')}% of shuffled pseudo-prompts. The fit then "
        "hesitates between two neighbouring layers.",
        "  - **Exceptions:** more than 5% of prompts are further away in " + ", ".join(far) + ".",
        f"- **A, B: growth rates vary a little.** The late rate varies by {_rng(lam3_rel, '{:.0f}')}% (relative "
        f"standard deviation). The dots spread more than the grey bar in {lam3_more} of {n} models.",
        "- **The differences between models are much larger** than those between prompts of the same model.",
        "",
        "## 6. Summary per model",
        "",
        "![summary](figures/prompt_summary.png)",
        "",
        "**How to read it.** Every value is a median over the middle layers.",
        "",
        "- **A.** The typical difference of the curves, in %:",
        "  - **blue:** between real prompts;",
        "  - **grey:** between shuffled prompts (chance);",
        "  - **orange:** between the six kinds of text.",
        "- **B.** The prompt effect of figure 3, with three summaries of a prompt's tokens:",
        "  - their median norm (as in stat/);",
        "  - their mean norm without the huge tokens;",
        "  - their mean norm with all tokens.",
        "- **C.** Whether the concentration inside a prompt (its Var/E²) depends on the prompt: the variance of "
        "log(Var/E²) across real prompts over that across shuffled prompts.",
        "- **D.** The concentration levels of figure 4, for all 20 models, with 1/(2d) for random vectors (orange tick).",
        "",
        "**What we see.**",
        "",
        f"- **A: blue is to the right of grey in {sum(r > x for r, x in zip(real, null))} of {n} models.** Prompts "
        f"differ beyond chance, by {_rng([r - x for r, x in zip(real, null)])} percentage points more.",
        f"- **A: orange is to the right of blue in {corp_vs} of {len(cm)} models.** In these models, changing the kind "
        "of text (code, stories, French, shuffled words...) moves the curve more than changing the WikiText excerpt.",
        f"- **B: the median and the mean without huge tokens give similar ratios** ({_rng(eff)} and {_rng(eff_bb)}).",
        f"- **B: the mean with all tokens fails in models with huge tokens** ({_rng([eff_ba[i] for i in dirty])} in "
        f"these {len(dirty)} models). It then measures how many huge tokens a prompt contains rather than its typical "
        "norm.",
        f"  - **{_label(low)}** has the lowest ratio ({mid_med(low, 'effect_all_between'):.2f}). "
        + ("Every real prompt contains exactly one huge token. Shuffling gives some prompts none and others several "
           f"(variance of the count across prompts: {low['huge_per_prompt'].var(ddof=1):.1f} real, "
           f"{low['huge_var_null']:.1f} shuffled), so real prompts look more alike than chance. " if one_each else "")
        + f"The ratio is below 1 in {', '.join(_label(models[i]) for i in below) or 'no model'}.",
        "  - **This is why stat/ and this page use the median.**",
        f"- **C: the concentration inside a prompt depends on the prompt** ({_rng(eff_wb)} times chance without the "
        "huge tokens). Some prompts have more varied tokens than others."
        + (f" With all tokens the ratio falls to {_rng([eff_wa[i] for i in flat_within], '{:.2f}')} in "
           f"{', '.join(_label(models[i]) for i in flat_within)}, where the huge tokens dominate Var/E²."
           if flat_within else ""),
        f"- **D: inside a prompt (green) is the least concentrated level in every model.** Green is "
        f"{_rng(gauss, '{:.0f}')} times the random-vector value (orange) and {_rng(w_over_b, '{:.0f}')} times the "
        "between-prompt level (blue).",
        "",
        "## Caveats",
        "",
        "- **The 64 WikiText prompts are approximately i.i.d.** They come from different articles but share a style "
        "(encyclopedic English).",
        f"- **Prompt lengths vary** from {lengths.min()} to {lengths.max()} tokens. The shuffle keeps each prompt's "
        "exact positions, so length and position effects are part of the chance level, not of the prompt effect.",
        f"- **The p-values come from permutations:** {N_PERM} shuffles, so the smallest possible p is "
        f"{1 / (1 + N_PERM):.3f}. The fit parameters of shuffled prompts use {N_FIT_PERM} shuffles "
        f"({N_FIT_PERM} × 64 pseudo-prompts).",
        f"- **The huge-token threshold ({HUGE:g}× the median) is a convention,** the same as in spread/.",
        "",
        "## Data and reproduction",
        "",
        "- `summary.csv` has one row per model; `curves.csv` has the depth-by-depth values. Both also give Var/E "
        "(the variance divided by the mean, in units of the norm) next to Var/E².",
        "- **To reproduce:** run `prenorm-prompts`. It reads the saved per-token arrays only, runs no model and takes "
        "about a minute.",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines))


def report(models, out: Path):
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    fig_curves(models, figs)
    fig_deviation(models, figs)
    fig_effect(models, figs)
    fig_concentration(models, figs)
    fig_fits(models, figs)
    fig_summary(models, figs)
    with open(out / "curves.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        head = ["model_id", "layer", "relative_depth", "sd_log_between_prompts", "sd_log_shuffled", "prompt_effect",
                "p_value"]
        for k in ("all", "bulk"):
            head += [f"varE2_within_median_{k}", f"varE2_between_{k}", f"varE2_between_shuffled_{k}",
                     f"effect_between_{k}", f"p_between_{k}", f"effect_within_{k}", f"p_within_{k}",
                     f"varE_within_median_{k}", f"varE_between_{k}"]
        w.writerow(head + ["sd_log_between_corpora"])
        for m in models:
            for t in range(m["L"] + 1):
                row = [m["model_id"], t, f"{m['depth'][t]:.4f}", f"{m['sd_between'][t]:.5g}", f"{m['sd_null'][t]:.5g}",
                       f"{m['effect'][t]:.5g}", f"{m['p_effect'][t]:.4g}"]
                for k in ("all", "bulk"):
                    c = m[f"conc_{k}"]
                    row += [f"{np.median(c['within'][t]):.5g}", f"{c['between'][t]:.5g}",
                            f"{m[f'conc_{k}_null_between'][t]:.5g}", f"{m[f'effect_{k}_between'][t]:.5g}",
                            f"{m[f'p_{k}_between'][t]:.4g}", f"{m[f'effect_{k}_within_var'][t]:.5g}",
                            f"{m[f'p_{k}_within_var'][t]:.4g}", f"{np.median(c['within_vm'][t]):.5g}",
                            f"{c['between_vm'][t]:.5g}"]
                w.writerow(row + [f"{m['sd_between_corpora'][t]:.5g}" if "sd_between_corpora" in m else ""])
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model_id", "family", "size", "L", "width", "typical_prompt_difference_pct", "shuffled_pct",
                    "between_corpora_pct", "prompt_effect_median", "prompt_effect_mean_norm_bulk",
                    "prompt_effect_mean_norm_all", "varE2_within_bulk", "varE2_within_all", "varE2_between_bulk",
                    "varE2_between_all", "varE2_between_shuffled_bulk", "random_vector_1_over_2d",
                    "within_concentration_effect_bulk", "within_concentration_effect_all", "late_rate_pooled_pct",
                    "late_rate_prompts_sd_pct", "tau2_pooled", "tau2_prompts_p10", "tau2_prompts_p90"])
        for m in models:
            s = slice(1, m["L"])

            def med(a):
                return np.median(a[s])

            lam = 100 * (np.exp(m["fit"]["lam3"]) - 1)
            w.writerow([m["model_id"], m["family"], m["size"], m["L"], m["width"],
                        f"{pct(med(m['sd_between'])):.3g}", f"{pct(med(m['sd_null'])):.3g}",
                        f"{pct(med(m['sd_between_corpora'])):.3g}" if "sd_between_corpora" in m else "",
                        f"{med(m['effect']):.3g}", f"{med(m['effect_bulk_between']):.3g}",
                        f"{med(m['effect_all_between']):.3g}",
                        f"{med(np.median(m['conc_bulk']['within'], axis=1)):.3g}",
                        f"{med(np.median(m['conc_all']['within'], axis=1)):.3g}",
                        f"{med(m['conc_bulk']['between']):.3g}", f"{med(m['conc_all']['between']):.3g}",
                        f"{med(m['conc_bulk_null_between']):.3g}", f"{1 / (2 * m['width']):.3g}",
                        f"{med(m['effect_bulk_within_var']):.3g}", f"{med(m['effect_all_within_var']):.3g}",
                        f"{100 * (np.exp(m['fit_pooled']['lam3'][0]) - 1):.3g}", f"{np.std(lam, ddof=1):.3g}",
                        f"{m['fit_pooled']['tau2'][0] / m['L']:.3g}",
                        *[f"{v:.3g}" for v in np.percentile(m["fit"]["tau2"] / m["L"], [10, 90])]])
    write_readme(models, out)
    print(f"Wrote {out / 'README.md'}")
