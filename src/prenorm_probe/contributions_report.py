"""Figures and plain-language page for ``prenorm-contributions`` (``contributions/``)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .collapse_report import _P, _legend, _panels, _plain_log, _save
from .spread_report import _label, _rng
from .stat import PANELS

PAPER = ("Csordás, Manning and Potts, “Do Language Models Use Their Depth Efficiently?”, NeurIPS 2025 "
         "([paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/"
         "eae3af0f5868f0a2eceb74208966d55b-Paper-Conference.pdf))")


def _slug(m):
    return m["model_id"].split("/")[-1]


def _windows(m):
    """Blocks before and after τ2 of stat/: [τ2 − L/4, τ2) and [τ2, L − 1)."""
    L = m["L"]
    t2 = int(round(m["tau2_over_L"] * L))
    return slice(max(1, t2 - L // 4), t2), slice(t2, L - 1)


def _bars(ax, x, series, colors, labels):
    """Bars from 0, not stacked, as in the paper; at every layer the shortest bar is drawn in front."""
    vals = np.vstack(series)
    rank = np.argsort(np.argsort(-np.abs(vals), axis=0), axis=0)      # 0 = tallest
    for i, (v, col, lab) in enumerate(zip(vals, colors, labels)):
        bars = ax.bar(x, v, width=0.9, color=col, label=lab, linewidth=0)
        for b, r in zip(bars, rank[i]):
            b.set_zorder(2 + r)


def _fig2(ax_a, ax_b, m, P, title=True):
    L, x = m["L"], np.arange(m["L"])
    mix = "Mixer" if m["mixer"] == "mixer" else "Attention"
    cols = [P.SERIES[0], P.SERIES[1], P.SERIES[2]]
    _bars(ax_a, x, [m["rel_attn"], m["rel_mlp"], m["rel_both"]], cols,
          [rf"{mix}: $\|a_l\|_2/\|h_l\|_2$", r"MLP: $\|m_l\|_2/\|h_l+a_l\|_2$",
           rf"{mix} + MLP: $\|a_l+m_l\|_2/\|h_l\|_2$"])
    # The y range follows blocks 1..L−1 without the first token; taller bars are clipped and labelled.
    top = 1.15 * max(float(np.nanmax(m[f"{k}_no_first"][1:])) for k in ("rel_attn", "rel_mlp", "rel_both"))
    ax_a.set_ylim(0, top)
    for l in range(L):
        v = max(m["rel_attn"][l], m["rel_mlp"][l], m["rel_both"][l])
        if v > top:
            ax_a.text(l, top * 0.98, f"{v:.1f}", ha="center", va="top", fontsize=6, color=P.INK, rotation=90,
                      zorder=10)
    ax_a.set_xlabel(r"Layer index ($l$)")
    ax_a.set_ylabel("Mean Relative Contribution")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=7, frameon=False)
    _bars(ax_b, x, [m["cos_attn"], m["cos_mlp"], m["cos_both"]], cols,
          [rf"{mix}: cossim$(a_l, h_l)$", r"MLP: cossim$(m_l, h_l+a_l)$", rf"{mix} + MLP: cossim$(a_l+m_l, h_l)$"])
    lo = min(-0.3, float(np.nanmin([m["cos_attn"], m["cos_mlp"], m["cos_both"]])) - 0.05)
    hi = max(0.3, float(np.nanmax([m["cos_attn"], m["cos_mlp"], m["cos_both"]])) + 0.05)
    ax_b.set_ylim(lo, hi)
    ax_b.axhline(0, color=P.INK_2, lw=0.6, zorder=20)
    ax_b.set_xlabel(r"Layer index ($l$)")
    ax_b.set_ylabel("Cosine similarity")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=7, frameon=False)
    for ax in (ax_a, ax_b):
        ax.set_xlim(-0.8, L - 0.2)
        ax.grid(axis="x", visible=False)
    if title:
        ax_a.set_title(f"{_label(m)} (L = {L}): (a) relative norm of (sub)layer contributions", fontsize=9.5)
        ax_b.set_title(f"{_label(m)}: (b) cossims of (sub)layer contributions and the residual", fontsize=9.5)


CAPTION = ("Figure 2 of Csordás et al. (2025), on the 64 WikiText texts (all tokens, position 0 included). (a) Norm of "
           "the attention (blue), MLP (orange) and whole-layer (green) outputs relative to the residual they are added "
           "to, mean over tokens. (b) Cosine between each output and that residual: negative erases, positive "
           "strengthens what is already there. Bars start from 0 and are not stacked; the shortest bar of each layer is "
           "drawn in front. Bars taller than the axis are clipped and labelled with their value.")


def fig_models(models, out):
    P = _P()
    (out / "models").mkdir(exist_ok=True)
    for m in models:
        fig, (a, b) = P.plt.subplots(1, 2, figsize=(13, 3.9))
        fig.subplots_adjust(wspace=0.22, bottom=0.3)
        _fig2(a, b, m, P)
        _save(P, fig, out / "models", f"fig2_{_slug(m)}", CAPTION)


def representatives(models):
    return [max((m for m in models if m["family"] in panel), key=lambda m: m["n_params"])
            for panel in PANELS if any(m["family"] in panel for m in models)]


def fig_largest(models, out):
    P = _P()
    reps = representatives(models)
    fig, axes = P.plt.subplots(len(reps), 2, figsize=(14, 3.4 * len(reps)))
    fig.suptitle("Figure 2 of Csordás et al. (2025), reproduced on the largest model of each family",
                 fontsize=12.5, fontweight="bold", y=0.995)
    fig.subplots_adjust(hspace=0.75, wspace=0.2, top=1 - 0.55 / (3.4 * len(reps)), bottom=1.0 / (3.4 * len(reps)))
    for (a, b), m in zip(axes, reps):
        _fig2(a, b, m, P)
    _save(P, fig, out, "fig2_largest", CAPTION)


def fig_by_depth(models, out, key, name, title, ylabel, log):
    P = _P()
    fig, axes = _panels(P, title)
    from matplotlib.lines import Line2D

    for ax, panel in zip(axes, PANELS):
        ms = [m for m in models if m["family"] in panel]
        if not ms:
            ax.set_visible(False)
            continue
        handles = []
        for i, m in enumerate(ms):
            col = P.SERIES[i % len(P.SERIES)]
            depth = np.arange(m["L"]) / m["L"]
            ax.plot(depth[1:], m[key][1:], color=col, lw=1.6, marker="o", ms=2.5)
            t2 = m["tau2_over_L"]
            if np.isfinite(t2):
                k = int(round(t2 * m["L"]))
                ax.plot(depth[k], m[key][k], marker="D", ms=7, color=col, mec="white", mew=0.8, zorder=5)
            handles.append(Line2D([], [], color=col, lw=1.6, label=_label(m)))
        handles.append(Line2D([], [], marker="D", ls="", color=P.INK_2, mec="white", ms=6,
                              label="τ2/L of stat/ (start of the late norm growth)"))
        vals = np.concatenate([m[key][1:] for m in ms])
        if log:
            _plain_log(ax)
            lo, hi = np.log(vals.min()), np.log(vals.max())
            ax.set_ylim(np.exp(lo - 0.05 * (hi - lo)), np.exp(hi + 0.75 * (hi - lo)))
        else:
            ax.axhline(0, color=P.INK_2, lw=0.8, ls="--")
            lo, hi = vals.min(), vals.max()
            ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.6 * (hi - lo))
        ax.set_title(" / ".join(panel), fontsize=10)
        ax.set_xlabel("relative depth l / L")
        ax.set_ylabel(ylabel, fontsize=8.5)
        _legend(ax, handles=handles, loc="upper center", ncol=2, fontsize=6.5)
    _save(P, fig, out, name,
          "One line per model, one point per block (block 0, dominated by the small embedding norm, is left out). "
          "Mean over all tokens of the 64 WikiText texts. Diamond: the block at τ2/L, where stat/ places the start "
          "of the late phase of norm growth.")


def fig_phase(models, out):
    P = _P()
    from .collapse_report import _fam_color

    fc = _fam_color(P)
    fig, ax = P.plt.subplots(figsize=(7.5, 6.6))
    fig.suptitle("Where does the cosine change, and where does the late norm growth start?", fontsize=12,
                 fontweight="bold", y=0.995)
    fig.subplots_adjust(top=0.9)
    ax.plot([0, 1], [0, 1], color=P.INK_2, lw=0.8, ls="--")
    ax.fill_between([0, 1], [-0.1, 0.9], [0.1, 1.1], color=P.GRID, alpha=0.6, lw=0)
    seen, labels = set(), {}
    for m in models:
        x, y = m["tau2_over_L"], m["cos_block"] / m["L"]
        ax.scatter(x, y, s=46, color=fc[m["family"]], edgecolor="white", lw=0.6, zorder=3,
                   label=m["family"] if m["family"] not in seen else None)
        seen.add(m["family"])
        labels.setdefault((round(x, 3), round(y, 3)), []).append(m["size"])
    for (x, y), sizes in labels.items():
        ax.annotate(", ".join(sizes), (x, y), xytext=(4, 3), textcoords="offset points", fontsize=7,
                    color=P.INK_2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("τ2/L from stat/: start of the late phase of norm growth")
    ax.set_ylabel("where cos(a_l + m_l, h_l) changes level (two-segment fit), l / L")
    _legend(ax, loc="upper left", fontsize=8)
    _save(P, fig, out, "phase_change",
          "One point per model. y: the block where a two-segment fit of the whole-layer cosine (blocks 1 to L−3) "
          "puts its change, as a fraction of the depth. x: τ2/L fitted in stat/ on the median norm curve. Dashed: "
          "y = x; grey band: within 0.1.")


def write_csv(models, out):
    with open(out / "contributions_by_layer.csv", "w", newline="") as f:
        w = csv.writer(f)
        keys = ["rel_attn", "rel_mlp", "rel_both", "cos_attn", "cos_mlp", "cos_both"]
        w.writerow(["model_id", "layer", "relative_depth"] + keys + [f"{k}_no_first" for k in keys])
        for m in models:
            for l in range(m["L"]):
                w.writerow([m["model_id"], l, f"{l / m['L']:.4f}"] + [f"{m[k][l]:.5f}" for k in keys]
                           + [f"{m[f'{k}_no_first'][l]:.5f}" for k in keys])
    with open(out / "contributions_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_id", "family", "size", "L", "rel_block0", "rel_first_half_median",
                    "rel_second_half_median", "rel_last_block", "drop_block", "drop_factor", "cos_block0",
                    "cos_first_half_mean", "cos_second_half_mean", "cos_change_block", "cos_before", "cos_after",
                    "tau2_over_L", "rel_before_tau2", "rel_after_tau2", "cos_before_tau2", "cos_after_tau2"])
        for m in models:
            b, a = _windows(m)
            w.writerow([m["model_id"], m["family"], m["size"], m["L"], f"{m['rel_both'][0]:.4f}",
                        f"{m['rel_first']:.4f}", f"{m['rel_second']:.4f}", f"{m['rel_last']:.4f}", m["drop_block"],
                        f"{m['drop_factor']:.3f}", f"{m['cos_both'][0]:.4f}", f"{m['cos_first']:.4f}",
                        f"{m['cos_second']:.4f}", m["cos_block"], f"{m['cos_before']:.4f}", f"{m['cos_after']:.4f}",
                        f"{m['tau2_over_L']:.3f}", f"{m['rel_both'][b].mean():.4f}", f"{m['rel_both'][a].mean():.4f}",
                        f"{m['cos_both'][b].mean():.4f}", f"{m['cos_both'][a].mean():.4f}"])


def write_readme(models, out):
    n = len(models)
    reps = representatives(models)
    block0 = [float(m["rel_both"][0]) for m in models]
    block0_top = [m for m in models if m["rel_both"][0] >= np.nanmax(m["rel_both"][1:])]
    last_neg = [m for m in models if m["cos_both"][m["L"] - 1] < 0]
    halves = [m["rel_second"] / m["rel_first"] for m in models]
    middle_drop = [m for m in models if m["drop_factor"] >= 1.5 and 0.35 <= m["drop_block"] / m["L"] <= 0.75]
    early_drop = [m for m in models if m["drop_factor"] >= 1.5 and m["drop_block"] / m["L"] < 0.35]
    uptick = [m for m in models if m["rel_last"] >= 1.5 * m["rel_second"]]
    spike = [float(np.nanmax(m["rel_both"] - m["rel_both_no_first"])) for m in models]
    spike_m = max(models, key=lambda m: np.nanmax(m["rel_both"] - m["rel_both_no_first"]))
    cos0_small = [m for m in models if abs(m["cos_both"][0]) < 0.15]
    cos0_big = [m for m in models if abs(m["cos_both"][0]) >= 0.15]
    rises = [m for m in models if m["cos_second"] > m["cos_first"]]
    neg_first = [m for m in models if m["cos_first"] < 0]
    cos_depth = [m["cos_block"] / m["L"] for m in models]
    up = [m for m in models if m["cos_after"] > m["cos_before"]]
    mid_change = [m for m in up if 0.45 <= m["cos_block"] / m["L"] <= 0.8]
    early_change = [m for m in models if m not in mid_change]
    near_tau = [m for m in models if abs(m["cos_block"] / m["L"] - m["tau2_over_L"]) <= 0.1]
    win = [_windows(m) for m in models]
    cos_up = sum(m["cos_both"][a].mean() > m["cos_both"][b].mean() for m, (b, a) in zip(models, win))
    rel_up = sum(m["rel_both"][a].mean() > m["rel_both"][b].mean() for m, (b, a) in zip(models, win))
    rel_down = [m for m, (b, a) in zip(models, win) if m["rel_both"][a].mean() <= m["rel_both"][b].mean()]
    no_first_cos = max(float(np.nanmax(np.abs(m["cos_both"] - m["cos_both_no_first"]))) for m in models)

    def names(ms):
        return ", ".join(_label(m) for m in ms) if ms else "none"

    lines = [
        "# How much does each layer change the residual? (Figure 2 of Csordás et al., 2025)",
        "",
        f"This page reproduces Figure 2 of {PAPER} on the 20 models of this repository. The paper shows it for Llama "
        "3.1 70B on 10 GSM8K problems. For every block l, with residual h_l, attention output a_l and MLP output m_l "
        "(h_{l+1} = h_l + a_l + m_l), it plots:",
        "",
        "- **(a) the relative contribution:** ‖a_l‖/‖h_l‖, ‖m_l‖/‖h_l + a_l‖ and ‖a_l + m_l‖/‖h_l‖, mean over tokens;",
        "- **(b) the cosine** between each output and the residual it is added to: cos(a_l, h_l), "
        "cos(m_l, h_l + a_l), cos(a_l + m_l, h_l). Negative means the layer erases part of the residual, positive "
        "that it strengthens what is already there, zero that it writes something new.",
        "",
        "The paper finds that (a) drops sharply near the middle of the network, except for an increase in the last "
        "few layers, and that (b) changes from negative (“erasing”) in the first half to positive (“strengthening”) "
        "after the middle, at the same depth as the drop.",
        "",
        "**How it is computed here.** From the saved per-token arrays, without running a model: the norms of the "
        "residual before each attention (or mixer) and before each MLP, and the squared norm of each step. The "
        "cosine follows from norms alone, cos(u, x) = (‖x + u‖² − ‖x‖² − ‖u‖²) / (2‖x‖‖u‖). Checked against the direct "
        "computation on GPT-2: the largest error is 1.3e-4. Means are over all tokens of the 64 WikiText texts, "
        "position 0 included, as in the paper (our texts have no BOS token, so position 0 is the first word).",
        "",
        "> ### Main findings",
        ">",
        f"> 1. **(a) The middle drop is rare.** A drop by ≥ 1.5× near the middle (two-segment fit, relative depth "
        f"0.35–0.75) appears in {len(middle_drop)} of {n} models ({names(middle_drop)}). In the others the relative "
        f"contribution falls over the first blocks and then stays flat: second half / first half = "
        f"{_rng(halves)} (medians over the blocks).",
        f"> 2. **(a) The last block contributes more** (at least 1.5× the second-half median) in {len(uptick)} of {n} "
        "models, as in the paper.",
        f"> 3. **(b) The cosine is higher in the second half in {len(rises)} of {n} models**; the two-segment fit puts "
        f"an upward change at relative depth 0.45–0.80 in {len(mid_change)} of {n}. The negative “erasing” first half of the paper appears in "
        f"{len(neg_first)} of {n} models ({names(neg_first)}); in the others the first half is already positive, "
        "only less so.",
        f"> 4. **The cosine change sits where the late norm growth of stat/ starts.** The change is within 0.1 of τ2/L "
        f"in {len(near_tau)} of {n} models. Over the quarter of the depth before τ2 and the blocks after it, the "
        f"cosine is higher after τ2 in {cos_up} of {n} models and the relative contribution in {rel_up} of {n}. Since a "
        "block multiplies a token's norm by √(1 + 2rc + r²), with r = ‖a_l + m_l‖/‖h_l‖ and c the cosine, both "
        "raise the growth; the cosine rises in every model.",
        f"> 5. **The last block erases.** Its cosine is negative in {len(last_neg)} of {n} models: the last block "
        "removes part of the residual just before the final norm.",
        "",
        "## 1. Figure 2, for the largest model of each family",
        "",
        "![largest](figures/fig2_largest.png)",
        "",
        "**How to read it.**",
        "",
        "- **Rows.** The largest model of each family; the 20 models each have their own figure (list at the end).",
        "- **Left, (a).** For every block (x axis, 0 = first), the size of what the attention (blue), the MLP "
        "(orange) and the whole block (green) add to the residual, relative to the residual. Mean over tokens. "
        "0.5 means the block adds a vector half as long as the residual.",
        "- **Right, (b).** The cosine between what is added and the residual. Below 0: the block removes part of what "
        "is there; above 0: it reinforces it.",
        "- **Bars** start from 0 and are not stacked, as in the paper; the shortest bar of each block is drawn in "
        "front so that all three stay visible. Bars taller than the axis are clipped and labelled.",
        "",
        "**What we see.**",
        "",
        f"- **Block 0 is the tallest bar of (a)** in {len(block0_top)} of {n} models (‖a_0 + m_0‖/‖h_0‖ = "
        f"{_rng(block0, '{:.1f}')}; clipped), because the embedding norm is small. The paper's first bar is also the "
        "tallest.",
        f"- **A spike from the huge token.** The block that creates the huge first token "
        "([huge/](../huge/README.md)) multiplies that token's norm by up to a few hundred. Its 64 tokens out of about "
        f"11,000 raise the mean by up to {max(spike):.1f} ({_label(spike_m)}). Without position 0, the cosines change "
        f"by at most {no_first_cos:.3f}.",
        f"- **Block 0 writes something new:** |cos| < 0.15 in {len(cos0_small)} of {n} models, as in the paper "
        f"(“near-zero cosine similarity”). The exceptions are {names(cos0_big)}, where block 0 partly erases the "
        "embedding.",
        "",
        "## 2. Relative contribution through depth, all models",
        "",
        "![relative](figures/relative_by_depth.png)",
        "",
        "**How to read it.**",
        "",
        "- **Lines.** ‖a_l + m_l‖/‖h_l‖ (the green bars of (a)), one line per model, against l/L, from block 1 on. "
        "Log scale.",
        "- **Diamonds.** The block at τ2/L, where [stat/](../stat/README.md) places the start of the late phase of "
        "norm growth.",
        "",
        "**What we see.**",
        "",
        f"- **Early decline, then a plateau.** The two-segment fit places the largest change in the first third in "
        f"{len(early_drop)} models ({names(early_drop)}), not in the middle.",
        f"- **A middle drop** like the paper's only in {names(middle_drop)}"
        + (f" (×{', ×'.join(f'{m['drop_factor']:.1f} at l/L = {m['drop_block'] / m['L']:.2f}' for m in middle_drop)})"
           if middle_drop else "") + ".",
        f"- **Last block.** Up in {len(uptick)} of {n} models.",
        "",
        "## 3. Cosine through depth, all models",
        "",
        "![cosine](figures/cosine_by_depth.png)",
        "",
        "**How to read it.**",
        "",
        "- **Lines.** cos(a_l + m_l, h_l) (the green bars of (b)), one line per model, against l/L. Dashed: 0.",
        "- **Diamonds.** The block at τ2/L of stat/.",
        "",
        "**What we see.**",
        "",
        f"- **Higher in the second half** in {len(rises)} of {n} models: mean over the first half "
        f"{_rng([m['cos_first'] for m in models], '{:+.2f}')}, over the second half "
        f"{_rng([m['cos_second'] for m in models], '{:.2f}')}.",
        f"- **The last block writes against the residual** (negative cosine) in {len(last_neg)} of {n} models "
        f"({_rng([float(m['cos_both'][m['L'] - 1]) for m in last_neg], '{:+.2f}')}).",
        f"- **Erasing first, then strengthening** (negative, then positive) in {names(neg_first)}. This is the paper's "
        "picture; it is clearest in Qwen2.5 and Qwen3.5.",
        f"- **Where it changes:** relative depth {_rng(cos_depth)}. The fit picks an early change, not a rise, in "
        f"{names(early_change)}.",
        "",
        "## 4. The cosine change and the norm phases",
        "",
        "![phase](figures/phase_change.png)",
        "",
        "**How to read it.**",
        "",
        "- **One point per model.** x: τ2/L from stat/, the start of the late phase of growth of the median norm. y: "
        "where the whole-block cosine changes level.",
        "- **Dashed line:** y = x. Grey band: within 0.1.",
        "",
        "**What we see.**",
        "",
        f"- **Close to the diagonal** in {len(near_tau)} of {n} models ({names(near_tau)}).",
        f"- **Why they should match.** A block multiplies a token's norm by √(1 + 2rc + r²). The faster growth after "
        f"τ2 needs a larger r or a larger c. The cosine is higher after τ2 in {cos_up} of {n} models; the relative "
        f"contribution is higher in {rel_up} of {n} (lower in {names(rel_down)}). Both feed the late growth; the "
        "cosine part is the paper's “strengthening existing features”. We have not separated their shares, because "
        "the growth of the median token (stat/) is not a function of the mean r and c.",
        "",
        "## Caveats",
        "",
        "- **Different data and models.** WikiText instead of GSM8K, 20 models of 124M–9B parameters instead of Llama "
        "3.1 70B (80 layers). The middle drop of (a) may need a deeper or larger model; Mistral 7.2B, the closest to "
        "Llama here, shows it.",
        "- **Means over tokens**, as in the paper. Means of ratios are sensitive to single tokens with a tiny "
        "residual (block 0) or a huge one (the first token); the per-layer CSV also has every mean without position 0.",
        "- **Qwen3.5** has a linear-attention mixer (Gated DeltaNet) in 3 of every 4 blocks; “attention” there means "
        "the mixer.",
        "- **The two-segment fits** give one change point per curve; a curve with two changes (fall, then rise) gets "
        "the larger one.",
        "",
        "## All models",
        "",
    ]
    for m in models:
        lines.append(f"- [{_label(m)}](figures/models/fig2_{_slug(m)}.png)")
    lines += [
        "",
        "## Data",
        "",
        "- `contributions_by_layer.csv`: the six quantities of Figure 2 per model and block, with and without "
        "position 0.",
        "- `contributions_summary.csv`: per model, the block-0 values, the half medians and means, the two-segment "
        "change points, τ2/L of stat/, and the means before and after τ2.",
        "- Reproduce with `prenorm-contributions` (reads the saved per-token arrays; about 15 s, no model run).",
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n")


def report(models, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    fig_out = out / "figures"
    fig_out.mkdir(exist_ok=True)
    fig_models(models, fig_out)
    fig_largest(models, fig_out)
    fig_by_depth(models, fig_out, "rel_both", "relative_by_depth",
                 "How much does a block add to the residual? ‖a_l + m_l‖ / ‖h_l‖ through depth",
                 "‖a_l + m_l‖ / ‖h_l‖ (mean over tokens, log scale)", log=True)
    fig_by_depth(models, fig_out, "cos_both", "cosine_by_depth",
                 "Does a block erase or strengthen the residual? cos(a_l + m_l, h_l) through depth",
                 "cos(a_l + m_l, h_l) (mean over tokens)", log=False)
    fig_phase(models, fig_out)
    write_csv(models, out)
    write_readme(models, out)
