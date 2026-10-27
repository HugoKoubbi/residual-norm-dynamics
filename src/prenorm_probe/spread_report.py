"""Figures and plain-language page for ``prenorm-spread`` (``spread/``)."""

from __future__ import annotations

import collections
import csv
from pathlib import Path

import numpy as np

from .collapse_report import _P, _fam_color, _legend, _panels, _plain_log, _save
from .spread import HUGE
from .stat import FAMILIES, PANELS


def _label(m):
    return f"{m['family']} {m['size']}"


def _rng(vals, fmt="{:.2f}"):
    vals = [v for v in vals if np.isfinite(v)]
    a, b = fmt.format(min(vals)), fmt.format(max(vals))
    return a if a == b else (f"{a}–{b}" if min(vals) >= 0 else f"{a} to {b}")


def pct(var):
    return 100 * (np.exp(np.sqrt(np.clip(var, 0, None))) - 1)


def fig_variance(models, out):
    P = _P()
    fig, axes = _panels(P, "How different are the norms of the tokens? Variance of log‖x‖ across tokens, at every depth")
    fig.subplots_adjust(wspace=0.55)
    for ax, panel in zip(axes, PANELS):
        ms = [m for m in models if m["family"] in panel]
        if not ms:
            ax.set_visible(False)
            continue
        for i, m in enumerate(ms):
            col = P.SERIES[i % len(P.SERIES)]
            ax.fill_between(m["depth"], m["var_ci"][:, 0], m["var_ci"][:, 1], color=col, alpha=0.15, lw=0)
            ax.plot(m["depth"], m["var_log"], color=col, lw=2, label=f"{_label(m)} (L={m['L']})")
        ax.set_yscale("log")
        lo = min(min(m["var_log"].min(), m["var_ci"][:, 0].min()) for m in ms)
        hi = max(max(m["var_log"].max(), m["var_ci"][:, 1].max()) for m in ms)
        ax.set_ylim(max(lo, 1e-4) * 0.8, hi * 4)          # headroom on the log scale for the legend
        from matplotlib.ticker import FuncFormatter, NullFormatter

        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        sec = ax.secondary_yaxis("right", functions=(lambda v: pct(v), lambda q: np.log1p(np.clip(q, 0, None) / 100) ** 2))
        sec.set_ylabel("typical deviation from the typical norm (%)", fontsize=7.5)
        from matplotlib.ticker import FixedLocator

        sec.yaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50, 100]))
        sec.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"±{v:.0f}%"))
        sec.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(" / ".join(panel), fontsize=10)
        ax.set_xlabel("relative depth (fraction of the layers)")
        ax.set_ylabel("variance of log‖x‖ across tokens", fontsize=8.5)
        ax.set_xlim(0, 1)
        _legend(ax, fontsize=7, loc="upper left")
    _save(P, fig, out, "norm_variance_by_depth",
          "At every block input (0 = embedding, 1 = input of the final normalisation): variance over all tokens of the 64 "
          "WikiText texts (position 0 excluded) of the natural logarithm of the token's norm. Band: 95% interval from "
          "resampling whole texts. Log scale. Right axis: the same as a typical deviation, e^σ − 1 with σ the standard "
          "deviation (±10% means a typical token's norm is about 10% above or below the typical norm).")


def fig_bulk_tail(models, out):
    P = _P()
    fc = _fam_color(P)
    fig, axes = P.plt.subplots(1, 2, figsize=(15, 5.6))
    fig.subplots_adjust(wspace=0.25)
    seen = set()
    for m in models:
        lab = m["family"] if m["family"] not in seen else None
        seen.add(m["family"])
        axes[0].plot(m["depth"], m["p90_p10"], color=fc[m["family"]], lw=1.3, alpha=0.85, label=lab)
        axes[1].plot(m["depth"], m["max_over_median"], color=fc[m["family"]], lw=1.3, alpha=0.85)
    axes[0].set_ylabel("90th percentile / 10th percentile of ‖x‖")
    axes[0].set_title("A. The bulk: how far apart ordinary tokens are", fontsize=10.5)
    axes[1].set_yscale("log")
    _plain_log(axes[1])
    axes[1].axhline(HUGE, color=P.INK, ls=":", lw=1)
    axes[1].text(0.01, HUGE * 1.12, f"{HUGE:g}× the median", fontsize=8, color=P.INK_2)
    axes[1].set_ylabel("largest ‖x‖ / median ‖x‖")
    axes[1].set_title("B. The tail: the single largest token", fontsize=10.5)
    for ax in axes:
        ax.set_xlabel("relative depth (fraction of the layers)")
        ax.set_xlim(0, 1)
    _legend(axes[0], fontsize=8, loc="upper left")
    fig.suptitle("Two kinds of spread: a narrow bulk, and a few huge tokens in some models", fontsize=12.5,
                 fontweight="bold", y=1.02)
    _save(P, fig, out, "norm_bulk_and_tail",
          "A: ratio of the 90th to the 10th percentile of the token norms at each depth (1 = all tokens equal). B: largest "
          "norm divided by the median norm, log scale; dotted: 10×. Position 0 excluded. One line per model, colour = "
          "family.")


def fig_other(models, out):
    P = _P()
    fc = _fam_color(P)
    fig, axes = P.plt.subplots(1, 3, figsize=(17, 5.4))
    fig.subplots_adjust(wspace=0.28)
    specs = [("update", "A. Size of the update ‖Δx‖"), ("angle", "B. Angle turned in one block"),
             ("relstep", "C. Relative step ‖Δx‖ / ‖x‖")]
    seen = set()
    for ax, (key, title) in zip(axes, specs):
        for m in models:
            lab = m["family"] if (m["family"] not in seen and key == "update") else None
            if key == "update":
                seen.add(m["family"])
            ax.plot(m["step_depth"], m[f"var_log_{key}"], color=fc[m["family"]], lw=1.2, alpha=0.85, label=lab)
        ax.set_yscale("log")
        from matplotlib.ticker import FuncFormatter, NullFormatter

        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("relative depth (block t / L)")
        ax.set_ylabel("variance of the log across tokens", fontsize=9)
        ax.set_xlim(0, 1)
    _legend(axes[0], fontsize=8, loc="upper right")
    fig.suptitle("The same variance for the updates: how differently each block treats the tokens", fontsize=12.5,
                 fontweight="bold", y=1.02)
    _save(P, fig, out, "variance_other_quantities",
          "For every block t (x-axis t/L), variance across tokens of the logarithm of A: ‖x_t − x_(t−1)‖; B: the angle "
          "between x_(t−1) and x_t; C: ‖x_t − x_(t−1)‖ / ‖x_(t−1)‖. Position 0 excluded. Log scale. One line per model.")


def fig_sources(models, out):
    P = _P()
    fc = _fam_color(P)
    fig, axes = P.plt.subplots(1, 3, figsize=(17, 5.4), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    specs = [("src_token", "A. Which token it is"), ("src_position", "B. Where it is in the text"),
             ("src_text", "C. Which text it is in")]
    seen = set()
    for ax, (key, title) in zip(axes, specs):
        for m in models:
            lab = m["family"] if (m["family"] not in seen and key == "src_token") else None
            if key == "src_token":
                seen.add(m["family"])
            ax.plot(m["depth"], 100 * m[key], color=fc[m["family"]], lw=1.2, alpha=0.85, label=lab)
        ax.axhline(0, color=P.INK_2, lw=0.8)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("relative depth (fraction of the layers)")
        ax.set_xlim(0, 1)
        ax.set_ylim(-5, 105)
    axes[0].set_ylabel("share of the variance of log‖x‖ explained (%)")
    _legend(axes[0], fontsize=8, loc="lower left")
    fig.suptitle("What makes a token's norm larger or smaller than the others?", fontsize=12.5, fontweight="bold",
                 y=1.02)
    _save(P, fig, out, "variance_sources",
          "Share of the variance of log‖x‖ across tokens explained by grouping the tokens, as an unbiased ω² of a "
          "one-way analysis of variance (can be slightly negative when a grouping explains nothing). A: by token id "
          "(ids with at least 3 occurrences); B: by position in the text (bins 1, 2–3, 4–7, ..., 256–511); C: by text "
          "(64 texts). The three groupings overlap, so the shares do not add up.")


def _cv_axis(ax):
    """Right axis: Var/E² read as the standard deviation in % of the mean."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    sec = ax.secondary_yaxis("right", functions=(lambda v: 100 * np.sqrt(np.clip(v, 0, None)),
                                                 lambda q: (np.clip(q, 0, None) / 100) ** 2))
    sec.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500]))
    sec.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    sec.yaxis.set_minor_formatter(NullFormatter())
    sec.set_ylabel("standard deviation / mean", fontsize=8)


def fig_concentration(models, out):
    from matplotlib.lines import Line2D

    P = _P()
    fig, axes = _panels(P, "How concentrated are the norms? Var/E² of ‖x‖ across tokens, at every depth")
    fig.subplots_adjust(wspace=0.6)
    for ax, panel in zip(axes, PANELS):
        ms = [m for m in models if m["family"] in panel]
        if not ms:
            ax.set_visible(False)
            continue
        dashed = False
        for i, m in enumerate(ms):
            col = P.SERIES[i % len(P.SERIES)]
            ax.fill_between(m["depth"], m["rel_var_ci"][:, 0], m["rel_var_ci"][:, 1], color=col, alpha=0.15, lw=0)
            ax.plot(m["depth"], m["rel_var"], color=col, lw=2, label=f"{_label(m)} (L={m['L']}, d={m['width']})")
            if m["huge_mask"].any():
                ax.plot(m["depth"], m["rel_var_bulk"], color=col, lw=1.5, ls="--")
                dashed = True
        _plain_log(ax, subs=(1.0,))
        lo = min(min(m["rel_var_bulk"].min(), m["rel_var_ci"][:, 0].min()) for m in ms)
        hi = max(m["rel_var_ci"][:, 1].max() for m in ms)
        ax.set_ylim(lo * 0.7, hi * 30)                   # headroom on the log scale for the legend
        _cv_axis(ax)
        ax.set_title(" / ".join(panel), fontsize=10)
        ax.set_xlabel("relative depth (fraction of the layers)")
        ax.set_ylabel("Var / E² of ‖x‖ across tokens", fontsize=8.5)
        ax.set_xlim(0, 1)
        h, lab = ax.get_legend_handles_labels()
        if dashed:
            h.append(Line2D([], [], color=P.INK, lw=1.5, ls="--"))
            lab.append(f"dashed: without huge tokens (> {HUGE:g}× median)")
        ax.legend(h, lab, fontsize=7, loc="upper left", frameon=False)
    _save(P, fig, out, "norm_concentration_by_depth",
          "Var/E² = variance of ‖x‖ over all tokens of the 64 WikiText texts (position 0 excluded) divided by the square "
          "of its mean, i.e. (standard deviation / mean)²: a scale-free measure of concentration (Var/E would grow with "
          "the norm). Band: 95% interval from resampling whole texts. Dashed: the same without the huge tokens, in the "
          "models that have some. Log scale; right axis: the same as standard deviation / mean. For random vectors with "
          f"d independent Gaussian coordinates, Var/E² ≈ 1/(2d), between {1 / (2 * max(m['width'] for m in models)):.1e} "
          f"and {1 / (2 * min(m['width'] for m in models)):.1e} for these widths.")


def huge_rows(models):
    import json

    from transformers import AutoTokenizer

    from .config import resolve_path

    lock = json.load(open(resolve_path("models.lock.json")))["models"]
    rows = []
    for m in models:
        L = m["L"]
        hm = m["huge_mask"][1:L].any(0)
        if not hm.any():
            continue
        tok = AutoTokenizer.from_pretrained(lock[m["model_id"]]["snapshot_path"])
        top = collections.Counter(tok.decode([int(i)]) or tok.convert_ids_to_tokens(int(i))
                                  for i in m["ids"][hm]).most_common(4)
        layers = np.nonzero(m["huge_mask"][1:L].any(1))[0] + 1
        rows.append(dict(model=_label(m), n=int(hm.sum()), share=float(hm.mean()), peak=float(m["max_over_median"][1:L].max()),
                         first=int(layers.min()), last=int(layers.max()), L=L,
                         pos_med=float(np.median(m["pos"][hm])), top=top,
                         at_output=int(m["huge_mask"][L].sum()), out_ratio=float(m["max_over_median"][L])))
    return rows


def show(t):
    t = t.replace("\n", "\\n").replace("|", "\\|").replace("`", "ˋ").replace(" ", "␣")
    return f"`{t}`" if t else "`(empty)`"


def write_readme(models, out, huge):
    n = len(models)
    mid = {m["model_id"]: slice(1, m["L"]) for m in models}
    v_mid = [float(np.median(m["var_log"][mid[m["model_id"]]])) for m in models]
    v0 = [float(m["var_log"][0]) for m in models]
    v_out = [float(m["var_log"][m["L"]]) for m in models]
    last_wider = sum(m["var_log"][m["L"]] > m["var_log"][m["L"] - 1] for m in models)
    bulk = [float(np.median(m["p90_p10"][mid[m["model_id"]]])) for m in models]
    tok0 = [m for m in models if m["family"] != "GPT-2"]
    gpt = [m for m in models if m["family"] == "GPT-2"]
    src = {k: [float(np.nanmedian(m[k][mid[m["model_id"]]])) for m in models] for k in ("src_token", "src_position", "src_text")}
    src_out = [float(m["src_token"][m["L"]]) for m in models]
    tok_ok = [v for v in src["src_token"] if v >= 0.1]
    pooled = collections.Counter()
    for h in huge:
        for t, c in h["top"]:
            pooled[t] += c
    common_txt = ", ".join(show(t) for t, _ in pooled.most_common(5))
    upd = {k: [float(np.median(m[f"var_log_{k}"][1:])) for m in models] for k in ("update", "angle", "relstep")}
    ratio_upd = [u / v for u, v in zip(upd["update"], v_mid)]
    wide = [m for m in models if (m["p90_p10"][int(0.66 * m["L"]):m["L"]] > 2).any()]
    huge_models = {h["model"] for h in huge}
    # Concentration Var/E² (scale-free), with and without the huge tokens.
    rb = [float(np.median(m["rel_var_bulk"][mid[m["model_id"]]])) for m in models]
    gauss = [v * 2 * m["width"] for v, m in zip(rb, models)]
    hm = [m for m in models if m["huge_mask"][1:m["L"]].any()]
    clean = [i for i, m in enumerate(models) if not m["huge_mask"][1:m["L"]].any()]
    log_ratio = [rb[i] / v_mid[i] for i in clean]
    blow = {_label(m): float((m["rel_var"][1:m["L"]] / m["rel_var_bulk"][1:m["L"]]).max()) for m in hm}
    top_all = max(hm, key=lambda m: m["rel_var"][1:m["L"]].max())
    top_t = 1 + int(np.argmax(top_all["rel_var"][1:top_all["L"]]))
    top_all_v = float(top_all["rel_var"][top_t])
    trend = {}
    for m in models:
        q = max(1, m["L"] // 4)
        r = np.median(m["rel_var_bulk"][m["L"] - q:m["L"]]) / np.median(m["rel_var_bulk"][1:1 + q])
        trend[_label(m)] = "down" if r < 0.9 else ("up" if r > 1.1 else "flat")
    up = [k for k, v in trend.items() if v == "up"]
    flat = [k for k, v in trend.items() if v == "flat"]

    def cv(v):
        return 100 * np.sqrt(v)

    lines = [
        "# How different are the tokens? The variance of the norms through depth",
        "",
        "The other pages follow the **median** token: its norm ([stat/](../stat/README.md)), its updates and its "
        "direction. This page looks at the **spread around it**: at each depth, how different the norms of the "
        f"tokens are, what the extreme tokens are, and what makes a token larger or smaller than the others. It covers "
        f"all {n} models, on the per-token arrays of the 64 WikiText texts already measured (no model is re-run). The "
        "first token of each text (position 0, the attention sink) is left out, as elsewhere.",
        "",
        "**Why the variance of the logarithm.** Norms grow by factors of 10 to 1000 through depth, so the variance "
        "of ‖x‖ itself would mostly follow the growth of the median. The variance of log‖x‖ measures *relative* "
        "differences and does not depend on the scale. Its square root σ reads as a percentage: a typical token is "
        "about e^σ − 1 above or below the typical norm. For example, a variance of 0.01 is ±11% and 0.1 is ±37%.",
        "",
        "> ### Main findings",
        ">",
        f"> 1. **Tokens have similar norms at every depth.** In the middle of the network the variance of log‖x‖ is "
        f"{_rng(v_mid, '{:.3f}')} (median over layers), a typical deviation of ±{min(pct(v) for v in v_mid):.0f}% to "
        f"±{max(pct(v) for v in v_mid):.0f}%. All tokens grow together; the spread does not grow with the norm.",
        f"> 2. **The last block widens the spread** in {last_wider} of {n} models: the variance at the output is "
        f"{_rng(v_out, '{:.3f}')}.",
        f"> 3. **A few huge tokens, in {len(huge)} of {n} models.** They are up to {max(h['peak'] for h in huge):.0f}× "
        f"the median norm and at most {max(100 * h['share'] for h in huge):.1f}% of the tokens, but they can dominate "
        f"the variance. Most are very common, low-meaning tokens (most frequent: {common_txt}); in Qwen2.5-7B they are "
        "the second token of a text. This matches the \"massive activations\" described in the literature.",
        f"> 4. **A token's norm is mostly set by which token it is.**",
        f">    - **At the embedding** this is exact in every model except GPT-2 "
        f"({_rng([100 * m['src_token'][0] for m in tok0], '{:.0f}')}% of the variance; "
        f"{_rng([100 * m['src_token'][0] for m in gpt], '{:.0f}')}% in GPT-2, whose embedding adds a position vector).",
        f">    - **In the middle layers** the token's identity still explains "
        f"{_rng([100 * v for v in tok_ok], '{:.0f}')}% in {len(tok_ok)} models (median over layers), against "
        f"{_rng([100 * v for v in src['src_position']], '{:.0f}')}% for its position and "
        f"{_rng([100 * v for v in src['src_text']], '{:.0f}')}% for the text. The exception is "
        f"{', '.join(_label(m) for m, v in zip(models, src['src_token']) if v < 0.1)}, where the huge tokens dominate "
        "the variance and identity explains almost none of it.",
        f"> 5. **Relative to their size, the norms are concentrated, but much less than random vectors.** Without the "
        f"huge tokens, Var/E² (variance / squared mean) is {_rng(rb, '{:.3f}')} in the middle layers, a standard "
        f"deviation of {_rng([cv(v) for v in rb], '{:.0f}')}% of the mean. That is {_rng(gauss, '{:.0f}')} times the "
        f"value for random vectors of the same width. The huge tokens raise it up to {top_all_v:.3g} "
        f"({_label(top_all)}).",
        "",
        "## 1. The variance of the norms",
        "",
        "![variance](figures/norm_variance_by_depth.png)",
        "",
        "**How to read it.**",
        "",
        "- **Panels and lines.** One panel per family and one line per model.",
        "- **Left axis:** the variance of log‖x‖ over all tokens at that depth, on a log scale. The band is a 95% "
        "interval from resampling whole texts.",
        "- **Right axis:** the same as a typical deviation: ±10% means a typical token's norm is 10% above or below "
        "the typical norm.",
        "- **The x-axis** is the depth: 0 is the embedding, 1 the input of the final normalisation.",
        "",
        "**What we see.**",
        "",
        f"- **At the embedding:** a variance of {_rng(v0, '{:.3f}')} (±{min(pct(v) for v in v0):.0f}% to "
        f"±{max(pct(v) for v in v0):.0f}%).",
        f"- **Through the network the spread stays of the same order** (variance mostly 0.005–0.1), while the median "
        "norm grows by a factor 10 to 1000 ([stat/](../stat/README.md)). The norms of most tokens grow at nearly the "
        "same rate.",
        (f"- **{', '.join(_label(m) for m in wide)}: the bulk widens in the last third** (90/10 ratio up to "
         f"{max(m['p90_p10'][int(0.66 * m['L']):m['L']].max() for m in wide):.1f}, section 2). Here the tokens "
         "really do drift apart, not just a few of them." if wide else "- **No model's bulk widens much in its last "
         "third.**"),
        f"- **Spikes are huge tokens** (section 2). They appear in the families where some layers have a few tokens with "
        "a very large norm.",
        f"- **The last block widens the spread** in {last_wider} of {n} models.",
        "",
        "## 2. The bulk and the tail",
        "",
        "![bulk and tail](figures/norm_bulk_and_tail.png)",
        "",
        "**How to read it.**",
        "",
        "- **A, the bulk:** the norm of the 90th-percentile token divided by that of the 10th-percentile token. 1.3 "
        "means the larger ordinary tokens are 30% longer than the smaller ones.",
        f"- **B, the tail:** the largest norm at that depth divided by the median, on a log scale. The dotted line is "
        f"{HUGE:g}×.",
        "",
        "**What we see.**",
        "",
        f"- **The bulk is narrow.** The 90/10 ratio is {_rng(bulk)} in the middle layers (median over layers)."
        + (f" The exception is {', '.join(_label(m) for m in wide)}, whose bulk widens in its last third." if wide else ""),
        f"- **The tail is a separate phenomenon.** In {len(huge)} models a few tokens exceed {HUGE:g}× the median in "
        "the middle layers, while the bulk stays narrow:",
        "",
        "| Model | tokens above 10× the median | largest / median | layers | median position | most common tokens |",
        "|---|---:|---:|---|---:|---|",
    ]
    for h in huge:
        lines.append(f"| {h['model']} | {h['n']} ({100 * h['share']:.2f}%) | {h['peak']:.0f}× | {h['first']}–{h['last']} "
                     f"of {h['L']} | {h['pos_med']:.0f} | {', '.join(f'{show(t)} ({c})' for t, c in h['top'])} |")
    lines += [
        "",
        "- **Which tokens.** They are mostly frequent tokens with little meaning of their own, such as articles, "
        "prepositions, digits and spaces. Models are known to give a few such tokens \"massive activations\", which "
        "act as anchors for attention, like the first token (Sun et al., 2024, *Massive Activations in Large "
        "Language Models*).",
        f"- **Where they live.** They appear inside the network, from block {min(h['first'] for h in huge)} at the earliest "
        "(the layers column gives the range for each model)."
        + (f" At the output, the largest token is only {_rng([h['out_ratio'] for h in huge], '{:.1f}')}× the median: "
           "the huge tokens are gone before the final normalisation." if all(h["at_output"] == 0 for h in huge) else
           f" {sum(h['at_output'] > 0 for h in huge)} of these models still have huge tokens at the output."),
        "- **Qwen2.5-7B** is special: its huge tokens are the second token of a text (median position 1), whatever the "
        "word. Probably the second token takes over part of the role of the first one.",
        "",
        "## 3. The variance of the updates",
        "",
        "![other](figures/variance_other_quantities.png)",
        "",
        "**How to read it.** For every block, the variance across tokens of the logarithm of A: the size of the "
        "update; B: the angle the token turns; C: the update relative to the token's length. One line per model, "
        "colour = family. Log scales.",
        "",
        "**What we see.**",
        "",
        f"- **Updates usually vary more between tokens than norms do.** The update size varies more than the norm in "
        f"{sum(r > 1 for r in ratio_upd)} of {n} models, by a factor {_rng(ratio_upd, '{:.1f}')} (median variance "
        "over blocks, update size divided by norm).",
        f"- **The other two quantities.** The angle turned has a median variance of {_rng(upd['angle'], '{:.2f}')}, "
        f"and the relative step {_rng(upd['relstep'], '{:.2f}')}. They are highest in the first blocks and, for "
        "Mistral and SmolLM2, through much of the network.",
        "- **Varying updates, similar norms.** A block can change one token a lot and another little, yet the norm, "
        "which accumulates all the updates, stays similar across tokens.",
        "",
        "## 4. What makes a token's norm larger or smaller?",
        "",
        "![sources](figures/variance_sources.png)",
        "",
        "**How to read it.**",
        "",
        "- **Each panel groups the tokens in one way,** and gives the share of the variance of log‖x‖ that the "
        "grouping explains:",
        "  - **A, which token it is:** all occurrences of the same token;",
        "  - **B, where it is in the text:** position bins;",
        "  - **C, which text it is in.**",
        "- **Values.** 100% means the grouping explains all the differences; 0 means it explains none.",
        "- **The shares overlap,** so they do not add up.",
        "",
        "**What we see.**",
        "",
        f"- **At the embedding the token decides everything**, except in GPT-2, whose position vectors explain the "
        f"rest ({_rng([100 * m['src_position'][0] for m in gpt], '{:.0f}')}% by position at depth 0).",
        f"- **Identity remains the main factor in the middle layers:** {_rng([100 * v for v in src['src_token']], '{:.0f}')}% "
        f"(median over layers). At the output it is {_rng([100 * v for v in src_out], '{:.0f}')}%. The rest comes from "
        "the context, which changes the same token's norm from one sentence to another.",
        f"- **Position and text explain little:** {_rng([100 * v for v in src['src_position']], '{:.0f}')}% and "
        f"{_rng([100 * v for v in src['src_text']], '{:.0f}')}%.",
        "- **Exception.** In models with huge tokens, the identity share drops in the layers where they appear. The "
        "same word is huge in some sentences and ordinary in others, so its identity cannot explain the variance "
        "they add.",
        "",
        "## 5. Concentration: the variance relative to the size",
        "",
        "![concentration](figures/norm_concentration_by_depth.png)",
        "",
        "**How to read it.**",
        "",
        "- **The y-axis is Var/E²:** the variance of ‖x‖ across tokens divided by the square of its mean, i.e. "
        "(standard deviation / mean)². The right axis gives standard deviation / mean. Log scale.",
        "- **Why divide by E² and not E.** Var/E keeps the unit of the norm and would grow with it through depth. "
        "Var/E² does not change when all norms are multiplied by the same factor, so it measures concentration "
        "relative to the size. By Chebyshev's inequality, a fraction at most Var/(E²ε²) of the tokens stray more than "
        "ε·E from the mean.",
        "- **Solid lines:** all tokens, with a 95% band from resampling texts.",
        f"- **Dashed lines:** without the huge tokens (above {HUGE:g}× the median at that depth), for the "
        f"{len(hm)} models that have some.",
        f"- **Reference.** For random vectors with d independent Gaussian coordinates, Var/E² ≈ 1/(2d): "
        f"{1 / (2 * max(m['width'] for m in models)):.1e} to {1 / (2 * min(m['width'] for m in models)):.1e} for "
        "these widths (d is in the legend).",
        "",
        "**What we see.**",
        "",
        f"- **Without the huge tokens, the norms are concentrated around their mean:** Var/E² = {_rng(rb, '{:.3f}')} "
        f"in the middle layers, a standard deviation of {_rng([cv(v) for v in rb], '{:.0f}')}% of the mean.",
        f"- **Much less concentrated than random vectors:** {_rng(gauss, '{:.0f}')} times 1/(2d). Section 4 shows "
        "that a large part of the differences comes from which token it is.",
        f"- **Same answer as the variance of log‖x‖** (section 1) in the {len(clean)} models without huge tokens: "
        f"their ratio is {_rng(log_ratio, '{:.2f}')}. For small spreads both measure "
        "(standard deviation / mean)².",
        f"- **Along depth** (Var/E² without the huge tokens, last quarter of the layers vs first quarter):",
        f"  - **lower**, i.e. more concentrated, in {sum(v == 'down' for v in trend.values())} of {n} models;",
        f"  - **higher** in {', '.join(up) if up else 'none'};",
        f"  - **within 10%** in {', '.join(flat) if flat else 'none'}.",
        f"- **The huge tokens destroy the concentration.** Including them multiplies Var/E² by up to "
        + ", ".join(f"{v:,.0f} ({k})" for k, v in sorted(blow.items(), key=lambda kv: -kv[1]) if v >= 2)
        + f".",
        f"  - **{_label(top_all)}** reaches Var/E² = {top_all_v:.3g} at layer {top_t} (a standard deviation of "
        f"{cv(top_all_v):,.0f}% of the mean). There, {int(top_all['huge_mask'][top_t].sum())} of "
        f"{top_all['n_tokens']:,} tokens carry {100 * top_all['huge_sum_share'][top_t]:.0f}% of the sum of the norms.",
        "",
        "## Caveats",
        "",
        "- **WikiText only.** These statistics are measured on 64 WikiText texts; position 0 is excluded throughout.",
        "- **Variances are sensitive to the tail.** Section 2 separates the bulk from the tail for this reason.",
        "- **ω² is an estimate.** It corrects for the number of groups but can be slightly negative when a grouping "
        "explains nothing.",
        "",
        "## Data and reproduction",
        "",
        "- `summary.csv` has one row per model; `curves.csv` has every plotted value for every model and layer.",
        "- **To reproduce:** run `prenorm-spread`. It reads the saved per-token arrays only, takes about a minute and "
        "uses little memory.",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines))


def report(models, out: Path):
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    fig_variance(models, figs)
    fig_bulk_tail(models, figs)
    fig_other(models, figs)
    fig_sources(models, figs)
    fig_concentration(models, figs)
    huge = huge_rows(models)
    with open(out / "curves.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        keys = ["var_log", "p90_p10", "max_over_median", "huge_share", "src_token", "src_position", "src_text"]
        w.writerow(["model_id", "layer", "relative_depth", *keys, "var_ci_lo", "var_ci_hi",
                    "var_log_update", "var_log_angle", "var_log_relstep", "varE2", "varE2_ci_lo", "varE2_ci_hi",
                    "varE2_without_huge", "varE2_without_huge_ci_lo", "varE2_without_huge_ci_hi", "varE"])
        for m in models:
            for t in range(m["L"] + 1):
                step = [f"{m[f'var_log_{k}'][t - 1]:.5g}" if t >= 1 else "" for k in ("update", "angle", "relstep")]
                w.writerow([m["model_id"], t, f"{m['depth'][t]:.4f}", *[f"{m[k][t]:.5g}" for k in keys],
                            f"{m['var_ci'][t, 0]:.5g}", f"{m['var_ci'][t, 1]:.5g}", *step,
                            f"{m['rel_var'][t]:.5g}", *[f"{v:.5g}" for v in m["rel_var_ci"][t]],
                            f"{m['rel_var_bulk'][t]:.5g}", *[f"{v:.5g}" for v in m["rel_var_bulk_ci"][t]],
                            f"{m['var_over_mean'][t]:.5g}"])
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model_id", "family", "size", "L", "var_log_embedding", "var_log_middle_median", "var_log_output",
                    "p90_p10_middle_median", "largest_over_median_middle", "tokens_above_10x", "token_share_middle",
                    "position_share_middle", "text_share_middle", "width", "varE2_middle_median",
                    "varE2_without_huge_middle_median", "random_vector_1_over_2d"])
        hn = {h["model"]: h["n"] for h in huge}
        for m in models:
            s = slice(1, m["L"])
            w.writerow([m["model_id"], m["family"], m["size"], m["L"], f"{m['var_log'][0]:.4g}",
                        f"{np.median(m['var_log'][s]):.4g}", f"{m['var_log'][m['L']]:.4g}",
                        f"{np.median(m['p90_p10'][s]):.4g}", f"{m['max_over_median'][s].max():.4g}",
                        hn.get(_label(m), 0), f"{np.nanmedian(m['src_token'][s]):.4g}",
                        f"{np.nanmedian(m['src_position'][s]):.4g}", f"{np.nanmedian(m['src_text'][s]):.4g}",
                        m["width"], f"{np.median(m['rel_var'][s]):.4g}", f"{np.median(m['rel_var_bulk'][s]):.4g}",
                        f"{1 / (2 * m['width']):.4g}"])
    write_readme(models, out, huge)
    print(f"Wrote {out / 'README.md'}")
