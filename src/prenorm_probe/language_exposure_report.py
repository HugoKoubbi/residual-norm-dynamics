"""Figures and plain-language page for ``prenorm-language-exposure`` (``embeddings/language_exposure.md``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .collapse_report import _P, _legend, _plain_log, _save
from .embedding_tokens_report import _names, _order
from .language_exposure import BAND, CARDS, LANGS, NAMES, QWEN25_NAMED, SMOLLM3_TIERS
from .stat import family_of

GROUPS = [("GPT-2", "openai-community/gpt2-xl"), ("SmolLM2", "HuggingFaceTB/SmolLM2-1.7B"),
          ("SmolLM3", "HuggingFaceTB/SmolLM3-3B-Base"), ("Qwen2.5 and Qwen3", "Qwen/Qwen2.5-7B"),
          ("Qwen3.5", "Qwen/Qwen3.5-9B-Base"), ("Mistral", "mistralai/Mistral-7B-v0.3")]
CURVE_MODELS = ["Qwen/Qwen2.5-7B", "Qwen/Qwen3.5-9B-Base", "mistralai/Mistral-7B-v0.3",
                "Qwen/Qwen2.5-0.5B", "HuggingFaceTB/SmolLM3-3B-Base", "openai-community/gpt2-xl"]
CURVE_LANGS = [("en", "#0b0b0b"), ("zh", "#e34948"), ("fr", "#2a78d6"), ("ru", "#eb6834"), ("ar", "#1baf7a"),
               ("ko", "#e87ba4"), ("th", "#4a3aa7")]
GAP_MODELS = ["Qwen/Qwen2.5-7B", "Qwen/Qwen3.5-9B-Base"]


def median_slope(r) -> float:
    return float(np.median([v for k, v in r["slopes"].items() if k != "en"]))


def fig_tokens(results, out):
    P = _P()
    by = {r["model_id"]: r for r in results}
    rows = [(g, by[m]) for g, m in GROUPS if m in by]
    langs = sorted(LANGS, key=lambda l: np.mean([r["fertility"][l] for _, r in rows]))
    M = np.array([[r["fertility"][l] for l in langs] for _, r in rows])
    fig, ax = P.plt.subplots(figsize=(17, 0.55 * len(rows) + 2.6))
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    cmap = LinearSegmentedColormap.from_list("seq", ["#f0efec", "#9ec5f4", "#3987e5", "#104281", "#0b0b0b"])
    im = ax.imshow(M, cmap=cmap, norm=LogNorm(vmin=0.8, vmax=15), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7.5,
                    color="white" if M[i, j] > 3 else "#0b0b0b")
    ax.set_xticks(range(len(langs)), [NAMES[l] for l in langs], rotation=60, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(rows)), [g for g, _ in rows], fontsize=9)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cb.set_label("tokens needed / tokens for the English sentence")
    ax.set_title("Compute per sentence: how many tokens each tokenizer needs for the same content, relative to English",
                 fontsize=12, fontweight="bold")
    _save(P, fig, out, "language_tokens_per_sentence",
          "OPUS-100 test and validation sets: up to 4,000 sentence pairs English–X per language. Each cell: number of "
          "tokens of the X sentences divided by the number of tokens of their English translations, for one tokenizer "
          "(Qwen2.5 and Qwen3 share theirs). Reading or generating a text costs compute in proportion to its number of "
          "tokens. Languages sorted by the mean over tokenizers. Colour on a log scale.")


def fig_curves(results, names, out):
    P = _P()
    by = {r["model_id"]: r for r in results}
    ms = [by[m] for m in CURVE_MODELS if m in by]
    fig, axes = P.plt.subplots(2, 3, figsize=(16, 9.4), squeeze=False)
    fig.subplots_adjust(hspace=0.42, wspace=0.25)
    for ax, r in zip(axes.flat, ms):
        for lang, col in CURVE_LANGS:
            if lang in r["curves"] and len(r["curves"][lang][0]):
                x, y = r["curves"][lang]
                ax.plot(x, y, "-o", color=col, ms=3, lw=2.6 if lang == "en" else 1.5, label=NAMES[lang])
        ax.axhline(1, color="#888", lw=0.7, ls=":")
        ax.set_xscale("log")
        from matplotlib.ticker import FuncFormatter, NullFormatter

        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        rho = np.median(list(r["rho"].values()))
        ax.set_title(f"{names[r['model_id']]} — "
                     f"{'input matrix = output matrix' if r['tied'] else 'separate input matrix'}\n"
                     f"median rank correlation {rho:+.2f}", fontsize=9.5)
        ax.set_xlabel("frequency of the token within its language (per million tokens)", fontsize=8.5)
        ax.set_ylabel("median ‖e‖ / median of all tokens", fontsize=8.5)
    for ax in list(axes.flat)[len(ms):]:
        ax.set_visible(False)
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=len(lab), fontsize=9, frameon=False)
    fig.suptitle("Is the embedding norm an exposure meter? Norm of a language's own tokens against how frequent they are",
                 fontsize=12.5, fontweight="bold", y=1.03)
    _save(P, fig, out, "language_norm_vs_frequency",
          "For each language, the tokens with at least 90% of their occurrences in that language's OPUS-100 text "
          "(at least 2 occurrences), grouped by their frequency within the language (log-spaced bins, at least 8 tokens "
          "per bin); y: median norm of the group divided by the model's median norm. Top row: models whose input "
          "embedding is a separate matrix; bottom row: input and output share one matrix. Rank correlation: between "
          "norm and log frequency, median over the 29 languages.")


def fig_meter(results, names, out):
    P = _P()
    rs = _order(results)
    n = len(rs)
    fig, ax = P.plt.subplots(figsize=(10, 0.36 * n + 1.8))
    for row, r in enumerate(rs):
        y = n - 1 - row
        vals = np.array(list(r["rho"].values()))
        col = "#e34948" if not r["tied"] else "#2a78d6"
        ax.scatter(vals, np.full(len(vals), y), s=10, color=col, alpha=0.35, lw=0)
        ax.plot([np.median(vals)], [y], "o", ms=8, color=col, mec="#fcfcfb",
                label=("separate input matrix" if not r["tied"] else "input = output matrix") if row in (0, 1) or
                r["model_id"] in ("Qwen/Qwen2.5-7B",) else None)
    ax.axvline(0, color="#52514e", lw=0.9)
    ax.set_yticks(range(n), [names[r["model_id"]] for r in reversed(rs)], fontsize=8)
    ax.set_xlabel("rank correlation between a token's norm and its frequency within its language")
    ax.grid(axis="y", visible=False)
    h, lab = ax.get_legend_handles_labels()
    uniq = dict(zip(lab, h))
    _legend(ax, handles=list(uniq.values()), labels=list(uniq.keys()), fontsize=8.5, loc="lower right")
    k = sum(np.median(list(r["rho"].values())) > 0.2 for r in rs)
    ax.set_title(f"Only {k} of {n} models have norms that grow with how often a token is seen", fontsize=11.5,
                 fontweight="bold")
    _save(P, fig, out, "language_meter_by_model",
          "One row per model. Small dots: the rank correlation for each of the 29 languages (language-specific tokens, "
          "at least 2 occurrences); large dot: their median. Positive: frequent tokens have larger norms, as expected if "
          "the norm counts training exposure. Red: models whose input embedding is a separate matrix.")


def fig_gap(results, names, out):
    P = _P()
    by = {r["model_id"]: r for r in results}
    ms = [by[m] for m in GAP_MODELS if m in by]
    fig, axes = P.plt.subplots(1, len(ms), figsize=(8 * len(ms), 8.5), squeeze=False)
    fig.subplots_adjust(wspace=0.35)
    for ax, r in zip(axes[0], ms):
        langs = sorted(r["gap"], key=lambda l: r["gap"][l])
        named = QWEN25_NAMED if family_of(r["model_id"]) == "Qwen2.5" else None
        for i, l in enumerate(langs):
            g, (lo, hi) = r["gap"][l], r["gap_ci"][l]
            col = "#104281" if named is None or l in named else "#9ec5f4"
            ax.barh(i, g, color=col, height=0.7)
            ax.plot([lo, hi], [i, i], color="#0b0b0b", lw=1)
        ax.set_yticks(range(len(langs)), [NAMES[l] for l in langs], fontsize=8.5)
        ax.axvline(0, color="#0b0b0b", lw=1)
        ax.set_xlabel("norm gap with English at equal within-language frequency\n(units of the median norm; < 0: "
                      "smaller norms than English)", fontsize=9)
        ax.grid(axis="y", visible=False)
        slope = median_slope(r)
        sec = ax.secondary_xaxis("top", functions=(lambda g, s=slope: -g / s, lambda d, s=slope: -d * s))
        sec.set_xticks([t for t in (0, 1, 2, 3) if t <= -min(r["gap"].values()) / slope + 0.5])
        sec.set_xlabel("≈ tenfold steps of less exposure than English (rough conversion, shown only up to 3)",
                       fontsize=8)
        title = names[r["model_id"]]
        if named is not None:
            from matplotlib.patches import Patch

            _legend(ax, handles=[Patch(color="#104281", label="named on the model card"),
                                 Patch(color="#9ec5f4", label="not named (card: \"over 29 languages … and more\")")],
                    fontsize=8, loc="lower right")
        ax.set_title(f"{title}: card says \"{CARDS[family_of(r['model_id'])][0]}\"", fontsize=10.5)
    fig.suptitle("How much less were each language's tokens trained than English ones?", fontsize=12.5,
                 fontweight="bold", y=1.0)
    _save(P, fig, out, "language_norm_gap",
          f"Only the two models where the norm grows with frequency. For each language: median norm of its specific "
          f"tokens with {BAND[0]:g}–{BAND[1]:g} occurrences per million tokens of the language, minus the same for "
          "English; bars: 95% bootstrap interval over tokens. Top axis: the gap divided by the typical rise of the norm "
          "per tenfold increase of frequency (median over languages), i.e. how many tenfold steps of training exposure "
          "the gap corresponds to if the norm rose linearly with log exposure.")


def _rng(vals, fmt="{:.2f}"):
    vals = [v for v in vals if np.isfinite(v)]
    a, b = fmt.format(min(vals)), fmt.format(max(vals))
    return a if a == b else (f"{a}–{b}" if min(vals) >= 0 else f"{a} to {b}")


def write_page(results, names, out: Path, pairs, dropped):
    by = {r["model_id"]: r for r in results}
    meter = [r for r in results if np.median(list(r["rho"].values())) > 0.2]
    other = [r for r in results if r not in meter]
    q25, q35 = by.get("Qwen/Qwen2.5-7B"), by.get("Qwen/Qwen3.5-9B-Base")
    gpt, smol3, mis = by.get("openai-community/gpt2-xl"), by.get("HuggingFaceTB/SmolLM3-3B-Base"), \
        by.get("mistralai/Mistral-7B-v0.3")
    untr = max(max(r["untrained_share"].values()) for r in results)
    untr_where = max(((r["untrained_share"][l], names[r["model_id"]], l) for r in results for l in r["untrained_share"]))
    fvals = [v for g, m in GROUPS if m in by for v in by[m]["fertility"].values()]
    above = [r for r in other if r["gap"] and np.median(list(r["gap"].values())) > 0.05]
    flat = [r for r in other if r not in above]
    lines = [
        "# Do embedding norms reflect how much each language was trained?",
        "",
        "[small_norms.md](small_norms.md) found that the smallest embedding norms belong to particular kinds of tokens: "
        "Thai words in Qwen2.5 and Qwen3, reserved tokens in Mistral, rare tokens elsewhere. A natural question is "
        "whether the norm of a token measures **how much training it received**, and therefore how much compute was "
        "spent on its language.",
        "",
        "**What cannot be done.** None of these models publishes how much text of each language it was trained on, "
        "so there is no ground truth to compare with.",
        "",
        "**What can be done.** We measure three things on real text in 29 languages (the OPUS-100 test and validation "
        f"sets, {sum(len(v) for v in pairs.values()):,} sentence pairs English–X), and compare them with what the model "
        "cards say. Misaligned pairs, whose length ratio is more than 3 times away from their language's median (for "
        "example a whole document paired with one line), are dropped: "
        f"{sum(d for _, d in dropped.values())} pairs, mostly "
        f"{', '.join(NAMES[l] for l, _ in sorted(dropped.items(), key=lambda kv: -kv[1][1])[:2])}.",
        "",
        "1. **compute per sentence:** how many tokens each tokenizer needs for the same content;",
        "2. **whether the norm behaves like an exposure meter:** whether frequent tokens of a language have larger "
        "norms;",
        "3. **where it does, a per-language gap:** how much smaller a language's tokens are than English tokens of the "
        "same frequency within their language.",
        "",
        "> ### Short answer",
        ">",
    ]
    if q25 is not None and q35 is not None:
        g25 = q25["gap"]
        named = sorted((g25[l], l) for l in g25 if l in QWEN25_NAMED)
        unnamed_low = sorted((g, l) for l, g in g25.items() if g < min(v for v, _ in named))
        lines += [
            f"> 1. **Yes, but only in {len(meter)} of {len(results)} models:** "
            f"{', '.join(names[r['model_id']] for r in meter)}. There the input embedding is a separate matrix, "
            "and a token's norm grows with how often it is seen. In these two models, at equal frequency within their "
            "language, the tokens of most languages have smaller norms than English ones: they were trained less.",
            f"> 2. **The ordering matches the model cards.**",
            f">    - **Qwen2.5-7B:** Chinese is almost level with English (gap {g25.get('zh', np.nan):+.2f}), as "
            "expected for a Chinese–English model. Every language named on its card is between "
            f"{named[0][0]:+.2f} and {named[-1][0]:+.2f}.",
            f">    - **The {len(unnamed_low)} largest gaps** "
            f"({', '.join(NAMES[l] for _, l in unnamed_low)}: {_rng([g for g, _ in unnamed_low])}) are all languages "
            "the card does not name. The boundary itself is within the uncertainty, but "
            f"{sum(g < named[0][0] - 0.1 for g, _ in unnamed_low)} of them "
            f"({', '.join(NAMES[l] for g, l in unnamed_low if g < named[0][0] - 0.1)}) are more than 0.1 below every "
            "named language.",
            f">    - **Qwen3.5-9B** (card: 201 languages): no gap is below {min(q35['gap'].values()):+.2f}.",
            f"> 3. **In the other {len(other)} models the norm is not an exposure meter.** It does not grow with "
            "frequency, and in most of these models the tokens of other languages even have *larger* norms than "
            "English ones; GPT-2, trained on English only, is the clearest case. There, the norm says nothing reliable "
            "about compute per language.",
            f"> 4. **The untrained tokens barely appear in real text.** Tokens at the untrained floor make up at most "
            f"{100 * untr:.1f}% of the tokens of any language's text ({NAMES[untr_where[2]]} in {untr_where[1]}), "
            "usually 0%. They are tokens that the tokenizer does not produce, or that are very rare.",
            f"> 5. **The clearest compute measure is the tokenizer.** The same sentence costs from "
            f"{min(fvals):.1f}× to {max(fvals):.1f}× the tokens, hence the compute, of its English translation, "
            "depending on the language and the tokenizer (section 1).",
        ]
    lines += [
        "",
        "## 1. Compute per sentence",
        "",
        "![tokens](figures/language_tokens_per_sentence.png)",
        "",
        "**How to read it.**",
        "",
        "- **Rows and columns.** One row per tokenizer and one column per language.",
        "- **Each cell** is the number of tokens needed for the sentences in that language, divided by the number of "
        "tokens of their English translations. 1 = as cheap as English; 5 = five times the tokens.",
        "- **Why it is compute.** A model spends a fixed amount of computation per token (about 2 × its number of "
        "parameters, in operations), so this ratio is the relative compute needed to read or write the same content.",
        "- **Why it also reflects the tokenizer's data.** A tokenizer builds its tokens from its own training text, "
        "so a language it saw little of is cut into many short pieces.",
        "",
        "**What we see.**",
        "",
    ]
    fert = {g: by[m]["fertility"] for g, m in GROUPS if m in by}
    if fert:
        worst = {g: max(f.items(), key=lambda kv: kv[1]) for g, f in fert.items()}
        lines += [
            "- **English-centred tokenizers are expensive for other languages.**",
            f"  - **GPT-2:** {NAMES[worst['GPT-2'][0]]} needs {worst['GPT-2'][1]:.1f}× the tokens of English, Thai "
            f"{fert['GPT-2']['th']:.1f}× and Russian {fert['GPT-2']['ru']:.1f}×.",
            f"  - **SmolLM2:** similar: Thai {fert['SmolLM2']['th']:.1f}×, Russian {fert['SmolLM2']['ru']:.1f}×.",
            f"- **SmolLM3** cuts its stated languages almost as efficiently as Qwen: French {fert['SmolLM3']['fr']:.1f}×, "
            f"Russian {fert['SmolLM3']['ru']:.1f}×, Chinese {fert['SmolLM3']['zh']:.1f}×. But it stays expensive for "
            f"the others: Burmese {fert['SmolLM3']['my']:.1f}×, Khmer {fert['SmolLM3']['km']:.1f}×.",
            f"- **Qwen3.5's tokenizer is the most even.** Across the 28 languages the median is "
            f"{np.median(list(fert['Qwen3.5'].values())):.1f}× against {np.median(list(fert['GPT-2'].values())):.1f}× for "
            f"GPT-2. Chinese ({fert['Qwen3.5']['zh']:.1f}×) and Japanese ({fert['Qwen3.5']['ja']:.1f}×) are even cheaper "
            "than English.",
            f"- **Thai in Qwen2.5 and Qwen3.** It needs only {fert['Qwen2.5 and Qwen3']['th']:.1f}× the tokens of "
            "English, although most of the tokenizer's 1,906 unreachable tokens are Thai words "
            "([small_norms.md](small_norms.md)). Thai text is cut into shorter pieces, which are reachable and "
            "trained.",
        ]
    lines += [
        "",
        "## 2. Why the norm could count training",
        "",
        "These models are trained with AdamW, which does two things to every row of the embedding matrix:",
        "",
        "- **Shrinking (weight decay).** At every step, it shrinks the row slightly towards zero.",
        "- **Updates.** It moves the row by a fixed-size step whenever the row receives a gradient.",
        "",
        "When the input embedding is a separate matrix, a row receives a gradient only when its token appears in "
        "the training text. A token that never appears is only shrunk, and ends at zero: this is what "
        "[small_norms.md](small_norms.md) found for Qwen2.5-7B. A rarely seen token is pushed up a little at each "
        "occurrence and shrunk in between. So its norm should grow with how often it is seen, until it saturates. "
        "In that case, the norm is an **exposure meter**.",
        "",
        "When the input and output embeddings are the same matrix, every row also acts as an output vector. It then "
        "receives a gradient at every step, from every prediction, whether or not its token appears. The norm then "
        "depends on more than how often the token is read, and need not count exposure.",
        "",
        "## 3. Where the norm is an exposure meter",
        "",
        "![curves](figures/language_norm_vs_frequency.png)",
        "",
        "![meter](figures/language_meter_by_model.png)",
        "",
        "**How to read them.**",
        "",
        "- **Which tokens.** Each language is represented by its own tokens: those that occur almost only in that "
        "language's text.",
        "- **First figure.** The x-axis is how frequent those tokens are within their language (per million tokens, "
        "log scale); the y-axis is their median norm, in units of the model's median norm. One line per language; "
        "English is black.",
        "- **What an exposure meter looks like.** Lines rise from left to right, and the lines of less-trained "
        "languages are lower than English.",
        "- **Second figure.** It summarises the same test for every model: the rank correlation between norm and "
        "frequency, for each language (small dots) and its median (large dot).",
        "",
        "**What we see.**",
        "",
    ]
    if meter:
        flat_en = [r for r in meter if r["rho"].get("en", 1) < 0.2]
        lines += [f"- **The norm counts exposure in {', '.join(names[r['model_id']] for r in meter)}.** The lines rise "
                  f"(median rank correlation {_rng([np.median(list(r['rho'].values())) for r in meter], '{:+.2f}')})"
                  + (f", except English in {', '.join(names[r['model_id']] for r in flat_en)}: it is flat, and falls "
                     "for its most frequent tokens, as if saturated" if flat_en else "")
                  + ". At low and middle frequencies the other languages lie below English."]
    if other:
        lines += [f"- **In the {len(other)} other models, the norm does not rise with frequency** (median correlation "
                  f"{_rng([np.median(list(r['rho'].values())) for r in other], '{:+.2f}')}). The lines fall or stay flat.",
                  f"- **Other languages lie *above* English** in {', '.join(names[r['model_id']] for r in above)}. In the "
                  f"remaining {len(flat)} models ({', '.join(names[r['model_id']] for r in flat)}) they are about level with it "
                  "(median gap within ±0.05)."]
    if mis is not None:
        lines += [f"- **Mistral is the exception to the matrix rule.** Its input embedding is a separate matrix, yet it "
                  f"behaves like the shared ones (median {np.median(list(mis['rho'].values())):+.2f}). So sharing the "
                  "matrix is not the whole story; the training recipe (initialisation, whether embeddings are "
                  "weight-decayed, learning rate) also matters, and it is not published."]
    if q25 is not None and q35 is not None:
        s25, s35 = median_slope(q25), median_slope(q35)
        g25, g35 = q25["gap"], q35["gap"]
        named = {l: g for l, g in g25.items() if l in QWEN25_NAMED}
        unnamed = {l: g for l, g in g25.items() if l not in QWEN25_NAMED}
        both = sorted(set(g25) & set(g35))
        closer = [l for l in both if g35[l] > g25[l] + 0.02]
        lines += [
            "",
            "## 4. The norm gap per language",
            "",
            "![gap](figures/language_norm_gap.png)",
            "",
            "**How to read it.**",
            "",
            "- **Only the two models where the norm is a meter.**",
            f"- **The gap.** For each language, we take its own tokens with {BAND[0]:g}–{BAND[1]:g} occurrences per "
            "million tokens of that language, and compare their median norm with that of English tokens in the same "
            "frequency range.",
            "- **The bars.** A bar to the left means the language's tokens were trained less than English tokens equally "
            "common in their own language. The black lines are 95% intervals.",
            "- **Dark and light bars (Qwen2.5-7B only).** Dark bars are languages named on the model card; light bars "
            "are languages it does not name.",
            "",
            "**What we see.**",
            "",
            f"- **Chinese is almost level with English in both models** ({g25.get('zh', np.nan):+.2f} and "
            f"{g35.get('zh', np.nan):+.2f}). Qwen is built around these two languages.",
            f"- **Qwen2.5-7B, languages named on the card:** gaps between {min(named.values()):+.2f} and "
            f"{max(named.values()):+.2f}.",
            f"- **Qwen2.5-7B, languages the card does not name:** {_rng(list(unnamed.values()))}. The largest gaps are "
            f"all in this group: {', '.join(NAMES[l] for l in sorted(unnamed, key=unnamed.get)[:5])}.",
            f"- **Qwen3.5-9B narrows the gaps.** Its card claims 201 languages, and it is closer to English than "
            f"Qwen2.5-7B in {len(closer)} of {len(both)} languages. The biggest changes are "
            f"{', '.join(f'{NAMES[l]} ({g25[l]:+.2f} → {g35[l]:+.2f})' for l in sorted(closer, key=lambda l: g25[l] - g35[l])[:3])}.",
            f"- **Converting gaps into amounts is only rough.** Within a language, the norm rises by about {s25:.2f} "
            f"(Qwen2.5-7B) or {s35:.2f} (Qwen3.5-9B) per tenfold increase of frequency. A gap of −0.15 would therefore "
            f"mean about {0.15 / s25:.0f} tenfold steps, i.e. tokens seen roughly {10 ** (0.15 / s25):.0f} times less "
            "often than English tokens of the same within-language frequency. This conversion assumes the norm rises "
            "linearly with the logarithm of exposure, which fails near the untrained floor. For gaps beyond about −0.25 "
            "it gives absurd numbers, so read it only as an order of magnitude for the smaller gaps (top axis of the "
            "figure).",
        ]
    lines += ["", "## 5. Where the norm does not count exposure", ""]
    if gpt is not None:
        g = [v for v in gpt["gap"].values()]
        lines += [f"- **GPT-2** (card: English only). The few tokens of other languages it has are *larger* than "
                  f"English tokens of equal frequency (gaps {_rng(g, '{:+.2f}')}). Little-trained tokens keep larger "
                  "norms here: the direction is reversed."]
    if smol3 is not None:
        tiers = {k: [smol3["gap"][l] for l in v if l in smol3["gap"]] for k, v in SMOLLM3_TIERS.items()}
        rest = [g for l, g in smol3["gap"].items() if l not in set().union(*SMOLLM3_TIERS.values())]
        m_, f_, o_ = np.mean(tiers["main"]), np.mean(tiers["fewer"]), np.mean(rest)
        ordered = (m_ < f_ < o_) or (m_ > f_ > o_)
        lines += [f"- **SmolLM3** (card: 6 main languages, plus Arabic, Chinese and Russian with fewer tokens). A meter "
                  "should order these tiers, whatever its direction. The mean gap is "
                  f"{m_:+.2f} for its main languages, {f_:+.2f} for Arabic, Chinese and Russian, and {o_:+.2f} for the "
                  "other languages."
                  + (" The order matches the card." if ordered else
                     " The other languages are furthest from English, but the main languages are further than Arabic, "
                     "Chinese and Russian: the reverse of the card's order. So the norm does not track its documented "
                     "language mix.")]
    lines += [
        "- **The smaller Qwen models** (shared matrix) show no consistent gap either. The same languages that are "
        "clearly separated in Qwen2.5-7B are close to English there.",
        "- **A possible reason.** In a shared matrix, the output role keeps moving every row at every step, which "
        "can erase the record of how often the token was read.",
        "",
        "## Caveats",
        "",
        "- **No ground truth.** The language mixtures of the training data are not published. The model cards only "
        "say which languages are supported, so the comparison is qualitative.",
        "- **OPUS-100 is not the training data.** Frequencies within a language are measured on OPUS-100 (mostly "
        "subtitles and web text, a few thousand sentences per language). They approximate, but are not, the "
        "frequencies in the training data.",
        "- **The norm reflects more than exposure.** Tokens that appear in many different contexts tend to have "
        "smaller vectors, for example. The gap compares tokens of equal within-language frequency to reduce this, "
        "but cannot remove it.",
        "- **Converting gaps into amounts of exposure** needs an assumption (a linear rise with log exposure) that "
        "is not checked here; treat it as an order of magnitude at best.",
        "",
        "## Data and reproduction",
        "",
        "- `language_exposure.csv`: for every model and language, the tokens per sentence relative to English, the "
        "rank correlation, the norm gap with its interval, and the number of tokens used.",
        "- **To reproduce:** run `prenorm-embeddings`, then `prenorm-language-exposure`. The second step uses only "
        "tokenizers and about 12 MB of OPUS-100 text (Helsinki-NLP/opus-100, pinned revision), takes a few minutes, "
        "and runs no model.",
        "",
    ]
    (out / "language_exposure.md").write_text("\n".join(lines))


def report(results, run: Path, out: Path, pairs, dropped):
    names = _names(results, run)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    fig_tokens(results, figs)
    fig_curves(results, names, figs)
    fig_meter(results, names, figs)
    fig_gap(results, names, figs)
    write_page(results, names, out, pairs, dropped)
    print(f"Wrote {out / 'language_exposure.md'}")
