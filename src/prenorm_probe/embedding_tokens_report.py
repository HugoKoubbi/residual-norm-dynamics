"""Figures and plain-language page for the small-norm embedding tokens (``embeddings/small_norms.md``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .collapse_report import _P, _legend, _save
from .config import REPO_ROOT
from .embedding_tokens import COLORS, ORDER
from .embeddings_report import load as load_sizes
from .stat import FAMILIES, family_of

SCATTER_MODELS = ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-7B", "Qwen/Qwen3-4B-Base", "Qwen/Qwen3.5-9B-Base",
                  "mistralai/Mistral-7B-v0.3", "openai-community/gpt2-xl"]
TABLE_MODELS = ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-7B", "Qwen/Qwen3-4B-Base", "Qwen/Qwen3.5-9B-Base",
                "mistralai/Mistral-7B-v0.3"]


def _names(results, run):
    sizes = {m["model_id"]: f"{m['family']} {m['size']}" for m in load_sizes(run)}
    return {r["model_id"]: sizes.get(r["model_id"], r["model_id"]) for r in results}


def _order(results):
    fam = [f for f, _ in FAMILIES]
    return sorted(results, key=lambda r: (fam.index(family_of(r["model_id"])), r["V"], r["model_id"]))


def show(text: str) -> str:
    """A token's text, readable inside a Markdown table code span."""
    t = text.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t").replace("`", "ˋ").replace("|", "\\|")
    import unicodedata

    t = "".join(f"U+{ord(c):04X}" if unicodedata.category(c) in ("Co", "Cn", "Cc") else c for c in t)
    t = t.replace(" ", "␣")
    return f"`{t}`" if t else "(empty)"


def fig_by_id(results, names, out):
    P = _P()
    ms = [r for mid in SCATTER_MODELS for r in results if r["model_id"] == mid]
    fig, axes = P.plt.subplots(2, 3, figsize=(16.5, 9.5), squeeze=False)
    fig.subplots_adjust(hspace=0.38, wspace=0.25)
    layers = [("unreachable", "#4a3aa7", "unreachable (never produced by the tokenizer)"),
              ("special", "#e34948", "special / reserved"),
              ("byte fallback", "#9c2223", "byte fallback <0xNN>"),
              ("partial character", "#eda100", "partial character (bytes of a longer character)")]
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    for ax, r in zip(axes.flat, ms):
        n = r["norms"] / r["median"]
        ids = np.arange(r["V"])
        flag = r["unreachable"] | r["special"] | np.isin(r["cats"], ["byte fallback", "partial character"])
        ax.scatter(ids[~flag], n[~flag], s=0.3, color="#b5b3ad", alpha=0.25, lw=0, rasterized=True,
                   label="all other tokens")
        for key, col, lab in layers:
            sel = r[key] if key in ("unreachable", "special") else (r["cats"] == key)
            if sel.any():
                ax.scatter(ids[sel], n[sel], s=3, color=col, alpha=0.8, lw=0, rasterized=True, label=lab)
        if np.isfinite(r["pad_norm"]) and r["pad_norm"] > 0:
            ax.axhline(r["pad_norm"] / r["median"], color=P.INK, lw=0.8, ls="--",
                       label="norm of the unused padding rows")
        ax.set_ylim(-0.05, np.percentile(n, 99.9) * 1.15)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v else "0"))
        ax.set_title(f"{names[r['model_id']]} (vocabulary {r['V']:,})", fontsize=10)
        ax.set_xlabel("token id")
        ax.set_ylabel("‖e‖ / median ‖e‖")
    from matplotlib.lines import Line2D

    seen = []
    for ax in axes.flat:
        for ll in ax.get_legend_handles_labels()[1]:
            if ll not in seen:
                seen.append(ll)
    style = {lab: col for _, col, lab in layers}
    style["all other tokens"] = "#b5b3ad"
    h = [Line2D([], [], color=P.INK, ls="--", lw=0.8) if ll.startswith("norm of the unused") else
         Line2D([], [], ls="", marker="o", ms=6, color=style[ll]) for ll in seen]
    fig.legend(h, seen, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Where are the small embedding norms? Every token, by id, coloured by what kind of token it is",
                 fontsize=12.5, fontweight="bold", y=1.03)
    _save(P, fig, out, "small_norms_by_token_id",
          "One dot per token of the real vocabulary: norm of its input embedding vector divided by the model's median "
          "norm, against its id. Grey: ordinary tokens. Purple: tokens that the tokenizer never produces (encoding "
          "their own text gives other tokens; test not applicable to Mistral's SentencePiece-style tokenizer). Red: "
          "special or reserved tokens. Dark red: byte-fallback tokens. Orange: tokens holding part of a multi-byte "
          "character. Dashed: norm of the matrix rows beyond the tokenizer's vocabulary, which no text uses.")


def fig_composition(results, names, out):
    P = _P()
    rs = _order(results)
    n = len(rs)
    fig, axes = P.plt.subplots(1, 2, figsize=(16, 0.36 * n + 2.6), sharey=True)
    fig.subplots_adjust(wspace=0.05)
    for ax, (key, title) in zip(axes, (("low", "A. The 1% of tokens with the smallest norm"),
                                       ("all", "B. The whole vocabulary (for comparison)"))):
        for row, r in enumerate(rs):
            y = n - 1 - row
            sel = r["low"] if key == "low" else np.ones(r["V"], bool)
            left = 0.0
            for c in ORDER:
                share = float((r["cats"][sel] == c).mean())
                if share > 0:
                    ax.barh(y, share, left=left, color=COLORS[c], height=0.75, lw=0,
                            label=c if row == 0 or c not in ax.get_legend_handles_labels()[1] else None)
                    left += share
        ax.set_xlim(0, 1)
        ax.set_xlabel("share of the tokens")
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(n), [names[r["model_id"]] for r in reversed(rs)], fontsize=8)
    h, lab = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    order = [lab.index(c) for c in ORDER if c in lab]
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=6,
               fontsize=8.5, frameon=False)
    fig.suptitle("What kind of tokens have the smallest embedding norms?", fontsize=12.5, fontweight="bold", y=1.06)
    _save(P, fig, out, "small_norms_composition",
          "Each bar is one model. A: categories of the 1% of tokens with the smallest input-embedding norm. B: the same "
          "categories over the whole vocabulary. A category much wider in A than in B is over-represented among the "
          "small norms. Categories from the token's decoded text: its main Unicode script, or special, byte, partial "
          "character, digits, punctuation, whitespace; 'Latin code-like': camelCase, underscores or letters mixed with "
          "digits.")


def fig_unreachable(results, names, out):
    P = _P()
    rs = [r for r in _order(results) if r["unreachable"].any()]
    cols = 4
    rows = int(np.ceil(len(rs) / cols))
    fig, axes = P.plt.subplots(rows, cols, figsize=(16, 3.2 * rows + 1), squeeze=False)
    fig.subplots_adjust(hspace=0.55, wspace=0.25)
    bins = np.linspace(0, 1.8, 73)
    for ax, r in zip(axes.flat, rs):
        n = r["norms"] / r["median"]
        ok = r["testable"] & ~r["unreachable"]
        for sel, col, lab in ((ok, "#b5b3ad", "reachable"), (r["unreachable"], "#4a3aa7", "unreachable")):
            ax.hist(np.clip(n[sel], 0, 1.8), bins=bins, density=True, color=col, alpha=0.75, label=lab)
        if np.isfinite(r["pad_norm"]) and r["pad_norm"] > 0:
            ax.axvline(r["pad_norm"] / r["median"], color=P.INK, ls="--", lw=0.9, label="padding rows")
        ax.set_title(f"{names[r['model_id']]}: {int(r['unreachable'].sum()):,} unreachable", fontsize=9.5)
        ax.set_xlabel("‖e‖ / median", fontsize=8.5)
        ax.set_yticks([])
    for ax in list(axes.flat)[len(rs):]:
        ax.set_visible(False)
    _legend(axes.flat[0], fontsize=8, loc="upper left")
    fig.suptitle("Tokens the tokenizer never produces: are their embeddings trained?", fontsize=12.5,
                 fontweight="bold", y=1.0)
    _save(P, fig, out, "small_norms_unreachable",
          "For each model whose tokenizer has unreachable tokens: histograms (each scaled to unit area) of the norm of "
          "the reachable tokens (grey) and of the unreachable ones (purple), divided by the median norm. Dashed: norm "
          "of the unused padding rows of the matrix.")


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------

def _rng(vals, fmt="{:.0f}"):
    vals = list(vals)
    a, b = fmt.format(min(vals)), fmt.format(max(vals))
    return a if a == b else f"{a}–{b}"


def thai_example(r) -> list[str]:
    """Pre-tokenization of the Thai token with the smallest norm, and the Unicode categories at the cuts."""
    import unicodedata

    from transformers import AutoTokenizer

    from .config import resolve_path
    from .load_models import read_lock

    sel = np.nonzero(r["unreachable"] & (r["cats"] == "Thai"))[0]
    if not len(sel):
        return []
    i = int(sel[np.argmin(r["norms"][sel])])
    tok = AutoTokenizer.from_pretrained(read_lock(resolve_path("models.lock.json"))["models"][r["model_id"]]["snapshot_path"])
    word = r["texts"][i].strip()
    pieces = [tok.convert_tokens_to_string([p]) for p, _ in tok.backend_tokenizer.pre_tokenizer.pre_tokenize_str(word)]
    whole = [t.id for t in tok.backend_tokenizer.model.tokenize("".join(tok.convert_ids_to_tokens(
        tok(word, add_special_tokens=False)["input_ids"])))]
    starts = [p[0] for p in pieces[1:] if p]
    marks = sorted({f"{unicodedata.name(c).title()} ({unicodedata.category(c)})" for c in word
                    if unicodedata.category(c).startswith("M")})
    return [
        f"- **An example.** The Thai word {show(word)} (token {i}, norm {r['norms'][i] / r['median']:.2f} × the median "
        f"in this model) is first cut by the pre-tokenizer into {len(pieces)} pieces: "
        f"{' + '.join(show(p) for p in pieces)}. The cuts fall before "
        f"{', '.join(show(c) for c in starts) or 'its marks'}.",
        f"- **Why there.** The Thai vowel and tone signs in the word ({'; '.join(marks)}) are Unicode *marks* "
        "(category M), not letters. The pre-tokenizer's regular expression groups letters (`\\p{L}+`) and so cuts "
        "the word around them.",
        f"- **The merge itself exists.** Given the whole word at once, the BPE model does return the single token "
        f"({whole}). The token is in the vocabulary, but the pre-tokenizer never passes the whole word to BPE.",
    ]


def _runs(ids):
    ids = np.sort(np.asarray(ids))
    br = np.nonzero(np.diff(ids) > 1)[0]
    return list(zip(np.r_[ids[0], ids[br + 1]].tolist(), np.r_[ids[br], ids[-1]].tolist()))


def write_page(results, names, out: Path, run: Path):
    by = {r["model_id"]: r for r in results}
    qwen_old = [r for r in _order(results) if family_of(r["model_id"]) in ("Qwen2.5", "Qwen3")]
    qwen35 = [r for r in _order(results) if family_of(r["model_id"]) == "Qwen3.5"]
    others = [r for r in _order(results) if family_of(r["model_id"]) in ("GPT-2", "SmolLM2", "SmolLM3")]
    mis = by.get("mistralai/Mistral-7B-v0.3")
    pct = lambda a, b: 100 * a / b if b else float("nan")  # noqa: E731
    low_unr = {r["model_id"]: pct((r["unreachable"] & r["low"]).sum(), r["low"].sum()) for r in results}
    unr_med = {r["model_id"]: float(np.median(r["norms"][r["unreachable"]]) / r["median"])
               for r in results if r["unreachable"].any()}
    thai_low = {r["model_id"]: pct(((r["cats"] == "Thai") & r["low"]).sum(), r["low"].sum()) for r in qwen_old}
    thai_vocab = 100 * float((qwen_old[0]["cats"] == "Thai").mean()) if qwen_old else float("nan")
    thai_unr = pct((qwen_old[0]["unreachable"] & (qwen_old[0]["cats"] == "Thai")).sum(),
                   qwen_old[0]["unreachable"].sum()) if qwen_old else float("nan")
    same_unr = qwen_old and all(np.array_equal(r["unreachable"][:qwen_old[0]["V"]],
                                               qwen_old[0]["unreachable"][:r["V"]]) for r in qwen_old)
    pad_gap = max(abs(unr_med[r["model_id"]] - r["pad_norm"] / r["median"]) for r in qwen_old) if qwen_old else 0.0
    rare_at = {r["model_id"]: r["untrained_like"] & r["testable"] & ~r["unreachable"] for r in qwen_old}
    rare_single = [float(np.mean([len(r["texts"][i].strip()) == 1 for i in np.nonzero(rare_at[r["model_id"]])[0]]))
                   for r in qwen_old if rare_at[r["model_id"]].any()]
    GLOSS = {" و": "Arabic 'and'", " и": "Russian 'and'", " và": "Vietnamese 'and'", " في": "Arabic 'in'",
             " очень": "Russian 'very'"}
    lines = [
        "# Which embedding vectors are small, and why?",
        "",
        "**Follow-up:** do these norms reflect how much each language was trained? See "
        "[language_exposure.md](language_exposure.md).",
        "",
        "[The embeddings page](README.md) showed that a few tokens have much smaller embedding norms than the others: "
        "a flat line at the bottom of the Qwen panels, and exactly zero vectors in Qwen2.5-7B, Qwen3.5-9B and "
        "Mistral. This page identifies those tokens for all 20 models.",
        "",
        "**How.** Only the saved norms and each model's tokenizer are used; no model is run.",
        "",
        "- **Categories.** Every token of the vocabulary is decoded and put in one category: special or reserved, "
        "raw byte, part of a multi-byte character, or the main writing system of its letters (Latin, CJK, Cyrillic, "
        "Thai, …), code-like, digits, punctuation, whitespace.",
        "- **Reachability.** We also test whether the tokenizer can produce the token at all: we encode the token's "
        "own text and check that the same single token comes back. A token that fails is *unreachable*: it never "
        "appears in tokenized text, so during training the model never sees it, neither as input nor as the token to "
        "predict.",
        "",
        "> ### Main findings",
        ">",
    ]
    if qwen_old:
        lines += [
            f"> 1. **Qwen2.5 and Qwen3: untrained tokens the tokenizer never produces, mostly Thai.**",
            ">    - **They share one tokenizer,** with the same {:,} unreachable tokens in all {} sizes.".format(
                int(qwen_old[0]["unreachable"].sum()), len(qwen_old)) if same_unr else ">",
            f">    - **Their norm is the untrained level.** Their median norm equals the norm of the unused padding "
            + ("rows to three decimals" if pad_gap < 5e-4 else f"rows to within {pad_gap:.3f} × the median")
            + f" ({_rng([unr_med[r['model_id']] for r in qwen_old], '{:.2f}')} × the median depending on the model; "
            "exactly 0 in Qwen2.5-7B).",
            f">    - **They dominate the smallest norms:** {_rng([low_unr[r['model_id']] for r in qwen_old])}% of the 1% "
            "smallest.",
            f">    - **{thai_unr:.0f}% of them are Thai words.** The pre-tokenizer cuts Thai words at their vowel and "
            "tone marks, so the merged tokens can never be produced.",
            f">    - **Rare characters sit at the same level.** {_rng([int(v.sum()) for v in rare_at.values()])} tokens "
            f"that the tokenizer *can* produce have exactly the untrained norm too. "
            f"{_rng([100 * x for x in rare_single])}% of them are single rare characters (rare Hangul syllables, CJK, "
            "Arabic presentation forms), apparently absent from the training data.",
        ]
    if qwen35:
        lines += [f"> 2. **Qwen3.5 (new tokenizer): rare tokens, not unreachable ones.** Its smallest norms are mostly "
                  f"Latin and Cyrillic word fragments. Only {_rng([low_unr[r['model_id']] for r in qwen35])}% of them fail "
                  f"the reachability test, and the tokens that fail it are trained (median norm "
                  f"{_rng([unr_med[r['model_id']] for r in qwen35], '{:.2f}')} × the median). The near-zero tokens of "
                  "Qwen3.5-9B are \"glitch tokens\": code identifiers (for example "
                  f"{show(by['Qwen/Qwen3.5-9B-Base']['texts'][76550]) if 'Qwen/Qwen3.5-9B-Base' in by else ''}) and "
                  "long Chinese boilerplate phrases from web pages."]
    if mis is not None:
        nz = mis["near_zero"]
        ctrl = int((nz & mis["special"]).sum())
        byte = int((nz & (mis["cats"] == "byte fallback")).sum())
        lines += [f"> 3. **Mistral: zero vectors for tokens that are never used.** {int(nz.sum())} tokens have a "
                  f"(nearly) zero vector: {ctrl} reserved tokens (`[control_N]` and `<unk>`) and {byte} byte-fallback "
                  "tokens for bytes that never need a byte token. Plain ASCII characters all have their own tokens, and "
                  "some bytes never occur in UTF-8 text."]
    if others:
        lines += [f"> 4. **GPT-2 and SmolLM have no such tokens.** None of their tokens is unreachable and none is "
                  "near zero. Their smallest norms are ordinary English pieces, and numbers in GPT-2."]
    lines += [
        "",
        "## 1. Where the small norms are",
        "",
        "![by id](figures/small_norms_by_token_id.png)",
        "",
        "**How to read it.**",
        "",
        "- **One dot per token.** The x-axis is its id in the tokenizer; the y-axis is the norm of its embedding "
        "divided by the model's median norm, so 1 is a typical token.",
        "- **Grey dots** are ordinary tokens. The coloured dots are the special kinds of tokens named in the legend.",
        "- **The dashed line** is the norm of the rows of the matrix beyond the tokenizer's vocabulary, which no text "
        "ever uses: what a row looks like when training never touches it through the input.",
        "",
        "**What we see.**",
        "",
    ]
    if qwen_old:
        lines += [
            "- **Qwen2.5 and Qwen3.** The purple (unreachable) dots form a horizontal line exactly on the dashed "
            "padding level: they were trained exactly like rows no text uses.",
            "  - **Where:** they cluster in id blocks from about 120k to 150k.",
            "  - **Qwen2.5-7B:** its input and output embeddings are separate matrices, and the line sits at 0.",
        ]
    if qwen35:
        lines += ["- **Qwen3.5-9B.** The unreachable tokens are spread among the others at normal norms. The few "
                  "near-zero tokens are ordinary-looking grey dots: rare tokens rather than unreachable ones."]
    if mis is not None:
        lines += ["- **Mistral.** Two blocks of ids sit at zero: the reserved control tokens at the start of the "
                  "vocabulary, then most of the byte tokens."]
    lines += [
        "- **GPT-2** (for contrast): no coloured dots and no block of small norms.",
        "",
        "## 2. What kind of tokens are the smallest?",
        "",
        "![composition](figures/small_norms_composition.png)",
        "",
        "**How to read it.**",
        "",
        "- **One bar per model.** Left: the categories of the 1% of tokens with the smallest norms. Right: the same "
        "categories over the whole vocabulary.",
        "- **Over-representation.** A colour much wider on the left than on the right means that kind of token is "
        "over-represented among the small norms.",
        "",
        "**What we see.**",
        "",
    ]
    if qwen_old:
        lines += [f"- **Qwen2.5 and Qwen3 are dominated by Thai.** Thai is {_rng([thai_low[r['model_id']] for r in qwen_old])}% "
                  f"of their smallest norms, against {thai_vocab:.1f}% of their vocabulary. Korean, CJK and Arabic "
                  "follow."]
    q05 = by.get("Qwen/Qwen2.5-0.5B")
    if q05 is not None:
        padr = q05["pad_norm"] / q05["median"]
        below = np.nonzero((q05["norms"] / q05["median"] < padr * 0.995) & q05["testable"] & ~q05["unreachable"])[0]
        below = below[np.argsort(q05["norms"][below])]
        glossed = [f"{show(q05['texts'][i])} ({GLOSS[q05['texts'][i]]})" for i in below[:8] if q05["texts"][i] in GLOSS]
        if glossed:
            words = [q05["texts"][i] for i in below[:8] if q05["texts"][i] in GLOSS]
            tied = [r for r in qwen_old if r["model_id"] != "Qwen/Qwen2.5-7B"]
            untied = by.get("Qwen/Qwen2.5-7B")

            def pcts(r):
                idx = [r["texts"].index(w) for w in words if w in r["texts"]]
                return [100 * float((r["norms"] < r["norms"][i]).mean()) for i in idx]
            tp = [p for r in tied for p in pcts(r)]
            lines += [f"- **Frequent foreign words are small too.** In Qwen2.5-0.5B, {len(below)} tokens are even below "
                      "the untrained level. The very smallest are frequent function words of other languages: "
                      f"{', '.join(glossed)}. These words are not rare. In every Qwen model whose input and output share "
                      f"one matrix, they are among the smallest {max(tp):.0f}% of norms."
                      + (f" In Qwen2.5-7B, whose input embedding is a separate matrix, the same words have larger norms "
                         f"than {_rng(pcts(untied))}% of the tokens. Their small norm thus comes from the shared "
                         "input/output matrix, not from rarity." if untied is not None else "")]
    if qwen35:
        cy = [pct(((r["cats"] == "Cyrillic") & r["low"]).sum(), r["low"].sum()) for r in qwen35]
        cyv = 100 * float((qwen35[0]["cats"] == "Cyrillic").mean())
        lines += [f"- **Qwen3.5 has a different mix.** Latin and Cyrillic fragments dominate; Cyrillic is "
                  f"{_rng(cy)}% of its smallest norms against {cyv:.1f}% of its vocabulary."]
    if mis is not None:
        lines += [f"- **Mistral's smallest 1% are all special/reserved or byte tokens.**"]
    lines += ["- **GPT-2 and SmolLM's smallest tokens are mostly ordinary Latin pieces.** GPT-2 also has many numbers.",
              "",
              "## 3. Are the unreachable tokens trained?",
              "",
              "![unreachable](figures/small_norms_unreachable.png)",
              "",
              "**How to read it.**",
              "",
              "- **One panel per model** whose tokenizer has unreachable tokens.",
              "- **Two histograms** of the norm divided by the median: reachable tokens (grey) and unreachable ones "
              "(purple).",
              "- **The dashed line** is the padding-row norm.",
              "",
              "**What we see.**",
              ""]
    if qwen_old:
        lines += [
            "- **Qwen2.5 and Qwen3: a narrow spike at the padding level.** The purple histogram is a spike far below "
            "the grey one: the embedding of an unreachable token stays exactly where training leaves an unused row.",
            "  - **Tied models.** The input embedding is also the output layer, so these rows still receive the "
            "small gradient that pushes every non-target logit down.",
            "  - **Qwen2.5-7B (untied).** The input rows receive no gradient at all and end exactly at zero. Weight "
            "decay acting alone would produce this.",
        ]
    if qwen35:
        lines += [f"- **Qwen3.5: the two histograms largely overlap.** Its unreachable tokens have median norms of "
                  f"{_rng([unr_med[r['model_id']] for r in qwen35], '{:.2f}')} × the median, far above the padding "
                  "level: they are trained. In Qwen3.5-9B they are somewhat smaller than the others, with a tail toward "
                  "zero. The standalone test therefore over-flags tokens for this tokenizer: they must be produced in "
                  "context, or during training."]
    if qwen_old:
        lines += ["", "## Why the Thai tokens are unreachable in Qwen2.5 and Qwen3", "", *thai_example(qwen_old[0])]
    if mis is not None:
        nzb = np.nonzero(mis["near_zero"] & (mis["cats"] == "byte fallback"))[0]
        allb = np.nonzero(mis["cats"] == "byte fallback")[0]
        bvals = [int(mis["raw"][i][3:5], 16) for i in nzb]
        nzc = np.nonzero(mis["near_zero"] & mis["special"])[0]
        rest = np.nonzero(mis["near_zero"] & ~mis["special"] & (mis["cats"] != "byte fallback"))[0]
        ascii_zero = sorted(v for v in bvals if v < 0x80)
        ascii_kept = sorted(set(range(0x80)) - set(ascii_zero))
        high = sorted(v for v in bvals if v >= 0x80)
        invalid = [v for v in high if v in (0xC0, 0xC1) or v >= 0xF5]
        latin1 = [v for v in high if v not in invalid]
        cr = [i for i in rest if "\r" in mis["raw"][i]]
        names_b = {0x00: "NUL", 0x09: "tab", 0x0A: "newline", 0x0D: "carriage return"}
        lines += ["", "## Mistral's zero vectors", "",
                  f"- **Reserved tokens.** {len(nzc)} near-zero special tokens (ids "
                  f"{', '.join(f'{a}–{b}' if a != b else str(a) for a, b in _runs(nzc))}): the `[control_N]` tokens "
                  "reserved in Mistral v0.3 for future use, plus `<unk>`. They never appear in text.",
                  f"- **Byte tokens.** {len(nzb)} of the {len(allb)} byte-fallback tokens are near zero. A byte token is "
                  "only used to spell a character that has no token of its own:",
                  f"  - **{len(ascii_zero)} of the 128 ASCII bytes:** every ASCII character has its own token. The "
                  f"exceptions, with non-zero vectors, are "
                  f"{', '.join(names_b.get(v, f'0x{v:02X}') for v in ascii_kept)}, which Mistral does spell with byte "
                  "tokens.",
                  f"  - **{len(invalid)} bytes that never occur in valid UTF-8** "
                  f"({', '.join(f'0x{v:02X}' for v in invalid)}).",
                  f"  - **{len(latin1)} lead bytes of accented Latin letters** "
                  f"({', '.join(f'0x{v:02X}' for v in latin1)}), all of which have their own tokens."
                  if latin1 else "",
                  f"- **Other tokens.** {len(rest)} other tokens are near zero, {len(cr)} of them pieces of code ending "
                  "with a Windows carriage return (\\r), which the training text apparently did not contain: "
                  f"{', '.join(show(mis['texts'][i]) for i in rest[:13])}."]
    lines += ["", "## The smallest tokens, model by model", "",
              "Text shown with spaces as ␣. 'reachable': encoding the token's text gives it back (— = not tested).", ""]
    for mid in TABLE_MODELS:
        r = by.get(mid)
        if r is None:
            continue
        lines += [f"### {names[mid]}", "", "| id | text | category | ‖e‖ / median | reachable |", "|---:|---|---|---:|---|"]
        for i in np.argsort(r["norms"])[:12]:
            reach = "—" if not r["testable"][i] else ("no" if r["unreachable"][i] else "yes")
            lines.append(f"| {i} | {show(r['texts'][i])} | {r['cats'][i]} | {r['norms'][i] / r['median']:.3f} | {reach} |")
        lines.append("")
    lines += ["## Caveats", "",
              "- **The reachability test is a standalone test.** It tokenizes each token's text alone. A token can be "
              "produced inside longer text even if its text alone tokenizes differently (BPE merges depend on the "
              "neighbours), so 'unreachable' is an upper bound. The Qwen3.5 histograms show the test over-flags there.",
              "- **Untrained is inferred, not observed.** It is inferred from the norms (equal to rows no text uses) "
              "and from reachability; the training data are not available.",
              "- **Scripts are a coarse category.** A token is classified by the main Unicode script of its letters.",
              "",
              "## Data and reproduction", "",
              "- `small_norms_by_category.csv`: for every model and category, the number of tokens, their share among "
              "the 1% smallest, the over-representation factor, their median norm, and how many are near zero or "
              "unreachable.",
              "- **To reproduce:** run `prenorm-embeddings`, then `prenorm-embedding-tokens`. This uses tokenizers "
              "only, takes about a minute, and runs no model.", ""]
    (out / "small_norms.md").write_text("\n".join(lines))


def report(results, run: Path, out: Path):
    names = _names(results, run)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    fig_by_id(results, names, figs)
    fig_composition(results, names, figs)
    fig_unreachable(results, names, figs)
    write_page(results, names, out, run)
    print(f"Wrote {out / 'small_norms.md'}")
