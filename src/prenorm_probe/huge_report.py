"""Figures and plain-language page for ``prenorm-huge`` (``huge/``)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .collapse_report import _P, _legend, _panels, _plain_log, _save
from .corpora import CORPORA
from .huge import PERSISTENT
from .spread import HUGE
from .spread_report import _label, _rng
from .stat import PANELS

GREY = "#b9b8b3"


def _style(P):
    """class -> (legend name, color, marker). Persistent and transient differ by color and by marker."""
    return {1: ("persistent, first token", P.SERIES[6], "o"), 2: ("persistent, later token", P.SERIES[3], "D"),
            3: ("transient, first token", P.SERIES[2], "v"), 4: ("transient, later token", P.SERIES[2], "^")}


def _top(fig, height, room=0.9):
    """Keep the title close to a single-axis figure of the given height (inches)."""
    fig.subplots_adjust(top=1 - room / height)


def _show(token):
    """A decoded token for the text: spaces trimmed, a bare space as ␣ and a newline as ↵."""
    return token.replace("\n", "↵").strip() or "␣"


def _positions(pos):
    lo, hi = int(pos.min()), int(pos.max())
    return f"position {lo}" if lo == hi else f"positions {lo}–{hi}"


def has_huge(m):
    return bool((m["cls"] > 0).any())


def persistent(m):
    return np.isin(m["cls"], (1, 2))


def per_prompt(m):
    return m["per_prompt"][1] + m["per_prompt"][2]


def _block(site):
    """Block whose sublayer brought the ratio to ``site`` (site 2l+1: attention of block l; site 2l: MLP of l−1)."""
    return (np.asarray(site) - 1) // 2


def _counts_text(m):
    n = [int((m["cls"] == c).sum()) for c in (1, 2, 3, 4)]
    if not any(n):
        return "none"
    parts = [f"persistent: {n[0]} first + {n[1]} later"] if n[0] + n[1] else []
    if n[2] + n[3]:
        parts.append(f"transient: {n[2] + n[3]}")
    return " · ".join(parts)


def fig_census(models, out):
    P = _P()
    S = _style(P)
    n = len(models)
    fig, ax = P.plt.subplots(figsize=(12, 0.4 * n + 1.8))
    fig.suptitle("Which tokens are huge? The largest norm each token reaches in the middle layers, relative to the "
                 "median token", fontsize=12.5, fontweight="bold", y=0.995)
    _top(fig, 0.4 * n + 1.8, 0.75)
    rng = np.random.default_rng(0)
    for row, m in enumerate(models):
        y = n - 1 - row
        peak, cls = m["peak"], m["cls"]
        ordi = np.flatnonzero(cls == 0)
        show = np.union1d(rng.choice(ordi, min(1500, len(ordi)), replace=False), ordi[peak[ordi] > 3])
        ax.scatter(peak[show], y + rng.uniform(-0.27, 0.27, len(show)), s=3, color=GREY, alpha=0.6, lw=0,
                   rasterized=True)
        for c, (_, col, mk) in S.items():
            sel = cls == c
            if sel.any():
                ax.scatter(peak[sel], y + rng.uniform(-0.27, 0.27, sel.sum()), s=18, color=col, marker=mk,
                           edgecolor="white", lw=0.4, zorder=3)
        ax.text(1.01, y, _counts_text(m), transform=ax.get_yaxis_transform(), fontsize=7.5, va="center",
                color=P.INK_2)
        if row and m["family"] != models[row - 1]["family"]:
            ax.axhline(y + 0.5, color=P.GRID, lw=0.8)
    ax.axvline(HUGE, color=P.INK_2, ls="--", lw=0.9)
    ax.text(HUGE * 1.06, n - 0.45, f"huge: > {HUGE:g}× the median", fontsize=7.5, color=P.INK_2, va="bottom")
    ax.set_xscale("log")
    from matplotlib.ticker import FuncFormatter, NullFormatter

    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.8, max(m["peak"].max() for m in models) * 1.6)
    ax.set_ylim(-0.6, n - 0.1)
    ax.set_yticks(range(n))
    ax.set_yticklabels([_label(m) for m in models][::-1], fontsize=8.5)
    ax.set_xlabel("largest norm of the token over the middle layers / median norm of the other tokens at that layer "
                  "(log scale)")
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], marker="o", ls="", color=GREY, ms=4, label="ordinary token (sample)")]
    handles += [Line2D([], [], marker=mk, ls="", color=col, mec="white", ms=6, label=name)
                for name, col, mk in S.values()]
    _legend(ax, handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=5, fontsize=8)
    _save(P, fig, out, "huge_census",
          "One row per model; every point is one token of the 64 WikiText texts (ordinary tokens: a random sample of "
          f"1,500 plus all above 3×). x: the largest ratio of the token's norm to the median norm of the tokens at "
          f"positions ≥ 1, over the middle block inputs (log scale). Huge: above {HUGE:g}× at some middle layer; "
          f"persistent: above it at ≥ {PERSISTENT:.0%} of the middle layers, transient otherwise. Right: number of "
          "huge tokens of each kind in the 64 texts.")


def fig_depth(models, out):
    P = _P()
    fig, axes = _panels(P, "Where in depth are the huge tokens huge? Norm / median norm of the other tokens, at "
                           "every sublayer")
    from matplotlib.lines import Line2D

    for ax, panel in zip(axes, PANELS):
        ms = [m for m in models if m["family"] in panel]
        if not ms:
            ax.set_visible(False)
            continue
        handles = []
        any_tr = False
        for i, m in enumerate(ms):
            col = P.SERIES[i % len(P.SERIES)]
            main, lab = m["profile"]["persistent"], _label(m)
            if main is None:
                main, lab = m["profile"]["first"], f"{lab}: first token"
            ax.plot(m["site_depth"], main, color=col, lw=1.8)
            handles.append(Line2D([], [], color=col, lw=1.8, label=lab))
            if m["profile"]["transient"] is not None:
                ax.plot(m["site_depth"], m["profile"]["transient"], color=col, lw=1.3, ls=":")
                any_tr = True
        if any_tr:
            handles.append(Line2D([], [], color=P.INK_2, lw=1.3, ls=":", label="dotted: transient huge tokens"))
        ax.axhline(HUGE, color=P.INK_2, ls="--", lw=0.8)
        _plain_log(ax)
        ax.set_ylim(0.04, max(np.nanmax(m["profile"]["persistent"] if m["profile"]["persistent"] is not None
                                        else m["profile"]["first"]) for m in ms) * 2.5)
        ax.set_title(" / ".join(panel), fontsize=10)
        ax.set_xlabel("relative depth (fraction of the layers)")
        ax.set_ylabel("norm / median norm of the other tokens", fontsize=8.5)
        _legend(ax, handles=handles, loc="lower center", fontsize=7)
    _save(P, fig, out, "huge_depth",
          "Solid: median over the 64 texts of the ratio for the persistent huge token of each text (for Qwen3.5, "
          "which has none, the first token). Dotted: median over the transient huge tokens. The ratio is measured at "
          "every sublayer input (before each attention or mixer and before each MLP), so a vertical step shows "
          f"which sublayer makes it. Dashed line: the threshold {HUGE:g}×. Log scale.")


def fig_absolute(models, out):
    P = _P()
    fig, axes = _panels(P, "The huge token keeps its norm; the other tokens grow towards it (absolute norms)")
    from matplotlib.lines import Line2D

    for ax, panel in zip(axes, PANELS):
        ms = [m for m in models if m["family"] in panel]
        if not ms:
            ax.set_visible(False)
            continue
        handles = []
        for i, m in enumerate(ms):
            col = P.SERIES[i % len(P.SERIES)]
            if m["abs_persistent"] is not None:
                ax.plot(m["site_depth"], m["abs_persistent"], color=col, lw=1.8)
            ax.plot(m["site_depth"], m["median_norm"], color=col, lw=1.3, ls="--")
            handles.append(Line2D([], [], color=col, lw=1.8, label=_label(m)))
        if any(m["abs_persistent"] is not None for m in ms):
            handles.append(Line2D([], [], color=P.INK_2, lw=1.8, label="solid: the persistent huge token"))
        handles.append(Line2D([], [], color=P.INK_2, lw=1.3, ls="--", label="dashed: the median token"))
        _plain_log(ax)
        lo = min(m["median_norm"].min() for m in ms)
        hi = max(np.nanmax(m["abs_persistent"]) if m["abs_persistent"] is not None else m["median_norm"].max()
                 for m in ms)
        ax.set_ylim(lo / 30, hi * 2)
        ax.set_title(" / ".join(panel) + (" (no huge token)" if all(m["abs_persistent"] is None for m in ms) else ""),
                     fontsize=10)
        ax.set_xlabel("relative depth (fraction of the layers)")
        ax.set_ylabel("‖x‖ (log scale)", fontsize=8.5)
        _legend(ax, handles=handles, loc="lower right", fontsize=6.5)
    _save(P, fig, out, "huge_absolute",
          "Solid: the norm of the persistent huge token of each text, median over the 64 texts. Dashed: the median "
          "norm of the tokens at positions ≥ 1. Same color = same model. Every sublayer input; log scale. The ratio of "
          "the solid to the dashed line is the curve of huge_depth.")


def fig_sublayer(models, out):
    P = _P()
    ms = [m for m in models if persistent(m).any()]
    n = len(ms)
    fig, ax = P.plt.subplots(figsize=(10.5, 0.42 * n + 1.6))
    fig.suptitle("Which sublayer makes the norm jump? Largest increase of norm / median across one sublayer",
                 fontsize=12.5, fontweight="bold", y=0.995)
    _top(fig, 0.42 * n + 1.6, 0.45)
    for row, m in enumerate(ms):
        y = n - 1 - row
        j, sel = m["jumps"], np.isin(m["huge_cls"], (1, 2))
        mlp, attn = float(np.median(j["mlp"][sel])), float(np.median(j["attn"][sel]))
        block = int(np.median(j["block"][sel]))
        ax.barh(y + 0.19, mlp - 1, left=1, height=0.36, color=P.SERIES[1])
        ax.barh(y - 0.19, max(attn - 1, 1e-3), left=1, height=0.36, color=P.SERIES[0])
        ax.text(mlp * 1.08, y + 0.19, f"×{mlp:.0f}, in block {block}", fontsize=7.5, va="center", color=P.INK)
        ax.text(max(attn, 1) * 1.08, y - 0.19, f"×{attn:.1f}", fontsize=7.5, va="center", color=P.INK_2)
    ax.set_xscale("log")
    from matplotlib.ticker import FuncFormatter, NullFormatter

    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"×{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(1, max(float(np.median(m["jumps"]["mlp"][np.isin(m["huge_cls"], (1, 2))])) for m in ms) * 8)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(range(n))
    ax.set_yticklabels([_label(m) for m in ms][::-1], fontsize=8.5)
    ax.set_xlabel("factor by which one sublayer multiplies the token's norm / median (largest over the layers; log scale)")
    from matplotlib.patches import Patch

    _legend(ax, handles=[Patch(color=P.SERIES[1], label="largest increase across an MLP"),
                         Patch(color=P.SERIES[0], label="largest increase across an attention (mixer)")],
            loc="upper right", fontsize=8)
    _save(P, fig, out, "huge_sublayer",
          "Models with a persistent huge token. For each such token, the ratio norm / median is followed across every "
          "sublayer; the bars are the largest factor by which a single MLP (orange) and a single attention sublayer "
          "(blue) multiply it, median over the texts. The block is where the largest increase happens (0 = first "
          "block).")


def fig_tokens(models, out):
    P = _P()
    S = _style(P)
    ms = [m for m in models if m["n_other"]]
    n = len(ms)
    fig, (a1, a2) = P.plt.subplots(1, 2, figsize=(14, 0.55 * n + 2.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
    fig.suptitle("Which later tokens become huge? Frequent words, digits and delimiters, more often at their first "
                 "occurrence", fontsize=12.5, fontweight="bold", y=0.995)
    _top(fig, 0.55 * n + 2.2, 0.7)
    fig.subplots_adjust(wspace=0.35)
    rng = np.random.default_rng(0)
    for row, m in enumerate(ms):
        y = n - 1 - row
        a1.barh(y + 0.19, 100 * m["p_first"], height=0.36, color=P.SERIES[0])
        a1.barh(y - 0.19, 100 * m["p_later"], height=0.36, color=GREY)
        a1.text(100 * m["p_first"] + 1, y + 0.19, f"{100 * m['p_first']:.0f}% of {m['n_first']}", fontsize=7.5,
                va="center", color=P.INK)
        a1.text(100 * m["p_later"] + 1, y - 0.19, f"{100 * m['p_later']:.1f}% of {m['n_later']}", fontsize=7.5,
                va="center", color=P.INK_2)
        for c in (2, 4):
            sel = (m["cls"] == c)
            if sel.any():
                _, col, mk = S[c]
                a2.scatter(m["pos"][sel], y + rng.uniform(-0.25, 0.25, sel.sum()), s=20, color=col, marker=mk,
                           edgecolor="white", lw=0.4)
    for ax in (a1, a2):
        ax.set_yticks(range(n))
        ax.set_yticklabels([_label(m) for m in ms][::-1], fontsize=8.5)
        ax.set_ylim(-0.6, n - 0.4)
    a1.set_xlim(0, 100)
    a1.set_xlabel("share of the occurrences that are huge (%)")
    a1.set_title("Same tokens, first occurrence in the text vs later ones", fontsize=10)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    _legend(a1, handles=[Patch(color=P.SERIES[0], label="first occurrence in the text"),
                         Patch(color=GREY, label="later occurrences")], loc="lower right", fontsize=8)
    a2.set_xscale("log")
    from matplotlib.ticker import FuncFormatter, NullFormatter

    a2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a2.xaxis.set_minor_formatter(NullFormatter())
    a2.set_xlabel("position in the text (log scale)")
    a2.set_title("Positions of the huge tokens after the first", fontsize=10)
    _legend(a2, handles=[Line2D([], [], marker=S[c][2], ls="", color=S[c][1], mec="white", ms=6, label=S[c][0])
                         for c in (2, 4)], loc="lower right", fontsize=8)
    _save(P, fig, out, "huge_which_tokens",
          "Models with huge tokens after position 0. Left: for the token ids that are huge at least once (after "
          "position 0), the share of their occurrences that are huge, when the occurrence is the first of that id in "
          "its text (blue) and when it is a repeat (grey); n is the number of occurrences. Right: positions of these "
          "huge tokens.")


def fig_constancy(models, out):
    P = _P()
    ms = [m for m in models if m["cv_first"] is not None and _plateau(m).any()]
    n = len(ms)
    fig, ax = P.plt.subplots(figsize=(9.5, 0.4 * n + 1.6))
    fig.suptitle("Is the size of the huge first token the same in every text? Spread across the 64 texts",
                 fontsize=12.5, fontweight="bold", y=0.995)
    _top(fig, 0.4 * n + 1.6, 0.75)
    S = _style(P)
    for row, m in enumerate(ms):
        y = n - 1 - row
        f, o = _cv(m)
        ax.plot([f, o], [y, y], color=P.GRID, lw=1.5, zorder=1)
        ax.scatter([o], [y], s=40, color=GREY, zorder=2)
        ax.scatter([f], [y], s=40, color=S[1][1], marker=S[1][2], zorder=3)
    ax.set_yticks(range(n))
    ax.set_yticklabels([_label(m) for m in ms][::-1], fontsize=8.5)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(0, None)
    ax.set_xlabel("standard deviation / mean of the norm across texts, at the same layer (%), median over the layers "
                  "where the first token is huge")
    from matplotlib.lines import Line2D

    _legend(ax, handles=[Line2D([], [], marker="o", ls="", color=S[1][1], ms=6, label="huge first token (one per text)"),
                         Line2D([], [], marker="o", ls="", color=GREY, ms=6, label="ordinary tokens")],
            loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
    _save(P, fig, out, "huge_constancy",
          "Models whose first token is persistently huge. Purple: the spread of the first token's norm across the "
          "texts in which it is persistently huge. Grey: the spread of the norms of the ordinary tokens (positions ≥ 1, "
          "not huge) at the same layers. At position 0 the model sees only the first token, so the first token's "
          "spread measures how much its size depends on which word opens the text.")


def fig_corpora(models, out):
    P = _P()
    ms = [m for m in models if any((v["n1"] + v["n2"] + v["n3"] + v["n4"]).sum() for v in m["corpora"].values())]
    names = [c for c in CORPORA if all(c in m["corpora"] for m in ms)]
    pers = np.array([[float((m["corpora"][c]["n1"] + m["corpora"][c]["n2"]).mean()) for c in names] for m in ms])
    trans = np.array([[float((m["corpora"][c]["n3"] + m["corpora"][c]["n4"]).mean()) for c in names] for m in ms])
    fig, axes = P.plt.subplots(1, 2, figsize=(14, 0.42 * len(ms) + 2.4))
    fig.suptitle("Other kinds of text: huge tokens per text", fontsize=12.5, fontweight="bold", y=0.995)
    fig.subplots_adjust(wspace=0.45)
    _top(fig, 0.42 * len(ms) + 2.4, 0.7)
    for ax, val, title in ((axes[0], pers, "persistent huge tokens per text"),
                           (axes[1], trans, "transient huge tokens per text")):
        im = ax.imshow(val, cmap=P.SEQ_CMAP, aspect="auto", vmin=0, vmax=max(val.max(), 1))
        for i in range(val.shape[0]):
            for j in range(val.shape[1]):
                v = val[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 0.6 * max(val.max(), 1) else P.INK)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([CORPORA[c][1] for c in names], rotation=25, ha="right", fontsize=8)
        ax.set_yticks(range(len(ms)))
        ax.set_yticklabels([_label(m) for m in ms], fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    _save(P, fig, out, "huge_corpora",
          "Models with huge tokens on at least one corpus. Each cell: the mean number of huge tokens per text, over "
          "the 64 texts of that corpus (left: persistent, right: transient). The six corpora are those of corpora/.")


def _plateau(m):
    pl = m["plateau"].copy()
    pl[0] = pl[m["L"]] = False
    return pl


def _cv(m):
    pl = _plateau(m)
    return 100 * float(np.median(m["cv_first"][pl])), 100 * float(np.median(m["cv_ordinary"][pl]))


def _gap(m):
    """Smallest peak of a persistent huge token / largest peak of an ordinary (not huge) token."""
    return float(m["peak"][persistent(m)].min() / m["peak"][m["cls"] == 0].max())


def _depth_of(m, sites):
    return np.asarray(sites) / (2 * m["L"])


def write_csv(models, out):
    cols = ["model_id", "family", "size", "L", "width", "persistent_first", "persistent_later", "transient_first",
            "transient_later", "persistent_per_text", "peak_persistent_median", "gap_persistent_vs_ordinary",
            "norm_sum_share_median", "onset_depth_persistent", "end_depth_persistent", "largest_jump_in_mlp_share",
            "mlp_factor_median", "attention_factor_median", "jump_block_median", "cv_first_pct", "cv_ordinary_pct",
            "p_huge_first_occurrence", "p_huge_later_occurrence"]
    cols += [f"persistent_per_text_{c}" for c in CORPORA] + [f"transient_per_text_{c}" for c in CORPORA]
    with open(out / "huge_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for m in models:
            p = persistent(m)
            hp = np.isin(m["huge_cls"], (1, 2))
            j = m["jumps"]
            row = [m["model_id"], m["family"], m["size"], m["L"], m["width"]]
            row += [int((m["cls"] == c).sum()) for c in (1, 2, 3, 4)]
            row += [f"{per_prompt(m).mean():.3f}"]
            if p.any():
                cvf = _cv(m) if m["cv_first"] is not None and _plateau(m).any() else (np.nan, np.nan)
                row += [f"{np.median(m['peak'][p]):.1f}", f"{_gap(m):.2f}", f"{np.median(m['sum_share']):.4f}",
                        f"{np.median(_depth_of(m, m['onset_site'][hp])):.3f}",
                        f"{np.median(_depth_of(m, m['end_site'][hp])):.3f}", f"{j['by_mlp'].mean():.3f}",
                        f"{np.median(j['mlp'][hp]):.2f}", f"{np.median(j['attn'][hp]):.3f}",
                        f"{np.median(j['block'][hp]):.0f}", f"{cvf[0]:.2f}", f"{cvf[1]:.2f}"]
            else:
                row += [""] * 11
            row += [f"{m['p_first']:.4f}" if m["n_other"] else "", f"{m['p_later']:.4f}" if m["n_other"] else ""]
            for key in (("n1", "n2"), ("n3", "n4")):
                row += [f"{(m['corpora'][c][key[0]] + m['corpora'][c][key[1]]).mean():.3f}" if c in m["corpora"]
                        else "" for c in CORPORA]
            w.writerow(row)
    with open(out / "huge_tokens.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_id", "token", "kind", "count"])
        names = {2: "persistent, later token", 4: "transient, later token"}
        for m in models:
            for (s, c), k in m["top_other"]:
                w.writerow([m["model_id"], repr(s), names[c], k])


def write_readme(models, out):
    n = len(models)
    S = {m["model_id"]: m for m in models}
    hm = [m for m in models if has_huge(m)]
    none = [m for m in models if not has_huge(m)]
    pm = [m for m in models if persistent(m).any()]
    exactly_one = sum(int((per_prompt(m) == 1).sum()) for m in pm)
    total = sum(m["n_prompts"] for m in pm)
    off = [(m, int((per_prompt(m) != 1).sum()), int(per_prompt(m).max())) for m in pm if (per_prompt(m) != 1).any()]
    first_main = [m for m in pm if (m["cls"] == 1).sum() == m["n_prompts"]]
    peak_med = [float(np.median(m["peak"][persistent(m)])) for m in pm]
    ord_gap = [_gap(m) for m in pm]
    big_transient = [m for m in pm if (m["cls"] >= 3).any()
                     and m["peak"][m["cls"] >= 3].max() > m["peak"][persistent(m)].min()]
    share = [float(np.median(m["sum_share"])) for m in pm]
    top_share = max(pm, key=lambda m: np.median(m["sum_share"]))
    none_first = max(float(m["peak"][m["pos"] == 0].max()) for m in none)
    none_all = max(float(m["peak"].max()) for m in none)
    gpt = [m for m in pm if m["family"] == "GPT-2"]
    gpt_peak = [float(np.median(m["peak"][persistent(m)])) for m in gpt]
    rest_peak = [float(np.median(m["peak"][persistent(m)])) for m in pm if m["family"] != "GPT-2"]
    # depth
    hp = {m["model_id"]: np.isin(m["huge_cls"], (1, 2)) for m in pm}
    onset = [float(np.median(_depth_of(m, m["onset_site"][hp[m["model_id"]]]))) for m in pm]
    onset_block = [int(np.median(_block(m["onset_site"][hp[m["model_id"]]]))) for m in pm]
    early = sum(b <= 3 for b in onset_block)
    late_onset = [f"{_label(m)} (block {b})" for m, b in zip(pm, onset_block) if b > 3]
    end_depth = [float(np.median(_depth_of(m, m["end_site"][hp[m["model_id"]]]))) for m in pm]
    one_step = [float(np.median(np.minimum(np.log(m["jumps"]["mlp"][hp[m["model_id"]]]) / m["rise"][hp[m["model_id"]]],
                                           1))) for m in pm]       # other steps can lower the ratio: cap at all
    gradual = [m for m, v in zip(pm, one_step) if v < 0.5]
    plateau = {}                                       # own norm, median norm and ratio: end / peak of the ratio
    for m in pm:
        end = int(np.median(m["end_site"][hp[m["model_id"]]]))
        r, a, md = m["profile"]["persistent"], m["abs_persistent"], m["median_norm"]
        pk = int(np.argmax(r[:end + 1]))
        plateau[m["model_id"]] = (a[end] / a[pk], md[end] / md[pk], r[end] / r[pk], a[pk] / a[-1], r[-1])
    own = [v[0] for v in plateau.values()]
    others = [v[1] for v in plateau.values()]
    falls = [1 / v[2] for v in plateau.values()]
    steady = [m for m in pm if 0.8 <= plateau[m["model_id"]][0] <= 1.25]
    cut = [v[3] for v in plateau.values()]
    final_ratio = [v[4] for v in plateau.values()]
    # sublayer
    all_mlp = sum(int(m["jumps"]["by_mlp"].sum()) for m in hm)
    all_huge = sum(len(m["huge_cls"]) for m in hm)
    mlp_f = [float(np.median(m["jumps"]["mlp"][hp[m["model_id"]]])) for m in pm]
    attn_f = [float(np.median(m["jumps"]["attn"][hp[m["model_id"]]])) for m in pm]
    attn_max = max(float(m["jumps"]["attn"].max()) for m in hm)
    mis = S.get("mistralai/Mistral-7B-v0.3")
    # which tokens
    om = [m for m in models if m["n_other"]]
    smol = [m for m in om if m["family"] == "SmolLM2"]
    q3b = S.get("Qwen/Qwen2.5-3B")
    favoured = [m for m in om if m["p_first"] >= 3 * m["p_later"]]
    never = [m for m in om if m["p_later"] == 0]

    def top(m, k=6, kinds=(2, 4)):
        return ", ".join(f"“{_show(s)}” ({c})" for (s, kind), c in m["top_other"][:k] if kind in kinds)

    def quote(words):
        return " or ".join(f"“{w.strip()}”" for w in words)

    def handover(m):
        """Texts whose persistent huge token is not the first token: first words, positions, fate of the first."""
        words = sorted({h[2] for h in m["handover"]})
        where = sorted({h[1] for h in m["handover"]})
        kinds = {h[3] for h in m["handover"]}
        fate = ("is then not huge at all" if kinds == {0} else
                "is huge only briefly" if kinds == {3} else "is not persistently huge")
        place = "the second token" if where == [1] else f"a later token (positions {where[0]}–{where[-1]})"
        return words, place, fate

    def trans_depth(m):
        sel = m["huge_cls"] == 4
        return (float(np.median(_depth_of(m, m["onset_site"][sel]))), float(np.median(_depth_of(m, m["end_site"][sel]))))

    # constancy
    cm = [m for m in models if m["cv_first"] is not None and _plateau(m).any()]
    cvs = {m["model_id"]: _cv(m) for m in cm}
    below5 = [m for m in cm if cvs[m["model_id"]][0] < 5]
    above = [m for m in cm if cvs[m["model_id"]][0] >= 5]

    def by_first_word(m, k=2):
        """The opening words with the smallest and the largest huge first token (median peak per word)."""
        sel = m["cls"][m["pos"] == 0] == 1
        peaks = m["peak"][m["pos"] == 0][sel]
        words = [w for w, s in zip(m["first_strings"], sel) if s]
        med = {w: float(np.median([p for p, x in zip(peaks, words) if x == w])) for w in set(words)}
        o = sorted(med, key=med.get)
        fmt = lambda ws: ", ".join(f"“{w.strip()}” ({med[w]:.0f}×)" for w in ws)
        return f"smallest after {fmt(o[:k])}, largest after {fmt(o[-k:])}"

    # corpora
    stable = [m for m in pm if m["family"] != "Mistral"]
    pers_c = [float((v["n1"] + v["n2"]).mean()) for m in stable for v in m["corpora"].values()]
    mis_c = {c: float((v["n1"] + v["n2"]).mean()) for c, v in mis["corpora"].items()} if mis else {}
    smol_tr = {c: float((v["n3"] + v["n4"]).mean()) for c, v in S["HuggingFaceTB/SmolLM2-1.7B"]["corpora"].items()} \
        if "HuggingFaceTB/SmolLM2-1.7B" in S else {}

    def fam_list(ms):
        seen = {}
        for m in ms:
            seen.setdefault(m["family"], []).append(m["size"])
        return "; ".join(f"{f} {', '.join(sizes)}" for f, sizes in seen.items())

    if mis:
        mis_pos = mis["pos"][mis["cls"] == 2]
        mis_first_end = int(np.median(_block(mis["end_site"][mis["huge_cls"] == 3])))
        mis_on = int(np.median(_block(mis["onset_site"][mis["huge_cls"] == 2])))
        mis_left = int(round(mis["L"] - np.median(mis["end_site"][mis["huge_cls"] == 2]) / 2))
    exceptions = ", ".join(f"{_label(m)}: {k} texts with {mx}" for m, k, mx in off)
    lines = [
        "# The huge tokens",
        "",
        f"In {len(hm)} of the {n} models a few tokens have a norm tens to hundreds of times larger than the others. "
        "They dominate means and variances, which is why [stat/](../stat/README.md) uses medians and "
        "[spread/](../spread/README.md) and [prompts/](../prompts/README.md) set position 0 aside and report "
        "results without them. The literature calls them **massive activations** (Sun et al., 2024) and links them to "
        "**attention sinks** (Xiao et al., 2024). This page is a small statistical study of them, from the saved "
        "per-token norms of the 64 WikiText texts (and of the five other corpora of [corpora/](../corpora/README.md)), "
        "followed by a comparison with the literature.",
        "",
        f"**Definitions.** At every sublayer input we divide each token's norm by the median norm of the tokens at "
        f"positions ≥ 1. A token is **huge** if this ratio exceeds {HUGE:g} at some middle layer (every block input "
        "except the embedding output and the last), as in spread/ and prompts/, but **position 0 is included here**. "
        f"A huge token is **persistent** if it is huge at ≥ {PERSISTENT:.0%} of the middle layers and **transient** "
        "otherwise. Texts are fed without a BOS token (`add_special_tokens=False`, as in all experiments of this "
        "repository), so position 0 holds the first word of the text.",
        "",
        "> ### Main findings",
        ">",
        f"> 1. **One persistent huge token per text.** {len(pm)} models have persistent huge tokens. In "
        f"{exactly_one:,} of their {total:,} texts there is exactly one"
        + (f" (the exceptions: {exceptions})." if off else ".")
        + f" Its norm is {_rng(peak_med, '{:.0f}')} times the median token. The huge tokens carry "
        f"{_rng([100 * s for s in share], '{:.0f}')}% of the sum of the norms of all the tokens of a layer (median "
        f"over the middle layers; {100 * np.median(top_share['sum_share']):.0f}% in {_label(top_share)}, whose texts "
        f"have {top_share['n_tokens'] / top_share['n_prompts']:.0f} tokens on average).",
        f"> 2. **It is usually the first token:** in every text, in {len(first_main)} of these {len(pm)} models. "
        "Otherwise a nearby token takes the role:",
    ]
    for m in pm:
        if m["handover"] and m is not mis:
            words, place, fate = handover(m)
            lines.append(f">    - **{_label(m)}:** {place}, in the {len(m['handover'])} texts that start with "
                         f"{quote(words)} (the first token {fate});")
    if mis:
        lines.append(
            f">    - **{_label(mis)}:** in every text, the first short function word or delimiter ({top(mis)}; ␣ is "
            f"the space before a number), at positions {int(mis_pos.min())}–{int(mis_pos.max())}; its "
            f"first token is huge only up to block {mis_first_end}. Sun et al. (2024) put Mistral-7B among the models whose "
            "massive activations sit on the starting token, on delimiters and on “word tokens with weak semantics”.")
    lines += [
        f"> 3. **None in Qwen3.5.** No token of the four Qwen3.5 models exceeds {none_all:.0f}× the median (the first "
        f"token: at most {none_first:.0f}×). Qwen3.5 has a gate on the attention output (`attn_output_gate: true` in "
        "its configuration), which the Qwen team reports removes massive activations and attention sinks (Qiu et al., "
        "2025). Qwen3.5 also replaces 3 of 4 attention layers by linear attention (Gated DeltaNet), so the two causes "
        "cannot be separated here.",
        f"> 4. **Made by an MLP, early.** For every one of the {all_huge:,} huge tokens of the {len(hm)} models, the "
        "largest one-sublayer increase of the ratio is across an MLP; no attention sublayer multiplies the ratio of a "
        f"huge token by more than {attn_max:.1f}. For the persistent token, that one MLP multiplies the ratio by "
        f"×{_rng(mlp_f, '{:.0f}')} and makes {_rng([100 * v for v in one_step], '{:.0f}')}% of its whole rise (log "
        f"scale). The token becomes huge in block {_rng(onset_block, '{:.0f}')} (0 = first; within the first 4 blocks "
        f"in {early} of {len(pm)} models).",
        f"> 5. **A fixed norm that the other tokens catch up with.** From its peak to the end of its plateau, the "
        f"persistent token's own norm changes by ×{_rng(own)} (within ±25% in {len(steady)} of {len(pm)} models), "
        f"while the median token grows ×{_rng(others, '{:.1f}')}. Its ratio to the median therefore falls "
        f"{_rng(falls, '{:.0f}')}-fold with depth, because the others grow, not because it shrinks. Only in the last "
        f"blocks is it removed: its own norm is divided by {_rng(cut, '{:.0f}')}, it falls below {HUGE:g}× at relative "
        f"depth {_rng(end_depth)} and reaches the final norm at {_rng(final_ratio, '{:.1f}')} times the median, an "
        "ordinary size.",
        f"> 6. **Nearly the same size in every text.** In {len(below5)} of {len(cm)} models, the norm of the huge first "
        f"token varies by {_rng([cvs[m['model_id']][0] for m in below5], '{:.1f}')}% across texts (standard deviation "
        f"/ mean), against {_rng([cvs[m['model_id']][1] for m in cm], '{:.0f}')}% for ordinary tokens at the same "
        "layers. Together with finding 5, this is the bias-like behaviour described by Sun et al. (2024). In the "
        f"other {len(above)}, the size depends on the opening word (section 6).",
        f"> 7. **First occurrences are favoured.** For the ids that are huge at least once after position 0, a first "
        f"occurrence in the text is at least 3 times more likely to be huge than a repeat in {len(favoured)} of "
        f"{len(om)} models. In {', '.join(_label(m) for m in never)}, no repeat is ever huge.",
    ]
    if mis:
        lines.append(
            f"> 8. **The same on other kinds of text.** Outside Mistral, the number of persistent huge tokens per text "
            f"stays {_rng(pers_c)} on all six corpora. Mistral's moves to the first delimiters of each kind of text: "
            f"{_rng(list(mis_c.values()))} per text (section 7).")
    lines += [
        "",
        "## 1. Census: which tokens are huge",
        "",
        "![census](figures/huge_census.png)",
        "",
        "**How to read it.**",
        "",
        "- **Rows.** One row per model, grouped by family, smallest first.",
        "- **Points.** Every point is one token of the 64 WikiText texts. Its x value is the largest ratio of its norm "
        "to the median norm, over the middle layers (log scale). Grey points are a random sample of the ordinary tokens "
        "(plus all ordinary tokens above 3×).",
        "- **Colors and markers.** Purple circles: the first token, persistently huge. Amber diamonds: a later token, "
        "persistently huge. Green triangles: transient huge tokens (pointing down at position 0, up later).",
        f"- **Dashed line.** The threshold {HUGE:g}×.",
        "- **Right.** How many huge tokens of each kind the 64 texts contain.",
        "",
        "**What we see.**",
        "",
        f"- **A separate class, not a tail.** In every model with persistent huge tokens, the smallest of them is "
        f"{_rng(ord_gap, '{:.0f}')} times larger than the largest ordinary token (median over models "
        f"{np.median(ord_gap):.0f}). The threshold {HUGE:g}× does not matter for them.",
        (f"- **Transient tokens can be larger.** In {', '.join(_label(m) for m in big_transient)}, a few transient "
         "tokens exceed the smallest persistent one: they are huge, but only for a few layers.") if big_transient
        else None,
        (f"- **Some transient tokens are a tail.** In {' and '.join(_label(m) for m in smol[:2])} they reach "
         f"{_rng([float(m['peak'][m['cls'] == 4].max()) for m in smol[:2]], '{:.0f}')}× at most, just above the "
         "threshold; another threshold would change their count.") if len(smol) >= 2 else None,
        (f"- **GPT-2 is milder.** Its huge first token is {_rng(gpt_peak, '{:.0f}')}× the median, against "
         f"{_rng(rest_peak, '{:.0f}')}× in the other families.") if gpt else None,
        f"- **None in Qwen3.5** ({fam_list(none)}): every token stays below {none_all:.0f}×.",
        "",
        "## 2. Through depth",
        "",
        "![depth](figures/huge_depth.png)",
        "",
        "**How to read it.**",
        "",
        "- **Panels.** One per family; one color per model.",
        "- **Solid lines.** For each model, the ratio norm / median for the persistent huge token of each text, "
        "median over the 64 texts. For Qwen3.5, which has none, the first token.",
        "- **Dotted lines.** The same for the transient huge tokens ("
        + "; ".join(f"{_label(m)}: " + " and ".join(w for c, w in ((3, "the first token"), (4, "later tokens"))
                                                     if (m["cls"] == c).any())
                    for m in models if (m["cls"] >= 3).any()) + ").",
        "- **x axis.** Every sublayer input, before each attention (or mixer) and before each MLP. A vertical step "
        "therefore shows which sublayer made the change. Log y scale; dashed line at the threshold.",
        "",
        "**What we see.**",
        "",
        f"- **Sudden onset.** The persistent token rises from about the median to tens or hundreds of times the median "
        f"within a few sublayers, and crosses {HUGE:g}× in block {_rng(onset_block, '{:.0f}')} (relative depth "
        f"{_rng(onset, '{:.2f}')}). The late ones are {', '.join(late_onset) or 'none'}.",
        (f"- **Gradual in {', '.join(_label(m) for m in gradual)}:** there the largest single step makes less than "
         "half of the rise.") if gradual else None,
        f"- **Then a slow decline of the ratio**, and a fall below {HUGE:g}× at relative depth {_rng(end_depth)} "
        "(section 3 shows why it declines).",
    ]
    if smol and q3b:
        sd = [trans_depth(m) for m in smol if (m["huge_cls"] == 4).any()]
        qd = trans_depth(q3b)
        lines.append(
            f"- **Transient tokens live in two places.** In SmolLM2 they are huge early (from relative depth "
            f"{_rng([a for a, _ in sd])} to {_rng([b for _, b in sd])}) and then fall back to ordinary. In Qwen2.5 "
            f"3.1B they appear only near the end ({qd[0]:.2f} to {qd[1]:.2f}).")
    if mis:
        lines.append(
            f"- **Mistral hands over.** Its first token is huge only up to block {mis_first_end} (dotted). The "
            f"function word that is persistently huge (solid) is huge from block {mis_on} to {mis_left} blocks before "
            "the end.")
    lines += [
        "",
        "## 3. A fixed norm, and the other tokens catch up",
        "",
        "![absolute](figures/huge_absolute.png)",
        "",
        "**How to read it.**",
        "",
        "- **Solid lines.** The norm ‖x‖ of the persistent huge token of each text, median over the 64 texts.",
        "- **Dashed lines.** The median norm of the tokens at positions ≥ 1, the curve of stat/. Same color = same "
        "model; log scale. The ratio of solid to dashed is the curve of section 2.",
        "",
        "**What we see.**",
        "",
        f"- **The huge token barely changes.** From the peak of its ratio to the end of its plateau, its own norm "
        f"changes by ×{_rng(own)}; within ±25% in {len(steady)} of {len(pm)} models"
        + (f" (the exceptions: {', '.join(f'{_label(m)} ×{plateau[m['model_id']][0]:.2f}' for m in pm if m not in steady)})"
           if len(steady) < len(pm) else "") + ".",
        f"- **The other tokens grow ×{_rng(others, '{:.1f}')} over the same layers**, as described in stat/. The ratio "
        f"falls {_rng(falls, '{:.0f}')}-fold: the bulk of the tokens grows towards a fixed huge norm.",
        f"- **Removed at the end.** In the last blocks its own norm is divided by {_rng(cut, '{:.0f}')}; at the input of "
        f"the final norm it is {_rng(final_ratio, '{:.1f}')} times the median, like an ordinary token.",
        "- **This matches the literature:** massive activations “remain nearly constant values” across the middle "
        "layers (Sun et al., 2024), and the super activation “persists throughout the model at exactly the same "
        "magnitude” (Yu et al., 2024).",
    ]
    lines += [
        "",
        "## 4. Which sublayer makes them",
        "",
        "![sublayer](figures/huge_sublayer.png)",
        "",
        "**How to read it.**",
        "",
        "- **Rows.** The models with a persistent huge token.",
        "- **Bars.** Following the ratio norm / median of the persistent token across every sublayer, the largest "
        "factor by which one MLP (orange) and one attention or mixer sublayer (blue) multiply it. Median over the "
        "texts; log scale.",
        "- **Labels.** The factor, and the block (0 = first) where the largest increase happens.",
        "",
        "**What we see.**",
        "",
        f"- **Always an MLP.** The MLP bar is ×{_rng(mlp_f, '{:.0f}')}; the attention bar ×{_rng(attn_f)}. Over all "
        f"{all_huge:,} huge tokens, persistent or transient, the largest increase is across an MLP every time "
        f"({all_mlp:,} of {all_huge:,}).",
        "- **Consistent with the super weight.** Yu et al. (2024) trace massive activations to one large weight in the "
        "down-projection of an early MLP (`layers[1].mlp.down_proj` for Mistral-7B v0.1 and Llama-2-7B, "
        "`layers[2]` for Llama-7B)."
        + (f" Here, in Mistral-7B v0.3 (a later release than the one they studied), the largest increase of the persistent token is in the MLP of block "
           f"{int(np.median(mis['jumps']['block'][mis['huge_cls'] == 2]))}, and that of the first token in block "
           f"{int(np.median(mis['jumps']['block'][mis['huge_cls'] == 3]))}." if mis else "")
        + " We do not see weights or single coordinates, only norms.",
        "",
        "## 5. Which later tokens become huge",
        "",
        "![tokens](figures/huge_which_tokens.png)",
        "",
        "**How to read it.**",
        "",
        "- **Left.** For the token ids that are huge at least once after position 0: the share of their occurrences "
        "that are huge, when the occurrence is the first of that id in its text (blue) or a repeat (grey). The labels "
        "give the number of occurrences.",
        "- **Right.** The positions of these huge tokens in their texts (log scale). Amber: persistent; green: "
        "transient.",
        "",
        "**What we see.**",
        "",
        "- **The tokens** (count over the 64 texts; ␣ is a space token):",
    ]
    for m in om:
        lines.append(f"    - **{_label(m)}:** {top(m)}.")
    lines += [
        f"- **First occurrences.** A huge later token is the first occurrence of its id in its text in "
        f"{_rng([100 * m['first_share'] for m in om], '{:.0f}')}% of cases. For the same ids, "
        f"P(huge | first occurrence) = {_rng([100 * m['p_first'] for m in om], '{:.0f}')}% against "
        f"P(huge | repeat) = {_rng([100 * m['p_later'] for m in om], '{:.1f}')}%.",
        "- **Positions.** Persistent later tokens: "
        + "; ".join(f"{_label(m)} at {_positions(m['pos'][m['cls'] == 2])}" for m in om if (m["cls"] == 2).any())
        + ". Transient later tokens: median position "
        + "; ".join(f"{np.median(m['pos'][m['cls'] == 4]):.0f} ({_label(m)})" for m in om if (m["cls"] == 4).any())
        + ".",
    ]
    if q3b:
        lines.append(
            "- **Numbers in Qwen2.5 3.1B.** Its transient tokens are mostly digits (“1”, “2”), late in depth. Sun et "
            "al. note that numeric tokens can carry massive activations “only in certain contexts, e.g., dates and "
            "years”.")
    lines += [
        "",
        "## 6. Is the size the same in every text?",
        "",
        "![constancy](figures/huge_constancy.png)",
        "",
        "**How to read it.**",
        "",
        "- **Rows.** The models whose first token is persistently huge.",
        "- **Purple.** How much the norm of the huge first token varies across the 64 texts: standard deviation / mean, "
        "at the same layer, median over the layers where it is huge.",
        "- **Grey.** The same for the ordinary tokens.",
        "",
        "**What we see.**",
        "",
        f"- **Almost constant.** In {len(below5)} of {len(cm)} models the huge first token varies by "
        f"{_rng([cvs[m['model_id']][0] for m in below5], '{:.1f}')}% across texts, "
        f"{_rng([cvs[m['model_id']][1] / cvs[m['model_id']][0] for m in below5], '{:.0f}')} times less than ordinary "
        "tokens.",
        "- **What this tests.** With causal attention the representation at position 0 depends only on the first "
        "token itself, never on the rest of the text. The spread therefore measures how much the size depends on "
        "which word opens the text, and the answer is: little.",
        (f"- **The exceptions** depend on the opening word: "
         + "; ".join(f"{_label(m)} ({cvs[m['model_id']][0]:.0f}%): {by_first_word(m)}" for m in above) + ".")
        if above else None,
        "",
        "## 7. Other kinds of text",
        "",
        "![corpora](figures/huge_corpora.png)",
        "",
        "**How to read it.**",
        "",
        "- **Rows.** The models with huge tokens; **columns** the six corpora of corpora/.",
        "- **Cells.** The mean number of huge tokens per text (left: persistent; right: transient).",
        "",
        "**What we see.**",
        "",
        f"- **One per text, whatever the text** for all models except Mistral ({_rng(pers_c)}).",
    ]
    if mis:
        lines.append(
            "- **Mistral follows the delimiters.** Its persistent huge tokens per text, and the most frequent ones "
            "(count over the 64 texts): "
            + "; ".join(f"{CORPORA[c][1]} {v:.2f} ("
                        + ", ".join(f"“{_show(t)}” {k}" for t, k in mis["corpora"][c]["top_persistent"][:3]) + ")"
                        for c, v in mis_c.items()) + ".")
    if smol_tr:
        lines.append(
            f"- **SmolLM2 1.7B's transient tokens depend on the text:** "
            f"{', '.join(f'{CORPORA[c][1]} {v:.1f}' for c, v in smol_tr.items())} per text.")
    lines += [
        "",
        "## 8. What the literature says, and what we see",
        "",
        "| Published finding | Here |",
        "|---|---|",
        "| Massive activations “emerge suddenly after a single layer of computation, and diminish at the last few "
        f"layers” (Sun et al., 2024). | Yes: above {HUGE:g}× from block {_rng(onset_block, '{:.0f}')}, mostly in one "
        f"MLP step, until relative depth {_rng(end_depth)}. In between the token's norm is nearly fixed and its ratio "
        "to the median falls as the other tokens grow. |",
        "| They sit on the starting token, on the first “strong” delimiter (“.” or “\\n”), or also on delimiters and "
        "“word tokens with weak semantics (such as ‘and’, ‘from’, ‘of’)”, depending on the model; Mistral-7B is in "
        "the last group (Sun et al., 2024). | The first token in "
        f"{len(first_main)} of {len(pm)} models; in Mistral, the first function word or delimiter. Without BOS, "
        "Mistral's first word is huge only briefly. |",
        (f"| GPT-2: “starting token only” (Sun et al., 2024). | Yes, and only {_rng(gpt_peak, '{:.0f}')}× the "
         "median. |") if gpt else None,
        "| Their values “largely stay constant regardless of the input”; they act as bias terms (Sun et al., 2024). "
        f"| The norm varies by {_rng([cvs[m['model_id']][0] for m in below5], '{:.1f}')}% across texts in "
        f"{len(below5)} of {len(cm)} models. We see norms only, not the coordinates. |",
        "| Numeric tokens carry them “only in certain contexts, e.g., dates and years” (Sun et al., 2024). | "
        "Qwen2.5 3.1B: transient huge digits, late in depth. |",
        "| A single “super weight” in `mlp.down_proj` of an early layer creates a “super activation” that persists "
        "through the model (Yu et al., 2024). | The jump is always across an MLP, in an early block for most "
        "models. |",
        "| The attention sink is on the first token, “not necessary to be a BOS token” (Gu et al., 2025). | Without "
        f"BOS, the first word carries the huge norm in {len(first_main)} of {len(pm)} models. "
        + " ".join(f"{_label(m)} passes over a first {quote(handover(m)[0])} and uses {handover(m)[1]}."
                   for m in pm if m["handover"] and m is not mis) + " |",
        "| A sigmoid gate after attention removes massive activations and the attention sink; with it the first "
        "token's share of attention falls from 46.7% to 4.8% on average (Qiu et al., 2025). | Qwen3.5, which has "
        "this gate, has no huge token. |",
        "| Vision transformers have “high-norm tokens appearing during inference primarily in low-informative "
        "background areas of images, that are repurposed for internal computations” (Darcet et al., 2024). | The "
        "later huge tokens here are low-information tokens too: function words, delimiters, spaces, digits. |",
        "",
        "**Why models do this (from the literature, not tested here).**",
        "",
        "- **No-op attention.** Softmax attention must put its weight somewhere. A head that should do nothing puts it "
        "on a token whose key attracts every query and whose value is small. A huge, nearly constant token makes such "
        "a key possible (Xiao et al., 2024; Bondarenko et al., 2023; Sun et al., 2024; Gu et al., 2025). Guo et al. "
        "(2024) find heads that switch between this dormant mode and an active one depending on the input.",
        "- **Removing the need removes them.** Explicit attention biases (Sun et al., 2024), clipped softmax or gated "
        "attention (Bondarenko et al., 2023; Qiu et al., 2025), or sigmoid attention without normalisation (Gu et "
        "al., 2025) remove massive activations in models trained from scratch.",
        "- **Over-mixing.** Barbero et al. (2025) argue that sinks let deep models keep heads idle, which limits the "
        "mixing of tokens that would otherwise make representations collapse.",
        "- **Related but different: outlier features.** Dettmers et al. (2022) found a few hidden dimensions with "
        "large values across many tokens, from about 6.7B parameters. Massive activations are much larger and sit on "
        "a few tokens. Both matter for quantization, and An et al. (2025) relate activation, weight and attention "
        "outliers to the softmax.",
        "",
        "## Caveats",
        "",
        "- **Norms only.** The saved arrays hold the norm of each token at each site, not its coordinates or the "
        "attention weights. We cannot check that the huge norm sits in one or two fixed dimensions (Sun et al.), nor "
        "that attention concentrates on the huge tokens. A light run on a few models could check both.",
        "- **No BOS.** All texts are fed without a BOS token. Mistral's tokenizer normally adds one, and the huge norm "
        "might then sit on it; we have not tested that. Sun et al. explain the role of the starting token by the fact "
        "that “every autoregressive training instance contains an initial token”.",
        f"- **Thresholds.** Huge = above {HUGE:g}×, persistent = huge at ≥ {PERSISTENT:.0%} of the middle layers. "
        "Persistent tokens are far from both thresholds; the count of transient tokens depends on them.",
        "- **Qwen3.5 differs in two ways** from the other families (gated attention and linear attention). We cannot "
        "tell which removes the huge tokens.",
        "- **64 texts per corpus, 20 models.** Counts are exact for these texts; rarer patterns can be missing.",
        "",
        "## Data",
        "",
        "- `huge_summary.csv`: one row per model: counts per kind, persistent huge tokens per text, size, gap to the "
        "ordinary tokens, share of the norm sum, onset and end depth, MLP and attention factors, the block of the jump, "
        "spread across texts, P(huge | first occurrence) and P(huge | repeat), and the counts on the six corpora.",
        "- `huge_tokens.csv`: the decoded later huge tokens and their counts, per model.",
        "- Reproduce with `prenorm-huge` (reads the saved per-token arrays and the tokenizers; about 15 s, under 1 GB).",
        "",
        "## References",
        "",
        "- An, Y. et al. (2025). Systematic Outliers in Large Language Models. ICLR 2025. "
        "[arXiv:2502.06415](https://arxiv.org/abs/2502.06415)",
        "- Barbero, F. et al. (2025). Why do LLMs attend to the first token? "
        "[arXiv:2504.02732](https://arxiv.org/abs/2504.02732)",
        "- Bondarenko, Y., Nagel, M., Blankevoort, T. (2023). Quantizable Transformers: Removing Outliers by Helping "
        "Attention Heads Do Nothing. NeurIPS 2023. [arXiv:2306.12929](https://arxiv.org/abs/2306.12929)",
        "- Darcet, T., Oquab, M., Mairal, J., Bojanowski, P. (2024). Vision Transformers Need Registers. ICLR 2024. "
        "[arXiv:2309.16588](https://arxiv.org/abs/2309.16588)",
        "- Dettmers, T., Lewis, M., Belkada, Y., Zettlemoyer, L. (2022). LLM.int8(): 8-bit Matrix Multiplication for "
        "Transformers at Scale. NeurIPS 2022. [arXiv:2208.07339](https://arxiv.org/abs/2208.07339)",
        "- Gu, X. et al. (2025). When Attention Sink Emerges in Language Models: An Empirical View. ICLR 2025. "
        "[arXiv:2410.10781](https://arxiv.org/abs/2410.10781)",
        "- Guo, T. et al. (2024). Active-Dormant Attention Heads: Mechanistically Demystifying Extreme-Token Phenomena "
        "in LLMs. [arXiv:2410.13835](https://arxiv.org/abs/2410.13835)",
        "- Qiu, Z. et al. (2025). Gated Attention for Large Language Models: Non-linearity, Sparsity, and "
        "Attention-Sink-Free. NeurIPS 2025. [arXiv:2505.06708](https://arxiv.org/abs/2505.06708)",
        "- Sun, M., Chen, X., Kolter, J. Z., Liu, Z. (2024). Massive Activations in Large Language Models. COLM 2024. "
        "[arXiv:2402.17762](https://arxiv.org/abs/2402.17762)",
        "- Xiao, G., Tian, Y., Chen, B., Han, S., Lewis, M. (2024). Efficient Streaming Language Models with Attention "
        "Sinks. ICLR 2024. [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)",
        "- Yu, M., Wang, D., Shan, Q., Reed, C., Wan, A. (2024). The Super Weight in Large Language Models. "
        "[arXiv:2411.07191](https://arxiv.org/abs/2411.07191)",
    ]
    (out / "README.md").write_text("\n".join(l for l in lines if l is not None) + "\n")


def report(models, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    fig_out = out / "figures"
    fig_census(models, fig_out)
    fig_depth(models, fig_out)
    fig_absolute(models, fig_out)
    fig_sublayer(models, fig_out)
    fig_tokens(models, fig_out)
    fig_constancy(models, fig_out)
    fig_corpora(models, fig_out)
    write_csv(models, out)
    write_readme(models, out)
