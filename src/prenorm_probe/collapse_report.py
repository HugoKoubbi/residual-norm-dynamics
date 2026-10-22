"""Figures and plain-language report for the collapse measurements (``prenorm-collapse-report``).

Reads the latest complete 64-text collapse run of every model (``runs/*_collapse_*``) and
writes ``collapse/``: figures (PNG + PDF), ``collapse/summary.csv`` and a README that
explains every figure (how to read it, what it shows, caveats). Plotting only: every
statistic was reduced on MPS by ``prenorm-collapse``; the averages over texts and the
small per-figure summaries here run on the host on those reduced arrays.
"""

from __future__ import annotations

import argparse
import csv
import glob
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import REPO_ROOT
from .results import read_json
from .stat import FAMILIES, PANELS, family_of, size_label

SITE_KIND_LABEL = {"pre_attn": "block input", "pre_mixer": "block input", "pre_mlp": "after the mixer", "pre_final": "final"}


@dataclass
class ModelCollapse:
    model_id: str
    family: str
    size: str
    n_params: int
    L: int
    d: int
    norm_kind: str
    dtype: str
    run: str
    z: dict = field(repr=False)
    depth: np.ndarray = field(repr=False)        # [S] relative depth of each site
    block: np.ndarray = field(repr=False)        # [S] bool, block inputs (+ pre_final)
    block_types: list | None = None              # hybrid only: linear_attention | full_attention per layer


def load_collapse(runs_root: Path, corpus: str = "wikitext") -> list[ModelCollapse]:
    from .corpora import corpus_sha

    sha = corpus_sha(corpus)
    best: dict[str, Path] = {}
    for m in sorted(glob.glob(str(runs_root / "*_collapse_*" / "models" / "*" / "manifest.json"))):
        man = read_json(m)
        if man.get("status") == "complete" and man.get("n_sequences", 0) >= 64 and man.get("corpus_sha256") == sha:
            best[man["model_id"]] = Path(m).parent
    out = []
    for mid, p in best.items():
        man = read_json(p / "manifest.json")
        with np.load(p / "collapse.npz", allow_pickle=False) as zz:
            z = {k: zz[k] for k in zz.files}
        L = int(man["num_layers"])
        types = z["site_type"]
        layer = z["site_layer"].astype(float)
        depth = (layer + np.where(types == "pre_mlp", 0.5, 0.0)) / L
        out.append(ModelCollapse(mid, family_of(mid), size_label(man["parameter_count"]), man["parameter_count"], L,
                                 int(man["width"]), man["norm_kind"], man["model_dtype"], p.parent.parent.name, z, depth,
                                 z["site_is_block_input"].astype(bool), man.get("block_types")))
    order = [f for f, _ in FAMILIES]
    return sorted(out, key=lambda m: (order.index(m.family), m.n_params))


def _P():
    from . import plot as P

    return P


def _save(P, fig, out: Path, name: str, caption: str):
    P._caption(fig, caption)
    fig.savefig(out / f"{name}.png", dpi=165, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    P.plt.close(fig)


def _legend(ax, **kw):
    return ax.legend(frameon=True, framealpha=0.9, facecolor="#fcfcfb", edgecolor="none", **kw)


def _fam_color(P):
    return {f: P.SERIES[i % len(P.SERIES)] for i, (f, _) in enumerate(FAMILIES)}


def _panels(P, title, figsize=(15.5, 9.2)):
    fig, axes = P.plt.subplots(2, 3, figsize=figsize)
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.995)
    fig.subplots_adjust(hspace=0.36, wspace=0.3)
    return fig, axes.flatten()


def _plain_log(ax, subs=(1.0, 2.0, 5.0)):
    """Log axis with plain tick labels (2, 5, 10, 20 ...) instead of 2×10^0."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=subs))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def _in_panel(models, panel):
    return [m for m in models if m.family in panel]


# ----------------------------------------------------------------------------
# Derived quantities
# ----------------------------------------------------------------------------

def sublayer_contributions(m: ModelCollapse, key: str = "mean_cos", transform=None):
    """Mean over texts of the change of a per-text statistic across each attention (mixer) and each MLP sublayer.

    Returns (depth_a, attn, depth_m, mlp, mixer_type): the change across the mixer of block ell and across its MLP,
    at the relative depth of the block input; ``mixer_type`` is the hybrid block type or "attention".
    """
    v = (m.z[key] if transform is None else transform(m.z[key])).mean(1)   # [S]
    types = m.z["site_type"]
    first = types[0]
    attn, mlp, depth_a, depth_m, kind = [], [], [], [], []
    for i, t in enumerate(types):
        if t == first:                       # block input -> after the mixer
            attn.append(v[i + 1] - v[i])
            depth_a.append(m.depth[i])
            ell = int(m.z["site_layer"][i])
            kind.append(m.block_types[ell] if m.block_types else "attention")
        elif t == "pre_mlp":                 # after the mixer -> next block input (or final)
            mlp.append(v[i + 1] - v[i])
            depth_m.append(m.depth[i])
    return np.array(depth_a), np.array(attn), np.array(depth_m), np.array(mlp), np.array(kind)


def _norm_fit(model_id: str) -> dict | None:
    """Row of the three-regime fit of the median norm (stat/regime_fits.csv)."""
    p = REPO_ROOT / "stat" / "regime_fits.csv"
    if not p.exists():
        return None
    with open(p) as fh:
        for r in csv.DictReader(fh):
            if r["model_id"] == model_id and r["curve"] == "norm":
                return r
    return None


def norm_regimes(model_id: str) -> tuple[float, float] | None:
    """(τ1/L, τ2/L) of the three-regime fit of the median norm."""
    r = _norm_fit(model_id)
    return (float(r["tau1_over_L"]), float(r["tau2_over_L"])) if r else None


def phase_slopes(m: ModelCollapse, values: np.ndarray, taus: tuple[float, float]) -> list[float]:
    """Least-squares slope of ``values`` (per block input) against relative depth in each of the three norm phases.

    Same range as the norm fits (2 <= t <= L-1); slopes are per 10% of the depth.
    """
    s = m.depth[m.block]
    v = values[m.block]
    t = np.rint(s * m.L)
    keep = (t >= 2) & (t <= m.L - 1)
    s, v = s[keep], v[keep]
    edges = [0.0, taus[0], taus[1], 1.0 + 1e-9]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (s >= lo - 1e-9) & (s <= hi + 1e-9)
        out.append(float(np.polyfit(s[sel], v[sel], 1)[0] / 10) if sel.sum() >= 3 else float("nan"))
    return out


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

EXAMPLE_MODELS = ["openai-community/gpt2-xl", "Qwen/Qwen3-4B-Base", "Qwen/Qwen3.5-4B-Base"]


def fig_example_similarity(models, out):
    P = _P()
    ms = [m for mid in EXAMPLE_MODELS for m in models if m.model_id == mid]
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("div", ["#104281", "#3987e5", "#9ec5f4", "#f0efec", "#f3b0ad", "#e34948",
                                                     "#9c2223"])
    fig, axes = P.plt.subplots(len(ms), 5, figsize=(16, 3.35 * len(ms) + 0.6), squeeze=False)
    for r, m in enumerate(ms):
        for c in range(5):
            ax = axes[r, c]
            im = ax.imshow(m.z["example_cos"][c].astype(np.float32), cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
            ax.set_xticks([0, 32, 64])
            ax.set_yticks([0, 32, 64])
            ax.tick_params(labelsize=7)
            ax.grid(False)
            if r == 0:
                ax.set_title(f"{int(100 * m.z['example_depths'][c])}% of the depth", fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{m.family} {m.size}\n({m.norm_kind})\ntoken position", fontsize=9)
            if r == len(ms) - 1:
                ax.set_xlabel("token position", fontsize=8)
    cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
    cb.set_label("cosine similarity between two tokens")
    fig.suptitle("What collapse looks like: similarity between every pair of tokens of one text, through the network",
                 fontsize=12.5, fontweight="bold", y=1.0)
    _save(P, fig, out, "example_similarity",
          "First 96 tokens of the same WikiText excerpt, tokenised by each model. Pixel (i, j) = cosine between the "
          "vectors of tokens i and j at that depth (red: same direction, white: orthogonal, blue: opposite). Row/column 0 "
          "is the first token. A uniformly red square means every token points the same way (collapse); a white square "
          "with a red diagonal means tokens are all different.")


def fig_pairwise_cosine(models, out, key="mean_cos", name="pairwise_cosine",
                        title="How similar are the tokens of a text? Mean cosine between all pairs of tokens",
                        ylabel="mean cosine between token pairs"):
    P = _P()
    fig, axes = _panels(P, title)
    for ax, panel in zip(axes, PANELS):
        ms = _in_panel(models, panel)
        for i, m in enumerate(ms):
            col = P.SERIES[i % len(P.SERIES)]
            v = m.z[key]                                    # [S, n_texts]
            for j in range(v.shape[1]):
                ax.plot(m.depth, v[:, j], color=col, lw=0.4, alpha=0.12)
            ax.plot(m.depth, v.mean(1), color=col, lw=2.2, label=f"{m.family} {m.size} (L={m.L})")
        ax.set_title(" / ".join(panel), fontsize=10)
        ax.set_xlabel("relative depth (fraction of the layers)")
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_xlim(0, 1)
        if ms:
            _legend(ax, fontsize=7, loc="best")
    _save(P, fig, out, name,
          "Thin lines: each of the 64 texts separately; thick line: their mean. Every site is shown (block inputs and "
          "the point between the attention/mixer and the MLP of each block). Position 0 excluded. Unit vectors: only "
          "directions count, not lengths.")


def fig_effective_dimension(models, out):
    P = _P()
    fig, axes = _panels(P, "How many independent directions do the tokens of a text occupy? (common direction removed)")
    for ax, panel in zip(axes, PANELS):
        ms = _in_panel(models, panel)
        for i, m in enumerate(ms):
            col = P.SERIES[i % len(P.SERIES)]
            v = m.z["pr_centered"]
            q25, q50, q75 = np.percentile(v, [25, 50, 75], axis=1)
            ax.fill_between(m.depth, q25, q75, color=col, alpha=0.18, lw=0)
            ax.plot(m.depth, q50, color=col, lw=2.0, label=f"{m.family} {m.size} (L={m.L}, d={m.d})")
        ax.set_title(" / ".join(panel), fontsize=10)
        ax.set_xlabel("relative depth (fraction of the layers)")
        ax.set_ylabel("effective number of directions\n(participation ratio)", fontsize=8.5)
        ax.set_xlim(0, 1)
        _plain_log(ax)
        if ms:
            _legend(ax, fontsize=7, loc="best")
    _save(P, fig, out, "effective_dimension",
          "Participation ratio (Σλ)²/Σλ² of the token cloud of each text after removing its mean direction (λ: variances "
          "along the principal directions). 1 = all tokens differ along a single line; large = the differences are spread "
          "over many directions. Line: median over the 64 texts; band: 25–75% of the texts. Texts have up to 511 tokens "
          "(position 0 excluded). Log scale.")


def fig_attention_vs_mlp(models, out):
    P = _P()
    from matplotlib.lines import Line2D

    fig, axes = _panels(P, "Which sublayer makes tokens more alike? Accumulated change of the mean cosine")
    for ax, panel in zip(axes, PANELS):
        ms = _in_panel(models, panel)
        for i, m in enumerate(ms):
            col = P.SERIES[i % len(P.SERIES)]
            da, a, dm, b, _ = sublayer_contributions(m)
            ax.plot(np.r_[0, da + 1 / m.L], np.r_[0, np.cumsum(a)], color=col, lw=2.0, label=f"{m.family} {m.size}")
            ax.plot(np.r_[0, dm + 0.5 / m.L], np.r_[0, np.cumsum(b)], color=col, lw=1.6, ls="--")
        ax.axhline(0, color=P.INK_2, lw=0.8)
        ax.set_title(" / ".join(panel), fontsize=10)
        ax.set_xlabel("relative depth (fraction of the layers)")
        ax.set_ylabel("accumulated change of the mean cosine", fontsize=8.5)
        ax.set_xlim(0, 1)
        if ms:
            h, lab = ax.get_legend_handles_labels()
            h += [Line2D([], [], color=P.INK_2, lw=2.0), Line2D([], [], color=P.INK_2, lw=1.6, ls="--")]
            lab += ["attention / mixer", "MLP"]
            _legend(ax, handles=h, labels=lab, fontsize=7, loc="best")
    _save(P, fig, out, "attention_vs_mlp",
          "For every block, the change of the text's mean pairwise cosine across the attention (or DeltaNet / attention "
          "mixer) sublayer and across the MLP sublayer, averaged over the 64 texts and accumulated from the input (both "
          "curves start at 0). Solid: attention/mixer; dashed: MLP; same colour = same model. Rising = that sublayer makes "
          "tokens more alike. Solid + dashed at the right end = total change of the mean cosine through the network.")


def _sublayer_table(models, key, transform=None):
    rows = []
    for m in models:
        da, a, dm, b, kind = sublayer_contributions(m, key, transform)
        groups = [("MLP", b)]
        if m.block_types:
            groups = [("DeltaNet mixer", a[kind == "linear_attention"]), ("attention", a[kind == "full_attention"])] + groups
        else:
            groups = [("attention", a)] + groups
        rows.append((m, groups))
    return rows


def fig_sublayer_summary(models, out):
    P = _P()
    style = {"attention": (P.SERIES[0], "o"), "DeltaNet mixer": (P.SERIES[2], "D"), "MLP": (P.SERIES[1], "s")}
    specs = [("mean_cos", None, "change of the mean cosine across one sublayer\n(> 0: tokens become more alike)",
              "A. Similarity between tokens"),
             ("pr_centered", np.log, "change of log(effective number of directions)\nacross one sublayer (> 0: more directions)",
              "B. Effective number of directions")]
    n = len(models)
    fig, axes = P.plt.subplots(1, 2, figsize=(14, 0.36 * n + 2.2), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    for ax, (key, tr, xlab, title) in zip(axes, specs):
        seen = set()
        for r, (m, groups) in enumerate(_sublayer_table(models, key, tr)):
            y0 = n - 1 - r
            for g, (name, vals) in enumerate(groups):
                col, mk = style[name]
                y = y0 + (g - (len(groups) - 1) / 2) * 0.22
                lo, med, hi = np.percentile(vals, [25, 50, 75])
                ax.plot([lo, hi], [y, y], color=col, lw=1.6, alpha=0.55, solid_capstyle="round")
                ax.plot([med], [y], mk, color=col, ms=5.5, mec="#fcfcfb", mew=0.6,
                        label=name if name not in seen else None)
                seen.add(name)
        ax.axvline(0, color=P.INK_2, lw=0.9)
        ax.set_xlabel(xlab, fontsize=9)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="y", visible=False)
    h, lab = axes[0].get_legend_handles_labels()
    order = [lab.index(k) for k in ("attention", "DeltaNet mixer", "MLP") if k in lab]
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="upper center", bbox_to_anchor=(0.5, 0.965),
               ncol=3, fontsize=9, frameon=False)
    axes[0].set_yticks(range(n), [f"{m.family} {m.size} (L={m.L})" for m in reversed(models)], fontsize=8)
    axes[0].set_ylim(-0.7, n - 0.3)
    fig.suptitle("Role of each sublayer, model by model: which one brings tokens together, which one pushes them apart?",
                 fontsize=12.5, fontweight="bold", y=1.0)
    _save(P, fig, out, "sublayer_summary",
          "One row per model. For every block, the change of a text statistic across its attention/mixer sublayer and "
          "across its MLP sublayer (mean over the 64 texts). Marker: median over the blocks of the model; bar: 25–75% of "
          "the blocks. For the Qwen3.5 hybrids the Gated DeltaNet mixers (3 of every 4 blocks) and the full-attention "
          "mixers are shown separately. Position 0 excluded.")


def fig_neural_collapse(models, out):
    P = _P()
    fc = _fam_color(P)
    fig, axes = P.plt.subplots(1, 3, figsize=(18, 5.7))
    fig.subplots_adjust(wspace=0.3)
    titles = {"cur": "A. Groups = the word itself\n(all occurrences of 'the', of ',', ...)",
              "next": "B. Groups = the next word\n(all tokens followed by 'the', by ',', ...)"}
    g = np.linspace(0, 1, 41)
    for ax, kind in zip(axes, ("cur", "next")):
        seen, shuf = set(), []
        for m in models:
            bi = m.block
            ax.plot(m.depth[bi], m.z[f"corpus_nc1_{kind}"][bi], color=fc[m.family], lw=1.3, alpha=0.85,
                    label=m.family if m.family not in seen else None)
            seen.add(m.family)
            shuf.append(np.interp(g, m.depth[bi], m.z[f"corpus_nc1_{kind}_shuffled"][bi]))
        shuf = np.array(shuf)
        ax.fill_between(g, np.percentile(shuf, 5, 0), np.percentile(shuf, 95, 0), color=P.GRID, alpha=0.9, lw=0,
                        label="random groups (control)")
        _plain_log(ax, subs=(1.0, 3.0))
        ax.set_ylim(0.05, 400)
        ax.set_xlim(0, 1)
        ax.set_xlabel("relative depth (fraction of the layers)")
        ax.set_ylabel("spread inside groups / spread between groups\n(lower = tighter, better separated groups)",
                      fontsize=8.5)
        ax.set_title(titles[kind], fontsize=10)
    axes[0].annotate("at the input this is 0 for models without\nposition embeddings: every occurrence of\na word is "
                     "the same vector", xy=(0.004, 0.055), xytext=(0.1, 0.075), fontsize=7, color=P.INK_2,
                     arrowprops=dict(arrowstyle="->", color=P.INK_2, lw=0.7))
    ax = axes[2]
    seen = set()
    for m in models:
        bi = np.nonzero(m.block)[0][1:]
        r = m.z["corpus_nc1_next"][bi] / m.z["corpus_nc1_cur"][bi]
        ax.plot(m.depth[bi], r, color=fc[m.family], lw=1.3, alpha=0.85, label=m.family if m.family not in seen else None)
        seen.add(m.family)
    ax.axhline(1, color=P.INK, lw=1.0, ls=":")
    ax.text(0.02, 1.08, "↑ grouped more by the word itself", ha="left", fontsize=7.5, color=P.INK_2)
    ax.text(0.02, 0.92, "↓ grouped more by the next word", ha="left", va="top", fontsize=7.5, color=P.INK_2)
    _plain_log(ax)
    ax.set_xlim(0, 1)
    ax.set_xlabel("relative depth (fraction of the layers)")
    ax.set_ylabel("ratio B / A", fontsize=9)
    ax.set_ylim(0.7, 700)
    ax.set_title("C. Which grouping is tighter?\n(from the first block on)", fontsize=10)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=len(lab), fontsize=8.5, frameon=False)
    fig.suptitle("Neural collapse across the corpus: are token vectors grouped by what they are, or by what comes next?",
                 fontsize=12.5, fontweight="bold", y=1.09)
    _save(P, fig, out, "neural_collapse",
          "NC1-style ratio tr Σ_W / tr Σ_B on unit vectors, block inputs, one line per model (colour = family). Groups: the "
          "40 most frequent tokens (A) or next tokens (B) of the 64 texts, each with at least 10 occurrences. Σ_W: spread of "
          "the tokens around their group mean; Σ_B: spread of the group means. Grey: 5–95% range over models of the same "
          "ratio with random groups of the same sizes (no structure). Position 0 excluded.")


def fig_token_distribution(models, out):
    P = _P()
    reps = []
    for f, _ in FAMILIES:
        fm = [m for m in models if m.family == f]
        if fm:
            reps.append(max(fm, key=lambda m: m.n_params))
    fig, axes = P.plt.subplots(1, len(reps), figsize=(2.6 * len(reps) + 1, 4.8), sharey=True, squeeze=False)
    axes = axes[0]
    ramp = ["#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#0d366b"]
    bins = np.linspace(-0.5, 1.0, 76)
    for ax, m in zip(axes, reps):
        bi = np.nonzero(m.block)[0]
        for j, s_target in enumerate((0.0, 0.25, 0.5, 0.75, 1.0)):
            i = bi[np.argmin(np.abs(m.depth[bi] - s_target))]
            h, _ = np.histogram(m.z["cos_to_mean"][i].astype(np.float32), bins=bins, density=True)
            ax.plot(0.5 * (bins[1:] + bins[:-1]), h, color=ramp[j], lw=1.6, label=f"{int(100 * s_target)}%")
        ax.set_title(f"{m.family} {m.size}", fontsize=9.5)
        ax.set_xlabel("cosine with the text's\nmean direction", fontsize=8)
        ax.set_xlim(-0.4, 1.0)
    axes[0].set_ylabel("density of tokens")
    _legend(axes[0], fontsize=7.5, loc="upper left", title="depth", title_fontsize=8)
    fig.suptitle("Beyond the average: how the individual tokens align with their text's common direction",
                 fontsize=12.5, fontweight="bold", y=1.03)
    _save(P, fig, out, "token_distribution",
          "Largest model of each family. For every token (position 0 excluded), the cosine between its vector and the mean "
          "direction of its text; histogram over all tokens of the 64 texts, at five depths (light: input, dark: output). "
          "A narrow peak near 1 = all tokens share the direction; a wide spread = tokens differ.")


def fig_pca(models, out):
    P = _P()
    ms = [m for mid in EXAMPLE_MODELS for m in models if m.model_id == mid]
    fig, axes = P.plt.subplots(len(ms), 5, figsize=(16, 3.3 * len(ms) + 0.5), squeeze=False)
    fig.subplots_adjust(hspace=0.42)
    from matplotlib.colors import LinearSegmentedColormap

    seq = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#6da7ec", "#256abf", "#0d366b"])
    for r, m in enumerate(ms):
        for c in range(5):
            ax = axes[r, c]
            X = m.z["example_pca"][c]
            share = float(m.z["example_pca_var"][c].sum() / m.z["example_pca_total"][c])
            sc = ax.scatter(X[:, 0], X[:, 1], c=np.arange(1, len(X) + 1), cmap=seq, s=9, lw=0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title(f"{int(100 * m.z['example_depths'][c])}% of the depth\n2 directions = {100 * share:.0f}% of "
                         "the spread", fontsize=8.6)
            if c == 0:
                ax.set_ylabel(f"{m.family} {m.size}", fontsize=10)
    cb = fig.colorbar(sc, ax=axes, fraction=0.015, pad=0.01)
    cb.set_label("token position in the text")
    fig.suptitle("The tokens of one text, projected on their two main directions, through the network", fontsize=12.5,
                 fontweight="bold", y=1.0)
    _save(P, fig, out, "pca_example",
          f"Each dot is one token of the example text (the first WikiText excerpt, about {len(ms[0].z['example_pca'][0])} "
          "tokens, position 0 excluded), colour = its position. Unit vectors, mean direction removed, projected on the two "
          "directions along which the tokens differ most (PCA computed by orthogonal iteration on MPS). Title: share of "
          "the total spread captured by these two directions; axes are not comparable between panels.")


PHASES = ("early\n(before τ1)", "middle\n(τ1 → τ2)", "late\n(after τ2)")


def fig_norm_phases(models, out):
    P = _P()
    fc = _fam_color(P)
    specs = [("mean_cos", None, "change of the mean pairwise cosine\nper 10% of the depth",
              "A. Do tokens become more alike?"),
             ("pr_centered", np.log, "change of log(effective number of directions)\nper 10% of the depth",
              "B. Do tokens use more directions?")]
    fig, axes = P.plt.subplots(1, 2, figsize=(13.5, 5.5))
    fig.subplots_adjust(wspace=0.3)
    res = {}
    for ax, (key, tr, ylab, title) in zip(axes, specs):
        seen, rows = set(), []
        for j, m in enumerate(models):
            taus = norm_regimes(m.model_id)
            if taus is None:
                continue
            v = (m.z[key] if tr is None else tr(m.z[key])).mean(1)
            sl = phase_slopes(m, v, taus)
            rows.append((m.model_id, sl))
            off = (j - (len(models) - 1) / 2) * 0.012
            ax.plot(np.arange(3) + off, sl, "-o", color=fc[m.family], lw=0.9, ms=4, alpha=0.75,
                    label=m.family if m.family not in seen else None)
            seen.add(m.family)
        med = np.nanmedian(np.array([r[1] for r in rows]), axis=0)
        ax.plot(np.arange(3), med, "-", color=P.INK, lw=2.8, alpha=0.9, label="median over models", zorder=5)
        ax.axhline(0, color=P.INK_2, lw=0.8)
        ax.set_xticks(range(3), PHASES)
        ax.set_xlim(-0.35, 2.35)
        ax.set_ylabel(ylab, fontsize=9)
        ax.set_title(title, fontsize=10.5)
        _legend(ax, fontsize=7.5, loc="best")
        res[key] = rows
    fig.suptitle("The three phases of norm growth seen through the geometry of the tokens", fontsize=12.5,
                 fontweight="bold", y=1.02)
    _save(P, fig, out, "norm_phases",
          "For each model, the three depth ranges found for the median norm (stat/: fast, slow, fast growth; breakpoints τ1, "
          "τ2). In each range, slope of a least-squares line through the block-input values (mean over the 64 texts) against "
          "relative depth, on the same layers as the norm fits (2 ≤ t ≤ L−1). One line per model (colour = family; small "
          "horizontal offsets to avoid overlap); black: median over models.")
    return res


# ----------------------------------------------------------------------------
# README
# ----------------------------------------------------------------------------

def _at(m: ModelCollapse, arr: np.ndarray, t: int) -> float:
    """Value at the block input after t blocks (t = L: before the final norm)."""
    bi = np.nonzero(m.block)[0]
    return float(arr[bi[t]])


def summary_rows(models):
    rows = []
    for m in models:
        bi = np.nonzero(m.block)[0]
        mid = bi[2:m.L]                                     # 2 <= t <= L-1
        mc = m.z["mean_cos"].mean(1)
        pr = np.median(m.z["pr_centered"], axis=1)
        _, a, _, b, kind = sublayer_contributions(m)
        _, la, _, lb, _ = sublayer_contributions(m, "pr_centered", np.log)
        n1c, n1n = m.z["corpus_nc1_cur"], m.z["corpus_nc1_next"]
        ratio = n1n[bi[1:]] / n1c[bi[1:]]
        below = np.nonzero(ratio < 1)[0]
        taus = norm_regimes(m.model_id)
        nf = _norm_fit(m.model_id)
        ph_c = phase_slopes(m, mc, taus) if taus else [float("nan")] * 3
        ph_p = phase_slopes(m, np.log(m.z["pr_centered"]).mean(1), taus) if taus else [float("nan")] * 3
        row = {
            "model_id": m.model_id, "family": m.family, "size": m.size, "L": m.L, "d": m.d, "norm": m.norm_kind,
            "dtype": m.dtype,
            "mean_cos_t0": _at(m, mc, 0), "mean_cos_t1": _at(m, mc, 1),
            "mean_cos_early_max": float(mc[bi[1:max(2, m.L // 4 + 1)]].max()),
            "mean_cos_mid_min": float(mc[mid].min()), "mean_cos_mid_min_depth": float(m.depth[mid][np.argmin(mc[mid])]),
            "mean_cos_t_Lm1": _at(m, mc, m.L - 1), "mean_cos_final": _at(m, mc, m.L),
            "mean_cos_text_sd_Lm1": _at(m, m.z["mean_cos"].std(1), m.L - 1),
            "pr_t0": _at(m, pr, 0), "pr_mid_max": float(pr[mid].max()),
            "pr_mid_max_depth": float(m.depth[mid][np.argmax(pr[mid])]), "pr_t_Lm1": _at(m, pr, m.L - 1),
            "pr_final": _at(m, pr, m.L),
            "attn_median_change": float(np.median(a)), "mlp_median_change": float(np.median(b)),
            "attn_share_up": float((a > 0).mean()), "mlp_share_up": float((b > 0).mean()),
            "attn_total_change": float(a.sum()), "mlp_total_change": float(b.sum()),
            "deltanet_median_change": float(np.median(a[kind == "linear_attention"])) if m.block_types else float("nan"),
            "fullattn_median_change": float(np.median(a[kind == "full_attention"])) if m.block_types else float("nan"),
            "attn_median_dlogpr": float(np.median(la)), "mlp_median_dlogpr": float(np.median(lb)),
            "nc1_cur_t0": _at(m, n1c, 0), "nc1_cur_t1": _at(m, n1c, 1), "nc1_cur_final": _at(m, n1c, m.L),
            "nc1_next_t0": _at(m, n1n, 0), "nc1_next_t1": _at(m, n1n, 1), "nc1_next_min": float(n1n[bi].min()),
            "nc1_next_final": _at(m, n1n, m.L),
            "nc1_cur_shuffled_final": _at(m, m.z["corpus_nc1_cur_shuffled"], m.L),
            "nc1_next_shuffled_final": _at(m, m.z["corpus_nc1_next_shuffled"], m.L),
            "next_over_cur_t1": float(ratio[0]), "next_over_cur_final": float(ratio[-1]),
            "nc1_next_drop_after_half": float((np.interp(0.5, m.depth[bi[1:]], n1n[bi[1:]]) - n1n[bi[-1]])
                                              / (n1n[bi[1]] - n1n[bi[-1]])) if n1n[bi[1]] > n1n[bi[-1]] else float("nan"),
            "nc1_max_after_input": float(max(n1c[bi[1:]].max(), n1n[bi[1:]].max())),
            "next_tighter_from_depth": float(m.depth[bi[1:]][below[0]]) if below.size else float("nan"),
            "nc2_equinorm_next_final": _at(m, m.z["corpus_nc2_equinorm_next"], m.L),
            "nc2_cos_mean_next_final": _at(m, m.z["corpus_nc2_cos_mean_next"], m.L),
            "nc2_cos_std_next_final": _at(m, m.z["corpus_nc2_cos_std_next"], m.L),
            "nc2_simplex_cos": _at(m, m.z["corpus_nc2_simplex_cos_next"], m.L),
            "sink_effect_max": float((m.z["mean_cos_with0"] - m.z["mean_cos"]).mean(1).min()),
            "tau1_norm": taus[0] if taus else float("nan"), "tau2_norm": taus[1] if taus else float("nan"),
            "norm_rate_middle": float(nf["lam2"]) if nf else float("nan"),
            "norm_rate_late": float(nf["lam3"]) if nf else float("nan"),
        }
        for k, ph in enumerate(("early", "middle", "late")):
            row[f"slope_cos_{ph}"] = ph_c[k]
            row[f"slope_logpr_{ph}"] = ph_p[k]
        rows.append(row)
    return rows


def _rng(vals, nd=2):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    lo, hi = min(vals), max(vals)
    if f"{lo:.{nd}f}" == f"{hi:.{nd}f}":
        return f"{lo:.{nd}f}"
    return f"{lo:.{nd}f} to {hi:.{nd}f}" if lo < 0 else f"{lo:.{nd}f}–{hi:.{nd}f}"


def _family_table(rows):
    out = ["| Family | Models | Normalisation | Mean cosine: input → after block 1 → lowest (at depth) → before the last "
           "block → output | Effective directions: input → highest → output | NC1 next / current word at the output |",
           "| --- | --- | --- | --- | --- | --- |"]
    for f, _ in FAMILIES:
        fr = [r for r in rows if r["family"] == f]
        if not fr:
            continue
        out.append(
            f"| {f} | {', '.join(r['size'] for r in fr)} | {fr[0]['norm']} | "
            f"{_rng([r['mean_cos_t0'] for r in fr])} → {_rng([r['mean_cos_t1'] for r in fr])} → "
            f"{_rng([r['mean_cos_mid_min'] for r in fr])} ({_rng([100 * r['mean_cos_mid_min_depth'] for r in fr], 0)}%) → "
            f"{_rng([r['mean_cos_t_Lm1'] for r in fr])} → {_rng([r['mean_cos_final'] for r in fr])} | "
            f"{_rng([r['pr_t0'] for r in fr], 0)} → {_rng([r['pr_mid_max'] for r in fr], 0)} → "
            f"{_rng([r['pr_final'] for r in fr], 0)} | {_rng([r['next_over_cur_final'] for r in fr], 1)} |")
    return out


REALIGN_THRESHOLD = 0.45   # mean cosine before the last block separating the two end behaviours (gap 0.40 -> 0.51)


def _names(rs):
    names = [f"{r['family']} {r['size']}" for r in rs]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def write_readme(models, rows, out: Path):
    n = len(rows)
    med = lambda k, rs=rows: float(np.nanmedian([r[k] for r in rs]))  # noqa: E731
    cnt = lambda cond, rs=rows: sum(bool(cond(r)) for r in rs)  # noqa: E731
    fam = lambda *fs: [r for r in rows if r["family"] in fs]  # noqa: E731
    hyb, gpt = fam("Qwen3.5"), fam("GPT-2")
    hi = [r for r in rows if r["mean_cos_t_Lm1"] > REALIGN_THRESHOLD]
    lo = [r for r in rows if r["mean_cos_t_Lm1"] <= REALIGN_THRESHOLD]
    sep = max(r["slope_cos_late"] for r in lo) < min(r["slope_cos_late"] for r in hi) if lo and hi else False
    rises = cnt(lambda r: r["mean_cos_t_Lm1"] > r["mean_cos_t0"])
    attn_up = cnt(lambda r: r["attn_median_change"] > 0)
    mlp_down = cnt(lambda r: r["mlp_median_change"] < 0)
    attn_tot = cnt(lambda r: r["attn_total_change"] > 0)
    mlp_tot = cnt(lambda r: r["mlp_total_change"] < 0)
    attn_dim_down = cnt(lambda r: r["attn_median_dlogpr"] < 0)
    mlp_dim_up = cnt(lambda r: r["mlp_median_dlogpr"] > 0)
    jump = cnt(lambda r: r["mean_cos_t1"] - r["mean_cos_t0"] > 0.1)
    late_up = cnt(lambda r: r["slope_cos_late"] > r["slope_cos_middle"])
    late_up_hi = cnt(lambda r: r["slope_cos_late"] > r["slope_cos_middle"], hi)
    late_dim = cnt(lambda r: r["slope_logpr_late"] < r["slope_logpr_middle"])
    lo_fast = [r for r in lo if r["norm_rate_late"] > r["norm_rate_middle"]]
    lo_slow = [r for r in lo if r not in lo_fast]
    next_down = cnt(lambda r: r["nc1_next_final"] < r["nc1_next_t1"])
    cur_up = cnt(lambda r: r["nc1_cur_final"] > r["nc1_cur_t1"])
    never = cnt(lambda r: not np.isfinite(r["next_tighter_from_depth"]))
    pr_early = cnt(lambda r: r["pr_mid_max_depth"] <= 0.25)
    gpt_dip = cnt(lambda r: r["mean_cos_mid_min"] < r["mean_cos_early_max"] - 0.05
                  and r["mean_cos_mid_min_depth"] > 0.3, gpt)
    closest = sorted(rows, key=lambda r: r["next_over_cur_final"])[:5]
    last_down = cnt(lambda r: r["mean_cos_final"] < r["mean_cos_t_Lm1"])
    pr_late = [r for r in rows if r["pr_mid_max_depth"] > 0.25]
    pr_narrow = cnt(lambda r: r["pr_final"] < r["pr_mid_max"])
    half = [r for r in rows if np.isfinite(r["nc1_next_drop_after_half"])]
    half_most = cnt(lambda r: r["nc1_next_drop_after_half"] > 0.5, half)
    big = max(rows, key=lambda r: r["attn_total_change"])
    hi_fams = list(dict.fromkeys(r["family"] for r in hi))
    lo_std = [r for r in lo if r["family"] != "Qwen3.5"]
    lines = [
        "# Collapse: how the tokens of a text are arranged, layer after layer",
        "",
        f"The [depth statistics](../stat/README.md) followed the **length** of each token's vector through {n} language "
        "models, summarised by medians over tokens. This page looks at the **cloud of token vectors as a whole**:",
        "",
        "- where the vectors point relative to each other;",
        "- how many directions they use;",
        "- how they group across the corpus;",
        "- which part of each block (attention or MLP) is responsible.",
        "",
        "Every statistic uses *directions only* (x/‖x‖), so it does not depend on the norm growth studied before. "
        "Each is shown text by text, token by token or model by model, rather than as a single median.",
        "",
        "> ### Main findings",
        ">",
        f"> 1. **Tokens become more alike with depth, but never collapse to one direction.** The mean cosine between "
        f"the tokens of a text grows from the input to the last block in {rises} of {n} models, from "
        f"{_rng([r['mean_cos_t0'] for r in rows])} to {_rng([r['mean_cos_t_Lm1'] for r in rows])}. A full collapse "
        "would be 1.",
        f"> 2. **Two behaviours at the end of the network.** {len(hi)} models re-align their tokens strongly in the "
        f"last layers, reaching {_rng([r['mean_cos_t_Lm1'] for r in hi])} before the last block. {len(lo)} models "
        f"({_names(lo)}) keep them distinct, at {_rng([r['mean_cos_t_Lm1'] for r in lo])}.",
        f"> 3. **Attention brings tokens together; the MLP pushes them apart.** Over the whole network, attention "
        f"raises the similarity in {attn_tot} of {n} models and the MLPs lower it in {mlp_tot} of {n}. Every curve on "
        "this page is the balance of these two forces.",
        f"> 4. **The last phase of fast norm growth is where tokens re-align,** in {late_up_hi} of the {len(hi)} "
        f"re-aligning models. In the other {len(lo)}, that phase brings little or no re-alignment, although in "
        f"{len(lo_fast)} of them the norm still grows faster there than in the middle of the network.",
        f"> 5. **Neural collapse is only partial.** Deeper layers group tokens more and more by the word they will "
        f"predict ({next_down} of {n} models). But in {never} of {n} models the grouping by the token itself stays "
        "tighter at every depth, and both stay far from the collapsed limit.",
        "",
        "## Contents",
        "",
        "1. [What collapse looks like: one text](#1-what-collapse-looks-like-one-text)",
        "2. [How similar are the tokens of a text?](#2-how-similar-are-the-tokens-of-a-text)",
        "3. [Beyond the average: individual tokens](#3-beyond-the-average-individual-tokens)",
        "4. [How many directions do the tokens use?](#4-how-many-directions-do-the-tokens-use)",
        "5. [One text seen from above](#5-one-text-seen-from-above)",
        "6. [Who makes tokens alike: attention or MLP?](#6-who-makes-tokens-alike-attention-or-mlp)",
        "7. [The same, model by model](#7-the-same-model-by-model)",
        "8. [Neural collapse: grouped by word, or by what comes next?](#8-neural-collapse-grouped-by-word-or-by-what-comes-next)",
        "9. [The norm phases seen through the geometry](#9-the-norm-phases-seen-through-the-geometry)",
        "10. [What this says about architecture](#10-what-this-says-about-architecture)",
        "",
        "## The quantities, in plain words",
        "",
        "Every quantity uses the **direction** of each token vector, x̂ = x/‖x‖. It is measured at the input of each "
        "normalisation layer, as in the rest of the project. The **first token of every text is left out**: it is an "
        "'attention sink' with a huge norm and a direction of its own. Including it would change the mean cosine by "
        f"at most {max(-r['sink_effect_max'] for r in rows):.3f}.",
        "",
        "| Name | Definition | What it measures | Range |",
        "| --- | --- | --- | --- |",
        "| **mean cosine** | average of x̂ᵢ·x̂ⱼ over all pairs of tokens i ≠ j of one text | how alike the tokens "
        "of a text are | 0: unrelated directions · 1: all identical (full collapse) |",
        "| **effective number of directions** | participation ratio (Σλ)²/Σλ² of the token cloud of one text, after "
        "removing its mean direction (λ: variances along the principal axes) | over how many independent directions "
        "the *differences* between tokens are spread | 1: a single line · n−1 for n tokens spread evenly |",
        "| **cosine with the text's mean direction** | x̂ᵢ · (mean of the x̂ / its length), per token | how much each "
        "token follows the common direction of its text | −1 to 1 |",
        "| **attention / MLP contribution** | change of the mean cosine across one attention (or DeltaNet) sublayer, "
        "or across one MLP sublayer | which part of the block makes tokens alike | > 0: brings tokens together |",
        "| **NC1 ratio** | tr Σ_W / tr Σ_B over the corpus, for groups of tokens: spread of the tokens around their "
        "group mean divided by the spread of the group means | how well the groups are separated | 0: each group "
        "collapsed to a point · large: groups mixed |",
        "",
        "**Groups for NC1.** They are either the **token itself** (all occurrences of 'the', of ',', ...) or the "
        "**next token** (all tokens followed by 'the', ...). We use the 40 most frequent ones in the 64 texts.",
        "",
        "**Neural collapse.** This is what happens at the end of training in image classifiers. The last-layer "
        "features of each class shrink to their class mean (NC1 → 0), and the class means spread out as a regular "
        "simplex (NC2). For a language model, the natural 'class' of a position is the next token, which is what "
        "panel B of section 8 tests.",
        "",
        "## 1. What collapse looks like: one text",
        "",
        "![example](figures/example_similarity.png)",
        "",
        "**How to read it.**",
        "",
        "- **Rows** are three models with different designs: GPT-2 (LayerNorm, learned positions), Qwen3 (RMSNorm, "
        "rotary positions) and Qwen3.5 (hybrid with Gated DeltaNet).",
        "- **Columns** are five depths.",
        "- **Each square** compares the first 96 tokens of the same text with each other. Pixel (i, j) is the cosine "
        "between tokens i and j: red means same direction, white orthogonal, blue opposite.",
        "- **The diagonal** is always dark red (each token with itself).",
        "",
        "**What we see.**",
        "",
        "- **Input (0%): white, with isolated red dots.** At the input, tokens point in unrelated directions. The red "
        "dots are *repeated words*. In Qwen3 and Qwen3.5, two occurrences of the same word are exactly the same "
        "vector, because position only enters inside attention. GPT-2 adds a position vector, so its repeats differ.",
        "- **Deeper: red almost everywhere.** All tokens now share a common direction. This is the well-known "
        "*anisotropy* of language-model representations, and it is what the mean cosine of section 2 measures.",
        "- **White stripes: tokens that keep their own direction.** Deep in the network they are mostly pieces of rare "
        "names cut into sub-words ('Wh|ish|aw', 'Raven|hill', 'Boul|ter' in this text).",
        "- **Row 0 is the first token.** It points in its own direction; in GPT-2 it is even blue (opposite).",
        "",
        "## 2. How similar are the tokens of a text?",
        "",
        "![pairwise](figures/pairwise_cosine.png)",
        "",
        "**How to read it.**",
        "",
        "- **Panels and colours.** One panel per family, one colour per model.",
        "- **Thin and thick lines.** Each **thin line is one text** (64 per model); the thick line is their average.",
        "- **The x-axis** is the position in the network as a fraction of the layers. Both points of each block are "
        "shown (before attention and before the MLP), which explains the small zigzags.",
        "- **The y-axis** is the mean cosine between the tokens of a text.",
        "",
        "**What we see.** The shape depends strongly on the family.",
        "",
        f"- **GPT-2: up, down, up.** Similarity rises over the first blocks "
        f"(to {_rng([r['mean_cos_early_max'] for r in gpt])}), then dips through the middle "
        f"({gpt_dip} of {len(gpt)} models; lowest at {_rng([100 * r['mean_cos_mid_min_depth'] for r in gpt], 0)}% of "
        "the depth), and rises sharply in the last fifth.",
        f"- **SmolLM2: a plateau, then a rise.** It stays near 0.5 up to the middle, then rises to "
        f"{_rng([r['mean_cos_t_Lm1'] for r in fam('SmolLM2')])} before the last block.",
        f"- **Qwen2.5 and Qwen3: low, then a steady rise.** Similarity stays low after the first blocks (lowest "
        f"{_rng([r['mean_cos_mid_min'] for r in fam('Qwen2.5', 'Qwen3')])}), then rises steadily through the second "
        f"half, to {_rng([r['mean_cos_t_Lm1'] for r in fam('Qwen2.5', 'Qwen3')])}.",
        f"- **Qwen3.5: a large first-block jump, then a fall.** In the two larger models the first block makes the "
        f"tokens almost identical (up to {max(r['mean_cos_early_max'] for r in hyb):.2f} in the 9B). The following "
        f"layers then spread them apart again, down to {_rng([r['mean_cos_t_Lm1'] for r in hyb])}.",
        f"- **SmolLM3 and Mistral: low throughout.** They stay low everywhere "
        f"({_rng([r['mean_cos_t_Lm1'] for r in fam('SmolLM3', 'Mistral')])} before the last block).",
        f"- **The first block often jumps.** It raises the mean cosine by more than 0.1 in {jump} of {n} models: right "
        "after the embedding, a large component shared by every token is added.",
        f"- **The last block moves it again.** It changes the mean cosine by "
        f"{_rng([r['mean_cos_final'] - r['mean_cos_t_Lm1'] for r in rows])}, downwards in {last_down} of {n} "
        "models.",
        f"- **Texts agree.** The thin lines stay close to their mean (standard deviation over texts "
        f"{_rng([r['mean_cos_text_sd_Lm1'] for r in rows], 3)} before the last block). This is a property of the "
        "model, not of a particular text.",
        "",
        "## 3. Beyond the average: individual tokens",
        "",
        "![distribution](figures/token_distribution.png)",
        "",
        "**How to read it.**",
        "",
        "- **Panels.** One panel per family, showing its largest model.",
        "- **The quantity.** For every token, the cosine between its vector and the common (mean) direction of its "
        "text.",
        "- **The curves.** Each curve is the histogram of that cosine over all ~11,000 tokens of the 64 texts, at one "
        "depth. Colours go from light (input) to dark (output).",
        "- **Shape.** A tall narrow peak means nearly all tokens follow the shared direction to the same degree; a "
        "broad curve means tokens differ.",
        "",
        "**What we see.**",
        "",
        "- **The input is broad and low.** The distribution lies mostly below 0.5: there is no shared direction yet. "
        "SmolLM3 even spreads from −0.4 to 0.9.",
        "- **Deeper, there is a single peak.** The shared direction is followed by almost every token, not by a "
        "subset; no second group of tokens appears.",
        "- **Where the peak sits repeats section 2.** On average, the cosine with the mean direction is the square "
        "root of the mean cosine (exactly, for long texts). So the peak moves as in section 2: for example, Qwen3.5 "
        "9B jumps to 0.85 at 25% of the depth and comes back to about 0.7.",
        "- **The width is the new information.** A narrow peak (Qwen3 4B at the output, Qwen3.5 9B at 25%) means "
        "all tokens share the direction to the same degree. SmolLM3 and Mistral keep broad peaks: their tokens "
        "follow the common direction unevenly.",
        "- **The left tail is a minority.** It is the few tokens that keep their own direction, the white stripes of "
        "section 1 (visible in GPT-2).",
        "",
        "## 4. How many directions do the tokens use?",
        "",
        "![dimension](figures/effective_dimension.png)",
        "",
        "**How to read it.**",
        "",
        "- **The common direction of the text is removed first;** it would otherwise dominate everything.",
        "- **The y-axis** counts over how many independent directions the remaining differences between tokens are "
        "spread. For example, 40 means about forty directions carry most of the variation.",
        "- **Line and band.** The line is the median over the 64 texts; the band covers the middle half of the texts. "
        "Log scale.",
        "- **For scale:** a text has about 200 tokens here, and the vectors have d = 576 to 5120 coordinates.",
        "",
        "**What we see.**",
        "",
        f"- **The cloud is low-dimensional at every depth.** The tokens of a text use about {med('pr_t0'):.0f} "
        f"directions at the input (median over models). This rises to {med('pr_mid_max'):.0f} at the widest point, "
        f"falls to {med('pr_t_Lm1'):.0f} before the last block and to {med('pr_final'):.0f} at the output. That is "
        "far fewer than the number of tokens or coordinates.",
        f"- **Widen early, then narrow.** The widest point comes in the first quarter of the network for {pr_early} "
        f"of {n} models; it comes later for {_names(pr_late)}. The output is narrower than the widest point in "
        f"{pr_narrow} of {n} models.",
        "- **The narrowing is strongest in two GPT-2 models.** GPT-2 355M and 1.6B end with only "
        f"{_rng([r['pr_final'] for r in gpt if r['size'] in ('355M', '1.6B')], 0)} directions.",
        "- **Similar and flat are different things.** Section 2 says whether tokens point the same way. This section "
        "says whether their differences are confined to a few directions. In the late layers both happen.",
        "",
        "## 5. One text seen from above",
        "",
        "![pca](figures/pca_example.png)",
        "",
        "**How to read it.**",
        "",
        "- **Each dot** is a token of the example text, coloured by its position (light: start, dark: end).",
        "- **Its coordinates** are its projection on the two directions along which the tokens of this text differ "
        "most. This is the best possible flat picture of the cloud.",
        "- **The panel title** says how much of the total variation these two directions capture. A high value means "
        "the picture is faithful; a low value means most of the structure lies in other directions.",
        "",
        "**What we see.**",
        "",
        "- **The middle layers are the least flat.** Two directions capture only about 10% of the variation there, "
        "as section 4 predicts: the cloud is spread out.",
        "- **The output is flatter.** The share rises at the output (to 39% in GPT-2), and the cloud stretches along a "
        "curve.",
        "- **Position.** At the input of GPT-2 the colours separate (light at the top, dark at the bottom): the learned "
        "position vectors are one of the main axes. In the last layer of Qwen3 the colours line up again along the "
        "main axis.",
        "",
        "## 6. Who makes tokens alike: attention or MLP?",
        "",
        "![attn_mlp](figures/attention_vs_mlp.png)",
        "",
        "**How to read it.**",
        "",
        "- **Each block has two sublayers.** **Attention** (or **Gated DeltaNet** in Qwen3.5) mixes information "
        "*between* tokens. The **MLP** transforms each token *on its own*.",
        "- **What is plotted.** For every sublayer, we measure how much the mean cosine of section 2 changes across "
        "it, and add these changes up from the input.",
        "- **Lines.** Solid lines are attention, dashed lines MLP, and the same colour is the same model. Both start "
        "at 0.",
        "- **Reading direction.** A rising curve means that kind of sublayer makes tokens more alike. At the right "
        "end, solid + dashed is the total change of section 2.",
        "",
        "**What we see.**",
        "",
        f"- **Solid lines go up, dashed lines go down.** Over the whole network, attention adds "
        f"{_rng([r['attn_total_change'] for r in rows])} to the mean cosine, while the MLPs remove up to "
        f"{-min(r['mlp_total_change'] for r in rows):.2f}.",
        "- **Section 2 is often the small difference between two large opposite effects.** For example, in "
        f"{big['family']} {big['size']} attention adds {big['attn_total_change']:+.2f} and the MLPs "
        f"{big['mlp_total_change']:+.2f}, for a net change of "
        f"{big['attn_total_change'] + big['mlp_total_change']:+.2f}.",
        "- **This matches theory.** Attention takes weighted averages of the tokens, and repeated averaging drives all "
        "tokens towards the same vector. Pure self-attention is known to lose rank this way (Dong, Cordonnier & "
        "Loukas, 2021, *Attention is not all you need: pure attention loses rank doubly exponentially with depth*), "
        "with MLPs and skip connections slowing the loss. Here the two forces act with opposite signs in trained "
        "models.",
        "- **Exceptions are local.** One example: the first MLP of GPT-2 355M alone adds about 0.45 to the mean "
        "cosine (the jump at the left of its dashed curve).",
        "- **Qwen3.5 9B.** The jump of section 2 comes from the first mixer, and the MLPs then pull the tokens apart "
        "block after block.",
        "",
        "## 7. The same, model by model",
        "",
        "![sublayers](figures/sublayer_summary.png)",
        "",
        "**How to read it.**",
        "",
        "- **One row per model.**",
        "- **Each marker** is the change caused by a *typical* sublayer of that kind: the median over the blocks of the "
        "model. The bar shows the middle half of the blocks.",
        "- **The vertical line at 0** separates 'brings tokens together / adds directions' (right) from 'pushes apart / "
        "removes directions' (left).",
        "- **Qwen3.5.** For the hybrids, the DeltaNet sublayers (3 out of every 4 blocks) and the full-attention "
        "sublayers are shown separately.",
        "",
        "**What we see.**",
        "",
        f"- **A. Similarity.** A typical attention sublayer brings tokens together in {attn_up} of {n} models; a "
        f"typical MLP pushes them apart in {mlp_down} of {n}.",
        f"- **Qwen3.5.** Both kinds of mixer bring tokens together (median per sublayer: DeltaNet "
        f"{_rng([r['deltanet_median_change'] for r in hyb], 3)}, full attention "
        f"{_rng([r['fullattn_median_change'] for r in hyb], 3)}). Its MLPs push apart harder than in any other "
        f"family except SmolLM2 1.7B ({_rng([r['mlp_median_change'] for r in hyb], 3)}).",
        f"- **B. Number of directions.** Attention also *reduces* the number of directions in {attn_dim_down} of {n} "
        f"models, while the MLP increases it in {mlp_dim_up} of {n}. The pattern is the same as for similarity, but "
        "weaker and less consistent.",
        "",
        "## 8. Neural collapse: grouped by word, or by what comes next?",
        "",
        "![nc](figures/neural_collapse.png)",
        "",
        "**How to read it.**",
        "",
        "- **Grouping.** Tokens of all 64 texts are put into groups in two ways: **A**, by the token itself, and **B**, "
        "by the next token (the one the model must predict).",
        "- **The y-axis** is the NC1 ratio: spread *inside* the groups divided by spread *between* the groups. **Lower "
        "means tighter, better separated groups;** 0 would be perfect collapse.",
        "- **Grey band:** the same ratio when tokens are put into groups at random (same group sizes). It is what 'no "
        "grouping at all' looks like.",
        "- **C** divides B by A: above 1, tokens are still grouped more by what they *are* than by what *follows*.",
        "- **One line per model,** coloured by family. Log scales.",
        "",
        "**What we see.**",
        "",
        f"- **Both groupings are far from random at every depth.** After the input, both ratios stay below "
        f"{max(r['nc1_max_after_input'] for r in rows):.0f}, against about {med('nc1_next_shuffled_final'):.0f} for "
        "random groups.",
        "- **A: context pulls the occurrences of a word apart.** At the input every occurrence of a word is (nearly) "
        f"the same vector, so the ratio is about 0. It then grows with depth in {cur_up} of {n} models, from "
        f"{med('nc1_cur_t1'):.2f} after the first block to {med('nc1_cur_final'):.1f} at the output (medians). This "
        "is *contextualisation*: the same word gets different vectors in different sentences.",
        f"- **B: tokens gather by what they will predict.** After the first block the ratio falls in {next_down} of "
        f"{n} models, from {med('nc1_next_t1'):.1f} to {med('nc1_next_final'):.1f} (medians). Most of the decrease "
        f"happens in the second half of the network ({half_most} of {len(half)} models).",
        f"- **C: the gap closes but never reverses.** The ratio B/A falls from "
        f"{min(r['next_over_cur_t1'] for r in rows):.0f} or more after the first block to "
        f"{_rng([r['next_over_cur_final'] for r in rows], 2)} at the output. It never goes below 1 (in {never} of "
        f"{n} models), so even at the output a token's vector says a little more about the token itself than about "
        f"the next one. The five models closest to 1 are {_names(closest)} "
        f"({_rng([r['next_over_cur_final'] for r in closest])}).",
        "- **NC2: the group means are not a regular simplex.** The mean cosine between the next-token group means at "
        f"the output is {_rng([r['nc2_cos_mean_next_final'] for r in rows], 3)}, close to the value of a regular "
        f"simplex (−1/39 = {rows[0]['nc2_simplex_cos']:.3f}). But the pairwise cosines vary a lot (standard deviation "
        f"{_rng([r['nc2_cos_std_next_final'] for r in rows])}; 0 for a simplex), and the group means have unequal "
        f"lengths (coefficient of variation {_rng([r['nc2_equinorm_next_final'] for r in rows])}; 0 for a simplex).",
        "- **Conclusion.** Pre-trained language models show the *direction* of neural collapse (tokens organised by "
        "their prediction near the output) but not its *limit*. This is expected: the next word is uncertain, and "
        "the same context must support many possible continuations.",
        "",
        "## 9. The norm phases seen through the geometry",
        "",
        "![phases](figures/norm_phases.png)",
        "",
        "**How to read it.**",
        "",
        "- **The phases.** The [depth statistics](../stat/README.md) split every model into three phases of norm "
        "growth: early (fast), middle (slow) and late (fast), with breakpoints τ1 and τ2 found for each model.",
        "- **What is plotted.** For every model and phase, we fit a straight line to the mean cosine (A) and to "
        "log(effective number of directions) (B), and plot its slope per 10% of the depth.",
        "- **Lines.** Each thin line is one model; the black line is the median over models. Above 0, the quantity "
        "grows in that phase.",
        "",
        "**What we see.**",
        "",
        f"- **A: the late phase is where tokens re-align.** The median slope goes from {med('slope_cos_middle'):+.3f} "
        f"in the middle phase to {med('slope_cos_late'):+.3f} in the late phase. It is larger in the late phase for "
        f"{late_up} of {n} models. In the re-aligning models, fast norm growth at the end comes with tokens turning "
        "towards a common direction.",
        f"- **The two end behaviours separate here.** The {len(lo)} models that keep tokens distinct have late slopes "
        f"of {_rng([r['slope_cos_late'] for r in lo], 3)}, against {_rng([r['slope_cos_late'] for r in hi], 3)} for "
        "the others"
        + (", with no overlap. " if sep else ". ")
        + f"Yet in {len(lo_fast)} of them the norm grows faster in the late phase than in the middle one"
        + (f" (all except {_names(lo_slow)})" if lo_slow else "")
        + ": fast norm growth does not *require* tokens to align.",
        f"- **B: the cloud flattens in the late phase.** The number of directions shrinks faster there in {late_dim} "
        f"of {n} models (median slope {med('slope_logpr_middle'):+.3f} → {med('slope_logpr_late'):+.3f}).",
        "- **Caution.** The early phase often has few layers, so its slopes are noisy. They are missing for models "
        "whose first phase has fewer than three layers.",
        "",
        "## 10. What this says about architecture",
        "",
        "Ranges over the models of each family. *Input* is the embedding; *output* is the input of the final "
        "normalisation.",
        "",
        *_family_table(rows),
        "",
        "**Common to every model.**",
        "",
        "- **Opposite sublayers.** Attention-type sublayers (including Gated DeltaNet) make tokens alike; MLPs make "
        "them different.",
        "- **Low dimension.** The token cloud of a text uses only a few dozen directions.",
        "- **First block.** It often adds a large component shared by all tokens.",
        "- **Partial collapse.** Near the output, tokens are organised more and more by the word to predict, without "
        "reaching neural collapse.",
        "",
        "**What differs: re-aligning at the end or not.**",
        "",
        f"- **Re-align strongly** ({len(hi)} models: every {', '.join(hi_fams)} model): "
        f"{_rng([r['mean_cos_t_Lm1'] for r in hi])} before the last block.",
        f"- **Stay distinct** ({_names(lo)}): {_rng([r['mean_cos_t_Lm1'] for r in lo])}.",
        "- **The cause is not clear.** The normalisation type does not decide it: both groups use RMSNorm. Neither "
        "does the hybrid mixer: SmolLM3 and Mistral use standard attention. Size does not either: the second group "
        "spans 0.75B to 9B. With 20 public checkpoints, which also differ in data and training, we cannot tell "
        "which design or training choice causes it.",
        "- **Two different routes to the same end level.** In Qwen3.5 the MLPs push tokens apart harder than "
        f"almost anywhere else (section 7). In {_names(lo_std)}, attention brings tokens together less than in most "
        f"models (total {_rng([r['attn_total_change'] for r in lo_std])}, against a median of "
        f"{med('attn_total_change', hi):.2f} for the re-aligning models).",
        f"- **Grouping by the next word.** The models that come closest to it are all "
        f"{' or '.join(dict.fromkeys(r['family'] for r in closest))} "
        f"({_rng([r['next_over_cur_final'] for r in closest])} at the output, section 8).",
        "",
        "**Specific to GPT-2 (LayerNorm, learned positions).**",
        "",
        "- **Shape.** Similarity dips through the middle and climbs sharply in the last fifth.",
        "- **Positions are visible at the input.** The learned position vectors make even repeated words differ.",
        "",
        "**Specific to the rotary-position models (all the others).**",
        "",
        "- **Repeated words start identical,** because the embedding carries no position.",
        "",
        "## Caveats",
        "",
        "- **A shared direction is not collapse.** A common direction (anisotropy) raises the mean cosine even when "
        "tokens carry different information. Sections 4, 5 and 8 remove it or look at what differs between tokens.",
        "- **The groups are only the most frequent words.** NC statistics use the 40 most frequent words or next words "
        "(mostly function words and punctuation) on 64 texts of about 200 tokens. Rarer words could behave "
        "differently.",
        "- **These are measurements, not interventions.** The sublayer contributions are measured differences between "
        "sites, not the effect of removing a sublayer. The links with the norm phases are correlations across "
        f"{n} checkpoints that also differ in data, width and training. The threshold separating the two end "
        f"behaviours ({REALIGN_THRESHOLD} before the last block) was chosen after looking at the data, in the gap "
        f"between {max(r['mean_cos_t_Lm1'] for r in lo):.2f} and {min(r['mean_cos_t_Lm1'] for r in hi):.2f}.",
        "- **bfloat16 for the largest models.** The 7–9B models run in bfloat16, validated against float32 on smaller "
        "models of the same families (see the main README).",
        "",
        "## Data and reproduction",
        "",
        "- `summary.csv` has one row per model with every number quoted above.",
        "- **Raw arrays (local, not versioned).** They are in `runs/*_collapse_*/models/*/collapse.npz`: per-text "
        "statistics at every site, per-token cosines with the text direction, the corpus statistics for each group, "
        "and the example matrices and projections.",
        "- **To reproduce:** run `prenorm-collapse --config configs/<config>.yaml` (MPS, one fresh process per model), "
        "then `prenorm-collapse-report`.",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Figures and explanations for the collapse measurements.")
    parser.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "collapse")
    args = parser.parse_args(argv)
    models = load_collapse(args.runs_root)
    if not models:
        raise SystemExit("No complete collapse runs found (run prenorm-collapse first).")
    out_fig = args.out / "figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    print(f"{len(models)} models: " + ", ".join(f"{m.family} {m.size}" for m in models))
    fig_example_similarity(models, out_fig)
    fig_pairwise_cosine(models, out_fig)
    fig_effective_dimension(models, out_fig)
    fig_attention_vs_mlp(models, out_fig)
    fig_neural_collapse(models, out_fig)
    fig_token_distribution(models, out_fig)
    fig_sublayer_summary(models, out_fig)
    fig_pca(models, out_fig)
    fig_norm_phases(models, out_fig)
    rows = summary_rows(models)
    with open(args.out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
    write_readme(models, rows, args.out)
    print(f"Wrote {args.out / 'README.md'} and figures in {out_fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
