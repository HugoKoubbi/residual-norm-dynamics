"""Figures and plain-language report for the embedding norms and isotropy (``embeddings/``)."""

from __future__ import annotations

import csv
import glob
from pathlib import Path

import numpy as np

from .collapse_report import _P, _fam_color, _legend, _panels, _plain_log, _save
from .config import REPO_ROOT
from .results import read_json
from .stat import FAMILIES, PANELS, family_of, select_model_dirs, size_label

NEAR_ZERO = 0.05     # a vector whose norm is below 5% of the median norm is counted as (nearly) zero


def load(run: Path) -> list[dict]:
    params = {mid: read_json(d / "manifest.json")["model_loading"]["parameter_count_loaded"]
              for mid, d in select_model_dirs(REPO_ROOT / "runs").items()}
    out = []
    for f in sorted(glob.glob(str(run / "*.npz"))):
        with np.load(f, allow_pickle=False) as z:
            mid = str(z["model_id"])
            m = dict(model_id=mid, family=family_of(mid), n_params=params.get(mid, 0),
                     size=size_label(params[mid]) if mid in params else "?")
            for w in ("input", "output"):
                if f"{w}_norms" in z.files:
                    m[w] = {k[len(w) + 1:]: (z[k] if z[k].ndim else z[k].item()) for k in z.files if k.startswith(w + "_")}
            out.append(m)
    order = [f for f, _ in FAMILIES]
    return sorted(out, key=lambda m: (order.index(m["family"]), m["n_params"]))


def stats(e: dict) -> dict:
    n = e["norms"]
    med = float(np.median(n))
    lam = e["eig"]
    pad = e["padding_norms"]
    untrained = int((np.abs(n - pad.mean()) < 0.005 * pad.mean()).sum()) if len(pad) else 0
    return dict(median=med, cv=float(n.std() / n.mean()), cv_gauss=1 / np.sqrt(2 * int(e["d"])), untrained=untrained, p1=float(np.percentile(n, 1)), p99=float(np.percentile(n, 99)),
                near_zero=int((n < NEAR_ZERO * med).sum()), mean_cos=float(e["mean_cos"]),
                mean_dir_share=float(e["mean_dir_share"]), pr_frac=float(e["pr"]) / int(e["d"]),
                pr_dir_frac=float(e["pr_dir"]) / int(e["d"]), iso_frac=float(e["pr_isotropic"]) / int(e["d"]),
                max_over_median=float(n.max() / med), over_2x=int((n > 2 * med).sum()),
                top1=float(e["top1_share"]), top10=float(lam[:10].sum() / lam.sum()), d=int(e["d"]), V=int(e["V"]),
                padding=int(len(e["padding_norms"])))


def label(m):
    return f"{m['family']} {m['size']}"


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def fig_norm_by_token(models, out):
    P = _P()
    n = len(models)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = P.plt.subplots(rows, cols, figsize=(17, 3.1 * rows + 0.8), squeeze=False)
    fig.subplots_adjust(hspace=0.55, wspace=0.28)
    for ax, m in zip(axes.flat, models):
        norms = m["input"]["norms"]
        ids = np.arange(len(norms))
        ax.scatter(ids, norms, s=0.3, color=P.SERIES[0], alpha=0.15, lw=0, rasterized=True)
        # running median over windows of token ids
        w = max(len(norms) // 200, 50)
        edges = np.arange(0, len(norms) + w, w)
        mids = 0.5 * (edges[1:] + edges[:-1])[: len(edges) - 1]
        meds = [np.median(norms[a:b]) for a, b in zip(edges[:-1], edges[1:]) if a < len(norms)]
        ax.plot(mids[: len(meds)], meds, color=P.INK, lw=1.2)
        pad = m["input"]["padding_norms"]
        if len(pad):
            ax.scatter(len(norms) + np.arange(len(pad)), pad, s=2, color=P.SERIES[7], lw=0)
        s = stats(m["input"])
        ax.set_ylim(0, s["p99"] * 1.6)
        from matplotlib.ticker import FuncFormatter, MaxNLocator

        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v else "0"))
        ax.set_title(f"{label(m)}  (d = {s['d']})", fontsize=9.5)
        ax.set_xlabel("token id", fontsize=8)
        ax.set_ylabel("‖e‖", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.text(0.98, 0.95, f"spread {100 * s['cv']:.0f}%" + (f"\n{s['near_zero']} ≈ 0" if s["near_zero"] else ""),
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=P.INK_2)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.suptitle("The norm of every input embedding vector, token by token", fontsize=13, fontweight="bold", y=1.0)
    _save(P, fig, out, "norm_by_token",
          "One dot per token of the vocabulary (x: its id in the tokenizer; y: the Euclidean norm of its embedding "
          "vector). Black: running median. Red dots after the vocabulary: padding rows of the matrix that no token "
          "uses. Token ids in thousands. 'spread': standard deviation of the norms divided by their mean; '≈ 0': tokens whose vector has less "
          f"than {100 * NEAR_ZERO:.0f}% of the median norm. y-axis from 0 to 1.6 × the 99th percentile.")


def fig_norm_distribution(models, out):
    P = _P()
    fig, axes = _panels(P, "How concentrated are the norms? Distribution of ‖e‖ / median, model by model")
    bins = np.linspace(0, 3, 121)
    for ax, panel in zip(axes, PANELS):
        ms = [m for m in models if m["family"] in panel]
        if not ms:
            ax.set_visible(False)
            continue
        for i, m in enumerate(ms):
            n = m["input"]["norms"]
            h, _ = np.histogram(n / np.median(n), bins=bins, density=True)
            ax.plot(0.5 * (bins[1:] + bins[:-1]), h, color=P.SERIES[i % len(P.SERIES)], lw=1.8,
                    label=f"{label(m)} (spread {100 * stats(m['input'])['cv']:.0f}%)")
        ax.axvline(1, color=P.INK_2, lw=0.8, ls=":")
        ax.set_title(" / ".join(panel), fontsize=10)
        ax.set_xlabel("norm divided by the model's median norm")
        ax.set_ylabel("density of tokens", fontsize=8.5)
        ax.set_xlim(0, 3)
        _legend(ax, fontsize=7, loc="upper right")
    _save(P, fig, out, "norm_distribution",
          "Histogram of the norms of all input embedding vectors of the real vocabulary, each divided by the model's "
          "median norm so that models with different scales can be compared. A narrow peak at 1 = all vectors have "
          "nearly the same length (a thin shell).")


def fig_isotropy(models, out):
    P = _P()
    n = len(models)
    fig, axes = P.plt.subplots(1, 3, figsize=(16, 0.36 * n + 2.4), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    specs = [("mean_cos", "mean cosine between two embedding vectors\n(0 = no shared direction)", None),
             ("pr_frac", "effective number of directions / d\n(participation ratio of the covariance)", "iso_frac"),
             ("top1", "share of the variance along the top direction", None)]
    for ax, (key, xlabel, ref) in zip(axes, specs):
        for r, m in enumerate(models):
            y = n - 1 - r
            si = stats(m["input"])
            ax.plot([si[key]], [y], "o", color=P.SERIES[0], ms=6, mec="#fcfcfb", label="input embedding" if r == 0 else None)
            if ref:
                ax.plot([si[ref]], [y], "|", color=P.INK_2, ms=10, mew=1.5, label="isotropic cloud of the same size" if r == 0 else None)
            if "output" in m:
                so = stats(m["output"])
                ax.plot([so[key]], [y], "s", color=P.SERIES[1], ms=6, mec="#fcfcfb", label="output embedding (separate)")
        ax.set_xlabel(xlabel, fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(n), [f"{label(m)} (d={stats(m['input'])['d']})" for m in reversed(models)], fontsize=8)
    h, lab = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=len(lab), fontsize=9, frameon=False)
    fig.suptitle("Are the embedding vectors isotropic?", fontsize=13, fontweight="bold", y=1.04)
    _save(P, fig, out, "isotropy",
          "Real vocabulary only. Mean cosine: average of ê_i · ê_j over all pairs of tokens (exact). Effective number of "
          "directions: (Σλ)²/Σλ² of the eigenvalues λ of the covariance of the vectors (mean removed), divided by "
          "the dimension d; the grey tick is the value for the same number of random Gaussian vectors in dimension d. "
          "Top direction: largest eigenvalue / sum. An isotropic cloud has mean cosine 0, an effective dimension near "
          "the tick, and no dominant direction.")


def fig_spectrum(models, out):
    P = _P()
    fig, axes = _panels(P, "The spectrum of the embedding cloud: variance along each principal direction")
    for ax, panel in zip(axes, PANELS):
        ms = [m for m in models if m["family"] in panel]
        if not ms:
            ax.set_visible(False)
            continue
        for i, m in enumerate(ms):
            lam = m["input"]["eig"]
            d = len(lam)
            ax.plot(np.arange(1, d + 1) / d, lam / lam.mean(), color=P.SERIES[i % len(P.SERIES)], lw=1.8, label=label(m))
            if "output" in m:
                lo = m["output"]["eig"]
                ax.plot(np.arange(1, d + 1) / d, lo / lo.mean(), color=P.SERIES[i % len(P.SERIES)], lw=1.2, ls="--",
                        label=f"{label(m)} (output)")
        ax.axhline(1, color=P.INK, lw=1, ls=":")
        ax.set_xscale("log")
        _plain_log(ax)
        ax.set_title(" / ".join(panel), fontsize=10)
        ax.set_xlabel("direction rank / d (log scale)")
        ax.set_ylabel("variance / mean variance", fontsize=8.5)
        _legend(ax, fontsize=7, loc="lower left")
    _save(P, fig, out, "spectrum",
          "Eigenvalues of the covariance of the input embedding vectors (mean removed), sorted, divided by their mean, "
          "against their rank divided by d. Dotted: a perfectly isotropic cloud (every direction has the mean "
          "variance). Steep curves = a few directions carry most of the variance. Dashed: separate output embedding.")


# ----------------------------------------------------------------------------
# README
# ----------------------------------------------------------------------------

def _rng(vals, fmt="{:.2f}"):
    vals = [v for v in vals if np.isfinite(v)]
    a, b = fmt.format(min(vals)), fmt.format(max(vals))
    return a if a == b else f"{a}–{b}"


def write_readme(models, rows, run: Path, out: Path):
    n = len(rows)
    inp = [r for r in rows if r["which"] == "input"]
    outp = [r for r in rows if r["which"] == "output"]
    by = {(r["model_id"], r["which"]): r for r in rows}
    zero = [r for r in inp if r["near_zero"]]
    thin = [r for r in inp if r["cv"] <= 0.2]
    big_cos = sorted(inp, key=lambda r: -r["mean_cos"])[:3]
    small_cos = sorted(inp, key=lambda r: r["mean_cos"])[:3]
    out_less_iso = sum(by[(r["model_id"], "output")]["pr_frac"] < by[(r["model_id"], "input")]["pr_frac"] for r in outp)
    fams = {}
    for r in inp:
        fams.setdefault(r["family"], []).append(r)
    dec = [f for f, rs in fams.items() if len(rs) >= 2 and rs[-1]["mean_cos"] < rs[0]["mean_cos"]]
    multi = [f for f, rs in fams.items() if len(rs) >= 2]
    wide = [r for r in inp if r["cv"] > 0.2]
    wide_txt = ", ".join(f"{r['model']} ({100 * r['cv']:.0f}%)" for r in wide) or "none"
    pr_up = [f for f, rs in fams.items() if len(rs) >= 2 and rs[-1]["pr_frac"] > rs[0]["pr_frac"]]
    untr = [r for r in inp if r["untrained"] >= 100]
    zero_txt = (", ".join(f"{r['model']} ({r['near_zero']} tokens)" for r in zero) + " have tokens with a (nearly) zero "
                "vector; these models probably set unused rows to zero." if zero else "No model has (nearly) zero vectors.")
    size_head = ("Larger models have a weaker shared direction" if len(dec) == len(multi) else
                 "Larger models tend to have a weaker shared direction" if len(dec) > len(multi) / 2 else
                 "Size does not decide the shared direction")
    lines = [
        "# Embedding vectors: norms and isotropy",
        "",
        f"The input of every network is the embedding of its tokens: one vector e per token of the vocabulary, the "
        f"rows of the embedding matrix. This page looks at all of them, for the {len(inp)} models, directly from the "
        "weights (no text, no forward pass). Two questions:",
        "",
        "- **Do all tokens have vectors of the same length?**",
        "- **Do the vectors point in all directions equally (isotropy),** or do they share a direction and live in a "
        "few dimensions?",
        "",
        f"Only the rows of the real vocabulary are used. Some matrices have extra rows that no token uses (padding to "
        f"a round size: {', '.join(sorted({r['family'] for r in inp if r['padding']}))}); they are shown in red in the "
        f"first figure. {len(outp)} models have a separate output embedding (W_U ≠ W_Eᵀ), analysed too.",
        "",
        "**Which tokens have small norms, and why:** see [small_norms.md](small_norms.md). In short, they are "
        "tokens the tokenizer never produces (Thai words in Qwen2.5 and Qwen3), reserved or byte tokens (Mistral) "
        "and rare tokens. Whether the norms reflect how much each language was trained: see "
        "[language_exposure.md](language_exposure.md).",
        "",
        "> ### Main findings",
        ">",
        f"> 1. **The norms are concentrated around a typical value, but less than random vectors would be.** The "
        f"spread of the norms (standard deviation / mean) is at most 20% in {len(thin)} of {len(inp)} models "
        f"({_rng([100 * r['cv'] for r in inp], '{:.0f}')}% over all models). Random Gaussian vectors of the same "
        f"dimension would give {_rng([100 * r['cv_gauss'] for r in inp], '{:.1f}')}%: the trained norms are "
        f"{_rng([r['cv'] / r['cv_gauss'] for r in inp], '{:.0f}')} times more spread. "
        + (f"A few tokens have a (nearly) zero vector in {', '.join(r['model'] for r in zero)}, probably tokens never "
           "seen in training." if zero else ""),
        f"> 2. **The directions are not isotropic.** The mean cosine between two embedding vectors is "
        f"{_rng([r['mean_cos'] for r in inp])}, not 0: the vectors share a common direction, strongly in "
        f"{', '.join(r['model'] for r in big_cos)}, hardly in {', '.join(r['model'] for r in small_cos)}.",
        f"> 3. **They use only part of the space.** The effective number of directions is "
        f"{_rng([100 * r['pr_frac'] for r in inp], '{:.0f}')}% of the dimension, against "
        f"{_rng([100 * r['iso_frac'] for r in inp], '{:.0f}')}% for an isotropic cloud of the same size.",
        f"> 4. **{size_head}, but not more effective directions.** Within a family, the largest model has a smaller "
        f"mean cosine than the smallest in {len(dec)} of {len(multi)} families. Its effective number of directions "
        f"is higher in only {len(pr_up)} of {len(multi)} ({', '.join(pr_up) or 'none'}).",
        f"> 5. **Separate output embeddings are less isotropic than the input ones.** They have fewer effective "
        f"directions in {out_less_iso} of {len(outp)} models.",
        "",
        "## The quantities, in plain words",
        "",
        "| Name | Definition | Isotropic cloud |",
        "| --- | --- | --- |",
        "| norm | ‖e‖, the Euclidean length of a token's vector | — |",
        "| spread | standard deviation of the norms / their mean | — (0 = all the same length) |",
        "| mean cosine | average of the cosine between the vectors of two different tokens, over all pairs | 0 |",
        "| effective number of directions | (Σλ)²/Σλ² for the variances λ of the cloud along its principal directions "
        "(mean removed), divided by d | ≈ 1/(1 + d/V), close to 1 |",
        "| top direction | share of the total variance along the first principal direction | ≈ 1/d |",
        "",
        "## 1. The norm of every token",
        "",
        "![norms](figures/norm_by_token.png)",
        "",
        "**How to read it.**",
        "",
        "- **One panel per model; one dot per token.** The x-axis is the token's id in the tokenizer and the y-axis "
        "is the norm of its embedding vector.",
        "- **The black line** is the running median.",
        "- **Red dots,** after the last token, are unused padding rows.",
        "- **In the corner:** the spread, and the number of tokens with a (nearly) zero vector.",
        "- **What the id means.** In these BPE tokenizers the id roughly follows the order in which tokens were "
        "created when the tokenizer was built: early ids are bytes and frequent pieces, late ids rarer and longer "
        "pieces.",
        "",
        "**What we see.**",
        "",
        f"- **A thin band.** In most models, nearly all tokens have nearly the same norm (spread "
        f"{_rng([100 * r['cv'] for r in thin], '{:.0f}')}% in {len(thin)} models).",
        f"- **The exceptions** (spread above 20%) are {wide_txt}.",
        "- **Isolated low dots** are probably tokens whose vector stayed near its initial value: tokens that never or "
        "rarely occur in the training data (reserved, control or malformed tokens).",
        f"- **A flat line at the bottom** of the Qwen panels: in {', '.join(r['model'] for r in untr)}, "
        f"{_rng([r['untrained'] for r in untr], '{:.0f}')} tokens have exactly the norm of the unused padding rows "
        "(within 0.5%). These rows were probably never updated in training: tokens absent from the training data, "
        "mostly near the end of the vocabulary.",
        f"- **Zero vectors.** {zero_txt}",
        "",
        "## 2. How concentrated are the norms?",
        "",
        "![distribution](figures/norm_distribution.png)",
        "",
        "**How to read it.** For each model, the histogram of the norms divided by that model's median norm, so that "
        "models of different scales can be compared. A narrow peak at 1 means a thin shell.",
        "",
        "**What we see.**",
        "",
        f"- **A single peak, with a short tail.** The longest vector is at most "
        f"{max(r['max_over_median'] for r in inp if r['family'] != 'SmolLM3'):.1f} times the median norm"
        + (f", except in SmolLM3 ({[r for r in inp if r['family'] == 'SmolLM3'][0]['max_over_median']:.1f} times, "
           f"with {[r for r in inp if r['family'] == 'SmolLM3'][0]['over_2x']:,} tokens above twice the median)"
           if any(r['family'] == 'SmolLM3' for r in inp) else "")
        + ". The peak is wider than for random vectors (section 1).",
        "- **Wide or skewed peaks** are the models with a large spread in section 1.",
        "",
        "## 3. Are the directions isotropic?",
        "",
        "![isotropy](figures/isotropy.png)",
        "",
        "**How to read it.**",
        "",
        "- **One row per model;** blue circles are the input embedding, orange squares the separate output embedding.",
        "- **Left:** the mean cosine between two tokens' vectors. 0 means no shared direction.",
        "- **Middle:** the effective number of directions as a fraction of the dimension. The grey tick is what random "
        "isotropic vectors would give.",
        "- **Right:** the share of the variance carried by the single most important direction.",
        "",
        "**What we see.**",
        "",
        f"- **A shared direction in most models.** The mean cosine is {_rng([r['mean_cos'] for r in inp])}, nearly equal "
        f"to the share of the energy along the mean vector ({_rng([r['mean_dir_share'] for r in inp])}). The "
        "vectors are spread around a common offset.",
        f"- **Far from the isotropic tick.** The effective dimension is "
        f"{_rng([100 * r['pr_frac'] for r in inp], '{:.0f}')}% of d. The top direction alone carries "
        f"{_rng([100 * r['top1'] for r in inp], '{:.1f}')}% of the variance (an isotropic cloud: "
        f"{_rng([100 / r['d'] for r in inp], '{:.2f}')}%).",
        f"- **SmolLM3 is extreme.** It has an effective dimension of "
        f"{100 * [r for r in inp if r['family'] == 'SmolLM3'][0]['pr_frac']:.1f}% of d, and its top direction "
        f"carries {100 * [r for r in inp if r['family'] == 'SmolLM3'][0]['top1']:.0f}% of the variance."
        if any(r["family"] == "SmolLM3" for r in inp) else "",
        f"- **The weakest shared direction** is in {', '.join(r['model'] for r in small_cos)} (mean cosine "
        f"{_rng([r['mean_cos'] for r in small_cos], '{:.3f}')}).",
        "",
        "## 4. The spectrum",
        "",
        "![spectrum](figures/spectrum.png)",
        "",
        "**How to read it.**",
        "",
        "- **The curve.** For each model, the variance of the cloud along each principal direction, sorted from the "
        "largest, divided by the mean variance. The x-axis is the rank of the direction divided by d, on a log scale.",
        "- **Reference.** A perfectly isotropic cloud would be the dotted flat line at 1.",
        "",
        "**What we see.**",
        "",
        "- **A few dominant directions.** Every curve starts well above 1: a few directions carry much more variance "
        "than average.",
        "- **A long tail.** The curves then fall below 1 for the last directions, which carry little variance.",
        "- **Output embeddings are steeper.** The dashed curves (separate output embeddings) are steeper than the "
        "solid ones (input embeddings).",
        "",
        "## Link with the rest of the project",
        "",
        "- **These vectors are layer 0 of the residual stream.** In every model except GPT-2, which adds a position "
        "vector, they are exactly the vectors measured at layer 0 on the other pages.",
        "- **The shared direction is already present.** The mean cosine at the input of [collapse/](../collapse/"
        "README.md) (section 2) is measured over the tokens of real texts, so frequent tokens count more; here every "
        "vocabulary token counts once. Both show a common direction before any block has run.",
        "- **Input and output share a matrix in most models.** When the output embedding is the transposed input "
        "embedding (all but three models), the anisotropy seen here also shapes the logit lens of "
        "[certainty/](../certainty/README.md) and [logit_ranks/](../logit_ranks/README.md). That is why layer 0 "
        "reads back the current token.",
        "",
        "## Per model",
        "",
        "| Model | matrix | V | d | median norm | spread | ≈ 0 vectors | padding rows | mean cosine | effective directions / d | isotropic value | top direction |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r['model']} | {r['which']} | {r['V']:,} | {r['d']} | {r['median']:.3f} | {100 * r['cv']:.0f}% | "
                     f"{r['near_zero']} | {r['padding']} | {r['mean_cos']:.3f} | {r['pr_frac']:.2f} | {r['iso_frac']:.2f} | "
                     f"{100 * r['top1']:.1f}% |")
    lines += [
        "",
        "## Caveats",
        "",
        "- **Isotropy is measured by second moments only.** These are the mean and the covariance. A cloud can have "
        "a flat covariance and still be clustered.",
        "- **Euclidean norms are not what the model reads.** The first block reads e through a normalisation with "
        "learned gains, so the effective geometry seen by the first block is rescaled per coordinate.",
        "- **The vocabulary is not the text.** Statistics weight every token of the vocabulary equally, rare or not.",
        "",
        "## Data and reproduction",
        "",
        "- `summary.csv` has one row per model and matrix.",
        f"- Raw arrays (local, not versioned): `{run.relative_to(REPO_ROOT)}/*.npz`, which holds every norm and the "
        "eigenvalues of both covariances.",
        "- **To reproduce:** run `prenorm-embeddings`. It reads the weights only; all 20 models take about 3 minutes "
        "and under 3 GB of memory.",
        "",
    ]
    (out / "README.md").write_text("\n".join(l for l in lines if l is not None))


def report(run: Path, out: Path) -> None:
    models = load(run)
    out_fig = out / "figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    fig_norm_by_token(models, out_fig)
    fig_norm_distribution(models, out_fig)
    fig_isotropy(models, out_fig)
    fig_spectrum(models, out_fig)
    rows = []
    for m in models:
        for w in ("input", "output"):
            if w in m:
                rows.append(dict(model_id=m["model_id"], model=label(m), family=m["family"], which=w, **stats(m[w])))
    with open(out / "summary.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
    write_readme(models, rows, run, out)
    print(f"Wrote {out}")
