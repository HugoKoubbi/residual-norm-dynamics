"""Figures and plain-language report for the backward (gradient) measurements (``prenorm-backward-report``).

Reads the latest complete backward run of every model on one corpus (``runs/*_backward_*``)
and writes ``backward/``: figures (PNG + PDF), ``summary.csv`` and a README that explains
every figure. Tokens at position 0 and at the last position of each text (whose gradient is
exactly 0) are excluded. The token medians over the saved per-token arrays are small host
reductions; every gradient was computed and reduced per token on MPS by ``prenorm-backward``.
"""

from __future__ import annotations

import argparse
import csv
import glob
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .collapse_report import _P, _legend, _names, _panels, _plain_log, _rng, _save, _fam_color, _in_panel
from .config import REPO_ROOT
from .results import read_json
from .stat import FAMILIES, PANELS, family_of, size_label

POSITION_BINS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]


@dataclass
class ModelGrad:
    model_id: str
    family: str
    size: str
    n_params: int
    L: int
    d: int
    dtype: str
    mean_loss: float
    block_types: list | None
    depth: np.ndarray = field(repr=False)     # [S]
    block: np.ndarray = field(repr=False)     # [S]
    types: np.ndarray = field(repr=False)     # [S]
    g: np.ndarray = field(repr=False)         # [S, N] ||g||, kept tokens only
    x: np.ndarray = field(repr=False)         # [S, N] ||x||
    radial: np.ndarray = field(repr=False)    # [S, N] cos(-g, x)
    cos_step: np.ndarray = field(repr=False)  # [S, N] cos(g_s, g_{s+1})
    position: np.ndarray = field(repr=False)  # [N]
    loss: np.ndarray = field(repr=False)      # [N]


def select_backward_dirs(runs_root: Path, corpus: str = "wikitext") -> dict[str, Path]:
    from .corpora import corpus_sha

    sha = corpus_sha(corpus)
    best: dict[str, Path] = {}
    for m in sorted(glob.glob(str(runs_root / "*_backward_*" / "models" / "*" / "manifest.json"))):
        man = read_json(m)
        if man.get("status") == "complete" and man.get("n_sequences", 0) >= 64 and man.get("corpus_sha256") == sha:
            best[man["model_id"]] = Path(m).parent
    return best


def load_backward(runs_root: Path, corpus: str = "wikitext") -> list[ModelGrad]:
    out = []
    for mid, p in select_backward_dirs(runs_root, corpus).items():
        man = read_json(p / "manifest.json")
        with np.load(p / "backward.npz", allow_pickle=False) as z:
            keep = (z["position"] > 0) & np.isfinite(z["loss"])
            types = z["site_type"]
            L = int(man["num_layers"])
            depth = (z["site_layer"].astype(float) + np.where(types == "pre_mlp", 0.5, 0.0)) / L
            g = z["g_l2"][:, keep]
            out.append(ModelGrad(
                mid, family_of(mid), size_label(man["parameter_count"]), man["parameter_count"], L, int(man["width"]),
                man["model_dtype"], float(man["mean_loss_nats"]), man.get("block_types"), depth,
                z["site_is_block_input"].astype(bool), types, g, z["x_l2"][:, keep],
                -z["g_radial"][:, keep] / np.maximum(g, 1e-30), z["g_cos_step"][:, keep], z["position"][keep],
                z["loss"][keep]))
    order = [f for f, _ in FAMILIES]
    return sorted(out, key=lambda m: (order.index(m.family), m.n_params))


# ----------------------------------------------------------------------------
# Derived quantities
# ----------------------------------------------------------------------------

def norm_gradient_law(m: ModelGrad) -> dict:
    """OLS of log median ||g|| on log median ||x|| over block inputs 2 <= t <= L-1, and the two amplifications."""
    bi = np.nonzero(m.block)[0]
    t = np.arange(len(bi))
    sel = bi[(t >= 2) & (t <= m.L - 1)]
    lg, lx = np.log(np.median(m.g[sel], axis=1)), np.log(np.median(m.x[sel], axis=1))
    beta, a = np.polyfit(lx, lg, 1)
    pred = a + beta * lx
    r2 = 1 - np.sum((lg - pred) ** 2) / np.sum((lg - lg.mean()) ** 2)
    i1, iL = bi[1], bi[m.L - 1]
    return {"beta": float(beta), "r2": float(r2),
            "fwd_amp": float(np.median(m.x[iL]) / np.median(m.x[i1])),
            "bwd_amp": float(np.median(m.g[i1]) / np.median(m.g[iL]))}


def sublayer_gradient(m: ModelGrad):
    """Per sublayer: median over tokens of log(||g_in|| / ||g_out||) and of cos(g_in, g_out), with the mixer type."""
    first = m.types[0]
    res = {"attention": [], "DeltaNet mixer": [], "MLP": []}
    rot = {"attention": [], "DeltaNet mixer": [], "MLP": []}
    for i, t in enumerate(m.types[:-1]):
        gain = np.median(np.log(m.g[i] / np.maximum(m.g[i + 1], 1e-30)))
        cos = np.median(m.cos_step[i])
        if t == first:
            ell = int(round(m.depth[i] * m.L))
            kind = "DeltaNet mixer" if m.block_types and m.block_types[ell] == "linear_attention" else "attention"
        elif t == "pre_mlp":
            kind = "MLP"
        else:
            continue
        res[kind].append(gain)
        rot[kind].append(cos)
    return {k: np.array(v) for k, v in res.items()}, {k: np.array(v) for k, v in rot.items()}


def position_profile(m: ModelGrad, s_target: float, key: str = "g") -> np.ndarray:
    bi = np.nonzero(m.block)[0]
    i = bi[np.argmin(np.abs(m.depth[bi] - s_target))]
    v = getattr(m, key)[i]
    out = []
    for lo, hi in zip(POSITION_BINS[:-1], POSITION_BINS[1:]):
        sel = (m.position >= lo) & (m.position < hi)
        out.append(np.median(v[sel]) if sel.sum() >= 20 else np.nan)
    return np.array(out)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def _depth_panels(models, out, name, title, ylabel, value, caption, log=True, ref=None):
    P = _P()
    fig, axes = _panels(P, title)
    for ax, panel in zip(axes, PANELS):
        ms = _in_panel(models, panel)
        for i, m in enumerate(ms):
            col = P.SERIES[i % len(P.SERIES)]
            v = value(m)                                   # [S, N]
            q25, q50, q75 = np.percentile(v, [25, 50, 75], axis=1)
            ax.fill_between(m.depth, q25, q75, color=col, alpha=0.15, lw=0)
            ax.plot(m.depth, q50, color=col, lw=2.0, label=f"{m.family} {m.size} (L={m.L})")
            if ref is not None:
                ax.axhline(ref(m), color=col, lw=0.9, ls=":")
        ax.set_title(" / ".join(panel), fontsize=10)
        ax.set_xlabel("relative depth (fraction of the layers)")
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_xlim(0, 1)
        if log:
            _plain_log(ax)
        if ms:
            _legend(ax, fontsize=7, loc="best")
    _save(P, fig, out, name, caption)


def fig_gradient_norm(models, out):
    _depth_panels(models, out, "gradient_norm",
                  "How large is the error signal at each depth? Gradient of the loss with respect to each token's vector",
                  "‖g‖ = ‖∂loss/∂x‖ (per token)", lambda m: m.g,
                  "Backward pass of the summed next-token loss of each text, measured at the same sites as the forward "
                  "norms (input of every normalization). Line: median over the ~11,000 tokens of the 64 WikiText texts "
                  "(position 0 and each text's last token excluded); band: 25–75% of the tokens. Log scale. The backward "
                  "pass runs from right (output) to left (input).")


def fig_gradient_times_norm(models, out):
    _depth_panels(models, out, "gradient_times_norm",
                  "Once the norm growth is taken out: ‖g‖·‖x‖, the loss change for a relative change of the vector",
                  "‖g‖ · ‖x‖ (per token)", lambda m: m.g * m.x,
                  "Per token, the gradient norm times the norm of the vector at the same site: the change of the loss "
                  "when the vector is perturbed by a small fraction of its own length. Line: median over tokens; band: "
                  "25–75%. Log scale. A flat curve means the gradient shrinks exactly as the vector grows.")


def fig_radial(models, out):
    _depth_panels(models, out, "radial_component",
                  "Does the loss care about the length of the vectors? Cosine between −gradient and the token's vector",
                  "cos(−g, x) (per token)", lambda m: m.radial,
                  "Per token, cosine between the descent direction −g and the vector x. 0: the gradient is orthogonal "
                  "to x, so changing the length of x does not change the loss (to first order); > 0: the loss would "
                  "decrease if x were longer. Line: median over tokens; band: 25–75%. Dotted: 1/√d, the typical size of "
                  "the cosine between two unrelated directions.", log=False, ref=lambda m: 1 / np.sqrt(m.d))


def fig_law(models, out):
    P = _P()
    fc = _fam_color(P)
    fig, axes = P.plt.subplots(1, 3, figsize=(17.5, 5.4))
    fig.subplots_adjust(wspace=0.32)
    ax = axes[0]
    seen = set()
    for m in models:
        bi = np.nonzero(m.block)[0][1:m.L]
        lx = np.log(np.median(m.x[bi], axis=1) / np.median(m.x[bi[0]]))
        lg = np.log(np.median(m.g[bi], axis=1) / np.median(m.g[bi[0]]))
        ax.plot(lx, lg, color=fc[m.family], lw=1.2, alpha=0.85, label=m.family if m.family not in seen else None)
        seen.add(m.family)
    lim = ax.get_xlim()
    xx = np.linspace(0, lim[1], 10)
    ax.plot(xx, -xx, color=P.INK, ls=":", lw=1.2, label="‖g‖ ∝ 1/‖x‖ (slope −1)")
    ax.set_xlabel("log of the norm growth since block 1: log(‖x‖ / ‖x‖ at block 1)")
    ax.set_ylabel("log of the gradient change: log(‖g‖ / ‖g‖ at block 1)")
    ax.set_title("A. Gradient against norm, layer by layer\n(medians over tokens; each line = one model)", fontsize=10)
    _legend(ax, fontsize=7.5, loc="lower left")
    laws = [(m, norm_gradient_law(m)) for m in models]
    ax = axes[1]
    for r, (m, lw) in enumerate(laws):
        ax.plot([lw["beta"]], [len(laws) - 1 - r], "o", color=fc[m.family], ms=6, mec="#fcfcfb", mew=0.6)
    ax.axvline(-1, color=P.INK, ls=":", lw=1.2)
    ax.set_yticks(range(len(laws)), [f"{m.family} {m.size}" for m, _ in reversed(laws)], fontsize=7.5)
    ax.set_xlabel("exponent β in ‖g‖ ∝ ‖x‖^β (blocks 2 to L−1)")
    ax.set_title("B. Fitted exponent, model by model\n(−1: the gradient shrinks exactly as the norm grows)",
                 fontsize=10)
    ax.grid(axis="y", visible=False)
    ax = axes[2]
    for m, lw in laws:
        ax.plot([lw["fwd_amp"]], [lw["bwd_amp"]], "o", color=fc[m.family], ms=7, mec="#fcfcfb", mew=0.6)
        ax.annotate(m.size, (lw["fwd_amp"], lw["bwd_amp"]), fontsize=6.5, color=P.INK_2, xytext=(3, 2),
                    textcoords="offset points")
    ax.set_xscale("log")
    _plain_log(ax)
    lo = min(min(lw["fwd_amp"], lw["bwd_amp"]) for _, lw in laws) * 0.8
    hi = max(max(lw["fwd_amp"], lw["bwd_amp"]) for _, lw in laws) * 1.25
    ax.plot([lo, hi], [lo, hi], color=P.INK, ls=":", lw=1.2, label="equal")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    from matplotlib.ticker import FuncFormatter, NullFormatter

    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("forward: norm growth from block 1 to block L−1")
    ax.set_ylabel("backward: gradient growth from block L−1 to block 1")
    ax.set_title("C. Forward norm growth against\nbackward gradient growth", fontsize=10)
    _legend(ax, fontsize=8, loc="upper left")
    fig.suptitle("The gradient follows the norm, partly: ‖g‖ ∝ ‖x‖^β with β between −1 and −0.5",
                 fontsize=12.5, fontweight="bold", y=1.03)
    _save(P, fig, out, "gradient_norm_law",
          "Block inputs from block 1 to block L−1 (embedding and last block excluded), medians over tokens. A: both axes "
          "relative to block 1; the dotted line is the exact inverse law. B: slope of a least-squares line through the "
          "points of A for each model. C: ratio of the median norm at block L−1 to block 1 (x) and of the median "
          "gradient at block 1 to block L−1 (y); on the diagonal, the two amplifications are equal. Log scales in C.")
    return laws


def fig_sublayers(models, out):
    P = _P()
    style = {"attention": (P.SERIES[0], "o"), "DeltaNet mixer": (P.SERIES[2], "D"), "MLP": (P.SERIES[1], "s")}
    n = len(models)
    fig, axes = P.plt.subplots(1, 2, figsize=(14, 0.36 * n + 2.2), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    rows = []
    for r, m in enumerate(models):
        gains, rots = sublayer_gradient(m)
        rows.append((m, gains, rots))
        y0 = n - 1 - r
        groups = [k for k in ("attention", "DeltaNet mixer", "MLP") if len(gains[k])]
        for ax, data in zip(axes, (gains, rots)):
            for gi, k in enumerate(groups):
                col, mk = style[k]
                y = y0 + (gi - (len(groups) - 1) / 2) * 0.22
                lo, med, hi = np.percentile(data[k], [25, 50, 75])
                ax.plot([lo, hi], [y, y], color=col, lw=1.6, alpha=0.55, solid_capstyle="round")
                ax.plot([med], [y], mk, color=col, ms=5.5, mec="#fcfcfb", mew=0.6, label=k)
    axes[0].axvline(0, color=P.INK_2, lw=0.9)
    axes[0].set_xlabel("log(‖g‖ before the sublayer / ‖g‖ after it)\n(> 0: the error signal grows going backward)",
                       fontsize=9)
    axes[0].set_title("A. How much each sublayer amplifies the gradient", fontsize=10.5)
    axes[1].axvline(1, color=P.INK_2, lw=0.9)
    axes[1].set_xlabel("cos(g before, g after the sublayer)\n(1: the error signal keeps its direction)", fontsize=9)
    axes[1].set_title("B. How much each sublayer turns the gradient", fontsize=10.5)
    for ax in axes:
        ax.grid(axis="y", visible=False)
    h, lab = axes[0].get_legend_handles_labels()
    uniq = dict(zip(lab, h))
    fig.legend([uniq[k] for k in ("attention", "DeltaNet mixer", "MLP") if k in uniq],
               [k for k in ("attention", "DeltaNet mixer", "MLP") if k in uniq], loc="upper center",
               bbox_to_anchor=(0.5, 0.965), ncol=3, fontsize=9, frameon=False)
    axes[0].set_yticks(range(n), [f"{m.family} {m.size} (L={m.L})" for m in reversed(models)], fontsize=8)
    axes[0].set_ylim(-0.7, n - 0.3)
    fig.suptitle("The backward pass, sublayer by sublayer", fontsize=12.5, fontweight="bold", y=1.0)
    _save(P, fig, out, "sublayer_gradient",
          "One row per model. For every sublayer, the median over tokens of the log ratio of the gradient norms on "
          "its two sides (A) and of the cosine between the two gradients (B). Marker: median over the blocks of the "
          "model; bar: 25–75% of the blocks. Qwen3.5: DeltaNet and full-attention mixers shown separately.")
    return rows


EXAMPLES = ["openai-community/gpt2-xl", "Qwen/Qwen3-4B-Base", "Qwen/Qwen3.5-4B-Base"]


def fig_position(models, out):
    P = _P()
    ms = [m for mid in EXAMPLES for m in models if m.model_id == mid]
    fig, axes = P.plt.subplots(1, len(ms), figsize=(5.2 * len(ms), 4.6), squeeze=False)
    axes = axes[0]
    ramp = ["#9ec5f4", "#3987e5", "#0d366b"]
    centers = np.sqrt(np.array(POSITION_BINS[:-1]) * np.array(POSITION_BINS[1:]))
    for ax, m in zip(axes, ms):
        for j, s in enumerate((1.0, 0.5, 0.0)):
            v = position_profile(m, s)
            ax.plot(centers, v / np.nanmedian(v), "-o", color=ramp[j], ms=4,
                    label={1.0: "output (100%)", 0.5: "middle (50%)", 0.0: "input (0%)"}[s])
        ax.set_xscale("log")
        _plain_log(ax)
        from matplotlib.ticker import FuncFormatter, NullFormatter

        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("position of the token in the text")
        ax.set_title(f"{m.family} {m.size}", fontsize=10)
    axes[0].set_ylabel("median ‖g‖, relative to its median\nover positions at that depth")
    _legend(axes[0], fontsize=8, loc="best", title="depth", title_fontsize=8)
    fig.suptitle("Early tokens collect error signal from every later token", fontsize=12.5, fontweight="bold", y=1.03)
    _save(P, fig, out, "gradient_by_position",
          "Median gradient norm of the tokens in position bins (1, 2–3, 4–7, ..., 256–511), at three depths, each "
          "curve divided by its own median over the bins so that the shapes can be compared. Bins with fewer than 20 "
          "tokens are not shown. Log scales.")


def fig_loss(models, out):
    P = _P()
    fc = _fam_color(P)
    fig, ax = P.plt.subplots(figsize=(7.5, 5))
    seen = set()
    for f, _ in FAMILIES:
        fm = [m for m in models if m.family == f]
        if not fm:
            continue
        ax.plot([m.n_params for m in fm], [m.mean_loss for m in fm], "-o", color=fc[f], ms=6, label=f)
        seen.add(f)
    ax.set_xscale("log")
    ax.set_xlabel("parameters")
    ax.set_ylabel("mean next-token loss (nats per token)")
    ax.set_title("The loss being differentiated: mean next-token cross-entropy on the 64 texts", fontsize=10.5)
    _legend(ax, fontsize=8, loc="best")
    _save(P, fig, out, "loss",
          "Mean over all predicted tokens of the 64 WikiText texts (position 0 included as a predictor, the last "
          "token predicts nothing). Lower is better; exp(loss) is the perplexity. Tokenizers differ between families, "
          "so losses are per token of each model's own tokenizer and are not directly comparable across families.")


# ----------------------------------------------------------------------------
# Summary and README
# ----------------------------------------------------------------------------

def summary_rows(models, laws, subl):
    rows = []
    for (m, lw), (_, gains, rots) in zip(laws, subl):
        bi = np.nonzero(m.block)[0]
        gx = np.median(m.g * m.x, axis=1)
        mid = bi[2:m.L]
        rad = np.median(m.radial, axis=1)
        prof_in, prof_out = position_profile(m, 0.0), position_profile(m, 1.0)
        rows.append({
            "model_id": m.model_id, "family": m.family, "size": m.size, "L": m.L, "d": m.d, "dtype": m.dtype,
            "mean_loss": m.mean_loss,
            "grad_input": float(np.median(m.g[bi[0]])), "grad_t1": float(np.median(m.g[bi[1]])),
            "grad_t_Lm1": float(np.median(m.g[bi[m.L - 1]])), "grad_output": float(np.median(m.g[bi[-1]])),
            "beta": lw["beta"], "beta_r2": lw["r2"], "fwd_amp": lw["fwd_amp"], "bwd_amp": lw["bwd_amp"],
            "gx_mid_min": float(gx[mid].min()), "gx_mid_max": float(gx[mid].max()),
            "gx_mid_spread": float(gx[mid].max() / gx[mid].min()), "gx_output": float(gx[bi[-1]]),
            "radial_mid_max_abs": float(np.abs(rad[mid]).max()), "radial_output": float(rad[bi[-1]]),
            "inv_sqrt_d": 1 / np.sqrt(m.d),
            "attn_gain": float(np.median(gains["attention"])) if len(gains["attention"]) else float("nan"),
            "deltanet_gain": float(np.median(gains["DeltaNet mixer"])) if len(gains["DeltaNet mixer"]) else float("nan"),
            "mlp_gain": float(np.median(gains["MLP"])),
            "attn_cos": float(np.median(rots["attention"])) if len(rots["attention"]) else float("nan"),
            "deltanet_cos": float(np.median(rots["DeltaNet mixer"])) if len(rots["DeltaNet mixer"]) else float("nan"),
            "mlp_cos": float(np.median(rots["MLP"])),
            "position_slope_input": float(np.polyfit(np.log(np.sqrt(np.array(POSITION_BINS[:-1]) *
                                                                    np.array(POSITION_BINS[1:])))[np.isfinite(prof_in)],
                                                     np.log(prof_in[np.isfinite(prof_in)]), 1)[0]),
            "position_ratio_input": float(prof_in[0] / prof_in[np.isfinite(prof_in)][-1]),
            "position_ratio_output": float(prof_out[0] / prof_out[np.isfinite(prof_out)][-1]),
        })
    return rows


def write_readme(models, rows, out: Path, missing: list[str] | None = None):
    n = len(rows)
    med = lambda k, rs=rows: float(np.nanmedian([r[k] for r in rs]))  # noqa: E731
    cnt = lambda cond, rs=rows: sum(bool(cond(r)) for r in rs)  # noqa: E731
    grows = cnt(lambda r: r["grad_t1"] > r["grad_t_Lm1"])
    beta_gt = cnt(lambda r: r["beta"] > -1)
    near = cnt(lambda r: r["beta"] <= -0.75)
    below = cnt(lambda r: r["bwd_amp"] < r["fwd_amp"])
    flatter = cnt(lambda r: r["gx_mid_spread"] < r["bwd_amp"])
    not_flatter = [r for r in rows if r["gx_mid_spread"] >= r["bwd_amp"]]
    attn = [r for r in rows if np.isfinite(r["attn_gain"])]
    attn_amp = cnt(lambda r: r["attn_gain"] > 0, attn)
    attn_straighter = cnt(lambda r: r["attn_cos"] > r["mlp_cos"], attn)
    mlp_less = cnt(lambda r: r["mlp_gain"] < r["attn_gain"], attn)
    radial_small = cnt(lambda r: r["radial_mid_max_abs"] < r["inv_sqrt_d"])
    hyb = [r for r in rows if np.isfinite(r["deltanet_gain"])]
    b = med("beta")
    near_rows = [r for r in rows if r["beta"] <= -0.75]
    flattest = sorted(rows, key=lambda r: -r["beta"])[:2]
    mlp_up = [r for r in rows if r["mlp_gain"] > 0.005]
    mlp_zero = [r for r in rows if abs(r["mlp_gain"]) <= 0.005]
    mlp_down = [r for r in rows if r["mlp_gain"] < -0.005]
    emb = {f"{r['family']} {r['size']}": r["grad_input"] / r["grad_t1"] for r in rows}
    emb_big = [k for k, v in emb.items() if v >= 5]
    emb_small = [k for k, v in emb.items() if v < 5]
    ex_x = 20.0
    lines = [
        "# Backward pass: how the error signal travels through depth",
        "",
        "The previous pages followed the **forward** pass:",
        "",
        "- the token vectors x and their norm ([stat/](../stat/README.md));",
        "- their geometry ([collapse/](../collapse/README.md)).",
        "",
        f"This page measures the **backward** pass of {n} of the same models on the same 64 WikiText texts. It looks at "
        "the gradient of the next-token loss with respect to each token vector, g = ∂loss/∂x, at exactly the same "
        "points. This is the signal that training uses to change the network. Its size at a given depth says how "
        "strongly the loss reacts to a change of the token vectors there.",
        "",
    ]
    if missing:
        lines += [f"**Not measured: {', '.join(missing)}.** Their backward pass needs about 20–24 GB of memory. On "
                  "the 32 GB Mac it could not run next to another program that was using 17 GB, so it was left out. "
                  "Their forward results are on the other pages.", ""]
    lines += [
        "> ### Main findings",
        ">",
        f"> 1. **The error signal grows going backward.** From the last block to the first, the gradient becomes "
        f"larger in {grows} of {n} models, by a factor of {_rng([r['bwd_amp'] for r in rows], 1)}.",
        f"> 2. **It follows the norm, but only partly.** Across the middle blocks, ‖g‖ ∝ ‖x‖^β with β = "
        f"{_rng([r['beta'] for r in rows])} (median {b:.2f}). For example, where the norm grows ×{ex_x:.0f}, the "
        f"gradient shrinks by about ×{ex_x ** -b:.0f}, not ×{ex_x:.0f}. Going toward the output, the gradient "
        f"decreases less than the norm increases in {beta_gt} of {n} models.",
        f"> 3. **The loss ignores the length of the vectors.** The gradient is orthogonal to the token's own vector: "
        f"its median cosine with x is at most {max(r['radial_mid_max_abs'] for r in rows):.3f} in absolute value, "
        f"below the cosine of two random directions in {radial_small} of {n} models. It is exactly 0 at the final "
        "normalisation.",
        f"> 4. **Attention and MLP play different roles going backward.** Attention amplifies the error signal "
        f"({attn_amp} of {len(attn)} models) while keeping its direction. The MLP turns it more ({attn_straighter} of "
        f"{len(attn)} models) and usually amplifies it less ({mlp_less} of {len(attn)}).",
        f"> 5. **Early tokens get larger gradients deeper in the backward pass.** At the input, tokens at the start "
        f"of a text receive {_rng([r['position_ratio_input'] for r in rows], 0)}× the gradient of tokens at the end; "
        f"at the output only {_rng([r['position_ratio_output'] for r in rows], 1)}×.",
        "",
        "## Why should the gradient follow the norm?",
        "",
        "**Each block adds an update computed from the normalised vector x/‖x‖.**",
        "",
        "- **Forward,** the norm grows by roughly the size of the update relative to the vector, ‖Δx‖/‖x‖, weighted by "
        "how aligned the update is with x.",
        "- **Backward,** the gradient picks up the derivative of the update. Because the update reads x through a "
        "normalisation, that derivative carries a factor 1/‖x‖, so it is also of the order of ‖Δx‖/‖x‖.",
        "- **The same relative steps drive both,** which is why log‖g‖ and log‖x‖ move together.",
        "",
        "**But nothing forces the exponent to be −1.** The two directions weigh the steps differently: alignment of "
        "the update with x forward, alignment of its derivative with the gradient backward. The value β = −1, ‖g‖ "
        "∝ 1/‖x‖, would describe a network that is exactly insensitive to rescaling its residual stream, which a "
        "pre-norm network is not, because rescaling x changes the balance between the old content of the stream and "
        "what later blocks add. β is therefore a measured property of each trained network.",
        "",
        "## 1. The size of the error signal",
        "",
        "![gradient](figures/gradient_norm.png)",
        "",
        "**How to read it.**",
        "",
        "- **The y-axis** is the norm of the gradient for each token, ‖g‖, on a log scale. The line is the median over "
        "the ~11,000 tokens; the band covers the middle half of the tokens.",
        "- **The x-axis** is the depth, as on all the other pages. The backward pass reads it from **right to left**: "
        "it starts at the output (1.0), where the loss is computed, and travels back to the embedding (0.0).",
        "- **The loss** is the *sum* of the per-token losses of a text. A token's own error therefore enters with "
        "weight 1, whatever the length of the text.",
        "",
        "**What we see.**",
        "",
        f"- **The gradient grows toward the input in {grows} of {n} models.** The median ‖g‖ is "
        f"{_rng([r['grad_t_Lm1'] for r in rows], 2)} before the last block and {_rng([r['grad_t1'] for r in rows], 2)} "
        "after the first block.",
        "- **The shape mirrors the norm curves of stat/ upside down.** After the first block the curves decline "
        "slowly, then faster in the second half of the network, where the norm grows fastest (the last norm phase). "
        "The last block often raises the gradient slightly again.",
        f"- **The first block multiplies the gradient going back to the embedding.** The factor is "
        f"{_rng(list(emb.values()), 1)} (median {np.median(list(emb.values())):.1f}): at least ×5 in {len(emb_big)} of "
        f"{n} models, smaller in {', '.join(emb_small) or 'none'}. Forward, the first block also changes the stream "
        "the most (see [collapse/](../collapse/README.md), section 2).",
        f"- **Levels follow the norms.** The levels differ by a factor of up to "
        f"{max(r['grad_output'] for r in rows) / min(r['grad_output'] for r in rows):.0f} between models, and they "
        "follow the norms: models whose residual stream is short have large gradients, and models with long "
        "vectors have small ones (section 2 shows that the product of the two is similar across models).",
        "",
        "## 2. Taking the norm out: ‖g‖·‖x‖",
        "",
        "![gx](figures/gradient_times_norm.png)",
        "",
        "**How to read it.**",
        "",
        "- **The quantity.** For each token we multiply the gradient by the norm of the vector at the same place.",
        "- **What it means.** ‖g‖·‖x‖ is how much the loss changes when the vector is pushed by, say, 1% of its own "
        "length: a sensitivity that does not depend on the scale of the vectors.",
        "- **What a flat curve means.** It would mean the gradient shrinks exactly as the vector grows (β = −1).",
        "",
        "**What we see.**",
        "",
        f"- **The output is similar in every model.** At the output, the value is "
        f"{_rng([r['gx_output'] for r in rows], 0)} in every model, although the raw gradient there differs by a "
        f"factor {max(r['grad_output'] for r in rows) / min(r['grad_output'] for r in rows):.0f} between models. "
        "Measured relative to the length of the vectors, all models are about equally sensitive to their last "
        "representation.",
        f"- **The middle is flatter than ‖g‖ alone in {flatter} of {n} models.** Across blocks 2 to L−1, ‖g‖·‖x‖ "
        f"changes by a factor {_rng([r['gx_mid_spread'] for r in rows], 1)}, while ‖g‖ alone changes by "
        f"{_rng([r['bwd_amp'] for r in rows], 1)}.",
        f"- **Exceptions.** {_names_short(not_flatter)}: there the norm grows much more than the gradient, so the "
        "product rises toward the output.",
        f"- **It rises toward the output in general.** With β ≈ {b:.1f}, ‖g‖·‖x‖ ∝ ‖x‖^(1+β) ≈ ‖x‖^{1 + b:.1f}: it "
        "increases slowly with the norm.",
        "",
        "## 3. The law, measured",
        "",
        "![law](figures/gradient_norm_law.png)",
        "",
        "**How to read it.**",
        "",
        "- **A** puts, for every block, the log of the norm growth on the x-axis and the log of the gradient change on "
        "the y-axis, both measured from block 1. A line of slope −1 (dotted) would be ‖g‖ ∝ 1/‖x‖.",
        "- **B** gives the fitted slope β for each model.",
        "- **C** compares the two total amplifications: how much the norm grows from block 1 to block L−1 (x), and how "
        "much the gradient grows over the same blocks in the backward direction (y). The dotted diagonal means equal.",
        "",
        "**What we see.**",
        "",
        f"- **Straight lines.** The lines of A are nearly straight (R² {_rng([r['beta_r2'] for r in rows])}): over "
        "the middle blocks, the gradient is well described by a power of the norm.",
        f"- **Flatter than −1.** The slopes are {_rng([r['beta'] for r in rows])}, flatter than −1 in {beta_gt} of "
        f"{n} models. They are within 0.25 of −1 in {near} ({_names_short(near_rows)}); the flattest are "
        f"{_names_short(flattest)}.",
        f"- **The backward pass amplifies less than the forward pass.** C lies below the diagonal for {below} of "
        f"{n} models: the norm grows ×{_rng([r['fwd_amp'] for r in rows], 0)} between block 1 and block L−1, the "
        f"gradient only ×{_rng([r['bwd_amp'] for r in rows], 1)}.",
        "",
        "## 4. Does the loss care about the length of the vectors?",
        "",
        "![radial](figures/radial_component.png)",
        "",
        "**How to read it.**",
        "",
        "- **The quantity.** For each token, the cosine between the descent direction −g and the vector x.",
        "- **Positive** means the loss would decrease if the vector were made a little longer; **negative**, shorter; "
        "**0**, the length does not matter.",
        "- **The dotted lines** show 1/√d, the typical cosine between two unrelated directions in dimension d.",
        "",
        "**What we see.**",
        "",
        f"- **The median cosine is essentially 0 at every depth:** at most "
        f"{max(r['radial_mid_max_abs'] for r in rows):.3f} in absolute value in the middle blocks, against "
        f"1/√d = {_rng([r['inv_sqrt_d'] for r in rows], 3)}.",
        "- **The gradient lies in the directions orthogonal to x.** At the final normalisation it is exactly "
        "orthogonal, because nothing but the norm reads that vector.",
        "- **The loss does not push on the norm.** To first order, the norm of a token vector is not something the "
        "loss pushes on. Its growth comes from the blocks adding their updates, not from the gradient asking for it "
        "at that point.",
        "",
        "## 5. Sublayer by sublayer",
        "",
        "![sublayers](figures/sublayer_gradient.png)",
        "",
        "**How to read it.**",
        "",
        "- **One row per model.**",
        "- **A: amplification.** For every attention (or DeltaNet) and MLP sublayer, the log ratio of the gradient "
        "before the sublayer to the gradient after it. Positive means the error signal grows as it passes back "
        "through. 0.03 is about +3%.",
        "- **B: rotation.** The cosine between the two gradients. 1 means the sublayer passes the error signal back "
        "with an unchanged direction, i.e. the skip connection dominates.",
        "- **Markers and bars.** Each marker is the median over the blocks of the model; the bar shows the middle half "
        "of the blocks.",
        "",
        "**What we see.**",
        "",
        f"- **Attention amplifies.** A typical attention sublayer amplifies the gradient going backward in "
        f"{attn_amp} of {len(attn)} models, by {_rng([100 * r['attn_gain'] for r in attn], 0)}% (median over blocks).",
        f"- **The MLP usually amplifies less.** Less than attention in {mlp_less} of {len(attn)} models. A typical "
        f"MLP amplifies the gradient by more than 0.5% in {len(mlp_up)} of "
        f"{n} models. It leaves the size unchanged (within ±0.5%) in {len(mlp_zero)} "
        f"({_names_short(mlp_zero)}), and shrinks it in {len(mlp_down)} ({_names_short(mlp_down)}).",
        f"- **The MLP turns the signal more.** Its median cosine is {_rng([r['mlp_cos'] for r in rows])}, against "
        f"{_rng([r['attn_cos'] for r in attn])} for attention; attention keeps the direction better in "
        f"{attn_straighter} of {len(attn)} models.",
        "- **This mirrors the forward roles of [collapse/](../collapse/README.md).** Attention mixes tokens and makes "
        "them alike; backward, it gathers the errors of many tokens into each one, so the signal grows but keeps its "
        "overall direction. The MLP acts on each token alone and changes what the error signal points to.",
    ]
    if hyb:
        lines += [f"- **Qwen3.5.** Its DeltaNet mixers amplify more ({_rng([100 * r['deltanet_gain'] for r in hyb], 1)}%) "
                  f"and turn more (cosine {_rng([r['deltanet_cos'] for r in hyb])}) than its full-attention mixers "
                  f"({_rng([100 * r['attn_gain'] for r in hyb], 1)}%, {_rng([r['attn_cos'] for r in hyb])})."]
    lines += [
        "",
        "## 6. Which tokens receive the largest gradients?",
        "",
        "![position](figures/gradient_by_position.png)",
        "",
        "**How to read it.**",
        "",
        "- **The x-axis** is the position of the token in its text (log scale, grouped in bins 1, 2–3, 4–7, ...).",
        "- **The y-axis** is the median gradient of the tokens in each bin. Each curve is divided by its own median "
        "so that the shapes at different depths can be compared.",
        "- **Colours** are three depths: output, middle and input.",
        "",
        "**What we see.**",
        "",
        f"- **At the output the curve is nearly flat** (first bin / last bin = "
        f"{_rng([r['position_ratio_output'] for r in rows], 1)}). Each token's gradient there comes from its own "
        "prediction only. The slight excess at the start probably reflects predictions made with little context, "
        "which are harder.",
        f"- **At the input, early tokens dominate** (first bin / last bin = "
        f"{_rng([r['position_ratio_input'] for r in rows], 0)}). Through attention, a token early in the text "
        "influences the predictions of every token after it, so the backward pass brings it the errors of all of "
        "them. The median gradient falls roughly as position^"
        f"{med('position_slope_input'):.2f} along the text.",
        "",
        "## 7. The loss itself",
        "",
        "![loss](figures/loss.png)",
        "",
        "**How to read it.** The mean next-token loss (nats per token) of each model on the 64 texts, against its "
        "number of parameters. Lower is better.",
        "",
        "**What we see.**",
        "",
        f"- **Plausible values.** Losses lie between {min(r['mean_loss'] for r in rows):.2f} and "
        f"{max(r['mean_loss'] for r in rows):.2f} nats per token and decrease with size within each family. This "
        "confirms that the full model, including its output layer, is used correctly.",
        "- **Families are not directly comparable:** each counts tokens with its own tokenizer.",
        "",
        "## Caveats",
        "",
        "- **One loss, summed.** The loss is the summed next-token cross-entropy of each text. A mean over tokens "
        "would divide every gradient by the text length without changing any shape, ratio or cosine.",
        "- **Gradients with respect to activations, not weights.** The weight gradients that training applies are "
        "built from these activation gradients and the forward activations, but they are not measured here.",
        "- **Activation checkpointing.** Each decoder layer recomputes its activations during the backward pass, to fit "
        "in memory. The results are bit-identical to a plain backward pass; this was checked on four architectures.",
        "- **The text is fixed.** Gradients depend on the text; the [corpora page](../corpora/README.md) repeats this "
        "measurement on other kinds of text.",
        "",
        "## Data and reproduction",
        "",
        "- `summary.csv` has one row per model with every number quoted above.",
        "- **Raw per-token arrays (local, not versioned):** `runs/*_backward_*/models/*/backward.npz`. They hold ‖g‖, "
        "g·x̂, ‖x‖, the cosine between the gradients at successive sites, and the per-token loss.",
        "- **To reproduce:** run `prenorm-backward --config configs/<config>.yaml`, then `prenorm-backward-report`.",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines))


def _names_short(rs):
    return ", ".join(f"{r['family']} {r['size']}" for r in rs) or "none"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Figures and explanations for the backward measurements.")
    parser.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "backward")
    parser.add_argument("--corpus", default="wikitext")
    args = parser.parse_args(argv)
    models = load_backward(args.runs_root, args.corpus)
    if not models:
        raise SystemExit("No complete backward runs found (run prenorm-backward first).")
    out_fig = args.out / "figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    print(f"{len(models)} models: " + ", ".join(f"{m.family} {m.size}" for m in models))
    fig_gradient_norm(models, out_fig)
    fig_gradient_times_norm(models, out_fig)
    laws = fig_law(models, out_fig)
    fig_radial(models, out_fig)
    subl = fig_sublayers(models, out_fig)
    fig_position(models, out_fig)
    fig_loss(models, out_fig)
    rows = summary_rows(models, laws, subl)
    with open(args.out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
    from .stat import select_model_dirs

    measured = {m.model_id for m in models}
    missing = [mid.split("/")[-1] for mid in select_model_dirs(args.runs_root, args.corpus) if mid not in measured]
    write_readme(models, rows, args.out, missing)
    print(f"Wrote {args.out / 'README.md'} and figures in {out_fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
