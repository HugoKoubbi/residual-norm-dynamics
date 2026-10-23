"""Every experiment on every corpus: what depends on the text and what does not (``prenorm-corpora-report``).

Reads, for each corpus of ``prenorm_probe.corpora.CORPORA``, the latest complete runs of every
model: forward norms (``prenorm-run --corpus``), collapse geometry (``prenorm-collapse --corpus``)
and gradients (``prenorm-backward --corpus``), plus the three-regime norm fits of
``prenorm-stat --corpus K --tables-only --out corpora/tables/K`` (``stat/`` for WikiText).
Writes ``corpora/``: figures, ``summary.csv`` (one row per model and corpus) and a README.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .backward_report import load_backward, norm_gradient_law
from .collapse_report import (
    REALIGN_THRESHOLD, _P, _plain_log, _save, load_collapse,
)
from .collapse_report import summary_rows as collapse_rows
from .config import REPO_ROOT
from .corpora import CORPORA
from .results import read_json
from .stat import FAMILIES, family_of, select_model_dirs, size_label

REPRESENTATIVES = ["openai-community/gpt2-xl", "HuggingFaceTB/SmolLM3-3B-Base", "Qwen/Qwen2.5-3B",
                   "Qwen/Qwen3-4B-Base", "Qwen/Qwen3.5-4B-Base", "mistralai/Mistral-7B-v0.3"]


def corpus_colors(P):
    return {k: P.SERIES[i] for i, k in enumerate(CORPORA)}


def label(k):
    return CORPORA[k][1]


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def forward_curves(runs_root: Path, corpus: str) -> dict:
    """model_id -> dict(depth, rms (median over tokens, position 0 excluded), block, L, n_params, mean tokens)."""
    out = {}
    for mid, p in select_model_dirs(runs_root, corpus).items():
        sites = read_json(p / "sites.json")
        man = read_json(p / "manifest.json")
        with np.load(p / "token_norms.npz", allow_pickle=False) as z:
            keep = z["position"] > 0
            rms = np.median(z["l2"][:, keep], axis=1) / np.sqrt(int(sites["width"]))
            n_tok = int(keep.sum())
        types = np.array([s["site_type"] for s in sites["sites"]])
        layer = np.array([s["layer"] for s in sites["sites"]], dtype=float)
        L = int(sites["num_layers"])
        out[mid] = {"depth": (layer + np.where(types == "pre_mlp", 0.5, 0.0)) / L, "rms": rms,
                    "block": types != "pre_mlp", "L": L, "tokens": n_tok,
                    "n_params": int(man.get("model_loading", {}).get("parameter_count_loaded", 0))}
    return out


def regime_table(corpus: str, root: Path) -> dict:
    path = (REPO_ROOT / "stat" if corpus == "wikitext" else root / "tables" / corpus) / "regime_fits.csv"
    if not path.exists():
        return {}
    with open(path) as fh:
        return {r["model_id"]: r for r in csv.DictReader(fh) if r["curve"] == "norm"}


def load_all(runs_root: Path, out: Path) -> dict:
    data = {}
    for k in CORPORA:
        col = load_collapse(runs_root, k)
        bwd = load_backward(runs_root, k)
        data[k] = {"forward": forward_curves(runs_root, k), "regimes": regime_table(k, out),
                   "collapse": {m.model_id: m for m in col},
                   "collapse_rows": {r["model_id"]: r for r in collapse_rows(col)} if col else {},
                   "backward": {m.model_id: m for m in bwd}}
        print(f"{k:13s} forward {len(data[k]['forward']):2d}  regimes {len(data[k]['regimes']):2d}  "
              f"collapse {len(col):2d}  backward {len(bwd):2d}", flush=True)
    return data


def model_order(data) -> list[str]:
    ids = set()
    for d in data.values():
        ids |= set(d["forward"]) | set(d["collapse"]) | set(d["backward"])
    fam = [f for f, _ in FAMILIES]
    params = {}
    for d in data.values():
        for mid, c in d["forward"].items():
            params[mid] = c["n_params"]
        for mid, m in d["collapse"].items():
            params.setdefault(mid, m.n_params)
    return sorted(ids, key=lambda m: (fam.index(family_of(m)), params.get(m, 0)))


def short(mid: str, data) -> str:
    for d in data.values():
        if mid in d["collapse"]:
            m = d["collapse"][mid]
            return f"{m.family} {m.size}"
        if mid in d["forward"] and d["forward"][mid]["n_params"]:
            return f"{family_of(mid)} {size_label(d['forward'][mid]['n_params'])}"
    return mid.split("/")[-1]


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def _rep_panels(P, data, title, ylabel, getter, out, name, caption, log=True):
    fig, axes = P.plt.subplots(2, 3, figsize=(15.5, 9.2))
    fig.subplots_adjust(hspace=0.36, wspace=0.3)
    cc = corpus_colors(P)
    for ax, mid in zip(axes.flatten(), REPRESENTATIVES):
        for k in CORPORA:
            xy = getter(data[k], mid)
            if xy is not None:
                ax.plot(*xy, color=cc[k], lw=2.4 if k == "wikitext" else 1.5, label=label(k),
                        ls="-" if k != "shuffled" else "--")
        ax.set_title(short(mid, data), fontsize=10)
        ax.set_xlabel("relative depth (fraction of the layers)")
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_xlim(0, 1)
        if log:
            _plain_log(ax)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=len(lab), fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.995)
    _save(P, fig, out, name, caption)


def fig_norm(data, out):
    P = _P()

    def get(d, mid):
        c = d["forward"].get(mid)
        return None if c is None else (c["depth"], c["rms"])

    _rep_panels(P, data, "Norm growth through depth, on six kinds of text", "median RMS norm of the token vectors",
                get, out, "norm_by_corpus",
                "One panel per family (its largest float32 model, and Mistral 7B in bfloat16), one line per corpus. "
                "Median over the tokens of the 64 texts (position 0 excluded) of ‖x‖/√d at every site. Log scale. The "
                "corpora have the same number of characters text by text; dashed: WikiText with its words shuffled.")


def fig_collapse(data, out):
    P = _P()

    def get(d, mid):
        m = d["collapse"].get(mid)
        return None if m is None else (m.depth, m.z["mean_cos"].mean(1))

    _rep_panels(P, data, "How similar are the tokens of a text, on six kinds of text", "mean cosine between token pairs",
                get, out, "collapse_by_corpus",
                "Mean over the 64 texts of the mean pairwise cosine between the tokens of a text (position 0 excluded), "
                "as in collapse/ section 2, one line per corpus.", log=False)


def fig_gradient(data, out):
    P = _P()

    def get(d, mid):
        m = d["backward"].get(mid)
        return None if m is None else (m.depth, np.median(m.g, axis=1))

    _rep_panels(P, data, "The backward error signal through depth, on six kinds of text",
                "median ‖∂loss/∂x‖ per token", get, out, "gradient_by_corpus",
                "Median over tokens of the gradient of the summed next-token loss with respect to each token vector, as "
                "in backward/ section 1, one line per corpus. Log scale.")


def _dot_rows(P, data, panels, out, name, title, caption):
    """panels: list of (title, xlabel, value(corpus_data, model_id) -> float | None, ref_line)."""
    ids = model_order(data)
    n = len(ids)
    cc = corpus_colors(P)
    fig, axes = P.plt.subplots(1, len(panels), figsize=(5.4 * len(panels) + 2, 0.34 * n + 2.3), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    axes = np.atleast_1d(axes)
    for ax, (ptitle, xlabel, value, ref, logx) in zip(axes, panels):
        for r, mid in enumerate(ids):
            y0 = n - 1 - r
            vals = []
            for j, k in enumerate(CORPORA):
                v = value(data[k], mid)
                if v is None or not np.isfinite(v):
                    continue
                vals.append(v)
                ax.plot([v], [y0 + (j - 2.5) * 0.11], "o" if k != "shuffled" else "x", color=cc[k], ms=4.8,
                        mec="#fcfcfb" if k != "shuffled" else cc[k], mew=0.5 if k != "shuffled" else 1.2,
                        label=label(k) if r == 0 else None)
            if vals:
                ax.plot([min(vals), max(vals)], [y0, y0], color=P.GRID, lw=5, zorder=0, solid_capstyle="round")
        if ref is not None:
            ax.axvline(ref, color=P.INK_2, lw=0.9, ls=":")
        if logx:
            ax.set_xscale("log")
            from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 1.5, 2.0, 3.0, 5.0, 7.0)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(ptitle, fontsize=10.5)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(n), [short(m, data) for m in reversed(ids)], fontsize=8)
    axes[0].set_ylim(-0.7, n - 0.3)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.97), ncol=len(lab), fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.0)
    _save(P, fig, out, name, caption)


def _reg(d, mid, key):
    r = d["regimes"].get(mid)
    return float(r[key]) if r else None


def fig_norm_summary(data, out):
    P = _P()

    def amp(d, mid):
        c = d["forward"].get(mid)
        if c is None:
            return None
        bi = np.nonzero(c["block"])[0]
        return float(c["rms"][bi[c["L"] - 1]] / c["rms"][bi[1]])

    panels = [("A. Total norm growth", "median norm at block L−1 / at block 1", amp, None, True),
              ("B. Where the last fast phase starts", "τ2 / L (three-regime fit of the norm)",
               lambda d, m: _reg(d, m, "tau2_over_L"), None, False),
              ("C. Is the middle phase the slowest?", "growth rate: middle / late phase (λ2 / λ3)",
               lambda d, m: (_reg(d, m, "lam2") / _reg(d, m, "lam3")) if _reg(d, m, "lam3") else None, 1.0, False)]
    _dot_rows(P, data, panels, out, "norm_summary_by_corpus", "Forward norms: model by model, corpus by corpus",
              "One row per model, one marker per corpus (×: shuffled WikiText); the grey bar spans the corpora. A: ratio "
              "of the median token norm at the input of the last block to that after the first block. B, C: parameters "
              "of the three-regime exponential fit of the median norm (prenorm-stat on each corpus; λ = growth rate per "
              "block in each phase). In C, below 1 (dotted line) = the middle phase grows more slowly than the late one.")


def fig_collapse_summary(data, out):
    P = _P()

    def cr(key):
        return lambda d, mid: d["collapse_rows"].get(mid, {}).get(key)

    panels = [("A. Similarity before the last block", "mean cosine between tokens", cr("mean_cos_t_Lm1"),
               REALIGN_THRESHOLD, False),
              ("B. Attention's total contribution", "Σ change of the mean cosine across attention",
               cr("attn_total_change"), 0.0, False),
              ("C. MLPs' total contribution", "Σ change of the mean cosine across MLPs", cr("mlp_total_change"), 0.0,
               False),
              ("D. Next word vs the word itself", "NC1 next / NC1 current at the output", cr("next_over_cur_final"),
               1.0, True)]
    _dot_rows(P, data, panels, out, "collapse_summary_by_corpus", "Collapse geometry: model by model, corpus by corpus",
              f"As in collapse/: A, mean pairwise cosine at the input of the last block (dotted: the threshold "
              f"{REALIGN_THRESHOLD} separating the two end behaviours on WikiText); B, C, total change of the mean "
              "cosine across all attention (DeltaNet) sublayers and across all MLP sublayers; D, ratio of the NC1 "
              "statistic for next-token groups to current-token groups at the output (above 1: grouped more by the "
              "token itself). ×: shuffled WikiText.")


def fig_backward_summary(data, out):
    P = _P()

    def loss(d, mid):
        m = d["backward"].get(mid)
        return None if m is None else m.mean_loss

    def beta(d, mid):
        m = d["backward"].get(mid)
        return None if m is None else norm_gradient_law(m)["beta"]

    def amp(d, mid):
        m = d["backward"].get(mid)
        return None if m is None else norm_gradient_law(m)["bwd_amp"]

    panels = [("A. How well the model predicts the text", "mean next-token loss (nats per token)", loss, None, False),
              ("B. Gradient growth toward the input", "median ‖g‖ at block 1 / at block L−1", amp, 1.0, True),
              ("C. Exponent of the gradient–norm law", "β in ‖g‖ ∝ ‖x‖^β (blocks 2 to L−1)", beta, -1.0, False)]
    _dot_rows(P, data, panels, out, "backward_summary_by_corpus", "Backward pass: model by model, corpus by corpus",
              "As in backward/: A, mean next-token cross-entropy; B, backward amplification of the gradient from block "
              "L−1 to block 1; C, slope of log median ‖g‖ against log median ‖x‖ over blocks 2 to L−1 (dotted: −1, the "
              "exact inverse law). ×: shuffled WikiText.")


# ----------------------------------------------------------------------------
# Summary rows, findings table, README
# ----------------------------------------------------------------------------

def summary_rows(data):
    rows = []
    for k, d in data.items():
        for mid in model_order(data):
            r = {"corpus": k, "model_id": mid, "model": short(mid, data)}
            c = d["forward"].get(mid)
            if c is not None:
                bi = np.nonzero(c["block"])[0]
                r["tokens"] = c["tokens"]
                r["norm_growth"] = float(c["rms"][bi[c["L"] - 1]] / c["rms"][bi[1]])
            g = d["regimes"].get(mid)
            if g:
                for key in ("lam1", "lam2", "lam3", "tau1_over_L", "tau2_over_L"):
                    r[key] = float(g[key])
            cr = d["collapse_rows"].get(mid)
            if cr:
                for key in ("mean_cos_t0", "mean_cos_t_Lm1", "mean_cos_final", "pr_mid_max", "pr_final",
                            "attn_total_change", "mlp_total_change", "attn_median_change", "mlp_median_change",
                            "nc1_cur_final", "nc1_next_t1", "nc1_next_final", "next_over_cur_final",
                            "next_tighter_from_depth", "slope_cos_middle", "slope_cos_late"):
                    r[key] = cr[key]
            m = d["backward"].get(mid)
            if m is not None:
                law = norm_gradient_law(m)
                r.update(mean_loss=m.mean_loss, beta=law["beta"], bwd_amp=law["bwd_amp"], fwd_amp_bwd_run=law["fwd_amp"])
                rad = np.median(m.radial, axis=1)
                bi = np.nonzero(m.block)[0]
                r["radial_mid_max_abs"] = float(np.abs(rad[bi[2:m.L]]).max())
            rows.append(r)
    return rows


FINDINGS = [
    # (section, text, predicate on a row -> bool | None)
    ("Norm", "Three phases with the slowest growth in the middle (λ2 < λ1 and λ2 < λ3)",
     lambda r: None if "lam2" not in r else (r["lam2"] < r["lam1"] and r["lam2"] < r["lam3"])),
    ("Norm", "The norm grows from block 1 to block L−1", lambda r: None if "norm_growth" not in r else r["norm_growth"] > 1),
    ("Collapse", "Tokens more alike before the last block than at the input",
     lambda r: None if "mean_cos_t_Lm1" not in r else r["mean_cos_t_Lm1"] > r["mean_cos_t0"]),
    ("Collapse", f"Strong re-alignment (mean cosine before the last block > {REALIGN_THRESHOLD})",
     lambda r: None if "mean_cos_t_Lm1" not in r else r["mean_cos_t_Lm1"] > REALIGN_THRESHOLD),
    ("Collapse", "Attention brings tokens together (total change > 0)",
     lambda r: None if "attn_total_change" not in r else r["attn_total_change"] > 0),
    ("Collapse", "MLPs push tokens apart (total change < 0)",
     lambda r: None if "mlp_total_change" not in r else r["mlp_total_change"] < 0),
    ("Collapse", "Grouping by the next word tightens after block 1",
     lambda r: None if "nc1_next_final" not in r else r["nc1_next_final"] < r["nc1_next_t1"]),
    ("Collapse", "Grouping by the word itself stays tighter at every depth",
     lambda r: None if "next_tighter_from_depth" not in r else not np.isfinite(r["next_tighter_from_depth"])),
    ("Backward", "The gradient grows toward the input (block L−1 → block 1)",
     lambda r: None if "bwd_amp" not in r else r["bwd_amp"] > 1),
    ("Backward", "The gradient is orthogonal to the vector (|median cos(g, x)| < 0.02 in blocks 2 to L−1)",
     lambda r: None if "radial_mid_max_abs" not in r else r["radial_mid_max_abs"] < 0.02),
]


def findings_table(rows) -> list[str]:
    ks = list(CORPORA)
    out = ["| | Finding (count of models where it holds / models measured) | "
           + " | ".join(label(k) for k in ks) + " |",
           "| --- | --- | " + " | ".join("---" for _ in ks) + " |"]
    for sec, text, pred in FINDINGS:
        cells = []
        for k in ks:
            vals = [pred(r) for r in rows if r["corpus"] == k]
            vals = [v for v in vals if v is not None]
            cells.append(f"{sum(vals)}/{len(vals)}" if vals else "—")
        out.append(f"| {sec} | {text} | " + " | ".join(cells) + " |")
    return out


def _med(rows, k, key):
    v = [r[key] for r in rows if r["corpus"] == k and key in r and r[key] is not None and np.isfinite(r[key])]
    return float(np.median(v)) if v else float("nan")


def medians_table(rows) -> list[str]:
    ks = list(CORPORA)
    spec = [("tokens", "tokens per corpus (median over models)", 0),
            ("mean_loss", "mean next-token loss (nats)", 2),
            ("norm_growth", "norm growth, block 1 → L−1", 1),
            ("tau2_over_L", "start of the last norm phase τ2/L", 2),
            ("mean_cos_t0", "mean cosine at the input", 2),
            ("mean_cos_t_Lm1", "mean cosine before the last block", 2),
            ("pr_mid_max", "effective directions, widest point", 0),
            ("next_over_cur_final", "NC1 next / current at the output", 2),
            ("bwd_amp", "gradient growth, block L−1 → 1", 1),
            ("beta", "exponent β of ‖g‖ ∝ ‖x‖^β", 2)]
    out = ["| Quantity (median over models) | " + " | ".join(label(k) for k in ks) + " |",
           "| --- | " + " | ".join("---" for _ in ks) + " |"]
    for key, text, nd in spec:
        cells = [_med(rows, k, key) for k in ks]
        out.append(f"| {text} | " + " | ".join(f"{v:.{nd}f}" if np.isfinite(v) else "—" for v in cells) + " |")
    return out


def _per_model(rows, key):
    """model_id -> {corpus: value} for one key."""
    out = {}
    for r in rows:
        v = r.get(key)
        if v is not None and np.isfinite(v):
            out.setdefault(r["model_id"], {})[r["corpus"]] = v
    return out


def _count(rows, k, pred):
    vals = [pred(r) for r in rows if r["corpus"] == k]
    vals = [v for v in vals if v is not None]
    return sum(vals), len(vals)


def _span(vals) -> str:
    lo, hi = min(vals), max(vals)
    return f"{lo}" if lo == hi else f"{lo}–{hi}"


def main_findings(data, rows) -> list[str]:
    """Data-driven summary box: every number is computed from the rows."""
    ks = list(CORPORA)
    real = [k for k in ks if k != "shuffled"]
    med = lambda k, key: _med(rows, k, key)  # noqa: E731
    pred = {text: f for _, text, f in FINDINGS}
    growth = _per_model(rows, "norm_growth")
    spread = [max(v.values()) / min(v.values()) for v in growth.values() if len(v) == len(ks)]
    tau = [med(k, "tau2_over_L") for k in ks]
    slow = [_count(rows, k, FINDINGS[0][2]) for k in ks]
    attn = [_count(rows, k, pred["Attention brings tokens together (total change > 0)"]) for k in ks]
    mlp = [_count(rows, k, pred["MLPs push tokens apart (total change < 0)"]) for k in ks]
    realign_key = f"Strong re-alignment (mean cosine before the last block > {REALIGN_THRESHOLD})"
    realign = {k: _count(rows, k, pred[realign_key]) for k in ks}
    tighter = {k: _count(rows, k, pred["Grouping by the word itself stays tighter at every depth"]) for k in ks}
    out = [
        f"> 1. **The norm growth is a property of the network, not of the text.** Across the six corpora, a model's "
        f"total norm growth (block 1 → L−1) varies by a factor of only {np.median(spread):.2f} in median (at most "
        f"{max(spread):.2f}). The last fast phase starts at τ2/L = {min(tau):.2f}–{max(tau):.2f} (medians), and the "
        f"middle phase is the slowest in {_span([c for c, _ in slow])} of 20 models on every "
        "corpus.",
        f"> 2. **The roles of the sublayers do not depend on the text.** Attention brings tokens together in "
        f"{_span([c for c, _ in attn])} of 20 models on every corpus, and the MLPs push them apart in "
        f"{_span([c for c, _ in mlp])}.",
        f"> 3. **Without word order, tokens collapse more.** On shuffled WikiText the tokens of a text end much more "
        f"alike (mean cosine before the last block {med('shuffled', 'mean_cos_t_Lm1'):.2f} in median, against "
        f"{min(med(k, 'mean_cos_t_Lm1') for k in real):.2f}–{max(med(k, 'mean_cos_t_Lm1') for k in real):.2f} on real "
        f"texts). All {realign['shuffled'][1]} models re-align strongly, against "
        f"{_span([realign[k][0] for k in real])} on real texts. A plausible reading: with no structure to build "
        "on, the representations drift toward a shared direction.",
        f"> 4. **Code is the one text where the next token can outweigh the current one.** On Python code, grouping by "
        f"the next token becomes tighter than grouping by the token itself in {tighter['code'][1] - tighter['code'][0]} "
        f"of {tighter['code'][1]} models"
        + (", and on no other corpus" if max(tighter[k][1] - tighter[k][0] for k in ks if k != 'code') == 0 else
           f", against at most {max(tighter[k][1] - tighter[k][0] for k in ks if k != 'code')} on any other corpus")
        + ". A plausible reason: in "
        "code the next token is often nearly determined by the context (closing brackets, `self.`, indentation).",
    ]
    if any(r.get("bwd_amp") is not None for r in rows if r["corpus"] != "wikitext"):
        grows = [_count(rows, k, pred["The gradient grows toward the input (block L−1 → block 1)"]) for k in ks]
        measured = [k for k, (c, n) in zip(ks, grows) if n]
        grows = [(c, n) for c, n in grows if n]
        beta = [med(k, "beta") for k in ks if np.isfinite(med(k, "beta"))]
        loss = {k: med(k, "mean_loss") for k in ks if np.isfinite(med(k, "mean_loss"))}
        every = all(c == n for c, n in grows)
        out.append(
            f"> 5. **The backward pass was measured on {len(measured)} corpora only** "
            f"({', '.join(label(k) for k in measured)}; the other runs were stopped). On those, the gradient grows "
            f"toward the input in {'every measured model' if every else 'most models'} "
            f"({', '.join(f'{c}/{n}' for c, n in grows)}), and the exponent of "
            f"‖g‖ ∝ ‖x‖^β is {min(beta):.2f} to {max(beta):.2f} (medians). The loss is lowest on "
            f"{label(min(loss, key=loss.get))} ({min(loss.values()):.2f} nats), highest on "
            f"{label(max(loss, key=loss.get))} ({max(loss.values()):.2f}).")
    return out


def write_readme(data, rows, out: Path):
    ks = list(CORPORA)
    n_models = len(model_order(data))
    meta = {k: json.loads((REPO_ROOT / CORPORA[k][0]).with_suffix(".meta.json").read_text()) for k in ks}
    med = lambda k, key: _med(rows, k, key)  # noqa: E731
    with_loss = [k for k in ks if np.isfinite(med(k, "mean_loss"))]
    lo_loss = min(with_loss, key=lambda k: med(k, "mean_loss"))
    hi_loss = max(with_loss, key=lambda k: med(k, "mean_loss"))
    real = [k for k in ks if k != "shuffled"]
    growth = _per_model(rows, "norm_growth")
    spread = {m: max(v.values()) / min(v.values()) for m, v in growth.items() if len(v) == len(ks)}
    worst = max(spread, key=spread.get)
    names = {r["model_id"]: r["model"] for r in rows}
    bwd_n = {k: sum(r.get("bwd_amp") is not None for r in rows if r["corpus"] == k) for k in ks}
    bwd_full = max(bwd_n.values())
    measured = [f"{label(k)}" + (f" ({bwd_n[k]} of {bwd_full} models)" if bwd_n[k] < bwd_full else "")
                for k in ks if bwd_n[k]]
    pred = {text: f for _, text, f in FINDINGS}
    tighter_code = _count(rows, "code", pred["Grouping by the word itself stays tighter at every depth"])
    mlp = {k: _count(rows, k, pred["MLPs push tokens apart (total change < 0)"])[0] for k in ks}

    def argmax_corpus(key):
        """Per model, the corpus with the largest value of `key`; returns the count for shuffled and the total."""
        per = _per_model(rows, key)
        full = [v for v in per.values() if len(v) == len(ks)]
        return sum(max(v, key=v.get) == "shuffled" for v in full), len(full)

    def lower_than_wiki(k):
        per = _per_model(rows, "mean_loss")
        both = [v for v in per.values() if k in v and "wikitext" in v]
        return sum(v[k] < v["wikitext"] for v in both), len(both)

    shuf_cos, shuf_attn = argmax_corpus("mean_cos_t_Lm1"), argmax_corpus("attn_total_change")
    easy = [(k, *lower_than_wiki(k)) for k in ("stories", "code") if lower_than_wiki(k)[1]]
    lines = [
        "# Six kinds of text: which results depend on the input?",
        "",
        f"All earlier pages used the same 64 WikiText excerpts (English Wikipedia). Here **every experiment is "
        f"repeated on five other kinds of text**, for the same {n_models} models:",
        "",
        "- the forward norms behind [stat/](../stat/README.md);",
        "- the collapse geometry of [collapse/](../collapse/README.md);",
        "- the gradients of [backward/](../backward/README.md).",
        "",
        "The question is which findings are properties of the networks, and which depend on what they read.",
        "",
        "## The texts",
        "",
        "| Corpus | Content | Source |",
        "| --- | --- | --- |",
    ]
    for k in ks:
        src = meta[k].get("attribution") or meta[k].get("source") or meta[k].get("dataset", "")
        if k == "wikitext":
            src = "WikiText-2 test (Salesforce/wikitext), CC BY-SA"
        lines.append(f"| **{label(k)}** | {CORPORA[k][2]} | {src} |")
    lines += [
        "",
        "**Same lengths in characters.** Every corpus has 64 texts, and text i of each corpus is cut to the same "
        "number of characters as WikiText text i, at a word boundary. The corpora therefore differ in *content*, "
        "not in length.",
        "",
        "**Token counts still differ.** Each model tokenises the raw text itself, and characters per token vary: "
        "code and French produce more tokens per character for most tokenizers. The first table below gives the "
        "token counts.",
        "",
        "**The shuffled corpus is a control.** It contains exactly the words of each WikiText text, in random "
        "order: the same vocabulary and topics, but no grammar and no meaning. It shows what the network does "
        "when the input has no structure to exploit.",
        "",
        "> ### Main findings",
        ">",
        *main_findings(data, rows),
        "",
        "## Does each finding hold on every kind of text?",
        "",
        *findings_table(rows),
        "",
        "## The main quantities, corpus by corpus",
        "",
        *medians_table(rows),
        "",
        f"The loss is lowest on {label(lo_loss)} and highest on {label(hi_loss)} (medians over models).",
        "",
        "## 1. Norm growth",
        "",
        "![norm](figures/norm_by_corpus.png)",
        "",
        "**How to read it.**",
        "",
        "- **Panels.** One panel per family, showing one representative model.",
        "- **Lines.** One line per kind of text; WikiText is the thick line and shuffled WikiText is dashed.",
        "- **The y-axis** is the median norm of the token vectors (RMS per coordinate) at each depth, as in "
        "[stat/](../stat/README.md). Log scale.",
        "",
        "![norm_summary](figures/norm_summary_by_corpus.png)",
        "",
        "**How to read it.**",
        "",
        "- **One row per model;** each coloured marker is one corpus, and the grey bar spans the corpora.",
        "- **A narrow bar** means the quantity hardly depends on the text.",
        "- **A** is the total norm growth. **B** is the start of the last, fast phase (τ2/L). **C** compares the growth "
        "rate of the middle phase with that of the late phase.",
        "",
        "**What we see.**",
        "",
        f"- **The curves nearly overlap.** For a typical model, the total norm growth changes by a factor of only "
        f"{np.median(list(spread.values())):.2f} from one text to another; the largest difference is "
        f"{spread[worst]:.2f} ({names[worst]}). Shuffled WikiText gives the largest growth in median "
        f"({med('shuffled', 'norm_growth'):.1f}, against {min(med(k, 'norm_growth') for k in real):.1f}–"
        f"{max(med(k, 'norm_growth') for k in real):.1f}).",
        f"- **The three phases stay where they are.** The last phase starts at τ2/L = "
        f"{min(med(k, 'tau2_over_L') for k in ks):.2f}–{max(med(k, 'tau2_over_L') for k in ks):.2f} (medians over "
        "models) on every text. The norm dynamics are set by the network, not by what it reads.",
        "",
        "## 2. Collapse geometry",
        "",
        "![collapse](figures/collapse_by_corpus.png)",
        "",
        "**How to read it.** As above, with the mean cosine between the tokens of a text (section 2 of "
        "[collapse/](../collapse/README.md)) on the y-axis.",
        "",
        "![collapse_summary](figures/collapse_summary_by_corpus.png)",
        "",
        "**How to read it.**",
        "",
        "- **A:** similarity before the last block; the dotted line is the threshold that separated the two end "
        "behaviours on WikiText.",
        "- **B and C:** the total contribution of attention and of the MLPs.",
        "- **D:** grouping by the next word compared with grouping by the word itself; above 1, tokens are grouped "
        "more by what they are.",
        "",
        "**What we see.**",
        "",
        f"- **Shuffled text stands out.** Tokens end much more alike: shuffled WikiText gives the highest similarity "
        f"of the six texts in {shuf_cos[0]} of {shuf_cos[1]} models (panel A; median {med('shuffled', 'mean_cos_t_Lm1'):.2f}, "
        f"against {min(med(k, 'mean_cos_t_Lm1') for k in real):.2f}–{max(med(k, 'mean_cos_t_Lm1') for k in real):.2f} "
        f"on real texts). Attention's contribution is also the largest there in {shuf_attn[0]} of {shuf_attn[1]} "
        "models (panel B).",
        f"- **French gives the least similar tokens** ({med('wikitext_fr', 'mean_cos_t_Lm1'):.2f}) and the widest "
        f"cloud ({med('wikitext_fr', 'pr_mid_max'):.0f} effective directions, against "
        f"{med('wikitext', 'pr_mid_max'):.0f} for English). French is also cut into more tokens "
        f"({med('wikitext_fr', 'tokens'):.0f} against {med('wikitext', 'tokens'):.0f}), so its texts are longer for the "
        "model.",
        f"- **Code is the only text where panel D goes below 1:** in {tighter_code[1] - tighter_code[0]} of "
        f"{tighter_code[1]} models, tokens end grouped more by the next token than by themselves.",
        f"- **The sublayer roles hold everywhere.** Attention's contribution is positive for every model and text "
        f"(panel B), and the MLPs' is negative for {min(mlp.values())}–{max(mlp.values())} of 20 models depending on "
        "the text (panel C).",
        "",
        "## 3. Backward pass",
        "",
        f"**Partial.** The backward pass was measured on {', '.join(measured)} only; the runs on the other corpora "
        "were stopped to free the computer. Medians over a different set of models are not strictly comparable. The "
        "four models whose backward pass needs about 24 GB (Qwen3.5-4B and the three 7–9B models) are not measured "
        "on any corpus.",
        "",
        "![gradient](figures/gradient_by_corpus.png)",
        "",
        "![backward_summary](figures/backward_summary_by_corpus.png)",
        "",
        "**How to read it.**",
        "",
        "- **A:** how well the model predicts each kind of text (mean next-token loss).",
        "- **B:** how much the gradient grows from the last block back to the first.",
        "- **C:** the exponent of the gradient–norm law of [backward/](../backward/README.md).",
        "",
        "**What we see.**",
        "",
        f"- **The text changes the loss, not the shape of the backward pass.** Medians: loss from "
        f"{med(lo_loss, 'mean_loss'):.2f} nats ({label(lo_loss)}) to {med(hi_loss, 'mean_loss'):.2f} "
        f"({label(hi_loss)}). The gradient grows toward the input on every measured text, and the exponent β stays "
        f"between {min(med(k, 'beta') for k in with_loss):.2f} and {max(med(k, 'beta') for k in with_loss):.2f}.",
        "- **Predictable texts give lower losses.** "
        + "; ".join(f"{label(k)}: lower than WikiText in {c} of {n} models" for k, c, n in easy)
        + ". Simple stories and code are easier to predict, token by token, than encyclopedic English.",
        "",
        "## Caveats",
        "",
        "- **64 texts per corpus,** about 11,000–20,000 tokens per model. Individual corpora are small samples of "
        "their kind of text.",
        "- **Families are not directly comparable.** Tokenizers differ, so token counts and losses mean different "
        "things in different families.",
        "- **The code is from one source.** All of it is the Python standard library, a single style and a single "
        "language.",
        "- **The stories are synthetic.** They were written by GPT-4 for TinyStories.",
        "- **bfloat16 for the largest models.** The 7–9B models run in bfloat16 as on the other pages (forward and "
        "backward validated on float32 proxies).",
        "",
        "## Data and reproduction",
        "",
        "- `summary.csv` has one row per model and corpus with the numbers behind every figure and table.",
        "- `tables/<corpus>/regime_fits.csv` holds the three-regime norm fits on each corpus (prenorm-stat).",
        "- **To reproduce:**",
        "  1. `prenorm-prepare-corpora`, which builds the corpora in `data/` with their provenance in `*.meta.json`;",
        "  2. `bash scripts/run_all_experiments.sh`, which runs all measurements on all corpora;",
        "  3. `prenorm-stat --corpus <name> --tables-only --out corpora/tables/<name>` for each corpus;",
        "  4. `prenorm-corpora-report`.",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Every experiment on every corpus.")
    parser.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "corpora")
    args = parser.parse_args(argv)
    out_fig = args.out / "figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    data = load_all(args.runs_root, args.out)
    fig_norm(data, out_fig)
    fig_norm_summary(data, out_fig)
    fig_collapse(data, out_fig)
    fig_collapse_summary(data, out_fig)
    fig_gradient(data, out_fig)
    fig_backward_summary(data, out_fig)
    rows = summary_rows(data)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
    write_readme(data, rows, args.out)
    print(f"Wrote {args.out / 'README.md'} and figures in {out_fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
