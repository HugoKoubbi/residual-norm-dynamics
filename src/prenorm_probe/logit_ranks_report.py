"""Zipf-like rank profiles of the next-token distribution through depth (``prenorm-logit-ranks-report``).

For every model, boundary and lens, the sorted log-probabilities log p_(r) (= sorted logits minus their
logsumexp) are regressed on log r over a window of ranks:

    log p_(r) ≈ a − s · log r      i.e.      p_(r) ≈ e^a · r^(−s)

s is the Zipf exponent of the distribution (large s: the probability falls fast with rank, a peaked
distribution; small s: a flat one), a the fitted log-probability of the top token, R² the quality of the
straight line in log-log. Fits are made per sampled position; curves are means over positions with 95%
intervals from resampling whole texts. Writes ``logit_ranks/`` (figures, ``fits.csv``, ``summary.csv``, README).
"""

from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path

import numpy as np

from .collapse_report import _P, _fam_color, _legend, _panels, _plain_log, _save
from .config import REPO_ROOT
from .results import read_json
from .stat import FAMILIES, PANELS, family_of, size_label

WINDOWS = {"head": (1, 100), "main": (1, 1000), "body": (100, 10000)}
MAIN = "main"


def load_runs(runs_root: Path) -> list[dict]:
    """Latest complete logit-rank result per model (WikiText)."""
    from .corpora import corpus_sha

    sha = corpus_sha("wikitext")
    best = {}
    for m in sorted(glob.glob(str(runs_root / "*_logit_ranks_*" / "models" / "*" / "manifest.json"))):
        man = read_json(m)
        if man.get("status") == "complete" and man.get("corpus_sha256") == sha and man.get("n_sequences", 0) >= 64:
            best[man["model_id"]] = Path(m).parent
    out = []
    for mid, p in best.items():
        man = read_json(p / "manifest.json")
        with np.load(p / "logit_ranks.npz") as z:
            d = {k: z[k] for k in z.files}
        out.append(dict(model_id=mid, run=p.parent.parent, family=family_of(mid), size=size_label(man["parameter_count"]),
                        n_params=man["parameter_count"], L=man["num_layers"], V=man["vocab_size"],
                        dtype=man["model_dtype"], z=d))
    order = [f for f, _ in FAMILIES]
    return sorted(out, key=lambda m: (order.index(m["family"]), m["n_params"]))


def fit_rows(ranks: np.ndarray, logp: np.ndarray, window: tuple[int, int]):
    """Per-row OLS of log p on log r over the window. logp [..., R] -> (s, a, r2) arrays [...]."""
    sel = (ranks >= window[0]) & (ranks <= window[1])
    x = np.log(ranks[sel].astype(float))
    y = logp[..., sel]
    xm = x - x.mean()
    slope = (y * xm).sum(-1) / (xm ** 2).sum()
    a = y.mean(-1) - slope * x.mean()
    resid = y - (a[..., None] + slope[..., None] * x)
    ss = ((y - y.mean(-1, keepdims=True)) ** 2).sum(-1)
    return -slope, a, 1 - (resid ** 2).sum(-1) / np.maximum(ss, 1e-30)


def text_bootstrap(values: np.ndarray, sample_index: np.ndarray, B: int = 400, seed: int = 0):
    """values [S, N] -> mean over texts (equal text weight) and 95% interval from resampling whole texts."""
    texts = np.unique(sample_index)
    per_text = np.stack([values[:, sample_index == t].mean(1) for t in texts], 1)        # [S, T]
    draws = np.random.default_rng(seed).integers(0, len(texts), (B, len(texts)))
    boot = per_text[:, draws].mean(-1)                                                     # [S, B]
    return per_text.mean(1), np.quantile(boot, .025, axis=1), np.quantile(boot, .975, axis=1)


def analyse(m: dict) -> None:
    z = m["z"]
    m["fits"] = {}
    for lens in ("lens", "direct"):
        for w, win in WINDOWS.items():
            if win[0] >= m["V"]:
                continue
            s, a, r2 = fit_rows(z["ranks"], z[f"logp_{lens}"], (win[0], min(win[1], m["V"])))
            m["fits"][(lens, w)] = {k: text_bootstrap(v, z["sample_index"]) for k, v in (("s", s), ("a", a), ("r2", r2))}
    m["rms"] = text_bootstrap(z["rms"], z["sample_index"])[0]
    m["depth"] = np.arange(m["L"] + 1) / m["L"]
    s_dir = m["fits"][("direct", MAIN)]["s"][0]
    sel = np.arange(1, m["L"])                       # blocks 1 .. L-1
    m["elasticity"] = float(np.polyfit(np.log(m["rms"][sel]), np.log(s_dir[sel]), 1)[0])
    m["ratio_cv"] = float(np.std(s_dir[sel] / m["rms"][sel]) / np.mean(s_dir[sel] / m["rms"][sel]))


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def fig_profiles(models, out):
    P = _P()
    ms = []
    for f, _ in FAMILIES:                                    # the largest measured model of each family
        fm = [m for m in models if m["family"] == f]
        if fm:
            ms.append(max(fm, key=lambda m: m["n_params"]))
    ms = ms[:6]
    fig, axes = P.plt.subplots(2, 3, figsize=(15.5, 9.4), squeeze=False)
    fig.subplots_adjust(hspace=0.4, wspace=0.28)
    ramp = ["#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#0d366b"]
    for ax, m in zip(axes.flat, ms):
        r = m["z"]["ranks"]
        for j, s in enumerate((0.0, 0.25, 0.5, 0.75, 1.0)):
            layer = int(round(s * m["L"]))
            prof = m["z"]["logp_lens"][layer].mean(0)
            ax.plot(r, np.exp(prof), color=ramp[j], lw=2, label=f"{int(100 * s)}% (layer {layer})")
            sl, a, _ = fit_rows(r, prof[None], WINDOWS[MAIN])
            xx = np.array(WINDOWS[MAIN], float)
            ax.plot(xx, np.exp(a[0]) * xx ** (-sl[0]), color=ramp[j], ls="--", lw=1)
        ax.axvspan(*WINDOWS[MAIN], color=P.GRID, alpha=0.35, lw=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-12, 1)
        ax.set_title(f"{m['family']} {m['size']} (L={m['L']}, vocabulary {m['V']:,})", fontsize=10)
        ax.set_xlabel("rank of the token (1 = most likely)")
        ax.set_ylabel("probability (geometric mean over positions)")
    for ax in list(axes.flat)[len(ms):]:
        ax.set_visible(False)
    _legend(axes.flat[0], fontsize=7.5, loc="lower left", title="depth", title_fontsize=8)
    fig.suptitle("The sorted next-token distribution in log-log, at five depths: close to a straight line (a power law)",
                 fontsize=12.5, fontweight="bold", y=0.995)
    _save(P, fig, out, "rank_profiles",
          "Logit lens (final norm + output embedding). For each sampled position the probabilities are sorted in "
          "decreasing order; the curve is the mean of log p at each rank over the 512 positions (a geometric mean), "
          "at five depths (light: input, dark: output). Dashed: least-squares line in log-log over ranks 1–1000 "
          "(shaded band), p ≈ e^a · rank^(−s). Sorted logits minus their logsumexp are exactly these log-probabilities.")


EARLY_LAYERS = (0, 1, 2, 4, 8)


def fig_profiles_early(models, out):
    """Rank profiles at the first layers 1, 2, 4, 8 (absolute), with the output for reference."""
    P = _P()
    ms = []
    for f, _ in FAMILIES:
        fm = [m for m in models if m["family"] == f]
        if fm:
            ms.append(max(fm, key=lambda m: m["n_params"]))
    ms = ms[:6]
    fig, axes = P.plt.subplots(2, 3, figsize=(15.5, 9.4), squeeze=False)
    fig.subplots_adjust(hspace=0.4, wspace=0.28)
    ramp = ["#e34948", "#cde2fb", "#9ec5f4", "#3987e5", "#104281"]   # layer 0 (the embedding) in red
    for ax, m in zip(axes.flat, ms):
        r = m["z"]["ranks"]
        xx = np.array(WINDOWS[MAIN], float)
        for j, layer in enumerate(EARLY_LAYERS):
            if layer > m["L"]:
                continue
            prof = m["z"]["logp_lens"][layer].mean(0)
            sl, a, _ = fit_rows(r, prof[None], WINDOWS[MAIN])
            name = "layer 0 (embedding)" if layer == 0 else f"layer {layer}"
            ax.plot(r, np.exp(prof), color=ramp[j], lw=2, label=f"{name}  (s = {sl[0]:.2f})")
            ax.plot(xx, np.exp(a[0]) * xx ** (-sl[0]), color=ramp[j], ls="--", lw=1)
        prof = m["z"]["logp_lens"][m["L"]].mean(0)
        sl, _, _ = fit_rows(r, prof[None], WINDOWS[MAIN])
        ax.plot(r, np.exp(prof), color=P.INK, lw=1.4, ls=":", label=f"output, layer {m['L']}  (s = {sl[0]:.2f})")
        ax.axvspan(*WINDOWS[MAIN], color=P.GRID, alpha=0.35, lw=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-12, 1)
        ax.set_title(f"{m['family']} {m['size']} (L={m['L']})", fontsize=10)
        ax.set_xlabel("rank of the token (1 = most likely)")
        ax.set_ylabel("probability (geometric mean over positions)")
        _legend(ax, fontsize=7.5, loc="lower left")
    for ax in list(axes.flat)[len(ms):]:
        ax.set_visible(False)
    fig.suptitle("The first layers: rank profiles at the embedding and after 1, 2, 4 and 8 blocks", fontsize=12.5,
                 fontweight="bold", y=0.995)
    _save(P, fig, out, "rank_profiles_early_layers",
          "Same as rank_profiles, at layer 0 (the token embedding itself, red) and at the boundaries after 1, 2, 4 "
          "and 8 blocks (light to dark blue), with the output (dotted) for reference. At layer 0 the probability of "
          "rank 1 is close to 1 and the rest falls below the y-range: a tied output embedding reads back the current "
          "token. Layer counts are absolute, so layer 8 is a larger fraction of a shallow model. "
          "Legend: exponent s of the fit over ranks 1–1000 (dashed lines, shaded band).")


def _family_metric(models, out, name, title, ylabel, getter, caption, log=False, ylim=None, ref=None):
    P = _P()
    fig, axes = _panels(P, title)
    for ax, panel in zip(axes, PANELS):
        ms = [m for m in models if m["family"] in panel]
        if not ms:
            ax.set_visible(False)
            continue
        for i, m in enumerate(ms):
            col = P.SERIES[i % len(P.SERIES)]
            mean, lo, hi = (v[1:] for v in getter(m))         # from block 1: layer 0 is the copy artefact
            ax.fill_between(m["depth"][1:], lo, hi, color=col, alpha=0.15, lw=0)
            ax.plot(m["depth"][1:], mean, color=col, lw=2, label=f"{m['family']} {m['size']} (L={m['L']})"
                    + (" *" if m["dtype"] != "float32" else ""))
        if ref is not None:
            ax.axhline(ref, color=P.INK_2, lw=0.8, ls=":")
        ax.set_title(" / ".join(panel), fontsize=10)
        ax.set_xlabel("relative depth (fraction of the layers)")
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_xlim(0, 1)
        if log:
            _plain_log(ax)
        if ylim:
            ax.set_ylim(*ylim)
        if ms:
            _legend(ax, fontsize=7, loc="best")
    _save(P, fig, out, name, caption)


def fig_exponent(models, out):
    _family_metric(models, out, "exponent_by_depth",
                   "Evolution of the slope: Zipf exponent s of the next-token distribution through depth",
                   "exponent s  (p ∝ rank^−s, ranks 1–1000)", lambda m: m["fits"][("lens", MAIN)]["s"],
                   "Logit lens (final norm + output embedding). For each position, slope of the least-squares line of "
                   "log p against log rank over ranks 1–1000; line: mean over positions (equal weight per text); band: "
                   "95% interval from resampling whole texts. Larger s = probability falls faster with rank = a more "
                   "peaked distribution. Dotted: s = 1 (classical Zipf). Curves start at block 1: at layer 0 a tied "
                   "output embedding reads back the current token (exponent 5 to 16, see the README).", ref=1.0)


def fig_intercept(models, out):
    _family_metric(models, out, "intercept_by_depth",
                   "Evolution of the intercept: fitted probability of the top-ranked token",
                   "e^a = fitted p at rank 1", lambda m: tuple(np.exp(v) for v in m["fits"][("lens", MAIN)]["a"]),
                   "Intercept a of the same fit, shown as e^a: the probability the straight line gives to the most likely "
                   "token. Log scale. Mean of a over positions, band: 95% text-bootstrap interval.", log=True)


def fig_r2(models, out):
    _family_metric(models, out, "fit_quality_by_depth",
                   "How straight is the line? R² of the log-log fit through depth",
                   "R² of log p vs log rank (ranks 1–1000)", lambda m: m["fits"][("lens", MAIN)]["r2"],
                   "R² of the least-squares line for each position, mean over positions. 1 = a perfect power law over "
                   "ranks 1–1000.", ylim=(0.8, 1.0))


def fig_direct(models, out):
    P = _P()
    fc = _fam_color(P)
    fig, axes = P.plt.subplots(1, 3, figsize=(17.5, 5.6))
    fig.subplots_adjust(wspace=0.32)
    ax = axes[0]
    seen = set()
    for m in models:
        s = m["fits"][("direct", MAIN)]["s"][0]
        ax.plot(m["depth"], s, color=fc[m["family"]], lw=1.3, alpha=0.85, label=m["family"] if m["family"] not in seen else None)
        seen.add(m["family"])
    _plain_log(ax)
    ax.set_xlabel("relative depth")
    ax.set_ylabel("exponent s without the final norm")
    ax.set_title("A. Output embedding applied directly to x:\nthe exponent grows by orders of magnitude", fontsize=10)
    _legend(ax, fontsize=7.5, loc="lower right")
    ax = axes[1]
    for m in models:
        sel = np.arange(1, m["L"])
        s = m["fits"][("direct", MAIN)]["s"][0]
        ax.plot(m["rms"][sel] / m["rms"][1], s[sel] / s[1], color=fc[m["family"]], lw=1.2, alpha=0.85)
    lim = ax.get_xlim()
    xx = np.logspace(0, np.log10(max(lim[1], 2)), 20)
    ax.plot(xx, xx, color=P.INK, ls=":", lw=1.2, label="s ∝ norm (slope 1)")
    ax.set_xscale("log")
    _plain_log(ax)
    from matplotlib.ticker import FuncFormatter, NullFormatter

    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("norm growth since block 1 (RMS norm / RMS at block 1)")
    ax.set_ylabel("exponent growth since block 1")
    ax.set_title("B. The exponent follows the norm\n(blocks 1 to L−1, one line per model)", fontsize=10)
    _legend(ax, fontsize=8, loc="upper left")
    ax = axes[2]
    for r, m in enumerate(models):
        ax.plot([m["elasticity"]], [len(models) - 1 - r], "o", color=fc[m["family"]], ms=6, mec="#fcfcfb")
    ax.axvline(1, color=P.INK, ls=":", lw=1.2)
    ax.set_yticks(range(len(models)), [f"{m['family']} {m['size']}" for m in reversed(models)], fontsize=7.5)
    ax.set_xlabel("slope of log s against log(norm), blocks 1 to L−1")
    ax.set_title("C. Elasticity, model by model\n(1 = the exponent is proportional to the norm)", fontsize=10)
    ax.grid(axis="y", visible=False)
    el = [m["elasticity"] for m in models]
    fig.suptitle(f"Without the final normalisation, the exponent grows with the norm of the residual stream "
                 f"(slope {min(el):.1f}–{max(el):.1f} in log-log)", fontsize=12.5, fontweight="bold", y=1.03)
    _save(P, fig, out, "direct_exponent_vs_norm",
          "Same fit (ranks 1–1000) on log_softmax(W_U · x), the output embedding applied to the raw residual vector "
          "without the final normalisation. Multiplying x by c multiplies every logit by c, i.e. divides the softmax "
          "temperature by c; for a power-law profile this multiplies s by c. A, mean exponent over positions; B, "
          "growth of the exponent against growth of the RMS norm since block 1 (log scales; dotted: proportional); "
          "C, least-squares slope of B for each model.")


def fig_windows(models, out):
    P = _P()
    fig, ax = P.plt.subplots(figsize=(9, 0.34 * len(models) + 1.8))
    style = {"head": (P.SERIES[0], "o", "ranks 1–100"), "main": (P.INK, "s", "ranks 1–1000 (used)"),
             "body": (P.SERIES[1], "D", "ranks 100–10,000")}
    for r, m in enumerate(models):
        y = len(models) - 1 - r
        for w, (col, mk, lab) in style.items():
            if ("lens", w) in m["fits"]:
                ax.plot([m["fits"][("lens", w)]["s"][0][-1]], [y], mk, color=col, ms=6, mec="#fcfcfb",
                        label=lab if r == 0 else None)
    ax.set_yticks(range(len(models)), [f"{m['family']} {m['size']}" for m in reversed(models)], fontsize=8)
    ax.set_xlabel("exponent s at the output")
    ax.grid(axis="y", visible=False)
    _legend(ax, fontsize=8, loc="best")
    ax.set_title("Does the exponent depend on the range of ranks used?", fontsize=11, fontweight="bold")
    _save(P, fig, out, "exponent_windows",
          "Exponent s at the output (the model's real distribution) fitted on three ranges of ranks. Equal values would "
          "mean one single power law over the whole range.")


# ----------------------------------------------------------------------------
# Tables and README
# ----------------------------------------------------------------------------

def summary_rows(models):
    rows = []
    for m in models:
        f = m["fits"][("lens", MAIN)]
        s, a, r2 = f["s"][0], f["a"][0], f["r2"][0]
        L = m["L"]
        mid = slice(1, L)
        rows.append(dict(
            model_id=m["model_id"], family=m["family"], size=m["size"], L=L, vocab=m["V"], dtype=m["dtype"],
            s_layer0=float(s[0]), s_layer1=float(s[1]), s_mid=float(s[L // 2]), s_Lm1=float(s[L - 1]), s_out=float(s[L]),
            s_min=float(s[mid].min()), s_min_depth=float((1 + np.argmin(s[mid])) / L),
            s_max=float(s[mid].max()), s_max_depth=float((1 + np.argmax(s[mid])) / L),
            p1_out=float(np.exp(a[L])), r2_min=float(r2[1:].min()), r2_median=float(np.median(r2[1:])),
            r2_out=float(r2[L]),
            s_out_head=float(m["fits"][("lens", "head")]["s"][0][L]),
            s_out_body=float(m["fits"][("lens", "body")]["s"][0][L]) if ("lens", "body") in m["fits"] else float("nan"),
            s_direct_1=float(m["fits"][("direct", MAIN)]["s"][0][1]),
            s_direct_Lm1=float(m["fits"][("direct", MAIN)]["s"][0][L - 1]),
            rms_growth=float(m["rms"][L - 1] / m["rms"][1]), elasticity=m["elasticity"], ratio_cv=m["ratio_cv"]))
    return rows


def write_fits_csv(models, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model_id", "lens", "window", "layer", "relative_depth", "s", "s_lo", "s_hi", "a", "r2", "rms"])
        for m in models:
            for (lens, win), f in m["fits"].items():
                for layer in range(m["L"] + 1):
                    w.writerow([m["model_id"], lens, win, layer, f"{layer / m['L']:.4f}"] +
                               [f"{f['s'][i][layer]:.5g}" for i in range(3)] +
                               [f"{f['a'][0][layer]:.5g}", f"{f['r2'][0][layer]:.5g}", f"{m['rms'][layer]:.5g}"])


def _rng(vals, fmt="{:.2f}"):
    vals = [v for v in vals if np.isfinite(v)]
    a, b = fmt.format(min(vals)), fmt.format(max(vals))
    return a if a == b else (f"{a}–{b}" if min(vals) >= 0 else f"{a} to {b}")


def early_lines(models) -> list[str]:
    """Data-driven description of the exponent at the embedding and after 1, 2, 4 and 8 blocks."""
    s = {m["model_id"]: m["fits"][("lens", MAIN)]["s"][0] for m in models}
    p1 = {m["model_id"]: float(np.exp(m["z"]["logp_lens"][0][:, 0]).mean()) for m in models}
    after = [k for k in EARLY_LAYERS if k > 0]
    per_layer = {k: [s[m["model_id"]][k] for m in models if k <= m["L"]] for k in after}
    out = [f"- **Layer 0 (the embedding) is not a power law.** Read through the output embedding, the token's own "
           f"embedding gives its top-ranked token a probability of {_rng(list(p1.values()))} on average, and all "
           "other tokens almost nothing: the curve drops vertically after rank 1. In these models the output "
           "embedding is the transposed input embedding, so the top token is usually the current token itself "
           "(copying): at 66–100% of the positions, the lowest in GPT-2 124M and 355M, whose embedding also contains "
           "a position vector, and in SmolLM2 135M (see the copying curves of [certainty/](../certainty/README.md)). "
           f"The fitted exponent ({_rng([s[m['model_id']][0] for m in models], '{:.0f}')}) only measures that drop.",
           f"- **One block is enough to make it a power law.** The exponent after layers "
           f"{', '.join(str(k) for k in after)} is, in median over the {len(models)} models, "
           f"{', '.join(f'{np.median(v):.2f}' for v in per_layer.values())}; the output median is "
           f"{np.median([s[m['model_id']][m['L']] for m in models]):.2f}."]
    flat = [m for m in models if all(abs(s[m["model_id"]][k] - s[m["model_id"]][1]) < .2 for k in after
                                     if k <= m["L"])]
    if flat:
        out.append(f"- **Almost no change over the first 8 layers** (within 0.2) in {len(flat)} of {len(models)} "
                   f"models: the shape of the distribution is set by the first block, and later layers mostly move "
                   "it in the last third of the network (section 2).")
    falls = [m for m in models if s[m["model_id"]][min(8, m["L"])] < s[m["model_id"]][1] - .2]
    rises = [m for m in models if s[m["model_id"]][min(8, m["L"])] > s[m["model_id"]][1] + .2]
    if falls:
        out.append(f"- **Flatter by layer 8:** {', '.join(m['family'] + ' ' + m['size'] for m in falls)}.")
    if rises:
        shallow = [m for m in rises if m["L"] <= 16]
        out.append(f"- **Steeper by layer 8:** {', '.join(m['family'] + ' ' + m['size'] for m in rises)}."
                   + "".join(f" For {m['family']} {m['size']} ({m['L']} layers), layer 8 is already "
                             f"{8 / m['L']:.0%} of the depth." for m in shallow))
    return out


def write_readme(models, rows, out: Path):
    from .stat import select_model_dirs

    n = len(rows)
    med = lambda k: float(np.median([r[k] for r in rows]))  # noqa: E731
    measured = {r["model_id"] for r in rows}
    missing = [mid.split("/")[-1] for mid in select_model_dirs(REPO_ROOT / "runs") if mid not in measured]
    late = [r for r in rows if r["s_max_depth"] >= 0.8]
    late_max = len(late)
    early = [r for r in rows if r["s_max_depth"] < 0.8]
    from datetime import datetime

    runs = {m["run"] for m in models}
    minutes = sum((datetime.fromisoformat(read_json(r / "run_manifest.json")["finished_at"])
                   - datetime.fromisoformat(read_json(r / "run_manifest.json")["started_at"])).total_seconds()
                  for r in runs) / 60
    s_all = np.concatenate([m["fits"][("lens", MAIN)]["s"][0][1:] for m in models])
    steep = [r for r in rows if r["s_max"] > 2.5]
    last_down = [r for r in rows if r["s_out"] < r["s_Lm1"]]
    below1 = [r for r in rows if r["s_min"] < 1]
    win_gap = max(abs(r["s_out_head"] - r["s_out_body"]) for r in rows)
    fam = lambda f: [r for r in rows if r["family"] == f]  # noqa: E731
    lines = [
        "# The shape of the next-token distribution through depth: rank profiles and their power law",
        "",
        f"**The idea.** Take the logits of the next-token distribution, sort them by size and plot them against "
        f"their rank in log-log; fit a straight line. Then do it at every depth, by reading each intermediate vector "
        f"through the model's output embedding, and follow the fitted parameters along the depth. Done here for "
        f"{n} models on the same 64 WikiText texts and 8 positions per text as [certainty/](../certainty/README.md).",
        "",
        "**One adjustment: logits become log-probabilities.** Logits are defined only up to an additive constant: "
        "adding the same number to every logit changes nothing in the softmax, and their sign is arbitrary, so the "
        "log of a logit has no meaning. Subtracting the constant that makes them a distribution (their logsumexp) "
        "gives log p. So the plot of the sorted logits against log(rank) *is* the log-log plot of the sorted "
        "probabilities, and a straight line there is a power law:",
        "",
        "> p_(r) ≈ e^a · r^(−s)  ⟺  log p_(r) = (sorted logit at rank r) − logsumexp ≈ a − s · log r",
        "",
        "- **s, the slope:** a Zipf exponent. A large s means the probability falls quickly with rank (a peaked "
        "distribution); s = 1 is the classical Zipf law.",
        "- **a, the intercept:** the fitted log-probability of the top-ranked token.",
        "- **R²:** how straight the line is.",
        "- **Fit range:** ranks 1 to 1000 for each sampled position; curves are means over positions.",
        "",
        "**Two ways of reading an intermediate vector x:**",
        "",
        "- **lens:** W_U · final_norm(x). This is the logit lens of [certainty/](../certainty/README.md); at the last "
        "layer it is exactly the model's output.",
        "- **direct:** W_U · x, the output embedding applied to the raw vector, without the final norm, so that the "
        "length of x matters.",
        "",
    ]
    if missing:
        lines += [f"**Models.** The {n} models with at most 2B parameters were run ({minutes:.0f} minutes in total; the "
                  f"largest needs about 8 GB of memory). The {len(missing)} larger ones ({', '.join(missing)}) were not, to keep the computer "
                  "usable; `prenorm-logit-ranks --all-local` measures them.", ""]
    lines += [
        "> ### Main findings",
        ">",
        f"> 1. **At every depth, the sorted distribution is close to a power law.** Over ranks 1–1000 the median R² "
        f"is {_rng([r['r2_median'] for r in rows], '{:.3f}')} per model; even the worst layer of any model has "
        f"R² ≥ {min(r['r2_min'] for r in rows):.2f}.",
        f"> 2. **The output exponent is nearly the same in every model:** s = {_rng([r['s_out'] for r in rows])} "
        f"(median {med('s_out'):.2f}), although vocabularies range from "
        f"{min(m['V'] for m in models):,} to {max(m['V'] for m in models):,} tokens. The fitted top probability is "
        f"{_rng([r['p1_out'] for r in rows])}.",
        f"> 3. **Along depth the exponent is not monotone.**",
        f">    - **It peaks near the end.** It is largest in the last fifth of the network in {late_max} of {n} "
        f"models (peak {_rng([r['s_max'] for r in late])}); the exceptions are "
        f"{', '.join(r['family'] + ' ' + r['size'] for r in early)}, which peak mid-depth.",
        f">    - **The last block flattens it** in {len(last_down)} of {n} models.",
        ">",
        ">    This is the same \"sharpen, then hedge\" pattern as in [certainty/](../certainty/README.md).",
        f"> 4. **Without the final norm, the exponent follows the norm of the vector.** Read directly by the output "
        f"embedding, s grows with the RMS norm of x across depth: the log-log slope is "
        f"{_rng([r['elasticity'] for r in rows])} (median {med('elasticity'):.2f}). A pure change of length would "
        "give exactly 1, because scaling x by c divides the softmax temperature by c. Values above 1 mean the "
        "direction also becomes more peaked.",
        "",
        "## 1. The rank profiles",
        "",
        "![profiles](figures/rank_profiles.png)",
        "",
        "**How to read it.**",
        "",
        "- **One panel per family,** showing its largest measured model.",
        "- **The x-axis** is the rank of a token in the distribution (1 = most likely); **the y-axis** is its "
        "probability. Both are logarithmic.",
        "- **Each curve is one depth,** from light (input) to dark (output). It is the geometric mean over the "
        "positions, i.e. the mean of log p at each rank.",
        "- **The dashed lines** are the fitted power laws over ranks 1–1000 (shaded band).",
        "",
        "**What we see.**",
        "",
        "- **Straight lines over three to four decades of ranks.** The fits over ranks 1–1000 are very good.",
        "- **The far tail bends down,** beyond about 10⁴ ranks: the least likely tokens are much less likely than "
        "the power law says.",
        f"- **Layer 0 is almost a vertical drop.** In these models the output embedding is the transposed input "
        f"embedding, so the lens at layer 0 puts nearly all the probability on the current token (copying). The "
        f"fitted exponent there is {_rng([r['s_layer0'] for r in rows], '{:.0f}')}, an artefact; the figures below "
        "start at block 1.",
        "",
        "### The first layers",
        "",
        "![early](figures/rank_profiles_early_layers.png)",
        "",
        "**How to read it.** The same profiles at layer 0, the token embedding itself (red), and after 1, 2, 4 and 8 "
        "blocks (light to dark blue), with the output (dotted). The legend gives the fitted exponent s of each curve.",
        "",
        "**What we see.**",
        "",
        *early_lines(models),
        "",
        "## 2. The slope through depth",
        "",
        "![exponent](figures/exponent_by_depth.png)",
        "",
        "**How to read it.** The exponent s for each model (one panel per family), against the depth. The band is a "
        "95% interval from resampling whole texts. Above the dotted line (s = 1) the distribution falls faster "
        "than the classical Zipf law.",
        "",
        "**What we see.**",
        "",
        f"- **GPT-2** starts low after the first block ({_rng([r['s_layer1'] for r in fam('GPT-2')])}). It rises "
        f"to a maximum at {_rng([100 * r['s_max_depth'] for r in fam('GPT-2')], '{:.0f}')}% of the depth "
        f"({_rng([r['s_max'] for r in fam('GPT-2')])}), and falls again in the last layers.",
        f"- **Qwen2.5 and Qwen3** stay near {_rng([r['s_mid'] for r in fam('Qwen2.5') + fam('Qwen3')], '{:.1f}')} "
        f"through the middle, then rise in the last third, peaking at "
        f"{_rng([100 * r['s_max_depth'] for r in fam('Qwen2.5') + fam('Qwen3')], '{:.0f}')}% of the depth.",
        f"- **Qwen3.5** goes *below* 1 in the middle (minimum {_rng([r['s_min'] for r in fam('Qwen3.5')])}, the "
        "flattest distributions of all), then rises steadily to the output.",
        f"- **The exceptions peak mid-depth:** {', '.join(r['family'] + ' ' + r['size'] for r in early)} (largest at "
        f"{_rng([100 * r['s_max_depth'] for r in early], '{:.0f}')}% of the depth, s up to "
        f"{max(r['s_max'] for r in early):.1f}). Their lens is already very concentrated in the middle layers (see "
        "the confidence curves of [certainty/](../certainty/README.md)).",
        f"- **The output values converge.** The exponents end at {_rng([r['s_out'] for r in rows])}. The last block "
        f"lowers s in {len(last_down)} of {n} models "
        f"({', '.join(r['family'] + ' ' + r['size'] for r in last_down)}).",
        "",
        "## 3. The intercept through depth",
        "",
        "![intercept](figures/intercept_by_depth.png)",
        "",
        "**How to read it.** e^a, the probability the fitted line gives to the most likely token (log scale). With "
        "the slope it fixes the whole line.",
        "",
        "**What we see.**",
        "",
        "- **The intercept follows the slope.** For a normalised distribution, a steeper line must start higher.",
        f"- **At the output, a is similar across models.** The fitted top probability is "
        f"{_rng([r['p1_out'] for r in rows])} in every model.",
        "",
        "## 4. How good is the straight line?",
        "",
        "![r2](figures/fit_quality_by_depth.png)",
        "",
        "![windows](figures/exponent_windows.png)",
        "",
        "**How to read them.**",
        "",
        "- **First figure:** the R² of the log-log fit at every depth.",
        "- **Second figure:** the output exponent fitted on three ranges of ranks: 1–100, 1–1000 and 100–10,000.",
        "",
        "**What we see.**",
        "",
        f"- **The power law holds at every depth.** The lowest R² of any layer is {_rng([r['r2_min'] for r in rows])} "
        f"depending on the model, and the median over layers is {_rng([r['r2_median'] for r in rows], '{:.3f}')}.",
        f"- **The exponent depends only a little on the range of ranks.** At the output, the head (ranks 1–100) and "
        f"the body (ranks 100–10,000) give exponents that differ by at most {win_gap:.2f}, i.e. at most "
        f"{100 * max(abs(r['s_out_head'] - r['s_out_body']) / r['s_out'] for r in rows):.0f}% of the exponent. A "
        "single power law is a good first description over about four decades of ranks.",
        "",
        "## 5. Without the final normalisation",
        "",
        "![direct](figures/direct_exponent_vs_norm.png)",
        "",
        "**How to read it.**",
        "",
        "- **Same fit, without the final norm.** The fit is applied to W_U · x, the output embedding on the raw "
        "vector.",
        "- **A:** the exponent against the depth, on a log scale.",
        "- **B:** its growth since block 1 against the growth of the vector's norm (log-log). The dotted line is "
        "proportionality.",
        "- **C:** the slope of B for each model.",
        "",
        "**What we see.**",
        "",
        f"- **A huge range.** From block 1 to block L−1, the exponent grows by a factor "
        f"{_rng([r['s_direct_Lm1'] / r['s_direct_1'] for r in rows], '{:.0f}')} while the norm grows by "
        f"{_rng([r['rms_growth'] for r in rows], '{:.0f}')}.",
        f"- **Roughly proportional to the norm.** The slope is {_rng([r['elasticity'] for r in rows])}. The closest "
        f"to exact proportionality are "
        f"{', '.join(r['family'] + ' ' + r['size'] for r in sorted(rows, key=lambda r: abs(r['elasticity'] - 1))[:3])}.",
        "- **The norm acts as an inverse temperature.** Multiplying x by c multiplies every logit by c: the distribution "
        "is the same one at temperature 1/c, and a power law r^(−s) becomes r^(−cs). Read without its final "
        "normalisation, the residual stream would therefore become more and more confident just because it grows. "
        f"The final norm removes exactly this effect. That is why the lens exponent of section 2 stays between "
        f"{s_all.min():.1f} and {s_all.max():.1f} after block 1"
        + (f", and below 2.5 except in {', '.join(r['family'] + ' ' + r['size'] for r in steep)}" if steep else "")
        + ".",
        "- **Slopes above 1** mean the exponent grows faster than the norm: the direction of the vector becomes "
        "more peaked too.",
        "",
        "## Per model",
        "",
        "| Model | L | vocabulary | s after block 1 | s mid-depth | s before last block | s at output | p₁ fitted (output) | median R² | slope of s vs norm (direct) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r['family']} {r['size']} | {r['L']} | {r['vocab']:,} | {r['s_layer1']:.2f} | {r['s_mid']:.2f} | "
                     f"{r['s_Lm1']:.2f} | {r['s_out']:.2f} | {r['p1_out']:.2f} | {r['r2_median']:.3f} | "
                     f"{r['elasticity']:.2f} |")
    lines += [
        "",
        "## Caveats",
        "",
        "- **The logit lens is a reading, not the model's belief.** Intermediate vectors are not trained to be read by "
        "the output embedding (see the caveats of [certainty/](../certainty/README.md)).",
        "- **Vocabularies differ.** They range from 49k to 248k tokens, so ranks are not the same objects across "
        "families. The fit range (1–1000) stays far from the vocabulary size.",
        "- **The profiles average over positions,** using the mean of log p. Individual positions can be much "
        "flatter or steeper; the fits are made per position and then averaged.",
        "- **Only 13 models,** those up to 2B parameters.",
        "",
        "## Data and reproduction",
        "",
        "- `summary.csv` has one row per model; `fits.csv` has s, its interval, a, R² and the RMS norm for every model, "
        "lens, rank range and layer.",
        "- **Raw profiles (local, not versioned):** `runs/*_logit_ranks_*/models/*/logit_ranks.npz`, log p at about "
        "64 log-spaced ranks for every layer and position.",
        "- **To reproduce:** run `prenorm-logit-ranks --all-local --max-params 2.1` (or without `--max-params` for all "
        "20), then `prenorm-logit-ranks-report`.",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Figures and explanations for the logit rank profiles.")
    parser.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "logit_ranks")
    args = parser.parse_args(argv)
    models = load_runs(args.runs_root)
    if not models:
        raise SystemExit("No complete logit-rank runs found (run prenorm-logit-ranks first).")
    for m in models:
        analyse(m)
    out_fig = args.out / "figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    print(f"{len(models)} models: " + ", ".join(f"{m['family']} {m['size']}" for m in models))
    fig_profiles(models, out_fig)
    fig_profiles_early(models, out_fig)
    fig_exponent(models, out_fig)
    fig_intercept(models, out_fig)
    fig_r2(models, out_fig)
    fig_direct(models, out_fig)
    fig_windows(models, out_fig)
    rows = summary_rows(models)
    with open(args.out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
    write_fits_csv(models, args.out / "fits.csv")
    if "write_readme" in globals():
        write_readme(models, rows, args.out)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
