"""Pages for ``prenorm-untrained-pages``: ``untrained/<page>/README.md``, one per page on norms.

The figures are drawn by each page's own code (``untrained_pages.plot``); every number in the text is computed here
from the same analyses.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from .spread_report import _rng
from .stat import BREAK_MODE_LABEL, FIT_CURVES, FORM_BY_KEY, SELECTED

TITLES = {"stat": "Token norms along depth", "contributions": "How much each layer changes the residual",
          "spread": "How different the tokens are", "huge": "The huge tokens",
          "prompts": "Does the norm curve depend on the prompt?"}


def _r(vals, fmt="{:.2f}"):
    return _rng([float(v) for v in vals], fmt)


def _med(vals, fmt="{:.2f}"):
    return fmt.format(float(np.median(vals)))


def _ci(d, k="slope_vs_logL", lo="ci_low", hi="ci_high"):
    return f"{d[k]:+.2f} [{d[lo]:+.2f}, {d[hi]:+.2f}]"


def _of(mask):
    mask = np.asarray(mask, dtype=bool)
    return f"{int(mask.sum())} of {len(mask)}"


def _form(key):
    return FORM_BY_KEY[key].label.split("  (")[0]


def _section(i, name, heading, how, what, kinds=("trained", "untrained")):
    lines = [f"## {i}. {heading}", ""]
    for k in kinds:
        lines += [f"**{'Trained' if k == 'trained' else 'Untrained'}:**", "", f"![{name}, {k}](figures/{k}/{name}.png)",
                  ""]
    return lines + ["**How to read it.**", "", *[f"- {h}" for h in how], "", "**What we see.**", "",
                    *[f"- {w}" for w in what], ""]


def _header(page, n, left_out, notes=()):
    return [f"# {TITLES[page]}: trained and untrained", "",
            f"The figures of [`{page}/`](../../{page}/README.md), drawn again by the same code for the {n} "
            "architectures that were also measured with random weights ([`untrained/`](../README.md) explains how "
            "they were built). Each pair shows **the trained checkpoints first, then the same architectures "
            "untrained**. The two figures of a pair share their axis ranges, so heights can be compared directly. "
            f"The trained figures are those of `{page}/` without the {len(left_out)} larger models that were not run "
            f"untrained ({', '.join(m.split('/')[-1] for m in left_out)}); `{page}/` explains every figure in more "
            "detail.", "", *notes]


# ----------------------------------------------------------------------------
# stat/
# ----------------------------------------------------------------------------

def _at(m, curve, t):
    tt, v = m.curves[curve]
    return float(v[0][int(np.flatnonzero(tt == t)[0])])


def _stat_facts(r):
    ms, fits = r["models"], r["fits"]
    f = {"n": len(ms)}
    f["growth"] = [_at(m, "norm", m.L - 1) / _at(m, "norm", 2) for m in ms]
    pct = np.array([[100 * (np.exp(fits[(m.model_id, "norm")]["point"][k]) - 1) for k in ("lam1", "lam2", "lam3")]
                    for m in ms])
    f["pct"] = pct
    f["mid_slowest"] = (pct[:, 1] < pct[:, 0]) & (pct[:, 1] < pct[:, 2])
    f["end_faster"] = pct[:, 2] > pct[:, 1]
    f["slowing"] = (pct[:, 0] > pct[:, 1]) & (pct[:, 1] > pct[:, 2])
    f["tau"] = np.array([[fits[(m.model_id, "norm")]["point"][k] / m.L for k in ("tau1", "tau2")] for m in ms])
    f["r2"] = {c: [fits[(m.model_id, c)]["r2"] for m in ms] for c in FIT_CURVES}
    f["wins"] = {c: Counter(row["form"] for row in r["comparison"] if row["curve"] == c and row["delta_aicc"] == 0)
                 for c in FIT_CURVES}
    f["velocity"] = [_at(m, "velocity", m.L - 1) / _at(m, "velocity", 2) for m in ms]
    f["direction"] = [_at(m, "direction", m.L - 1) / _at(m, "direction", 2) for m in ms]
    slopes, align, local, half, angle = [], [], [], [], []
    for m in ms:
        t, v = m.curves["relstep"]
        sel = (t >= 2) & (t <= m.L - 1)
        slopes.append(np.polyfit(np.log(t[sel]), np.log(v[0][sel]), 1)[0])
        t, v = m.curves["alignment"]
        a = v[0][(t >= 2) & (t <= m.L - 1)]
        align.append((np.median(a), np.abs(a).max(), np.median(a[-(len(a) // 3):])))
        t, v = m.curves["norm"]
        ly = np.log(v[0])
        rate, tc = (ly[2:] - ly[:-2]) / 2, t[1:-1]
        ok = (tc >= 2) & (tc <= m.L - 1)
        x, y = tc[ok] / m.L, rate[ok]
        local.append((y[x >= 2 / 3].mean(), y[(x >= 1 / 3) & (x < 2 / 3)].mean()))
        half.append((ly[m.L // 2] - ly[2]) / (ly[m.L - 1] - ly[2]))
        angle.append([np.degrees(2 * np.arcsin(_at(m, "direction", k) / 2)) for k in (2, m.L - 1)])
    f["relstep_slope"], f["align"], f["local"] = slopes, np.array(align), np.array(local)
    f["half"], f["angle"] = half, np.array(angle)
    f["angle_cum"] = [_at(m, "angle_cum", m.L - 1) for m in ms]
    f["path_over_norm"] = [_at(m, "path_over_norm", m.L - 1) for m in ms]
    f["U"], f["UA"] = r["U"], r["UA"]
    f["ps"] = {p["param"]: p for p in r["ps"]}
    f["dr"] = {row["quantity"]: row for row in r["rows"] if row["group"] == "all models"}
    f["FA"] = {k: (v["best"], np.asarray(v["variants"][v["best"]]["heldout_r2"], dtype=float))
               for k, v in r["FA"].items()}
    f["AS"] = r["AS"]
    return f


def _wins(f, c):
    return ", ".join(f"{_form(k)} ({n})" for k, n in f["wins"][c].most_common(3))


def _u(f, key, c, mode=("relative", True)):
    return float(np.nanmedian(f[key][c][mode]))


def _sign(f, key, c, who=""):
    k, n, p = f[key][c][("sign", True)]
    return f"{k} of {n}{who} (sign test p = {p:.2g})"


def _fam(f, curve):
    items = [(fam, best, r2) for (c, fam), (best, r2) in f["FA"].items() if c == curve]
    return items


def _ways(items):
    """'both at fixed fractions of depth in 4 of 5 families; SmolLM2: τ1 at a fixed layer, …'."""
    top, k = Counter(b for _, b, _ in items).most_common(1)[0]
    rest = [f"{fam}: {BREAK_MODE_LABEL[b]}" for fam, b, _ in items if b != top]
    return f"{BREAK_MODE_LABEL[top]} in {k} of {len(items)} families" + (f" ({'; '.join(rest)})" if rest else "")


def page_stat(T, U):
    T, U = _stat_facts(T), _stat_facts(U)
    n = T["n"]
    pm = {k: [f"+{np.median(F['pct'][:, i]):.0f}%" for i in range(3)] for k, F in (("t", T), ("u", U))}
    rel = lambda F: sum(BREAK_MODE_LABEL[b] == BREAK_MODE_LABEL[("rel", "rel")] for _, b, _ in _fam(F, "norm"))
    summary = [
        f"1. **The three phases are learned; untrained norms grow like a random walk.** From block 2 to L−1 the "
        f"median norm grows ×{_r(T['growth'], '{:.1f}')} in the trained checkpoints and ×{_r(U['growth'])} untrained. "
        f"Fitted with the three phases, the untrained growth slows down from phase to phase in {_of(U['slowing'])} "
        f"architectures (median {', '.join(pm['u'])} per layer). After training the end phase is faster than the "
        f"middle in {_of(T['end_faster'])} (median {', '.join(pm['t'])}).",
        f"2. **At initialisation the updates have a fixed size and are orthogonal to the residual.** The mean squared "
        f"update ‖Δx‖²/d changes by ×{_r(U['velocity'])} from block 2 to L−1 (trained ×{_r(T['velocity'], '{:.0f}')}), "
        f"and the median cos(x, Δx) stays within ±{U['align'][:, 1].max():.2f} at every block (trained: "
        f"{_r(T['align'][:, 2])} in the last third). Then ‖x_t‖² grows linearly in t: a random walk.",
        f"3. **Some regularities of `stat/` hold without training.** Three straight segments fit the untrained "
        f"log-norm as well (R² {_r(U['r2']['norm'], '{:.3f}')}) because its curvature is smooth. The curves of "
        f"different depths collapse in relative depth at least as well (held-out R² {_u(U, 'U', 'norm'):.3f} against "
        f"{_u(T, 'U', 'norm'):.3f}). The end-phase rate λ3 scales like 1/L in both (slope against L "
        f"{_ci(U['ps']['lam3'])} untrained, {_ci(T['ps']['lam3'])} trained), as it does for a random walk, whose "
        "growth rate at block t is about 1/(2t). What only training produces is a slow middle followed by a faster "
        f"end, from about {np.median(T['tau'][:, 1]):.2f} L, with blocks that write along the residual.",
    ]
    secs = []
    add = lambda *a: secs.append(a)
    add("overview", "Overview: growth since block 2 and the three phases",
        ["Left: the median token norm at each block, divided by its value at block 2, against the relative depth "
         "t/L; one line per model (colour = family). Shaded: the three phases of the fit at the median breakpoints; "
         "the text gives the median growth per layer in each phase.",
         "Right: the growth per layer in each phase (e^λ − 1), one dot per model; grey lines join a model's three "
         "phases; black bars: medians."],
        [f"**Total growth:** ×{_r(T['growth'], '{:.1f}')} trained, ×{_r(U['growth'])} untrained, on the same "
         "vertical axis.",
         f"**Order of the phases.** Untrained: every architecture slows down from phase to phase "
         f"({_of(U['slowing'])}; median {', '.join(pm['u'])} per layer). Trained: the middle is the slowest phase "
         f"in {_of(T['mid_slowest'])} and the end is faster than the middle in {_of(T['end_faster'])} (median "
         f"{', '.join(pm['t'])})."])
    add("fit_norm", "The three-phase fit of the median norm",
        ["One panel per family. Dots: the median norm at each block (log scale); line: the three-phase fit; vertical "
         "ticks: its breakpoints τ1, τ2. Legend: growth rate λ per block in each phase and R².",
         "Filled dots are the blocks used by the fit (2 ≤ t ≤ L−1); hollow dots are left out."],
        [f"**The fit is as close without training:** R² {_r(U['r2']['norm'], '{:.3f}')} untrained, "
         f"{_r(T['r2']['norm'], '{:.3f}')} trained. Three straight segments on a log scale can follow a smooth bend, "
         "so a high R² alone does not show three phases; the order of the rates does (section 1), and so does the "
         "comparison of forms (next)."])
    add("form_comparison", "Which functional form fits best",
        ["Fifteen candidate forms (rows), fitted to every model's curve; one panel per curve. Dot: median over the "
         "models of the error when each layer is left out and predicted; bar: interquartile range. Right: median R² "
         "and the number of models for which the form has the best AICc. Dashed: the error of predicting a layer from "
         "its two neighbours. Bold: the three exponential phases."],
        [f"**Median norm.** The three phases have the best AICc in {T['wins']['norm'][SELECTED]} of {n} trained "
         f"models and in {U['wins']['norm'][SELECTED]} of {n} untrained, where the best forms are "
         f"{_wins(U, 'norm')}.",
         "**The other curves.** The three phases are best for the squared velocity, direction change and relative "
         f"step in {T['wins']['velocity'][SELECTED]}, {T['wins']['direction'][SELECTED]} and "
         f"{T['wins']['relstep'][SELECTED]} trained models, against {U['wins']['velocity'][SELECTED]}, "
         f"{U['wins']['direction'][SELECTED]} and {U['wins']['relstep'][SELECTED]} untrained."])
    add("local_rate_norm", "The local growth rate of the norm",
        ["d log‖x_t‖/dt, the growth rate per block (centred difference), against t/L; band: 95% bootstrap interval. "
         "A phase of constant exponential growth is a flat stretch."],
        [f"**Untrained: falling all along depth.** The mean rate over the last third is below that of the middle "
         f"third in {_of(U['local'][:, 0] < U['local'][:, 1])} architectures, as for a random walk.",
         f"**Trained: rising again at the end.** The last third grows faster than the middle third in "
         f"{_of(T['local'][:, 0] > T['local'][:, 1])}."])
    add("regimes", "The three phases of every model, in relative depth",
        ["One row per model; its fitted range is split at the breakpoints τ1, τ2. Colour: growth rate per unit of "
         "relative depth λ·L (red: growing, blue: shrinking); numbers: the rate per block λ. One column per curve."],
        [f"**Earlier breakpoints untrained:** τ1/L {_med(U['tau'][:, 0])}, τ2/L {_med(U['tau'][:, 1])} in median, "
         f"against {_med(T['tau'][:, 0])} and {_med(T['tau'][:, 1])} trained.",
         f"**Norm column.** Untrained the rate falls from segment to segment in {_of(U['slowing'])} rows; trained the "
         f"last segment is the fastest of the three in "
         f"{_of(T['pct'][:, 2] > np.maximum(T['pct'][:, 0], T['pct'][:, 1]))}."])
    add("fit_velocity", "The size of the updates: mean ‖x_t − x_(t−1)‖² / d",
        ["Same layout as the norm fit, for the mean squared update per coordinate."],
        [f"**Untrained: nearly flat.** From block 2 to L−1 it changes by ×{_r(U['velocity'])} (median "
         f"×{_med(U['velocity'])}). In a pre-norm block the input of each sublayer is normalised, so with random "
         "weights the update has about the same size at every depth.",
         f"**Trained: growing** ×{_r(T['velocity'], '{:.0f}')} (median ×{_med(T['velocity'], '{:.0f}')})."])
    add("fit_direction", "Direction change per block: median ‖x̂_t − x̂_(t−1)‖",
        ["Same layout, for the change of direction of the unit vector x̂ = x/‖x‖ in one block."],
        [f"**Untrained: steadily smaller with depth,** ×{_r(U['direction'])} from block 2 to L−1: each update of "
         "fixed size turns a longer vector less.",
         f"**Trained:** ×{_r(T['direction'])}; it grows again in {_of(np.array(T['direction']) > 1)}."])
    add("fit_relstep", "Relative step per block: median ‖Δx‖ / ‖x‖",
        ["Same layout, for the size of the update relative to the vector it is added to."],
        [f"**Untrained: close to a power law,** with a slope of {_r(U['relstep_slope'])} against t on log-log axes "
         "(updates of fixed size on a norm with ‖x_t‖² ∝ t would give −0.5).",
         f"**Trained:** slopes {_r(T['relstep_slope'])}."])
    add("alignment", "Alignment of each update with the residual: median cos(x_(t−1), Δx_t)",
        ["One panel per family; band: 95% bootstrap interval. > 0: the update lengthens the residual; ≈ 0: "
         "orthogonal (random-walk-like); < 0: it shortens it."],
        [f"**Untrained: zero.** The median over depth is {_r(U['align'][:, 0], '{:+.3f}')} per architecture, and no "
         f"block goes beyond ±{U['align'][:, 1].max():.2f}.",
         f"**Trained: positive, larger at the end:** {_r(T['align'][:, 2])} in median over the last third. Training "
         "makes the blocks write along the residual, which is what makes the norm grow faster than a random walk."])
    add("universality", "Do all models follow one curve in relative depth?",
        ["One column per curve. Each model's curve (blocks 2 to L−1) is shifted and stretched to best match a shared "
         "curve G (thick line). Top: depth rescaled to t/L; bottom: aligned by absolute layer t.",
         "Panel titles: median held-out R² when G is rebuilt without each model and used to predict it."],
        [f"**Untrained curves collapse at least as well:** held-out R² {_u(U, 'U', 'norm'):.3f} for the norm "
         f"(trained {_u(T, 'U', 'norm'):.3f}), {_u(U, 'U', 'direction'):.3f} for the direction change "
         f"({_u(T, 'U', 'direction'):.3f}) and {_u(U, 'U', 'relstep'):.3f} for the relative step "
         f"({_u(T, 'U', 'relstep'):.3f}). All random walks have the same shape, so a shared curve is not by itself "
         "a sign of training.",
         f"**The alignment has nothing to share untrained** (held-out R² {_u(U, 'U', 'alignment'):.3f}, trained "
         f"{_u(T, 'U', 'alignment'):.3f}): it is noise around 0."])
    add("universality_scores", "Relative depth or absolute layer, model by model",
        ["One pair of dots per model: held-out R² when the models are aligned by absolute layer (grey) and by "
         "relative depth (blue), joined by a line; bars: medians. Above: the number of models predicted better in "
         "relative depth, and a two-sided sign test."],
        [f"**Norm.** Predicted better in relative depth for {_sign(T, 'U', 'norm', ' trained models')} and "
         f"{_sign(U, 'U', 'norm', ' untrained')}: at initialisation the two alignments do equally well.",
         f"**Alignment.** {_sign(T, 'U', 'alignment', ' trained')}; {_sign(U, 'U', 'alignment', ' untrained')}."])
    add("universality_alt", "Accumulated direction change and relative step",
        ["Columns 1 and 3: the per-layer direction change and relative step. The others accumulate them per token "
         "from block 2: total angle Σθ, Σ‖Δx‖/‖x‖, and the path length divided by the current norm. Same layout as "
         "the universality figure; 'beyond the simplest trend' is the share of what the simplest trend misses that "
         "the shared curve explains."],
        [f"**Untrained, every curve is almost exactly shared** (held-out R² "
         f"{_r([_u(U, 'UA', c) for c in ('angle_cum', 'relstep_cum', 'path_over_norm')], '{:.3f}')} for the "
         f"accumulated ones). Beyond the simplest trend: {_u(U, 'UA', 'angle_cum', ('relative', 'beyond_line')):.2f} for the "
         f"total angle untrained, {_u(T, 'UA', 'angle_cum', ('relative', 'beyond_line')):+.2f} trained."])
    add("universality_alt_scores", "Accumulated quantities: relative depth or absolute layer",
        ["Same layout as the scores above, for the five quantities of the previous figure."],
        ["**Untrained, the accumulated quantities follow the absolute layer.** Predicted better in relative depth "
         f"for the total angle in {_sign(U, 'UA', 'angle_cum')}, for Σ relative step in "
         f"{_sign(U, 'UA', 'relstep_cum')} and for path / norm in {_sign(U, 'UA', 'path_over_norm')}: what "
         "accumulates in a random walk depends on the number of blocks applied, not on the fraction of the network.",
         f"**Trained:** {_sign(T, 'UA', 'angle_cum')}, {_sign(T, 'UA', 'relstep_cum')} and "
         f"{_sign(T, 'UA', 'path_over_norm')}."])
    add("universality_readable", "The same curves in plain units",
        ["Nothing is fitted: the measured median over tokens in the units on the axis, on blocks 2 to L−1. Top: "
         "relative depth; bottom: absolute layer. Thin lines: models (colour = family); thick line and band: median "
         "and middle half of the models.",
         "Norm: share of the log-growth from block 2 to L−1 already done; squared speed: relative to the model's own "
         "geometric mean; angle: the median turn per block; direction of the update: cos(x, Δx)."],
        [f"**Half-way through the network** (t = L/2) the untrained norm has done {_r(np.array(U['half']) * 100, '{:.0f}')}% "
         f"of its log-growth; the trained one {_r(np.array(T['half']) * 100, '{:.0f}')}%.",
         f"**Angle per block.** Untrained it falls from {_med(U['angle'][:, 0], '{:.0f}')}° at block 2 to "
         f"{_med(U['angle'][:, 1], '{:.0f}')}° at block L−1 (medians); trained from "
         f"{_med(T['angle'][:, 0], '{:.0f}')}° to {_med(T['angle'][:, 1], '{:.0f}')}°."])
    add("universality_alt_readable", "Accumulated rotation and change in plain units",
        ["Same layout as the previous figure, for quantities accumulated from block 2. Shares divide a model's curve "
         "by its own value at block L−1."],
        [f"**The total turn is similar:** from block 2 to L−1 the median token turns by "
         f"{_r(U['angle_cum'], '{:.0f}')}° untrained and {_r(T['angle_cum'], '{:.0f}')}° trained (medians "
         f"{_med(U['angle_cum'], '{:.0f}')}° and {_med(T['angle_cum'], '{:.0f}')}°).",
         f"**Path length / final norm:** {_r(U['path_over_norm'])} untrained, {_r(T['path_over_norm'])} trained."])
    fam_n = {k: _fam(F, "norm") for k, F in (("t", T), ("u", U))}
    fam_v = {k: _fam(F, "velocity") for k, F in (("t", T), ("u", U))}
    add("family_fits_norm", "Within each family: one shared shape (norm)",
        ["One panel per family with at least two sizes. Dots: the median norm; lines: one three-phase shape shared "
         "by the family in relative depth, each size adding its level and amplitude; dashed lines: the breakpoints. "
         "Legend: held-out R² of each size predicted from the others."],
        [f"**Untrained:** held-out R² {_r(np.concatenate([r for *_, r in fam_n['u']]), '{:.3f}')} over sizes; "
         f"trained {_r(np.concatenate([r for *_, r in fam_n['t']]), '{:.3f}')}.",
         f"**Breakpoints at fixed fractions of depth** are the best description in {rel(U)} of {len(fam_n['u'])} "
         f"families untrained and {rel(T)} of {len(fam_n['t'])} trained."])
    add("family_fits_velocity", "Within each family: one shared shape (squared velocity)",
        ["Same layout, for the mean squared update."],
        [f"**Untrained there is little shape to share:** the curves are nearly flat (section 6), and R², which "
         "compares the error with a curve's own variation, is low: held-out R² "
         f"{_r([np.nanmedian(r) for *_, r in fam_v['u']])} per family (median over sizes), against "
         f"{_r([np.nanmedian(r) for *_, r in fam_v['t']])} trained."])
    add("family_variants", "Within each family: fixed fractions of depth or fixed layers?",
        ["Rows: families; columns: the four ways of placing the two breakpoints (each at a fixed fraction of the depth "
         "or at a fixed layer). Each cell: ΔAICc to the best way (0 = best) and the held-out R². Left: the norm; "
         "right: the squared velocity."],
        [f"**Norm, best way per family.** Untrained: {_ways(fam_n['u'])}. Trained: {_ways(fam_n['t'])}."])
    add("family_amplitude", "Within each family: total growth against depth",
        ["Amplitude c_m of each size (its total log-growth per unit of relative depth, in its family's shared shape) "
         "against the number of layers L, log-log. Title: the common within-family slope with its 95% interval: 0 = "
         "the same growth per unit of relative depth, 1 = the same growth per layer."],
        [f"**Slope** {_ci(T['AS'], 'slope')} trained, {_ci(U['AS'], 'slope')} untrained: in neither case does a "
         "deeper size grow in proportion to its number of layers."])
    add("parameter_scaling", "Which phase parameters are fixed in relative depth?",
        ["One dot per model: each three-phase parameter of the median norm against L (log-log). Black: least-squares "
         "slope with a bootstrap interval. Dotted: slope 0 (the same number of layers, or the same rate per layer, in "
         "every model); dashed: slope +1 for breakpoints, −1 for rates (the same in relative depth)."],
        [f"**Start of the end phase τ2:** slope {_ci(T['ps']['tau2'])} trained, consistent with a fixed fraction "
         f"of the depth (+1); {_ci(U['ps']['tau2'])} untrained.",
         f"**End-phase rate λ3 ∝ 1/L in both:** {_ci(T['ps']['lam3'])} trained, {_ci(U['ps']['lam3'])} untrained. "
         "For a random walk the growth rate at block t is about 1/(2t), so at a fixed fraction of the depth it "
         "scales like 1/L: this regularity of `stat/` does not need training.",
         f"**End of the start phase τ1:** {_ci(T['ps']['tau1'])} trained, {_ci(U['ps']['tau1'])} untrained."])
    add("depth_relation", "End-of-depth quantities against the depth L",
        ["One dot per model; per-family and all-model fits against L on log-log axes (slope with 95% interval in "
         "the legend): final RMS, amplification ‖x_L‖/‖x_0‖, total angle turned, path length / final norm, and two "
         "parameters of the end phase (τ2/L, λ3·L)."],
        [f"**Untrained: the √L of a random walk.** Over all models the total angle grows with slope "
         f"{_ci(U['dr']['total_angle_deg'])} and the path length / final norm with {_ci(U['dr']['path_over_final'])}. "
         "Both are 0.5 for a random walk: L steps of fixed size end at a distance ∝ √L, and the angles, ∝ 1/√t, "
         "add up to ∝ √L.",
         f"**Trained:** {_ci(T['dr']['total_angle_deg'])} and {_ci(T['dr']['path_over_final'])}."])
    return summary, secs, []


# ----------------------------------------------------------------------------
# contributions/
# ----------------------------------------------------------------------------

def _contrib_facts(C):
    f = {"rel0": [m["rel_both"][0] for m in C], "second": [m["cos_second"] for m in C],
         "first": [m["cos_first"] for m in C], "change": [m["cos_after"] - m["cos_before"] for m in C],
         "block": [m["cos_block"] / m["L"] for m in C], "tau2": [m["tau2_over_L"] for m in C]}
    f["slope"] = [np.polyfit(np.log(np.arange(1, m["L"])), np.log(m["rel_both"][1:]), 1)[0] for m in C]
    f["maxcos"] = max(np.abs(m[k][1:]).max() for m in C for k in ("cos_attn", "cos_mlp", "cos_both"))
    f["maxcos_t"] = [max(np.abs(m[k][1:]).max() for k in ("cos_attn", "cos_mlp", "cos_both")) for m in C]
    return f


def page_contributions(T, U):
    models = T
    T, U = _contrib_facts(T), _contrib_facts(U)
    summary = [
        f"1. **Untrained blocks write orthogonally to the residual.** No sublayer of any untrained network has a mean "
        f"cosine with the residual beyond ±{U['maxcos']:.2f} (blocks 1 to L−1); trained, the largest per model is "
        f"{_r(T['maxcos_t'])}, and the whole-layer cosine averages {_r(T['second'])} over the second half.",
        f"2. **The relative contribution falls like 1/√l untrained.** ‖a_l + m_l‖/‖h_l‖ against the block l has a "
        f"log-log slope of {_r(U['slope'])}, the −0.5 of a random walk; trained {_r(T['slope'])}.",
    ]
    secs = []
    add = lambda *a: secs.append(a)
    add("fig2_largest", "Figure 2 of Csordás et al. (2025), largest model of each family",
        ["Left (a): the norm of the attention (blue), MLP (orange) and whole-layer (green) outputs relative to the "
         "residual they are added to, mean over tokens; bars start from 0 and are not stacked. Right (b): the cosine "
         "between each output and that residual. Bars taller than the axis are clipped and labelled."],
        [f"**(b) is flat at 0 untrained** (|cos| ≤ {U['maxcos']:.2f} from block 1 on). Trained, the whole-layer "
         f"cosine is higher in the second half than in the first in {_of(np.array(T['second']) > np.array(T['first']))} "
         "models (section 3).",
         f"**(a) decays smoothly untrained,** like 1/√l (slopes {_r(U['slope'])}). The first block is large in both: "
         f"×{_r(U['rel0'], '{:.1f}')} the embedding untrained, ×{_r(T['rel0'], '{:.1f}')} trained."])
    add("relative_by_depth", "Relative contribution through depth, all models",
        ["One line per model, ‖a_l + m_l‖/‖h_l‖ (mean over tokens, log scale) against l/L; block 0 is left out. "
         "Diamond: τ2/L of the three-phase fit (trained: from `stat/`; untrained: the same fit on the untrained "
         "curve)."],
        [f"**Untrained: a steady decay,** with a log-log slope of {_r(U['slope'])} against the block l.",
         f"**Trained: flatter,** slopes {_r(T['slope'])}; the contribution grows with depth (positive slope) in "
         f"{_of(np.array(T['slope']) > 0)} models."])
    add("cosine_by_depth", "Cosine through depth, all models",
        ["One line per model, cos(a_l + m_l, h_l), mean over tokens, against l/L. Diamond: τ2/L as above."],
        [f"**Untrained: on the zero line**, mean over the second half {_r(U['second'], '{:+.3f}')}.",
         f"**Trained:** {_r(T['first'], '{:+.2f}')} over the first half and {_r(T['second'])} over the "
         f"second; higher in the second half in {_of(np.array(T['second']) > np.array(T['first']))} models."])
    add("phase_change", "Where the cosine changes, and where the late norm growth starts",
        ["One point per model. x: τ2/L of the three-phase fit of the median norm; y: where a two-segment fit of the "
         "whole-layer cosine puts its change. Dashed: y = x; grey band: within 0.1."],
        [f"**Untrained the points carry no information.** The cosine has no level to change: the two segments differ "
         f"by {_r(U['change'], '{:+.3f}')}, so the change point lands anywhere ({_r(U['block'])} of the depth); and "
         "τ2 is the breakpoint of a fit to a smoothly bending curve ([`stat/` pairs](../stat/README.md), section 1).",
         f"**Trained** the two segments differ by {_r(T['change'], '{:+.2f}')}, with the change at "
         f"{_r(T['block'])} of the depth."])
    per_model = ["## Every model", "",
                 "Figure 2 of the paper for each architecture, trained and untrained (same layout as section 1; the "
                 "two figures of a pair do not share their axes).", "",
                 "| Model | Trained | Untrained |", "|---|---|---|"]
    for m in models:
        slug = m["model_id"].split("/")[-1]
        per_model.append(f"| {m['family']} {m['size']} | [png](figures/trained/models/fig2_{slug}.png) | "
                         f"[png](figures/untrained/models/fig2_{slug}.png) |")
    return summary, secs, per_model + [""]


# ----------------------------------------------------------------------------
# spread/
# ----------------------------------------------------------------------------

def _mid(m, key):
    return float(np.median(m[key][1:m["L"]]))


def _spread_facts(S):
    f = {k: [_mid(m, k) for m in S] for k in ("var_log", "p90_p10")}
    f["dev"] = [100 * (np.exp(np.sqrt(v)) - 1) for v in f["var_log"]]
    f["out"] = [float(m["var_log"][m["L"]]) for m in S]
    f["tail"] = [m["max_over_median"][1:m["L"]].max() for m in S]
    f["conc"] = [_mid(m, "rel_var") * 2 * m["width"] for m in S]
    f["conc_bulk"] = [_mid(m, "rel_var_bulk") * 2 * m["width"] for m in S]
    for k in ("token", "position", "text"):
        f[k] = [100 * float(np.nanmedian(m[f"src_{k}"][1:m["L"]])) for m in S]
    for k in ("update", "angle", "relstep"):
        f[k] = [float(np.median(m[f"var_log_{k}"][1:])) for m in S]
    return f


def page_spread(T, U):
    T, U = _spread_facts(T), _spread_facts(U)
    summary = [
        f"1. **Untrained tokens have almost the same norm.** In the middle layers a typical token is "
        f"±{_r(U['dev'], '{:.1f}')}% from the typical norm untrained, ±{_r(T['dev'], '{:.1f}')}% trained; Var/E² is "
        f"{_r(U['conc'], '{:.1f}')} times its value for random Gaussian vectors untrained, {_r(T['conc'], '{:.0f}')} "
        "times trained.",
        f"2. **What sets a token's norm changes with training.** Untrained, the token's identity explains "
        f"{_r(U['token'], '{:.0f}')}% of the variance of log‖x‖ and its position in the text "
        f"{_r(U['position'], '{:.0f}')}%. Trained, the identity explains {_r(T['token'], '{:.0f}')}% and the position "
        f"{_r(T['position'], '{:.0f}')}%.",
    ]
    secs = []
    add = lambda *a: secs.append(a)
    add("norm_variance_by_depth", "The variance of the norms",
        ["One panel per family. The variance of log‖x‖ over all tokens (position 0 excluded) at every block input, "
         "log scale; band: 95% bootstrap interval. Right axis: the same as a typical deviation from the typical norm."],
        [f"**About ten times smaller untrained.** Median over the middle layers: {_r(U['var_log'], '{:.4f}')} "
         f"untrained (±{_r(U['dev'], '{:.1f}')}%), {_r(T['var_log'], '{:.4f}')} trained "
         f"(±{_r(T['dev'], '{:.1f}')}%).",
         f"**At the output** (input of the final normalisation) the variance is above its middle-layer median in "
         f"{_of(np.array(U['out']) > np.array(U['var_log']))} architectures untrained and "
         f"{_of(np.array(T['out']) > np.array(T['var_log']))} trained."])
    add("norm_bulk_and_tail", "The bulk and the tail",
        ["A: the ratio of the 90th to the 10th percentile of the token norms (1 = all equal). B: the largest norm "
         "divided by the median, log scale; dotted: 10×. One line per model, colour = family."],
        [f"**Bulk:** a 90th/10th ratio of {_r(U['p90_p10'], '{:.2f}')} untrained against {_r(T['p90_p10'])} "
         "trained (medians over the middle layers).",
         f"**Tail:** the largest token is {_r(U['tail'])} times the median untrained (position 0 excluded, largest "
         f"over the middle layers), {_r(T['tail'], '{:.1f}')} times trained."])
    add("variance_other_quantities", "The variance of the updates",
        ["For every block, the variance across tokens of the log of A: the update size ‖Δx‖; B: the angle turned; "
         "C: the relative step ‖Δx‖/‖x‖. Log scale, one line per model."],
        [f"**Every block treats the tokens much more alike untrained:** the variance of log‖Δx‖ is "
         f"{_r(U['update'], '{:.4f}')} untrained and {_r(T['update'], '{:.3f}')} trained (medians over blocks); for "
         f"the angle {_r(U['angle'], '{:.4f}')} and {_r(T['angle'], '{:.3f}')}."])
    add("variance_sources", "What makes a token's norm larger or smaller?",
        ["The share of the variance of log‖x‖ explained by grouping the tokens A: by token id, B: by position in the "
         "text, C: by text. The three groupings overlap, so the shares do not add up."],
        [f"**Token identity:** {_r(U['token'], '{:.0f}')}% untrained, {_r(T['token'], '{:.0f}')}% trained (medians "
         "over the middle layers).",
         f"**Position:** {_r(U['position'], '{:.0f}')}% untrained, {_r(T['position'], '{:.0f}')}% trained. "
         f"**Text:** {_r(U['text'], '{:.0f}')}% and {_r(T['text'], '{:.0f}')}%. With random weights the small "
         "differences between tokens come mostly from where they sit and which text they are in; training makes "
         "the token itself the main source."])
    add("norm_concentration_by_depth", "Concentration: the variance relative to the size",
        ["One panel per family: Var/E² of ‖x‖ across tokens at every depth (log scale; dashed: without the huge "
         "tokens). Right axis: the same as standard deviation / mean. For random vectors with d independent Gaussian "
         "coordinates, Var/E² ≈ 1/(2d)."],
        [f"**Close to random vectors untrained:** {_r(U['conc'], '{:.1f}')} × 1/(2d) over the middle layers, "
         f"against {_r(T['conc'], '{:.0f}')} × 1/(2d) trained."])
    return summary, secs, []


# ----------------------------------------------------------------------------
# huge/
# ----------------------------------------------------------------------------

def page_huge(T, U):
    cnt = {k: np.array([[int((m["cls"] == c).sum()) for c in (1, 2, 3, 4)] for m in M]) for k, M in (("t", T), ("u", U))}
    first = {k: [float(np.median(m["peak"][m["pos"] == 0])) for m in M] for k, M in (("t", T), ("u", U))}
    other = {k: [float(m["peak"][m["pos"] > 0].max()) for m in M] for k, M in (("t", T), ("u", U))}
    early = [(float(np.nanmax(m["profile"]["first"])), float(m["site_depth"][int(np.nanargmax(m["profile"]["first"]))]))
             for m in U]
    has = cnt["t"].sum(1) > 0
    summary = [
        f"1. **No huge token without training.** No token of the untrained networks exceeds 10× the median norm at "
        f"any middle layer; trained, {_of(has)} architectures have huge tokens ({_r(cnt['t'].sum(1)[has], '{:.0f}')} "
        "in the 64 texts).",
        f"2. **The first token is only slightly larger untrained:** its largest ratio to the median norm over the "
        f"middle layers is {_r(first['u'])} (median over texts), against {_r(first['t'], '{:.0f}')} trained.",
    ]
    secs = []
    add = lambda *a: secs.append(a)
    add("huge_census", "Census: which tokens are huge",
        ["One row per model; every point is a token of the 64 WikiText texts. x: the largest ratio of its norm to "
         "the median norm of the other tokens over the middle layers (log scale). Huge: above 10×; persistent: above "
         "it at ≥ 50% of the middle layers. Right: the number of huge tokens of each kind."],
        [f"**Untrained: every row reads 'none'.** The largest ratio of any token is {_r(other['u'])} (later tokens) "
         f"and {_r(first['u'])} (first token, median over texts).",
         f"**Trained:** a persistent huge first token in all 64 texts for {_of(cnt['t'][:, 0] == 64)} "
         f"architectures, and transient later huge tokens in {_of(cnt['t'][:, 3] > 0)}."])
    add("huge_depth", "Through depth",
        ["One panel per family: the norm of the persistent huge token divided by the median norm of the other "
         "tokens, at every sublayer input (median over the 64 texts, log scale). For models without one, the first "
         "token. Dashed: 10×."],
        [f"**Untrained: at most a short bump at the start.** The first token's peak is {_r([e[0] for e in early], '{:.1f}')} "
         f"times the median, at relative depth {_r([e[1] for e in early])}; over the middle layers it stays below "
         f"{max(first['u']):.1f}× (median over texts).",
         "**Trained:** a persistent huge token is, by definition, above 10× for at least half of the middle layers."])
    add("huge_absolute", "Absolute norms",
        ["Solid: the norm of the persistent huge token; dashed: the median norm of the tokens at positions ≥ 1; same "
         "colour = same model; every sublayer input, log scale."],
        ["**Untrained only the dashed lines remain** (panel titles: no huge token).",
         f"**Trained,** in the {_of(cnt['t'][:, 0] + cnt['t'][:, 1] > 0)} architectures with a persistent huge "
         "token, the solid line sits far above the dashed one over the middle layers."])
    notes = ["The other figures of `huge/` (which sublayer makes the huge tokens, which tokens become huge, whether "
             "their size is the same in every text, other kinds of text) describe the huge tokens themselves, so they "
             "have no untrained counterpart.", ""]
    return summary, secs, notes


# ----------------------------------------------------------------------------
# prompts/
# ----------------------------------------------------------------------------

def page_prompts(T, U):
    def facts(M):
        f = {"sd": [100 * _mid(m, "sd_between") for m in M], "null": [100 * _mid(m, "sd_null") for m in M],
             "effect": [_mid(m, "effect") for m in M],
             "sig": [100 * float((m["p_effect"][1:m["L"]] <= 0.05).mean()) for m in M],
             "within": [float(np.median(np.median(m["conc_bulk"]["within"], axis=1)[1:m["L"]])) * 2 * m["width"]
                        for m in M],
             "between": [_mid({**m, "b": m["conc_bulk"]["between"]}, "b") * 2 * m["width"] for m in M],
             "lam3_sd": [float(np.std(100 * (np.exp(m["fit"]["lam3"]) - 1), ddof=1)) for m in M],
             "lam3_null": [float(np.std(100 * (np.exp(m["fit_null"]["lam3"]) - 1), ddof=1)) for m in M],
             "beyond": np.array([float((m["p_effect"][1:m["L"]] <= 0.05).mean()) >= 0.5 for m in M]),
             "linear": np.array([m["family"] == "Qwen3.5" for m in M])}
        return f

    T, U = facts(T), facts(U)
    soft, lin = ~U["linear"], U["linear"]
    sel = lambda v, mask: [x for x, k in zip(v, mask) if k]
    summary = [
        f"1. **A prompt effect exists without training,** except in Qwen3.5. In the {int(soft.sum())} architectures "
        f"with softmax attention the per-prompt norm curves differ by {_r(sel(U['effect'], soft), '{:.1f}')} times "
        f"the shuffled-prompt level untrained, against {_r(T['effect'], '{:.1f}')} trained. In Qwen3.5, whose "
        f"blocks mostly use linear attention, the untrained effect is {_r(sel(U['effect'], lin), '{:.1f}')} "
        f"(significant at {_r(sel(U['sig'], lin), '{:.0f}')}% of the middle layers).",
        f"2. **The differences themselves are smaller untrained:** a typical prompt is "
        f"{_r(U['sd'], '{:.1f}')}% from the median prompt (shuffled {_r(U['null'], '{:.1f}')}%), against "
        f"{_r(T['sd'], '{:.1f}')}% trained (shuffled {_r(T['null'], '{:.1f}')}%).",
    ]
    secs = []
    add = lambda *a: secs.append(a)
    add("prompt_curves", "The curves, prompt by prompt",
        ["The largest model of each family. Each thin line is one of the 64 texts: the median norm of its tokens "
         "(position 0 excluded) at every block input, log scale. Black: the median over the texts."],
        ["**In both, the thin lines overlap at this scale:** the prompts differ by a few percent (next figure), too "
         "little to see on a log axis. Untrained the curve bends down like a random walk; trained it has the fast end "
         "of `stat/`."])
    add("prompt_deviation", "Zooming in on the differences",
        ["Thin lines: each prompt's median norm divided by the median over prompts at the same depth, in %. Thick "
         "blue: 5th and 95th percentiles of the 64 prompts. Grey band (dashed edges): the same range when the tokens "
         "are shuffled between prompts, keeping their positions: how much prompts differ by chance."],
        [f"**Typical difference** (standard deviation of the log, median over the middle layers): "
         f"{_r(U['sd'], '{:.1f}')}% untrained, {_r(T['sd'], '{:.1f}')}% trained; by chance "
         f"{_r(U['null'], '{:.1f}')}% and {_r(T['null'], '{:.1f}')}%.",
         f"**Real prompts differ beyond chance** (significant at half of the middle layers or more) in "
         f"{_of(U['beyond'])} architectures untrained and {_of(T['beyond'])} trained."])
    add("prompt_effect_by_depth", "The prompt effect, depth by depth",
        ["One line per model: the variance of the prompts' log median norm divided by its mean over 200 shuffles. 1 "
         "(dotted) = prompts differ only by chance. Open circles: not significant (permutation p > 0.05). Log scale."],
        [f"**Untrained, softmax attention:** {_r(sel(U['effect'], soft), '{:.1f}')} (median over the middle "
         f"layers), significant at {_r(sel(U['sig'], soft), '{:.0f}')}% of them; above the trained value in "
         f"{_of(np.array(sel(U['effect'], soft)) > np.array(sel(T['effect'], soft)))} architectures.",
         f"**Untrained Qwen3.5:** {_r(sel(U['effect'], lin), '{:.1f}')}, at chance.",
         f"**Trained:** {_r(T['effect'], '{:.1f}')}, significant at {_r(T['sig'], '{:.0f}')}% of the middle layers.",
         "**Why untrained prompts differ is not tested here.** One possibility: with random weights attention "
         "spreads its weight almost evenly over the context, so every token of a text receives a component shared "
         "by the whole text; Qwen3.5's linear-attention blocks would not."])
    add("prompt_concentration", "Concentration inside and between prompts",
        ["Largest model of each family. Var/E² of the norms inside a prompt (green, median over the 64 prompts), "
         "between the prompts' mean norms (blue), between shuffled prompts (dotted) and for random Gaussian vectors "
         "of the same width, 1/(2d) (dash-dot). Log scale; dashed: without the huge tokens."],
        [f"**Inside a prompt** (without huge tokens): {_r(U['within'], '{:.1f}')} × 1/(2d) untrained, "
         f"{_r(T['within'], '{:.0f}')} × 1/(2d) trained (medians over the middle layers).",
         f"**Between prompts:** {_r(U['between'], '{:.2f}')} × 1/(2d) untrained, {_r(T['between'], '{:.2f}')} × "
         "1/(2d) trained."])
    add("prompt_fit_parameters", "The three phases, prompt by prompt",
        ["The three-phase fit of `stat/` on each prompt's median-norm curve (blue dots), on all prompts pooled "
         "(black tick) and on shuffled pseudo-prompts (grey bar: their 5–95% range). A: middle-phase growth; B: "
         "late-phase growth (% per block); C: start of the late phase τ2/L."],
        [f"**Late-phase growth across prompts:** standard deviation {_r(U['lam3_sd'], '{:.2f}')} points untrained "
         f"(shuffled {_r(U['lam3_null'], '{:.2f}')}), {_r(T['lam3_sd'], '{:.2f}')} trained (shuffled "
         f"{_r(T['lam3_null'], '{:.2f}')}).",
         "**Untrained the phases are those of a smoothly slowing curve** ([`stat/` pairs](../stat/README.md), "
         "section 1), so these parameters describe the fit more than a mechanism."])
    add("prompt_summary", "Summary per model",
        ["One row per model; every value is the median over the middle layers. A: how much the norm curves differ "
         "(real and shuffled); B: the prompt effect for three summaries of a prompt's norm; C: whether the "
         "concentration inside a prompt depends on the prompt; D: the concentration levels and 1/(2d)."],
        [f"**A:** the typical difference between prompts is above its shuffled level in "
         f"{_of(np.array(U['sd']) > np.array(U['null']))} rows untrained and "
         f"{_of(np.array(T['sd']) > np.array(T['null']))} trained.",
         f"**D:** the concentration inside a prompt is {_r(U['within'], '{:.1f}')} × 1/(2d) untrained and "
         f"{_r(T['within'], '{:.0f}')} × 1/(2d) trained (section 4)."])
    return summary, secs, []


PAGES = {"stat": page_stat, "contributions": page_contributions, "spread": page_spread, "huge": page_huge,
         "prompts": page_prompts}


def report(page, trained, untrained, out: Path, left_out: list[str]):
    summary, secs, extra = PAGES[page](trained, untrained)
    n = len(trained["models"]) if page == "stat" else len(trained)
    notes = extra if page == "huge" else []
    lines = _header(page, n, left_out, notes)
    lines += ["> ### What changes without training", ">"] + [f"> {s}" for s in summary] + [""]
    for i, sec in enumerate(secs, 1):
        lines += _section(i, *sec)
    if page != "huge":
        lines += extra
    lines += ["## Reproduction", "",
              "`prenorm-untrained-pages` (all five pages; `--pages` for some). It reads the per-token arrays of the "
              "trained runs and of `configs/untrained.yaml`, reruns each page's analysis on both and draws each figure "
              "twice with that page's own code.", ""]
    out.mkdir(parents=True, exist_ok=True)
    (out / "README.md").write_text("\n".join(lines))
