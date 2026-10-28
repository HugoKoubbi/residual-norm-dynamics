"""Figures and page for ``prenorm-growth`` (``growth/``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .collapse_report import _P, _fam_color, _legend, _save
from .spread_report import _rng

KIND_LABEL = {"untrained": "untrained (random weights)", "tied": "constant parameters (one block L times)",
              "trained": "trained checkpoints"}


def _label(m):
    return f"{m['family']} {m['size']}"


def _r(vals, fmt="{:.2f}"):
    return _rng([float(v) for v in vals], fmt)


def _hinge(t, ph):
    return (ph["a"] + ph["lam1"] * t + (ph["lam2"] - ph["lam1"]) * np.maximum(0, t - ph["tau1"])
            + (ph["lam3"] - ph["lam2"]) * np.maximum(0, t - ph["tau2"]))


def tied_nets(res, which="tied"):
    """(model, name, summary) for every network with constant parameters: which = "tied" (a trained block),
    "random" (an untrained block) or "original" (the unchanged checkpoint, measured the same way)."""
    out = []
    for m in res["tied"]:
        for name, s in m["nets"].items():
            kind = "random" if name.startswith("random") else "original" if name == "original" else "tied"
            if kind == which:
                out.append((m, name, s))
    return out


def three_kinds(res):
    """(checkpoint, untrained summary, {k: constant-parameter summary}, trained summary) for every checkpoint
    measured all three ways."""
    U = {m["model_id"]: m for m in res["untrained"]}
    return [(m, U[m["model_id"]], {k: m["nets"][f"tied_{k}"] for k in m["blocks"]}, m["nets"]["original"])
            for m in res["tied"] if m["model_id"] in U]


def shape(s):
    """Blocks 2..L−1 and the median norm rescaled to 0 at block 2 and 1 at block L−1."""
    L, R = s["L"], s["R"]
    t = np.arange(2, L)
    return t, (R[t] - R[2]) / (R[L - 1] - R[2])


def half_share(s):
    """Share of the growth from block 2 to L−1 done half-way, at t = (L+1)/2 (0.5 for linear growth)."""
    t, y = shape(s)
    return float(np.interp((s["L"] + 1) / 2, t, y))


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def fig_kinds(res, out):
    P = _P()
    from matplotlib.lines import Line2D

    items = three_kinds(res)
    n = len(items)
    fig, axes = P.plt.subplots(2, n, figsize=(6.4 * n, 9.6), squeeze=False)
    fig.subplots_adjust(hspace=0.32, wspace=0.22, top=0.92)
    fig.suptitle("The norm along depth: at initialisation, with constant parameters, and after training", fontsize=12.5,
                 fontweight="bold", y=0.99)
    cu, ct, cr = P.INK_2, P.SERIES[0], P.SERIES[1]
    for j, (m, u, tied, tr) in enumerate(items):
        L, mid = m["L"], m["blocks"][1]
        top, bot = axes[0, j], axes[1, j]
        t = np.arange(L + 1)
        for s, col, lw, alpha in ([(u, cu, 2.0, 1.0)] + [(v, ct, 2.0 if k == mid else 1.0, 1.0 if k == mid else 0.45)
                                                          for k, v in tied.items()] + [(tr, cr, 2.2, 1.0)]):
            top.plot(t, s["R"], color=col, lw=lw, alpha=alpha)
            bot.plot(t, s["R"], color=col, lw=lw, alpha=alpha)
        top.set_title(f"{_label(m)} (L = {L})", fontsize=10.5)
        top.set_ylabel("median ‖x_t‖")
        top.set_ylim(bottom=0)
        bot.set_yscale("log")
        bot.set_ylabel("median ‖x_t‖ (log scale)")
        for ax in (top, bot):
            ax.set_xlabel("t (blocks applied; 0 = embedding, L = input of the final norm)")
            ax.set_xlim(0, L)
        handles = [Line2D([], [], color=cu, lw=2, label="initialisation (random weights)"),
                   Line2D([], [], color=ct, lw=2, label=f"constant parameters: block {mid} × {L}"),
                   Line2D([], [], color=ct, lw=1, alpha=0.45,
                          label=f"blocks {m['blocks'][0]} and {m['blocks'][2]} × {L}"),
                   Line2D([], [], color=cr, lw=2.2, label="trained network")]
        _legend(top, handles=handles, fontsize=7.5, loc="upper left")
    _save(P, fig, out, "kinds",
          "One column per checkpoint measured all three ways. Grey: the architecture with random weights (Transformers' "
          "initialisation, seed 0). Blue: the trained checkpoint with every block replaced by its block L/2 (thin: L/4 "
          "and 3L/4), so the same parameters act at every depth. Orange: the trained checkpoint. Median norm over the "
          "tokens of the 64 WikiText texts (position 0 excluded), at every block input from the embedding (t = 0) to "
          "the input of the final normalisation (t = L), in the model's own units. Top: linear axes (a random walk bends "
          "down, a constant amplitude is a straight line, exponential growth bends up); bottom: the same on a log "
          "scale.")


def fig_walk(res, out):
    P = _P()
    U = res["untrained"]
    ex = max(U, key=lambda m: m["L"])
    fig, axes = P.plt.subplots(1, 3, figsize=(17, 5.2))
    fig.subplots_adjust(wspace=0.28, top=0.83)
    fig.suptitle("Untrained networks: one random walk, which a three-phase fit cuts into three chords", fontsize=12.5,
                 fontweight="bold", y=0.99)
    ax = axes[0]
    L, R = ex["L"], ex["R"]
    t = np.arange(L + 1)
    sel = (t >= 2) & (t <= L - 1)
    ax.plot(t[sel], R[sel], "o", ms=4, color=P.INK, label="median norm (measured)", zorder=3)
    tf = np.linspace(2, L - 1, 300)
    ax.plot(tf, np.exp(_hinge(tf, ex["phases"])), color=P.SERIES[1], lw=2, label="three-phase fit of stat/")
    w = ex["walk"]
    ax.plot(tf, np.sqrt(w["alpha"] + w["beta"] * tf), color=P.SERIES[0], lw=1.6, ls="--",
            label="random walk, ‖x_t‖² = α + βt")
    for tau in (ex["phases"]["tau1"], ex["phases"]["tau2"]):
        ax.axvline(tau, color=P.SERIES[1], lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("t (blocks applied)")
    ax.set_ylabel("median ‖x_t‖ (log scale)")
    ax.set_title(f"(a) {_label(ex)} untrained (L = {L})", fontsize=10)
    _legend(ax, fontsize=8, loc="lower right")

    ax = axes[1]
    marks = ["o", "s", "^"]
    allv = []
    for i, name in enumerate(("start", "middle", "end")):
        x = [100 * (np.exp(m["phase_walk"][i]) - 1) for m in U]
        y = [100 * (np.exp(m["phase_fit"][i]) - 1) for m in U]
        allv += x + y
        ax.scatter(x, y, marker=marks[i], s=34, color=P.SERIES[i], edgecolor="white", lw=0.5, label=f"{name} phase",
                   zorder=3)
    lim = (0, max(allv) * 1.08)
    ax.plot(lim, lim, color=P.INK_2, lw=0.8, ls="--")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("growth per layer of the random walk over the same layers (%)")
    ax.set_ylabel("growth per layer of the fitted phase (%)")
    ax.set_title("(b) The three fitted rates are the random walk's", fontsize=10)
    _legend(ax, fontsize=8, loc="upper left")

    ax = axes[2]
    fc = _fam_color(P)
    for m in U:
        L, R = m["L"], m["R"]
        t = np.arange(2, L)
        y = (R[t] ** 2 - R[2] ** 2) / (R[L - 1] ** 2 - R[2] ** 2)
        ax.plot((t - 2) / (L - 3), y, color=fc[m["family"]], lw=1.2, alpha=0.85)
    ax.plot([0, 1], [0, 1], color=P.INK, lw=1, ls=":")
    ax.set_xlabel("(t − 2) / (L − 3)")
    ax.set_ylabel("‖x_t‖², rescaled between blocks 2 and L−1")
    ax.set_title("(c) ‖x_t‖² is a straight line in t", fontsize=10)
    from matplotlib.lines import Line2D

    present = [f for f in fc if any(m["family"] == f for m in U)]
    _legend(ax, handles=[Line2D([], [], color=fc[f], lw=2, label=f) for f in present], fontsize=8, loc="upper left")
    _save(P, fig, out, "walk",
          "Untrained networks (random weights). (a) Dots: the median norm at every block input (log scale, blocks 2 "
          "to L−1, position 0 excluded); orange: the three-phase fit of stat/ (dotted: its breakpoints); blue dashed: "
          "the random walk fitted to the same points. (b) For every network and phase: the fitted growth rate per "
          "layer against the rate of the random walk over the same layers, (log r(τ_b) − log r(τ_a)) / (τ_b − τ_a). "
          "Dashed: y = x. (c) ‖x_t‖² rescaled to [0, 1] between blocks 2 and L−1, against the rescaled block; a random "
          "walk is the dotted diagonal.")


def fig_tied(res, out):
    P = _P()
    ms = res["tied"]
    n = len(ms)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = P.plt.subplots(rows, cols, figsize=(5.4 * cols, 4.3 * rows + 0.8), squeeze=False)
    fig.subplots_adjust(hspace=0.42, wspace=0.22, top=1 - 0.9 / (4.3 * rows + 0.8))
    fig.suptitle("Constant parameters: one block applied L times makes the norm grow linearly", fontsize=12.5,
                 fontweight="bold", y=0.985)
    for ax, m in zip(axes.flat, ms):
        L = m["L"]
        t = np.arange(L + 1)
        for j, k in enumerate(m["blocks"]):
            s = m["nets"][f"tied_{k}"]
            ax.plot(t[1:], s["R"][1:] / s["R"][2], color=P.SERIES[j], lw=1.8, label=f"block {k} × {L}")
        rk = [k for k in m["nets"] if k.startswith("random")][0]
        s = m["nets"][rk]
        ax.plot(t[1:], s["R"][1:] / s["R"][2], color=P.INK_2, lw=1.4, ls="--",
                label=f"untrained block {rk.split('_')[-1]} × {L}")
        s = m["nets"]["original"]
        ax.plot(t[1:], s["R"][1:] / s["R"][2], color=P.INK, lw=2.2, label="the trained network itself")
        ax.set_title(f"{_label(m)} (L = {L})", fontsize=10)
        ax.set_xlabel("t (blocks applied)")
        ax.set_ylabel("median ‖x_t‖ / median ‖x_2‖")
        ax.set_xlim(0, L)
        _legend(ax, fontsize=7, loc="upper left")
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    _save(P, fig, out, "tied",
          "Each panel: one trained checkpoint. Coloured: the same network with every block replaced by its block k "
          "(k = L/4, L/2, 3L/4), so that the parameters are the same at every depth; grey dashed: the untrained "
          "network's middle block applied L times; black: the unchanged checkpoint. Median norm over the tokens of the "
          "64 WikiText texts (position 0 excluded), divided by its value at block 2. Linear axes: linear growth is a "
          "straight line.")


def fig_tied_summary(res, out):
    P = _P()
    groups = [("trained block\n× L", tied_nets(res, "tied"), P.SERIES[0]),
              ("untrained block\n× L", tied_nets(res, "random"), P.INK_2),
              ("trained\nnetwork", tied_nets(res, "original"), P.INK)]
    specs = [("late_cv", "(a) Spread of the increments ‖x_(t+1)‖ − ‖x_t‖\nover the last third (std / mean)", True),
             ("late_cos", "(b) Alignment of the update with the token\ncos(x_t, Δx_t), last third (median)", False),
             ("clus", "(c) Do the tokens share one direction?\ncos with their text's mean direction at block L−1",
              False)]
    fig, axes = P.plt.subplots(1, 3, figsize=(15, 4.6))
    fig.subplots_adjust(wspace=0.32, top=0.78)
    fig.suptitle("Constant parameters: constant increments along the token, as in x_(t+1) = x_t (1 + λ/‖x_t‖)",
                 fontsize=12, fontweight="bold", y=0.99)
    rng = np.random.default_rng(0)
    for ax, (key, title, log) in zip(axes, specs):
        for i, (name, items, col) in enumerate(groups):
            vals = [s[key][m["L"] - 1] if key == "clus" else s[key] for m, _, s in items]
            ax.scatter(np.full(len(vals), i) + rng.uniform(-0.12, 0.12, len(vals)), vals, s=26, color=col,
                       edgecolor="white", lw=0.5, zorder=3)
            ax.plot([i - 0.25, i + 0.25], [np.median(vals)] * 2, color=col, lw=2.5)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[0] for g in groups], fontsize=8.5)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        if log:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="x", visible=False)
    _save(P, fig, out, "tied_summary",
          "One dot per network; bars: medians. Blue: a trained block applied L times (three blocks per checkpoint); "
          "grey: an untrained block applied L times; black: the unchanged trained checkpoint, measured the same way. "
          "The last third is blocks 2L/3 to L−1. (a) 0 = every step adds the same length, as in the constant-amplitude "
          "model. (b) 1 = the update points along the token. (c) median over tokens of the cosine between a token and "
          "the mean direction of its text's tokens.")


def fig_exponent(res, out):
    P = _P()
    groups = [("untrained", [(m, m) for m in res["untrained"]], P.INK_2),
              ("tied", [(m, s) for m, _, s in tied_nets(res, "tied")], P.SERIES[0]),
              ("trained", [(m, m) for m in res["trained"]], P.SERIES[1])]
    fig, axes = P.plt.subplots(1, 4, figsize=(19, 4.9), gridspec_kw={"width_ratios": [1, 1, 1, 0.8]})
    fig.subplots_adjust(wspace=0.3, top=0.8)
    fig.suptitle("How the growth per layer scales with the norm: Δ‖x‖ ∝ ‖x‖^γ  (γ = −1 random walk, 0 constant "
                 "amplitude, 1 exponential)", fontsize=12, fontweight="bold", y=0.99)
    for ax, (kind, items, col) in zip(axes[:3], groups):
        for m, s in items:
            L, R, DR = s["L"], s["R"], s["DR"]
            st = np.arange(2, L - 1)
            ok = DR[st] > 0
            ax.plot(R[st][ok] / R[2], DR[st][ok] / R[2], color=col, lw=1, alpha=0.7)
        x0 = np.array([1.0, 30.0])
        for g, ls in ((-1, ":"), (0, "--"), (1, "-.")):
            ax.plot(x0, 0.3 * x0 ** g, color=P.INK, lw=0.9, ls=ls, label=f"slope {g:+d}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("‖x_t‖ / ‖x_2‖ (median)")
        ax.set_ylabel("(‖x_(t+1)‖ − ‖x_t‖) / ‖x_2‖ (median)")
        ax.set_title(KIND_LABEL[kind], fontsize=10)
        _legend(ax, fontsize=7.5, loc="lower right")
    ax = axes[3]
    rng = np.random.default_rng(0)
    for i, (kind, items, col) in enumerate(groups):
        g = [s["laws"]["free"]["gamma"] for _, s in items]
        ax.scatter(np.full(len(g), i) + rng.uniform(-0.12, 0.12, len(g)), g, s=26, color=col, edgecolor="white",
                   lw=0.5, zorder=3)
    for g, ls in ((-1, ":"), (0, "--"), (1, "-.")):
        ax.axhline(g, color=P.INK, lw=0.9, ls=ls)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["untrained", "constant\nparameters", "trained"], fontsize=8.5)
    ax.set_ylabel("γ of the best law dr/dt = c r^γ")
    ax.set_title("Fitted γ, one dot per network", fontsize=10)
    ax.grid(axis="x", visible=False)
    _save(P, fig, out, "exponent",
          "Left three panels: one line per network; each point is one step t → t+1 inside blocks 2 to L−1: the "
          "increase of the median norm against the median norm, both divided by the norm at block 2 (log-log). A law "
          "dr/dt = c r^γ is a straight line of slope γ: −1 for a random walk (r² = α + βt), 0 for a constant amplitude "
          "(r_{t+1} = r_t + λ), +1 for exponential growth. Right: γ of the best law of that family fitted to the "
          "median norm (blocks 2 to L−1, least squares on log r, grid step 0.05). Constant parameters: a trained block "
          "applied L times.")


def fig_relative(res, out):
    P = _P()
    groups = [("untrained", [s for s in res["untrained"]], P.INK_2),
              ("tied", [s for _, _, s in tied_nets(res, "tied")], P.SERIES[0]),
              ("trained", [s for s in res["trained"]], P.SERIES[1])]
    fig, axes = P.plt.subplots(1, 3, figsize=(16, 4.9), sharey=True)
    fig.subplots_adjust(wspace=0.12, top=0.8)
    fig.suptitle("Growth per layer, ‖x_(t+1)‖/‖x_t‖ − 1: the λ/‖x‖ of the constant-amplitude model", fontsize=12.5,
                 fontweight="bold", y=0.99)
    for ax, (kind, items, col) in zip(axes, groups):
        for s in items:
            L = s["L"]
            rel = s["DR"] / s["R"][:-1]
            t = np.arange(L)
            ok = rel > 0
            ax.plot(t[ok] + 1, rel[ok], color=col, lw=1, alpha=0.7)
        tt = np.array([2, 48])
        ax.plot(tt, 2.0 / tt, color=P.INK, lw=0.9, ls="--", label="∝ 1/t (λ constant, or random walk)")
        ax.axhline(1, color=P.INK, lw=0.9, ls=":", label="λ = ‖x‖")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("t + 1 (block whose output is measured)")
        ax.set_title(KIND_LABEL[kind], fontsize=10)
        _legend(ax, fontsize=7.5, loc="lower left")
    axes[0].set_ylabel("‖x_(t+1)‖ / ‖x_t‖ − 1 (medians)")
    _save(P, fig, out, "relative",
          "One line per network: the relative growth of the median norm in block t, for every block (the first block, "
          "t + 1 = 1, included). In the constant-amplitude model it equals λ/‖x_t‖: λ ≫ ‖x‖ means a value far above 1 "
          "(dotted). Dashed: a decay like 1/t, the signature of a constant λ and of a random walk alike (2/t and 1/(2t) "
          "asymptotically); exponential growth is a flat line. Log-log.")


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------

def _of(mask):
    mask = np.asarray(mask, dtype=bool)
    return f"{int(mask.sum())} of {len(mask)}"


def _gam(items):
    return [s["laws"]["free"]["gamma"] for s in items]


def write_readme(res, out):
    T, U = res["trained"], res["untrained"]
    tied = [s for _, _, s in tied_nets(res, "tied")]
    rnd = [s for _, _, s in tied_nets(res, "random")]
    nt, nu = len(T), len(U)
    measured = res["tied"]
    dfit = np.array([[100 * (np.exp(a) - np.exp(b)) for a, b in zip(m["phase_fit"], m["phase_walk"])] for m in U])
    d_later = float(np.abs(dfit[:, 1:]).max())
    fast = dfit[:, 0] > 3
    fast_start = [_label(m) for m, f in zip(U, fast) if f]
    t0 = np.array([m["t0"] for m in U])
    rate = {k: [100 * (np.exp(m["phase_fit"][i]) - 1) for m in U] for i, k in enumerate(("start", "middle", "end"))}
    d_aicc = [m["laws"][0.0]["aicc"] - m["laws"]["free"]["aicc"] for m in T]
    rel0 = np.array([m["DR"][0] / m["R"][0] for m in T])
    shrink = [f"{_label(m)} ×{1 + r:.2f}" for m, r in zip(T, rel0) if r < 0]
    big_later = [f"block {int(t)} of {_label(m)} (×{1 + (m['DR'] / m['R'][:-1])[t]:.2f})" for m in T
                 for t in np.flatnonzero(m["DR"][1:] / m["R"][1:-1] >= 1) + 1]
    relmid = [float(np.median((m["DR"] / m["R"][:-1])[2:m["L"] - 1])) for m in T]
    max_after = [float(np.max((m["DR"] / m["R"][:-1])[1:])) for m in T]
    decay = []
    for s in tied + U:
        L = s["L"]
        t = np.arange(2, L - 1)
        rel = s["DR"][t] / s["R"][t]
        ok = rel > 0
        decay.append(np.polyfit(np.log(t[ok]), np.log(rel[ok]), 1)[0])
    decay_t, decay_u = decay[:len(tied)], decay[len(tied):]
    trained_rel_slope = []
    for s in T:
        L = s["L"]
        t = np.arange(2, L - 1)
        rel = s["DR"][t] / s["R"][t]
        ok = rel > 0
        trained_rel_slope.append(np.polyfit(np.log(t[ok]), np.log(rel[ok]), 1)[0])
    names = ", ".join(_label(m) for m in measured)
    kinds = three_kinds(res)
    upd = [float(np.sqrt(m["P"][m["L"] - 2] ** 2) / m["P"][2]) for m in T]
    checks = [m["check"] for m in measured]

    lines = [
        "# Why does the norm grow? A random walk, a constant amplitude, or exponential growth", "",
        "In a pre-norm block x_(t+1) = x_t + F_t(Norm(x_t)) the update does not see ‖x_t‖: its size is set by the "
        "weights of block t. Write r_t = ‖x_t‖. Three simple laws:", "",
        "| law | update | norm | dr/dt |", "|---|---|---|---|",
        "| random walk (random weights) | fixed size, orthogonal to x_t | r_t² = α + βt | ∝ 1/r (γ = −1) |",
        "| constant amplitude (the same parameters in every block) | λ x_t/‖x_t‖, i.e. x_(t+1) = x_t (1 + λ/‖x_t‖) | "
        "r_t = r_0 + λt | constant (γ = 0) |",
        "| exponential | proportional to r_t | r_t = r_0 e^(κt) | ∝ r (γ = 1) |", "",
        "All three are dr/dt = c r^γ, solved by r_t = r_2 (1 + k (t − 2))^(1/(1−γ)). **Constant amplitude gives "
        "linear growth whatever the size of λ:** r_(t+1) = r_t + λ exactly, and the factor 1 + λ/r_t falls like "
        "1 + 1/t. It looks exponential only over a stretch where λt ≪ r_t, i.e. where the norm barely changes. "
        "Exponential growth needs an update proportional to ‖x_t‖, which a pre-norm block cannot get from ‖x_t‖ "
        "itself: the output of the blocks must grow with depth, through their weights or the directions they "
        "receive.", "",
        f"Three kinds of networks are compared: the {nu} untrained networks of `untrained/`, the {nt} trained "
        "checkpoints, and **networks with constant parameters** built here from the trained checkpoints: every block "
        f"replaced by one block k of the same checkpoint (k = L/4, L/2 and 3L/4), so that the same parameters act "
        f"at every depth ({len(measured)} checkpoints: {names}). The same is done with one block of the untrained "
        "network. The unchanged checkpoint is measured the same way as a check: its median norm matches the saved run "
        f"to within {max(checks):.0e}.", "",
        "> ### Main findings", ">",
        f"> 1. **Untrained: one random walk, no phases.** The best law dr/dt = c r^γ has γ = {_r(_gam(U))} (R² "
        f"{_r([m['laws']['free']['r2'] for m in U], '{:.3f}')}), and the random walk itself (γ = −1) has R² "
        f"{_r([m['laws'][-1.0]['r2'] for m in U], '{:.3f}')}. Adding up orthogonal steps of the measured sizes gives "
        f"the median norm to within {100 * max(m['orth_err'] for m in U):.1f}%. The three phases of `stat/` are three "
        "chords of this one concave curve on a log scale: each fitted rate matches the random walk's rate over the "
        f"same layers to within {d_later:.1f} points per layer in the middle and end phases (the start phase is "
        f"faster in {int(fast.sum())} of {nu}).",
        f"> 2. **Constant parameters: linear growth, as in x_(t+1) = x_t (1 + λ/‖x_t‖).** With one trained block "
        f"applied L times, the norm increment is constant over the last third (std/mean {_r([s['late_cv'] for s in tied], '{:.3f}')}), "
        f"the update points along the token (cos(x, Δx) {_r([s['late_cos'] for s in tied])}) and γ = "
        f"{_r(_gam(tied))}. One untrained block applied L times does the same (γ = {_r(_gam(rnd))}, cos "
        f"{_r([s['late_cos'] for s in rnd])}).",
        f"> 3. **Trained: neither, growth faster than exponential on average.** γ = {_r(_gam(T))} in the {nt} "
        f"checkpoints. The constant-amplitude law fits with R² {_r([m['laws'][0.0]['r2'] for m in T])} and is worse "
        f"than the best γ by {_r(d_aicc, '{:.0f}')} in AICc; the growth per layer does not fall like 1/t.",
        f"> 4. **λ ≥ ‖x‖ almost only in the first block** (growth ≥ 100% there in {_of(rel0 >= 1)} trained "
        f"checkpoints; elsewhere only in {', '.join(big_later) or 'no block'}). From block 2 on the growth per layer "
        f"is {_r(np.array(relmid) * 100, '{:.0f}')}% in median: λ ≪ ‖x‖. The exponential phases of the trained models "
        f"come from updates that grow with depth: ‖Δx‖ is ×{_r(upd, '{:.1f}')} larger at block L−2 than at block 2.",
        "",
        "## At a glance: initialisation, constant parameters, trained", "",
        "![kinds](figures/kinds.png)", "",
        "**How to read it.**", "",
        f"- One column per checkpoint measured all three ways ({names}). **Grey:** the same architecture with random "
        "weights (initialisation). **Blue:** the trained checkpoint with every block replaced by its block L/2 "
        "(thin: L/4 and 3L/4), so the same parameters act at every depth. **Orange:** the trained checkpoint.",
        "- **The median norm itself** at every block input, from the embedding (t = 0) to the input of the final "
        "normalisation (t = L). **Top:** linear axes; a random walk bends down, a constant amplitude is a straight "
        "line, exponential growth bends up. **Bottom:** the same values on a log scale, where the small untrained "
        "norms are visible.", "",
        "**What we see.**", "",
        "- **Final values** (t = L): " + "; ".join(
            f"{_label(m)}: {u['R'][m['L']]:.0f} at initialisation, "
            f"{_r([v['R'][m['L']] for v in tv.values()], '{:.0f}')} with constant parameters, "
            f"{tr['R'][m['L']]:.0f} trained" for m, u, tv, tr in kinds) + ". With constant parameters every block adds "
        "the same large length, so the norm ends above the trained one.",
        "- **Three shapes.** Half-way from block 2 to L−1, the norm has done "
        f"{_r([100 * half_share(u) for _, u, _, _ in kinds], '{:.0f}')}% of its growth at initialisation, "
        f"{_r([100 * half_share(v) for _, _, tv, _ in kinds for v in tv.values()], '{:.0f}')}% with constant "
        f"parameters (50% for a straight line) and {_r([100 * half_share(tr) for *_, tr in kinds], '{:.0f}')}% after "
        "training. Constant parameters stay slightly below 50% because their increments still grow a little before "
        f"settling (γ fitted on the second half: {_r([v['gamma_late'] for _, _, tv, _ in kinds for v in tv.values()])}, "
        "section 3).",
        "- **On the log scale** (bottom) the random walk looks like a fast start followed by slower and slower "
        "growth: that is what the three-phase fit of `stat/` cuts into phases (section 1).", "",
        "## 1. Untrained networks: one random walk", "",
        "![walk](figures/walk.png)", "",
        "**How to read it.**", "",
        "- **(a)** One untrained network: the median norm on a log scale, the three-phase fit of `stat/` (orange) "
        "and a random walk ‖x_t‖² = α + βt fitted to the same points (blue dashed).",
        "- **(b)** Every untrained network and phase: the growth per layer of the fitted phase against the growth "
        "per layer of the random walk over the same layers. On the dashed diagonal the phase is just a piece of the "
        "random walk.",
        "- **(c)** ‖x_t‖², rescaled between blocks 2 and L−1: a random walk is the dotted diagonal.", "",
        "**What we see.**", "",
        f"- **On a log scale a random walk is a curve, not a line.** log‖x_t‖ = ½ log(α + βt) has slope "
        "β/(2(α + βt)), which falls like 1/(2t). Three straight segments follow it with three falling slopes: "
        f"median {np.median(rate['start']):.0f}%, {np.median(rate['middle']):.0f}% and {np.median(rate['end']):.0f}% "
        "per layer here.",
        f"- **The middle and end rates are the random walk's,** within {d_later:.1f} points per layer in all {nu} "
        f"networks (b). The fitted walk has α = 0 in {_of([m['walk']['alpha'] == 0 for m in U])}, so its rates "
        "depend only on the breakpoints, ln(τ_b/τ_a) / (2(τ_b − τ_a)): networks with the same breakpoints get the "
        "same values.",
        f"- **The start phase is faster than the random walk** by more than 3 points in {len(fast_start)} of {nu} "
        f"({', '.join(fast_start) or 'none'}; up to {dfit[:, 0].max():.0f} points). Without the constraint α ≥ 0, "
        f"the line ‖x_t‖² = β (t − t0) reaches zero at t0 = {_r(t0)} blocks; {_r(t0[fast])} in these three, "
        f"{_r(t0[~fast])} in the others. A walk that effectively starts after block 0 grows fastest at the start, "
        "which the fit with α ≥ 0 cannot follow.",
        f"- **‖x_t‖² is the straight line you expected** (c): the random walk has R² "
        f"{_r([m['laws'][-1.0]['r2'] for m in U], '{:.3f}')} on log r, and the best γ is {_r(_gam(U))}.",
        f"- **Why not exactly −1:** the steps are not exactly of fixed size (the median ‖Δx‖² changes by "
        f"×{_r([(m['P'][m['L'] - 2] / m['P'][2]) ** 2 for m in U])} from block 2 to block L−2). Adding up orthogonal steps of the *measured* sizes, ‖x_t‖² = ‖x_2‖² + Σ ‖Δx_s‖², "
        f"reproduces the median norm to within {100 * max(m['orth_err'] for m in U):.1f}% in every network. The same "
        f"sum misses the trained norms by {_r([100 * m['orth_err'] for m in T], '{:.0f}')}%.", "",
        "## 2. Constant parameters: linear growth", "",
        "![tied](figures/tied.png)", "",
        "**How to read it.**", "",
        "- One panel per checkpoint. Coloured: the network with every block replaced by its block k, so the same "
        "parameters act at every depth. Grey dashed: one untrained block applied L times. Black: the unchanged "
        "checkpoint.",
        "- The median norm divided by its value at block 2, on **linear** axes: linear growth is a straight line.", "",
        "**What we see.**", "",
        f"- **Close to straight lines once the first few blocks are past** for every repeated block, trained or "
        f"not (growth from block 2 to L−1: ×{_r([s['growth'] for s in tied], '{:.1f}')}); the increments settle "
        "(section 3: γ fitted on the second half is close to 0).",
        f"- **The trained networks curve upwards** (×{_r([m['nets']['original']['growth'] for m in measured], '{:.1f}')} "
        "for the same checkpoints).", "",
        "![tied summary](figures/tied_summary.png)", "",
        "**How to read it.** One dot per network, bars: medians. (a) The spread of the increments ‖x_(t+1)‖ − ‖x_t‖ "
        "over the last third (0 = every step adds the same length). (b) cos(x_t, Δx_t) over the last third (1 = the "
        "update points along the token). (c) The cosine between each token and its text's mean direction at block "
        "L−1 (1 = all tokens share one direction).", "",
        "**What we see.**", "",
        f"- **(a, b) The constant-amplitude model holds:** constant increments (std/mean "
        f"{_r([s['late_cv'] for s in tied], '{:.3f}')}) along the token (cos {_r([s['late_cos'] for s in tied])}), "
        f"against {_r([m['nets']['original']['late_cv'] for m in measured])} and "
        f"{_r([m['nets']['original']['late_cos'] for m in measured])} in the trained networks.",
        f"- **(c) A shared direction is not needed:** at block L−1 the tokens' cosine with their text's mean "
        f"direction is {_r([s['clus'][s['L'] - 1] for s in tied])}. The update is nearly parallel to each token (b) "
        "whether or not the tokens of a text share one direction.", "",
        "## 3. Trained networks: neither law", "",
        "![exponent](figures/exponent.png)", "",
        "**How to read it.**", "",
        "- Left three panels: each step t → t+1 inside blocks 2 to L−1 is a point: the increase of the median norm "
        "against the median norm (log-log, both divided by the norm at block 2). A law dr/dt = c r^γ is a straight "
        "line of slope γ (black references: −1, 0, +1).",
        "- Right: the γ of the best law of that family, fitted to each network's median norm.", "",
        "**What we see.**", "",
        f"- **Untrained: slope −1** (γ = {_r(_gam(U))}).",
        f"- **Constant parameters: slope 0** (γ = {_r(_gam(tied))}); fitted on the second half only, γ = "
        f"{_r([s['gamma_late'] for s in tied])}: the increment settles after the first blocks.",
        f"- **Trained: positive slopes,** γ = {_r(_gam(T))}: in median the growth per layer *increases* with the norm. "
        f"The law with γ = 0 has R² {_r([m['laws'][0.0]['r2'] for m in T])} against "
        f"{_r([m['laws']['free']['r2'] for m in T], '{:.3f}')} for the best γ (AICc worse by {_r(d_aicc, '{:.0f}')}); "
        f"pure exponential growth (γ = 1) has R² {_r([m['laws'][1.0]['r2'] for m in T])}. None reaches the "
        "three phases of `stat/` (R² ≥ 0.996), because the trained curve is fast, then slow, then fast.", "",
        "## 4. The growth per layer, λ/‖x‖", "",
        "![relative](figures/relative.png)", "",
        "**How to read it.**", "",
        "- One line per network: ‖x_(t+1)‖/‖x_t‖ − 1 of the median norm in every block, the first one included "
        "(log-log). In the constant-amplitude model this is λ/‖x_t‖: λ ≫ ‖x‖ is a value far above 1 (dotted).",
        "- Dashed: a decay like 1/t, which a constant λ and a random walk both give; exponential growth is flat.", "",
        "**What we see.**", "",
        f"- **Above 1 in the first block:** it multiplies the norm by ×{_r(rel0[rel0 >= 1] + 1, '{:.1f}')} in "
        f"{_of(rel0 >= 1)} trained checkpoints" + (f" (it shrinks it in {', '.join(shrink)})" if shrink else "") + ". "
        f"Later blocks reach 100% only in {', '.join(big_later) or 'none'}; the largest growth after block 0 is "
        f"{_r(np.array(max_after) * 100, '{:.0f}')}% per model, the median over blocks 2 to L−2 "
        f"{_r(np.array(relmid) * 100, '{:.0f}')}%.",
        f"- **Constant parameters and random weights fall like 1/t:** log-log slope "
        f"{_r(decay_t)} (constant parameters) and {_r(decay_u)} (untrained) over blocks 2 to L−2.",
        f"- **Trained: much slower decay or none,** slope {_r(trained_rel_slope)} instead of about −1, although ‖x‖ "
        f"grows ×{_r([m['growth'] for m in T], '{:.1f}')}. With a constant λ the relative growth would fall in "
        f"proportion: the updates themselves grow, ×{_r(upd, '{:.1f}')} in size from block 2 to block L−2.", "",
        "## Caveats", "",
        "- **These are decoders,** not encoders: every token attends only to the tokens before it. The "
        "constant-amplitude law nevertheless describes them once the parameters are constant.",
        "- **A repeated trained block is not a network trained with shared weights.** It shows what constant "
        "parameters do to the norm in a pre-norm block, not what such a network would learn; a weight-tied model "
        "trained from scratch would be the stronger test.",
        f"- **Only {len(measured)} checkpoints were rebuilt with constant parameters** ({names}): the measurement "
        "stopped when the machine ran short of memory. `prenorm-growth --measure` adds the others.",
        "- Medians over the tokens of the 64 WikiText texts, position 0 excluded; laws fitted on blocks 2 to L−1, as "
        "in `stat/`.", "",
        "## Data and reproduction", "",
        "`prenorm-growth` reads the per-token arrays of the trained and untrained runs and of the latest "
        f"`runs/*_tied/` directory ({res.get('tied_dir', 'none')}); `prenorm-growth --measure` rebuilds the networks "
        "with constant parameters first (one process per checkpoint, models up to `--max-params` billion "
        "parameters, stopping when the free memory falls below `--min-free-memory`). `growth_summary.csv`: every "
        "network with its fitted γ, the R² and AICc of the three laws and the statistics of section 2.", ""]
    (out / "README.md").write_text("\n".join(lines))


def write_csv(res, out):
    import csv

    with open(out / "growth_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "model_id", "network", "L", "gamma_best", "r2_best", "r2_random_walk", "r2_constant_amplitude",
                    "r2_exponential", "aicc_constant_amplitude_minus_best", "increment_slope", "growth_2_to_L-1",
                    "orthogonal_steps_max_error", "late_increment_cv", "late_cos_update", "cos_text_mean_L-1"])
        rows = [("untrained", m, "untrained network", m) for m in res["untrained"]]
        rows += [("trained", m, "trained network", m) for m in res["trained"]]
        rows += [("constant_parameters", m, name, s) for kind in ("tied", "random") for m, name, s in tied_nets(res, kind)]
        for kind, m, name, s in rows:
            lw = s["laws"]
            w.writerow([kind, m["model_id"], name, s["L"], f"{lw['free']['gamma']:.2f}", f"{lw['free']['r2']:.4f}",
                        f"{lw[-1.0]['r2']:.4f}", f"{lw[0.0]['r2']:.4f}", f"{lw[1.0]['r2']:.4f}",
                        f"{lw[0.0]['aicc'] - lw['free']['aicc']:.1f}", f"{s['slope']:.3f}", f"{s['growth']:.3f}",
                        f"{s['orth_err']:.4f}", f"{s['late_cv']:.4f}", f"{s['late_cos']:.3f}",
                        f"{s['clus'][s['L'] - 1]:.3f}" if "clus" in s else ""])


def report(res, out: Path):
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    if res["tied"]:
        fig_kinds(res, figs)
    fig_walk(res, figs)
    if res["tied"]:
        fig_tied(res, figs)
        fig_tied_summary(res, figs)
    fig_exponent(res, figs)
    fig_relative(res, figs)
    write_csv(res, out)
    write_readme(res, out)
    print(f"Wrote {out / 'README.md'}")
