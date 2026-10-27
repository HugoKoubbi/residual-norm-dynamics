"""Figures for the short note ``logit_ranks/main_finding.tex``, then the PDF (``prenorm-logit-ranks-note``).

Same data and fits as ``prenorm-logit-ranks-report``, drawn at the width of an A4 page so that the labels stay
readable in print: the rank profiles of three models, the exponent through depth for all models, and the
exponent against the norm of the residual stream with and without the final normalisation.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .config import REPO_ROOT
from .logit_ranks_report import MAIN, WINDOWS, analyse, fit_rows, load_runs

WIDTH = 6.3          # inches: the text width of the note
RC = {"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
      "legend.fontsize": 6.5}


def _label(m):
    return f"{m['family']} {m['size']}"


def fig_profiles(P, models, out):
    picks = [m for m in models if _label(m) in ("GPT-2 1.6B", "Qwen3 1.7B", "Qwen3.5 1.9B")]
    ramp = ["#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#0d366b"]
    fig, axes = P.plt.subplots(1, len(picks), figsize=(WIDTH, 2.35), sharey=True)
    for ax, m in zip(axes, picks):
        r = m["z"]["ranks"]
        for j, frac in enumerate((0.0, 0.25, 0.5, 0.75, 1.0)):
            layer = int(round(frac * m["L"]))
            prof = m["z"]["logp_lens"][layer].mean(0)
            ax.plot(r, np.exp(prof), color=ramp[j], lw=1.4, label=f"{int(100 * frac)}% (layer {layer})")
            s, a, _ = fit_rows(r, prof[None], WINDOWS[MAIN])
            xx = np.array(WINDOWS[MAIN], float)
            ax.plot(xx, np.exp(a[0]) * xx ** (-s[0]), color=ramp[j], ls="--", lw=0.8)
        ax.axvspan(*WINDOWS[MAIN], color=P.GRID, alpha=0.4, lw=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-12, 1)
        ax.set_title(f"{_label(m)}\n(vocabulary {m['V'] // 1000}k, L = {m['L']})")
        ax.set_xlabel("rank r")
    axes[0].set_ylabel("probability p$_{(r)}$")
    axes[0].legend(loc="lower left", title="depth", title_fontsize=6.5, frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "note_profiles.pdf")
    P.plt.close(fig)


def fig_exponent(P, models, out, colors):
    fig, (a, b) = P.plt.subplots(1, 2, figsize=(WIDTH, 2.45), gridspec_kw=dict(width_ratios=[1.6, 1]))
    seen = set()
    for m in models:
        s = m["fits"][("lens", MAIN)]["s"][0]
        col = colors[m["family"]]
        a.plot(m["depth"][1:], s[1:], color=col, lw=1.1, label=m["family"] if m["family"] not in seen else None)
        seen.add(m["family"])
        b.scatter(m["V"], s[-1], color=col, s=18, zorder=3)
    a.axhline(1, color=P.INK_2, ls=":", lw=0.8)
    a.set_yscale("log")
    a.set_ylim(0.6, 10)                      # room above the curves for the legend
    a.set_yticks([0.7, 1, 1.5, 2, 3, 5])
    a.set_yticklabels(["0.7", "1", "1.5", "2", "3", "5"])
    a.minorticks_off()
    a.set_xlabel("relative depth ℓ/L (from block 1)")
    a.set_ylabel("exponent s (ranks 1–1000)")
    a.set_title("(a) the exponent through depth")
    a.legend(loc="upper left", ncol=2, frameon=False)
    b.set_xscale("log")
    b.set_xticks([5e4, 1e5, 2e5])
    b.set_xticklabels(["50k", "100k", "200k"])
    b.minorticks_off()
    b.set_ylim(0, 2)
    b.axhline(1, color=P.INK_2, ls=":", lw=0.8)
    b.set_xlabel("vocabulary size")
    b.set_ylabel("exponent s at the output")
    b.set_title("(b) at the output, all 13 models")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "note_exponent.pdf")
    P.plt.close(fig)


def fig_norm(P, models, out, colors):
    fig, (a, b) = P.plt.subplots(1, 2, figsize=(WIDTH, 2.5), gridspec_kw=dict(width_ratios=[1.35, 1]))
    sel_all = []
    for m in models:
        sel = np.arange(1, m["L"])
        g = m["rms"][sel] / m["rms"][1]
        col = colors[m["family"]]
        for lens, ls in (("direct", "-"), ("lens", "--")):
            s = m["fits"][(lens, MAIN)]["s"][0][sel]
            a.plot(g, s / s[0], color=col, lw=1.0, ls=ls)
        sel_all.append(g.max())
    hi = max(sel_all)
    a.plot([1, hi], [1, hi], color=P.INK, ls=":", lw=0.9)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("norm growth since block 1, ‖x$_ℓ$‖ / ‖x$_1$‖")
    a.set_ylabel("exponent growth since block 1")
    a.set_title("(a) solid: W$_U$x (no final norm); dashed: lens")
    from matplotlib.lines import Line2D

    a.legend(handles=[Line2D([], [], color=c, lw=1.2, label=f) for f, c in colors.items()
                      if any(m["family"] == f for m in models)]
             + [Line2D([], [], color=P.INK, ls=":", lw=0.9, label="s ∝ norm")], loc="upper left", frameon=False)
    order = list(models)[::-1]
    b.scatter([m["elasticity"] for m in order], range(len(order)), color=[colors[m["family"]] for m in order], s=16)
    b.axvline(1, color=P.INK, ls=":", lw=0.9)
    b.set_yticks(range(len(order)))
    b.set_yticklabels([_label(m) for m in order], fontsize=6.5)
    b.set_xlabel("elasticity d log s / d log ‖x‖")
    b.set_title("(b) slope of the solid lines")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "note_norm.pdf")
    P.plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "logit_ranks")
    p.add_argument("--no-pdf", action="store_true", help="only draw the figures, do not compile the note")
    args = p.parse_args(argv)
    from . import plot as P
    from .collapse_report import _fam_color

    models = load_runs(args.runs_root)
    for m in models:
        analyse(m)
    colors = _fam_color(P)
    fig_dir = args.out / "figures"
    with P.plt.rc_context(RC):
        fig_profiles(P, models, fig_dir)
        fig_exponent(P, models, fig_dir, colors)
        fig_norm(P, models, fig_dir, colors)
    print(f"figures written to {fig_dir}")
    if not args.no_pdf and shutil.which("latexmk"):
        subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main_finding.tex"],
                       cwd=args.out, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["latexmk", "-c", "main_finding.tex"], cwd=args.out, check=True, stdout=subprocess.DEVNULL)
        print(f"note written to {args.out / 'main_finding.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
