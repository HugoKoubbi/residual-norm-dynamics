"""Figures for the short note ``stat/main_finding.tex``, then the PDF (``prenorm-stat-note``).

Reads the saved outputs of ``prenorm-stat`` (``stat/curves.csv``: the median norm at every block input;
``stat/regime_fits.csv``: the three-phase fit of every model) and draws them at the width of an A4 page: three
example curves with their fits, all 20 curves on the relative-depth axis, and the two breakpoints against the
number of layers.
"""

from __future__ import annotations

import argparse
import collections
import csv
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .config import REPO_ROOT
from .stat import FAMILIES

WIDTH = 6.3          # inches: the text width of the note
RC = {"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
      "legend.fontsize": 6.5}
EXAMPLES = ("SmolLM2 1.7B", "Qwen2.5 7.6B", "Qwen3 4B")


def load(stat_dir: Path):
    norms = collections.defaultdict(dict)
    with open(stat_dir / "curves.csv") as f:
        for r in csv.DictReader(f):
            if r["curve"] == "norm":
                norms[r["model_id"]][int(r["t"])] = float(r["value"])
    with open(stat_dir / "regime_fits.csv") as f:
        fits = [r for r in csv.DictReader(f) if r["curve"] == "norm"]
    models = []
    for r in fits:
        n = norms[r["model_id"]]
        t = np.array(sorted(n))
        m = dict(label=f"{r['family']} {r['size']}", family=r["family"], L=int(r["L"]), t=t,
                 norm=np.array([n[k] for k in t]), t_min=int(r["t_min"]), t_max=int(r["t_max"]),
                 **{k: float(r[k]) for k in ("lam1", "lam2", "lam3", "tau1", "tau2")})
        models.append(m)
    return models


def three_phases(m, t):
    """Fitted log‖x_t‖: continuous, slopes λ1, λ2, λ3, breakpoints τ1, τ2; the level is the least-squares one."""
    def shape(t):
        t = np.asarray(t, float)
        return (m["lam1"] * t + (m["lam2"] - m["lam1"]) * np.maximum(0, t - m["tau1"])
                + (m["lam3"] - m["lam2"]) * np.maximum(0, t - m["tau2"]))
    sel = (m["t"] >= m["t_min"]) & (m["t"] <= m["t_max"])
    level = np.mean(np.log(m["norm"][sel]) - shape(m["t"][sel]))
    return level + shape(t)


def fig_curves(P, models, out):
    picks = [m for lab in EXAMPLES for m in models if m["label"] == lab]
    fig, axes = P.plt.subplots(1, len(picks), figsize=(WIDTH, 2.3))
    shade = ["#e9f1fb", "#f6f6f4", "#fbeee6"]
    for ax, m in zip(axes, picks):
        edges = [m["t_min"], m["tau1"], m["tau2"], m["t_max"]]
        for k in range(3):
            ax.axvspan(edges[k], edges[k + 1], color=shade[k], lw=0)
        ax.plot(m["t"], m["norm"], "o", ms=2.4, color=P.INK, zorder=2)
        tt = np.linspace(m["t_min"], m["t_max"], 200)
        ax.plot(tt, np.exp(three_phases(m, tt)), color=P.SERIES[1], lw=1.6, zorder=3)
        ax.set_yscale("log")
        rates = " → ".join(f"{100 * (np.exp(m[k]) - 1):+.0f}%" for k in ("lam1", "lam2", "lam3"))
        ax.set_title(f"{m['label']} (L = {m['L']})\n{rates} per layer", fontsize=7)
        ax.set_xlabel("layer t")
    axes[0].set_ylabel("median ‖x$_t$‖ (log scale)")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "note_curves.pdf")
    P.plt.close(fig)


def fig_universal(P, models, out, colors):
    fig, (a, b) = P.plt.subplots(1, 2, figsize=(WIDTH, 2.55), gridspec_kw=dict(width_ratios=[1.25, 1]))
    seen = set()
    for m in models:
        sel = (m["t"] >= m["t_min"]) & (m["t"] <= m["t_max"])
        ln = np.log(m["norm"][sel])
        frac = (ln - ln[0]) / (ln[-1] - ln[0])
        a.plot(m["t"][sel] / m["L"], frac, color=colors[m["family"]], lw=0.9, alpha=0.9,
               label=m["family"] if m["family"] not in seen else None)
        seen.add(m["family"])
    t2 = float(np.median([m["tau2"] / m["L"] for m in models]))
    a.axvline(t2, color=P.INK_2, ls="--", lw=0.8)
    a.text(t2 + 0.01, 0.02, f"τ2/L = {t2:.2f}\n(median)", fontsize=6.5, color=P.INK_2)
    a.set_xlim(0, 1)
    a.set_xlabel("relative depth t/L")
    a.set_ylabel("share of the log-growth done")
    a.set_title("(a) all 20 models, depth rescaled")
    a.legend(loc="upper left", frameon=False, ncol=2)
    Ls = np.array([m["L"] for m in models], float)
    for m in models:
        col = colors[m["family"]]
        b.scatter(m["L"], m["tau2"], s=16, color=col, zorder=3)
        b.scatter(m["L"], m["tau1"], s=16, facecolor="white", edgecolor=col, lw=1, zorder=3)
    xx = np.array([0, Ls.max() + 4])
    b.plot(xx, t2 * xx, color=P.INK_2, ls="--", lw=0.8)
    t1 = float(np.median([m["tau1"] for m in models]))
    b.plot(xx, [t1, t1], color=P.INK_2, ls=":", lw=0.8)
    b.text(xx[1], t2 * xx[1], f"τ2 = {t2:.2f} L ", fontsize=6.5, color=P.INK_2, ha="right", va="bottom")
    b.text(xx[1], t1, f"τ1 = {t1:.0f} ", fontsize=6.5, color=P.INK_2, ha="right", va="bottom")
    b.set_xlim(0, xx[1])
    b.set_ylim(0, None)
    b.set_xlabel("number of layers L")
    b.set_ylabel("breakpoint (layer)")
    b.set_title("(b) filled: τ2, open: τ1")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "note_universal.pdf")
    P.plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--stat-dir", type=Path, default=REPO_ROOT / "stat")
    p.add_argument("--no-pdf", action="store_true", help="only draw the figures, do not compile the note")
    args = p.parse_args(argv)
    from . import plot as P
    from .collapse_report import _fam_color

    order = [f for f, _ in FAMILIES]
    models = sorted(load(args.stat_dir), key=lambda m: (order.index(m["family"]), m["L"]))
    colors = _fam_color(P)
    fig_dir = args.stat_dir / "figures"
    with P.plt.rc_context(RC):
        fig_curves(P, models, fig_dir)
        fig_universal(P, models, fig_dir, colors)
    print(f"figures written to {fig_dir}")
    if not args.no_pdf and shutil.which("latexmk"):
        subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main_finding.tex"],
                       cwd=args.stat_dir, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["latexmk", "-c", "main_finding.tex"], cwd=args.stat_dir, check=True, stdout=subprocess.DEVNULL)
        print(f"note written to {args.stat_dir / 'main_finding.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
