"""Every norm page redrawn for the untrained networks (``prenorm-untrained-pages``).

``untrained/`` compares summary statistics. This draws the figures of each page on norms (``stat/``,
``contributions/``, ``spread/``, ``huge/``, ``prompts/``) twice, with that page's own analysis and plotting code, on
the architectures measured both ways (``configs/untrained.yaml``): once from the trained checkpoints, once from the
untrained networks. Same models, same code, so the two figures of a pair differ only by training.

Reads the saved per-token arrays only. Writes ``untrained/<page>/figures/{trained,untrained}/`` and
``untrained/<page>/README.md``.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

from .config import REPO_ROOT
from .stat import FAMILIES, select_model_dirs

PAGES = ("stat", "contributions", "spread", "huge", "prompts")
KINDS = ("trained", "untrained")


def _sorted(models):
    order = [f for f, _ in FAMILIES]
    return sorted(models, key=lambda m: (order.index(m["family"]), m["n_params"]))


def analyse(page: str, dirs: dict[str, Path], B: int, seed: int, device, tau2: dict | None = None):
    if page == "stat":
        from .stat import analyse_all

        return analyse_all(dirs, B, seed, device)
    if page == "contributions":
        from .contributions import analyse as run

        return _sorted([run(d, tau2) for d in dirs.values()])
    if page == "spread":
        from .spread import analyse as run

        return _sorted([run(d) for d in dirs.values()])
    if page == "huge":
        from .huge import analyse_model as run

        return _sorted([run(mid, {"wikitext": dirs}) for mid in dirs])
    if page == "prompts":
        from .prompts import analyse_model as run

        return _sorted([run(mid, {"wikitext": dirs}) for mid in dirs])
    raise ValueError(page)


def plot(page: str, r, out: Path) -> None:
    """The page's own figures that apply to both kinds. Only WikiText was measured untrained, so figures comparing
    corpora are left out."""
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*"):
        if old.is_file():
            old.unlink()
    if page == "stat":
        from .stat import plot_all

        plot_all(r, out)
    elif page == "contributions":
        from . import contributions_report as R

        (out / "models").mkdir(exist_ok=True)
        R.fig_models(r, out)
        R.fig_largest(r, out)
        R.fig_by_depth(r, out, "rel_both", "relative_by_depth",
                       "How much does a block add to the residual? ‖a_l + m_l‖ / ‖h_l‖ through depth",
                       "‖a_l + m_l‖ / ‖h_l‖ (mean over tokens, log scale)", log=True)
        R.fig_by_depth(r, out, "cos_both", "cosine_by_depth",
                       "Does a block erase or strengthen the residual? cos(a_l + m_l, h_l) through depth",
                       "cos(a_l + m_l, h_l) (mean over tokens)", log=False)
        R.fig_phase(r, out)
    elif page == "spread":
        from . import spread_report as R

        for f in (R.fig_variance, R.fig_bulk_tail, R.fig_other, R.fig_sources, R.fig_concentration):
            f(r, out)
    elif page == "huge":
        from . import huge_report as R

        # The untrained networks have no huge token: the figures that describe them (sublayer jumps, which tokens,
        # constancy) have nothing to draw.
        for f in (R.fig_census, R.fig_depth, R.fig_absolute):
            f(r, out)
    elif page == "prompts":
        from . import prompts_report as R

        for f in (R.fig_curves, R.fig_deviation, R.fig_effect, R.fig_concentration, R.fig_fits, R.fig_summary):
            f(r, out)


def _union(a, b):
    lo, hi = min(*a, *b), max(*a, *b)
    return (hi, lo) if a[0] > a[1] else (lo, hi)                      # keep inverted axes inverted


class SharedRanges:
    """Gives the two figures of a pair the same axis ranges: the union of the trained and untrained ones.

    Patches Figure.savefig. In "record" mode it notes the range of every visible axes and skips the save; in "apply"
    mode it widens each axes to the union recorded under the same file name and axes position, then saves. So every
    figure is drawn twice: once to measure, once for real."""

    SKIP = ("fig2_",)       # per-model Figure 2 of contributions/: clipped bars are labelled at the figure's own top

    def __init__(self):
        self.ranges, self.mode = {}, "record"

    def __enter__(self):
        from matplotlib.figure import Figure

        self._orig = Figure.savefig
        Figure.savefig = lambda fig, fname, *a, **k: self._save(fig, fname, *a, **k)
        return self

    def __exit__(self, *exc):
        from matplotlib.figure import Figure

        Figure.savefig = self._orig

    def _save(self, fig, fname, *a, **k):
        name = Path(fname).stem
        axes = [ax for ax in fig.axes if ax.axison and ax.get_visible()]
        if self.mode == "record":
            if Path(fname).suffix == ".png" and not name.startswith(self.SKIP):
                self.ranges.setdefault(name, []).append(
                    [(ax.get_xscale(), ax.get_xlim(), ax.get_yscale(), ax.get_ylim()) for ax in axes])
            return None
        rec = self.ranges.get(name, [])
        if len(rec) == 2 and all(len(r) == len(axes) for r in rec):
            for ax, (xs0, xl0, ys0, yl0), (xs1, xl1, ys1, yl1) in zip(axes, *rec):
                if xs0 == xs1 == ax.get_xscale():
                    ax.set_xlim(_union(xl0, xl1))
                if ys0 == ys1 == ax.get_yscale():
                    ax.set_ylim(_union(yl0, yl1))
        return self._orig(fig, fname, *a, **k)


def main(argv=None) -> int:
    from .contributions import tau2_over_L
    from .device import require_device

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "untrained")
    p.add_argument("--pages", nargs="+", default=list(PAGES), choices=PAGES)
    p.add_argument("--bootstrap", type=int, default=400, help="As in stat/.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="mps", choices=["mps", "cuda"])
    p.add_argument("--cache", type=Path, help="Pickle of the analyses: reused if present, written otherwise.")
    p.add_argument("--no-figures", action="store_true", help="Only the README pages (needs the cache).")
    args = p.parse_args(argv)
    device = require_device(args.device)

    untrained = select_model_dirs(args.runs_root, "wikitext", init="random")
    trained = select_model_dirs(args.runs_root, "wikitext")
    mids = [m for m in untrained if m in trained]
    left_out = [m for m in trained if m not in untrained]
    dirs = {"trained": {m: trained[m] for m in mids}, "untrained": {m: untrained[m] for m in mids}}
    res = pickle.loads(args.cache.read_bytes()) if args.cache and args.cache.exists() else {}
    # stat/ first: contributions/ places τ2 from it (trained: the published stat/ page; untrained: its own fit).
    pages = [pg for pg in PAGES if pg in args.pages or (pg == "stat" and "contributions" in args.pages)]
    for page in pages:
        for kind in KINDS:
            if (page, kind) in res:
                continue
            print(f"== {page}, {kind} ({len(mids)} models)", flush=True)
            tau2 = None
            if page == "contributions":
                tau2 = (tau2_over_L(REPO_ROOT / "stat") if kind == "trained" else
                        {mid: float(v["tau2_over_L"][0]) for mid, v in res[("stat", kind)]["vals"].items()})
            res[(page, kind)] = analyse(page, dirs[kind], args.bootstrap, args.seed, device, tau2)
            if args.cache:
                args.cache.write_bytes(pickle.dumps(res))
    from .untrained_pages_report import report

    for page in args.pages:
        if not args.no_figures:
            with SharedRanges() as shared:
                for shared.mode in ("record", "apply"):
                    for kind in KINDS:
                        print(f"== figures ({shared.mode}): {page}, {kind}", flush=True)
                        plot(page, res[(page, kind)], args.out / page / "figures" / kind)
        report(page, res[(page, "trained")], res[(page, "untrained")], args.out / page, left_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
