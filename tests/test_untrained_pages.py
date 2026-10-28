"""Shared axis ranges of prenorm-untrained-pages, and the family amplitude of stat/ with a sign-flipped shape."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from prenorm_probe.stat import amplitude_scaling  # noqa: E402
from prenorm_probe.untrained_pages import SharedRanges, _union  # noqa: E402


def test_union_keeps_inverted_axes_inverted():
    assert _union((0, 2), (1, 5)) == (0, 5)
    assert _union((3, -1), (5, 0)) == (5, -1)


def _draw(out, y):
    fig, ax = plt.subplots()
    ax.plot([0, 1], y)
    ax.set_yscale("log")
    fig.savefig(out / "pair.png")
    plt.close(fig)


def test_shared_ranges_give_both_figures_the_union(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    seen = []
    orig = Figure.savefig

    def spy(fig, fname, *a, **k):
        seen.append(fig.axes[0].get_ylim())
        return orig(fig, fname, *a, **k)

    monkeypatch.setattr(Figure, "savefig", spy)
    with SharedRanges() as shared:
        for shared.mode in ("record", "apply"):
            _draw(tmp_path, [1, 10])
            _draw(tmp_path, [0.1, 1000])
    assert Figure.savefig is spy                                       # restored on exit
    (_, _, _, y0), = shared.ranges["pair"][0]
    (_, _, _, y1), = shared.ranges["pair"][1]
    assert y0[1] < 100 and y1[1] > 1000                                # each figure measured on its own range
    assert len(seen) == 2                                              # only the apply pass saves
    assert seen[0] == seen[1] and seen[0][0] <= 0.1 and seen[0][1] >= 1000
    assert (tmp_path / "pair.png").exists()


def _fa(c_signs):
    """A minimal family_analysis output: two families, sizes at L = 12, 24, 48 with c_m ∝ L^0.5 and a given sign."""
    out = {}
    for fam, sign in c_signs.items():
        series = [(f"{fam}-{L}", L, None, None) for L in (12, 24, 48)]
        c = [sign * 2.0 * L ** 0.5 for L in (12, 24, 48)]
        out[("norm", fam)] = {"series": series, "best": ("rel", "rel"), "variants": {("rel", "rel"): {"c": c}}}
    return out


def test_amplitude_slope_uses_every_family_whatever_the_sign_of_its_shape():
    AS = amplitude_scaling(_fa({"A": +1, "B": -1}), B=50)
    assert AS["families"] == ["A", "B"]
    assert abs(AS["slope"] - 0.5) < 1e-9
    assert all(c > 0 for _, _, c, _ in AS["rows"])
