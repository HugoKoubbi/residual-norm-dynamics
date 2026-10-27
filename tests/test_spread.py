"""Variance-share and bootstrap helpers of prenorm-spread."""

import numpy as np
import pytest

from prenorm_probe.spread import omega2, text_bootstrap_var


def test_omega2_known_cases():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(50), 20)
    pure = groups.astype(float)                                 # value determined by the group
    assert omega2(pure, groups) == pytest.approx(1.0, abs=1e-9)
    noise = rng.normal(size=groups.size)                        # groups explain nothing
    assert abs(omega2(noise, groups)) < 0.03
    half = rng.normal(size=50)[groups] + rng.normal(size=groups.size)   # equal group and residual variance
    assert omega2(half, groups) == pytest.approx(0.5, abs=0.12)


def test_omega2_min_size_drops_singletons():
    v = np.r_[np.zeros(10), np.ones(10), 5.0]
    g = np.r_[np.zeros(10), np.ones(10), 2]
    assert omega2(v, g, min_size=3) == pytest.approx(1.0, abs=1e-9)


def test_text_bootstrap_interval_contains_variance():
    rng = np.random.default_rng(1)
    text = np.repeat(np.arange(40), 25)
    x = rng.normal(size=text.size) * 0.3
    lo, hi = text_bootstrap_var(x, text, B=300)
    assert lo < x.var() < hi and hi - lo < 0.05


def test_text_bootstrap_relative_variance():
    rng = np.random.default_rng(3)
    text = np.repeat(np.arange(40), 25)
    x = rng.lognormal(1.0, 0.2, size=text.size)
    lo, hi = text_bootstrap_var(x, text, B=300, relative=True)
    assert lo < x.var() / x.mean() ** 2 < hi
    assert np.allclose(text_bootstrap_var(5 * x, text, B=300, relative=True), (lo, hi))
