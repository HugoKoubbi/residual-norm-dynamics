"""The random-walk description of prenorm-untrained."""

import numpy as np

from prenorm_probe.untrained import random_walk


def test_random_walk_recovers_a_square_root_curve():
    L = 24
    t = np.arange(L + 1)
    norm = np.sqrt(3.0 + 2.0 * t)
    w = random_walk(t, norm, L)
    assert abs(w["alpha"] - 3.0) < 1e-6 and abs(w["beta"] - 2.0) < 1e-6 and w["r2"] > 0.999999


def test_random_walk_fits_exponential_growth_badly():
    L = 24
    t = np.arange(L + 1)
    w = random_walk(t, np.exp(0.2 * t), L)
    assert w["r2"] < 0.95
