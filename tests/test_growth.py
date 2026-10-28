"""The growth laws dr/dt = c r^γ of prenorm-growth, on synthetic curves and per-token arrays."""

import numpy as np

from prenorm_probe.growth import gamma_laws, summarise

L = 24
T = np.arange(2, L).astype(float)


def test_the_best_gamma_recovers_each_law():
    walk = np.sqrt(3.0 + 2.0 * T)
    line = 5.0 + 2.0 * T
    expo = np.exp(0.1 * T)
    assert abs(gamma_laws(T, walk)["free"]["gamma"] + 1) < 0.11
    assert abs(gamma_laws(T, line)["free"]["gamma"]) < 0.11
    assert abs(gamma_laws(T, expo)["free"]["gamma"] - 1) < 0.11


def test_the_fixed_laws_fit_their_own_curve_exactly():
    laws = gamma_laws(T, 5.0 + 2.0 * T)
    assert laws[0.0]["r2"] > 0.999999 and laws[0.0]["r2"] > laws[-1.0]["r2"] and laws[0.0]["r2"] > laws[1.0]["r2"]


def _tokens(step):
    """r [L+1, N], p2 [L, N] for N tokens whose norm follows r_{t+1} = step(r_t), the update parallel to x."""
    rng = np.random.default_rng(0)
    r = np.empty((L + 1, 50))
    r[0] = rng.uniform(1, 2, 50)
    for t in range(L):
        r[t + 1] = step(r[t])
    return r, (r[1:] - r[:-1]) ** 2


def test_constant_amplitude_tokens_have_constant_aligned_increments():
    s = summarise(*_tokens(lambda r: r + 3.0))
    assert s["late_cv"] < 1e-9 and abs(s["late_cos"] - 1) < 1e-9
    assert abs(s["slope"]) < 0.05 and abs(s["laws"]["free"]["gamma"]) < 0.11


def test_orthogonal_steps_rebuild_a_random_walk_exactly():
    rng = np.random.default_rng(1)
    r = np.empty((L + 1, 50))
    r[0] = 1.0
    p2 = rng.uniform(1, 2, (L, 50))
    for t in range(L):
        r[t + 1] = np.sqrt(r[t] ** 2 + p2[t])                          # orthogonal update of squared size p2
    s = summarise(r, p2)
    assert s["orth_err"] < 1e-12 and abs(s["late_cos"]) < 1e-9
