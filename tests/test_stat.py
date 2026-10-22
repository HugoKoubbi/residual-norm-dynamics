"""Depth statistics: weighted (bootstrap) reductions on MPS, form comparison and the three-regime fit."""

import numpy as np
import pytest
import torch

from prenorm_probe.stat import (
    FORM_BY_KEY, bootstrap_weights, fit_selected, neighbour_floor, score_form, solve_form, wmean, wmedian,
)

from conftest import requires_mps


@requires_mps
def test_weighted_median_and_mean(mps):
    v = torch.tensor([[1.0, 2.0, 3.0, 4.0, float("nan")]], device=mps)
    w = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 3.0, 1.0, 5.0], [5.0, 0.0, 0.0, 1.0, 0.0]], device=mps)
    assert wmedian(v, w).cpu().flatten().tolist() == [2.0, 3.0, 1.0]  # lower weighted median, NaN ignored
    assert wmean(v, w).cpu().flatten().tolist() == pytest.approx([2.5, 3.25, 1.5])
    bw = bootstrap_weights(np.array([0, 0, 1, 2]), 3, B=4, seed=0, device=mps).cpu()
    assert bw.shape == (5, 4) and torch.equal(bw[0], torch.ones(4))
    assert torch.equal(bw[1:, 0], bw[1:, 1])  # tokens of the same text share its weight
    assert torch.allclose(bw[1:, [0, 2, 3]].sum(1), torch.full((4,), 3.0))


def test_three_regime_fit_recovers_rates_and_breaks():
    L = 36
    t = np.arange(1, L + 1)
    lam = (0.30, 0.02, 0.15)
    ly = np.where(t <= 10, 1 + lam[0] * t, 1 + lam[0] * 10 + lam[1] * (t - 10))
    ly = np.where(t <= 25, ly, 1 + lam[0] * 10 + lam[1] * 15 + lam[2] * (t - 25))
    vals = np.exp(ly)[None, :].repeat(6, 0)
    f = fit_selected(t, vals, L)
    p = f["point"]
    assert (p["tau1"], p["tau2"]) == (10.0, 25.0)
    assert (p["lam1"], p["lam2"], p["lam3"]) == pytest.approx(lam, abs=1e-8)
    assert f["r2"] == pytest.approx(1.0) and f["loo"] < 1e-6


def test_form_scores_prefer_the_true_form():
    t = np.arange(2, 30).astype(float)
    rng = np.random.default_rng(0)
    ly_pow = np.log(3.0 * t ** 1.5) + rng.normal(0, 0.01, t.size)
    s_pow = {k: score_form(FORM_BY_KEY[k], t, ly_pow) for k in ("power", "exponential")}
    assert s_pow["power"]["aicc"] < s_pow["exponential"]["aicc"] and s_pow["power"]["r2"] > 0.99
    ly_exp = 0.2 * t + rng.normal(0, 0.01, t.size)
    s_exp = {k: score_form(FORM_BY_KEY[k], t, ly_exp) for k in ("power", "exponential")}
    assert s_exp["exponential"]["aicc"] < s_exp["power"]["aicc"]
    (cand,), (beta,) = solve_form(FORM_BY_KEY["power"], t, ly_pow[None])
    assert beta[1] == pytest.approx(1.5, abs=0.02) and cand == ()
    assert neighbour_floor(np.arange(10.0)) == pytest.approx(0.0)


def test_universality_prefers_the_true_time_axis():
    """Synthetic models sharing one shape in s = t/L (different depths) collapse better rescaled than by layer t."""
    from types import SimpleNamespace

    from prenorm_probe.stat import universality

    rng = np.random.default_rng(1)
    models = []
    for i, L in enumerate([12, 18, 24, 30, 36, 42, 48]):
        t = np.arange(1, L + 1)
        s = t / L
        shape = np.where(s < 0.6, s, 0.6 + 4 * (s - 0.6))  # slow, then fast, in relative depth
        y = np.exp(1.0 + 2.5 * shape + rng.normal(0, 0.01, t.size))
        cur = {c: (t, y[None, :]) for c in ("norm", "velocity", "direction", "relstep")}
        cur["alignment"] = (t, (0.1 + 0.3 * shape)[None, :])
        models.append(SimpleNamespace(model_id=f"m{i}", family="GPT-2", L=L, curves=cur))
    U = universality(models)
    rel, ab = U["norm"][("relative", False)], U["norm"][("absolute", False)]
    assert np.nanmedian(rel) > 0.99 and np.nanmedian(rel) > np.nanmedian(ab)
    k, n, _ = U["norm"][("sign", False)]
    assert k == n


def test_family_shape_recovers_relative_breakpoints():
    """Sizes sharing one three-segment shape in s = t/L (breaks at 30% and 70%) with their own level/amplitude."""
    from types import SimpleNamespace

    from prenorm_probe.stat import _fam_series, fit_family_shape

    ms = []
    for i, (L, a, c) in enumerate([(20, 1.0, 3.0), (30, 2.0, 4.0), (40, 0.5, 5.0)]):
        t = np.arange(1, L + 1)
        s = t / L
        g = s + 2.0 * np.maximum(0, s - 0.3) * -0.8 + 3.0 * np.maximum(0, s - 0.7)
        ms.append(SimpleNamespace(model_id=f"m{i}", L=L, n_params=i, curves={"norm": (t, np.exp(a + c * g)[None, :])}))
    ser = _fam_series(ms, "norm")
    rss_rel, b_rel, *_ = fit_family_shape(ser, ("rel", "rel"))
    rss_abs, *_ = fit_family_shape(ser, ("abs", "abs"))
    assert b_rel == pytest.approx((0.3, 0.7), abs=1e-9)
    assert rss_rel < 1e-12 < rss_abs
