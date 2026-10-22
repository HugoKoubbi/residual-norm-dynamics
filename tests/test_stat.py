"""Depth statistics: weighted (bootstrap) medians/means on MPS and the log-log / semi-log fits."""

import numpy as np
import pytest
import torch

from prenorm_probe.stat import bootstrap_weights, fit_curve, ols, wmean, wmedian

from conftest import requires_mps


@requires_mps
def test_weighted_median_and_mean(mps):
    v = torch.tensor([[1.0, 2.0, 3.0, 4.0, float("nan")]], device=mps)
    w = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 3.0, 1.0, 5.0], [5.0, 0.0, 0.0, 1.0, 0.0]], device=mps)
    assert wmedian(v, w).cpu().flatten().tolist() == [2.0, 3.0, 1.0]  # lower weighted median, NaN ignored
    assert wmean(v, w).cpu().flatten().tolist() == pytest.approx([2.5, 3.25, 1.5])
    sidx = np.array([0, 0, 1, 2])
    bw = bootstrap_weights(sidx, 3, B=4, seed=0, device=mps).cpu()
    assert bw.shape == (5, 4) and torch.equal(bw[0], torch.ones(4))
    assert torch.equal(bw[1:, 0], bw[1:, 1])  # tokens of the same text share its weight
    assert torch.allclose(bw[1:, [0, 2, 3]].sum(1), torch.full((4,), 3.0))  # 3 texts drawn per replicate


def test_fits_recover_known_laws():
    L = 30
    t = np.arange(1, L + 1)
    power = (3.0 * t ** 1.5)[None, :].repeat(5, 0)
    f = fit_curve(t, power, L)
    assert f["exponent"] == pytest.approx(1.5, abs=1e-9) and f["r2_loglog"] == pytest.approx(1.0)
    assert f["exponent_first_half"] == pytest.approx(1.5) and f["exponent_second_half"] == pytest.approx(1.5)
    expo = (2.0 * np.exp(0.2 * t))[None, :].repeat(5, 0)
    g = fit_curve(t, expo, L)
    assert g["exp_rate"] == pytest.approx(0.2, abs=1e-9) and g["r2_semilog"] == pytest.approx(1.0)
    assert g["r2_semilog"] > g["r2_loglog"] and g["exponent_second_half"] > g["exponent_first_half"]
    k, c, r2 = ols(np.array([0.0, 1.0, 2.0, 3.0]), np.array([1.0, 3.0, 5.0, np.nan]))
    assert (k, c, r2) == pytest.approx((2.0, 1.0, 1.0))
