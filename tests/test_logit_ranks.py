"""Rank profiles: grid, sorted log-probabilities and the log-log power-law fit."""

import numpy as np
import pytest
import torch

from conftest import requires_mps
from prenorm_probe.logit_ranks import rank_grid, sorted_logp
from prenorm_probe.logit_ranks_report import fit_rows, text_bootstrap


def test_rank_grid():
    r = rank_grid(50257)
    assert r[0] == 1 and r[-1] == 50257 and np.all(np.diff(r) > 0) and 40 <= len(r) <= 64


def test_fit_recovers_a_power_law():
    ranks = rank_grid(10000)
    s, a = 1.4, -1.2
    logp = a - s * np.log(ranks.astype(float))
    est_s, est_a, r2 = fit_rows(ranks, np.stack([logp, logp]), (1, 1000))
    assert np.allclose(est_s, s) and np.allclose(est_a, a) and np.allclose(r2, 1.0)


@pytest.mark.mps
@requires_mps
def test_sorted_logp_is_shift_invariant_and_scales_with_temperature(mps):
    torch.manual_seed(0)
    V = 5000
    ranks0 = torch.as_tensor(rank_grid(V) - 1, device=mps)
    # A Zipf distribution with exponent 1.5, in random token order.
    zipf = -1.5 * torch.log(torch.arange(1, V + 1, dtype=torch.float32, device=mps))
    z = zipf[torch.randperm(V, device=mps)]
    lp = sorted_logp(z[None], ranks0)
    assert torch.allclose(lp, sorted_logp(z[None] + 123.0, ranks0), atol=1e-4)   # logits defined up to a constant
    s, _, r2 = fit_rows(rank_grid(V), lp.cpu().numpy(), (1, 1000))
    assert s[0] == pytest.approx(1.5, rel=1e-4) and r2[0] == pytest.approx(1.0)
    s2, _, _ = fit_rows(rank_grid(V), sorted_logp(2 * z[None], ranks0).cpu().numpy(), (1, 1000))
    assert s2[0] == pytest.approx(3.0, rel=1e-4)                                  # x -> 2x doubles the exponent


def test_text_bootstrap_equal_text_weight():
    vals = np.array([[1.0, 1.0, 1.0, 5.0]])                # text 0 has three positions, text 1 one
    mean, lo, hi = text_bootstrap(vals, np.array([0, 0, 0, 1]), B=200)
    assert mean[0] == pytest.approx(3.0) and lo[0] <= mean[0] <= hi[0]
