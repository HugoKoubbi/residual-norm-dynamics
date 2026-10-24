"""Embedding statistics on synthetic clouds with known answers."""

import numpy as np
import pytest
import torch

from conftest import requires_mps
from prenorm_probe import embeddings as E


@pytest.mark.mps
@requires_mps
def test_isotropic_cloud(mps, monkeypatch):
    monkeypatch.setattr(E, "CHUNK", 1000)                      # several chunks
    torch.manual_seed(0)
    V, d = 6000, 64
    W = torch.randn(V, d)
    st = E.embedding_stats(W, V, mps)
    assert abs(st["mean_cos"]) < 0.01 and st["mean_dir_share"] < 0.01
    assert st["pr"] == pytest.approx(st["pr_isotropic"], rel=0.05)    # d / (1 + d/V)
    assert np.allclose(st["norms"], W.norm(dim=1).numpy(), rtol=1e-5)


@pytest.mark.mps
@requires_mps
def test_shared_direction_and_padding_rows(mps):
    torch.manual_seed(0)
    V, d = 4000, 32
    offset = torch.zeros(d)
    offset[0] = 3.0
    W = torch.randn(V, d) / np.sqrt(d) * 3.0 + offset           # unit-scale noise around a common offset of norm 3
    st = E.embedding_stats(torch.cat([W, torch.zeros(10, d)]), V, mps)   # padding rows are ignored
    exact = (W / W.norm(dim=1, keepdim=True)).sum(0).square().sum().item()
    assert st["mean_cos"] == pytest.approx((exact - V) / (V * (V - 1)), rel=1e-4)
    assert st["mean_cos"] > 0.4 and len(st["norms"]) == V
