"""Shared fixtures. Tensor/model tests run on MPS only; elsewhere they are skipped
with an explicit reason (a skip is not evidence of Mac validation)."""

import json

import pytest
import torch

from prenorm_probe.adapters import Site
from prenorm_probe.config import REPO_ROOT

MPS_AVAILABLE = bool(torch.backends.mps.is_built() and torch.backends.mps.is_available())
requires_mps = pytest.mark.skipif(
    not MPS_AVAILABLE,
    reason="PyTorch MPS is unavailable: tensor/model tests are MPS-only and no CPU substitute is run. "
           "This skip is NOT evidence of Mac validation.",
)
LOCK_PATH = REPO_ROOT / "models.lock.json"


@pytest.fixture
def mps():
    if not MPS_AVAILABLE:
        pytest.skip("MPS unavailable")
    return torch.device("mps")


def locked_entry(model_id: str) -> dict:
    if not LOCK_PATH.exists():
        pytest.skip("models.lock.json missing; run prenorm-download first")
    entry = json.loads(LOCK_PATH.read_text())["models"].get(model_id)
    if entry is None:
        pytest.skip(f"{model_id} not downloaded/locked")
    return entry


def make_sites(modules, width=None, types=None):
    """Sites over arbitrary modules, for synthetic recorder tests."""
    sites = []
    for i, m in enumerate(modules):
        st = types[i] if types else ("pre_attn" if i == 0 else "pre_mlp")
        sites.append(Site(index=i, site_id=f"s{i}", site_type=st, layer=i, module_path=f"m{i}",
                          module_class=type(m).__name__, norm_kind="test", eps=None,
                          scale_parameterization="n/a", module=m))
    return sites
