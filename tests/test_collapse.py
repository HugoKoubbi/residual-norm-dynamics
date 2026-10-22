"""Collapse metrics on synthetic token clouds with known answers, and the report's derived quantities."""

import math

import numpy as np
import pytest
import torch
from torch import nn

from prenorm_probe.collapse import CollapseRecorder, _orthogonal_iteration
from prenorm_probe.collapse_report import ModelCollapse, phase_slopes, sublayer_contributions

from conftest import make_sites, requires_mps


def _run(x: torch.Tensor, ids, cls_cur, cls_next, example=False):
    """One sequence through a single Identity site; returns the recorder."""
    m = nn.Identity()
    cls_cur, cls_next = np.array(cls_cur), np.array(cls_next)
    rec = CollapseRecorder(make_sites([m]), x.shape[-1], {0: 0} if example else {}, cls_cur, cls_next,
                           np.ones(len(cls_cur)), np.ones(len(cls_next)), x.device, seed=0)
    with rec:
        rec.begin(np.array(ids), is_example=example)
        m(x)
        rec.end()
    return rec


@pytest.mark.mps
@requires_mps
def test_mean_cosine_and_participation_ratio(mps):
    # Position 0 is ignored; tokens 1..3 are e1, 5·e1, e2 (lengths must not matter).
    x = torch.tensor([[[9.0, 9.0, 9.0], [1.0, 0, 0], [5.0, 0, 0], [0, 2.0, 0]]], device=mps)
    rec = _run(x, [7, 1, 1, 2], [1], [1])
    assert rec.rows["mean_cos"][0][0].item() == pytest.approx(1 / 3)       # pairs: 1, 0, 0
    assert rec.rows["pr_centered"][0][0].item() == pytest.approx(1.0)      # differences along one line
    assert rec.rows["mean_dir_share"][0][0].item() == pytest.approx(5 / 9)
    u = np.array([2 / math.sqrt(5), 2 / math.sqrt(5), 1 / math.sqrt(5)])
    assert np.allclose(rec.cos_to_mean[0][0].cpu().numpy(), u, atol=1e-6)
    # With position 0: average of the off-diagonal cosines of all four tokens.
    U = torch.nn.functional.normalize(x[0], dim=-1)
    G = U @ U.T
    expect0 = (G.sum() - 4) / 12
    assert rec.rows["mean_cos_with0"][0][0].item() == pytest.approx(expect0.item(), rel=1e-6)


@pytest.mark.mps
@requires_mps
def test_orthonormal_tokens(mps):
    # n orthonormal tokens: mean cosine 0; centred cloud has n−1 equal variances -> participation ratio n−1.
    n = 5
    x = torch.cat([torch.ones(1, n, device=mps), torch.eye(n, device=mps)])[None]
    rec = _run(x, list(range(n + 1)), [1], [1], example=True)
    assert rec.rows["mean_cos"][0][0].item() == pytest.approx(0.0, abs=1e-7)
    assert rec.rows["pr_centered"][0][0].item() == pytest.approx(n - 1, rel=1e-5)
    ex = rec.example[0]
    assert ex["cos_matrix"].shape == (n + 1, n + 1)
    assert ex["pca_total"].item() == pytest.approx(n - 1, rel=1e-5)            # trace of I − 11ᵀ/n
    assert np.allclose(ex["pca_var"].cpu().numpy(), [1.0, 1.0], atol=1e-4)


@pytest.mark.mps
@requires_mps
def test_nc1_known_ratio_and_nc2_simplex(mps):
    # Two classes (token ids 1 and 2) at ±θ around +e1 and −e1: within = sin²θ, between = cos²θ -> tan²θ.
    th = 0.3
    c, s = math.cos(th), math.sin(th)
    x = torch.tensor([[[1.0, 1.0], [c, s], [c, -s], [-c, s], [-c, -s]]], device=mps)
    rec = _run(x, [0, 1, 1, 2, 2], [1, 2], [1, 2])
    st = rec.class_stats()
    assert st["nc1_cur"][0].item() == pytest.approx(math.tan(th) ** 2, rel=1e-5)
    assert st["nc2_equinorm_cur"][0].item() == pytest.approx(0.0, abs=1e-6)
    assert st["nc2_cos_mean_cur"][0].item() == pytest.approx(-1.0, abs=1e-6)  # simplex for K = 2
    assert st["nc2_simplex_cos_cur"][0].item() == pytest.approx(-1.0)
    assert int(st["n_tokens_cur"].item()) == 4
    assert torch.isfinite(st["nc1_cur_shuffled"]).all()


@pytest.mark.mps
@requires_mps
def test_nc1_identical_within_class(mps):
    # Every occurrence of a token is the same vector -> no spread inside classes (current and next token).
    e1, e2 = [1.0, 0.0], [0.0, 1.0]
    x = torch.tensor([[[1.0, 1.0], e1, e2, e1, e2, e1, e2]], device=mps)
    rec = _run(x, [9, 1, 2, 1, 2, 1, 2], [1, 2], [1, 2])
    st = rec.class_stats()
    assert st["nc1_cur"][0].item() == pytest.approx(0.0, abs=1e-6)
    assert st["nc1_next"][0].item() == pytest.approx(0.0, abs=1e-6)
    assert int(st["n_tokens_next"].item()) == 5                                 # last token has no next token


@pytest.mark.mps
@requires_mps
def test_orthogonal_iteration(mps):
    G = torch.diag(torch.tensor([1.0, 5.0, 3.0, 0.5], device=mps))
    lam, Q = _orthogonal_iteration(G, 2)
    assert np.allclose(lam.cpu().numpy(), [5.0, 3.0], atol=1e-4)
    assert abs(Q[1, 0].item()) == pytest.approx(1.0, abs=1e-4)


def _fake_model(L=4, values=None, block_types=None):
    types = []
    for ell in range(L):
        types += ["pre_attn", "pre_mlp"]
    types.append("pre_final")
    layer = np.array([ell for ell in range(L) for _ in range(2)] + [L])
    depth = (layer + np.where(np.array(types) == "pre_mlp", 0.5, 0.0)) / L
    S = len(types)
    v = np.arange(S, dtype=float) ** 2 if values is None else values
    z = {"mean_cos": np.tile(v[:, None], (1, 3)), "site_type": np.array(types), "site_layer": layer}
    block = np.array([t != "pre_mlp" for t in types])
    return ModelCollapse("x/y", "GPT-2", "1M", 1, L, 8, "test", "float32", "run", z, depth, block, block_types)


def test_sublayer_contributions_add_up():
    m = _fake_model()
    da, a, dm, b, kind = sublayer_contributions(m)
    v = m.z["mean_cos"].mean(1)
    assert a.sum() + b.sum() == pytest.approx(v[-1] - v[0])
    assert np.allclose(da, [0, 0.25, 0.5, 0.75]) and np.allclose(dm, [0.125, 0.375, 0.625, 0.875])
    assert np.allclose(a, [1, 5, 9, 13]) and list(kind) == ["attention"] * 4
    hyb = _fake_model(block_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"])
    assert list(sublayer_contributions(hyb)[4]) == ["linear_attention"] * 3 + ["full_attention"]


def test_phase_slopes_piecewise_line():
    # Block-input values piecewise linear in relative depth: slope 0 then 1 then 3 (per unit depth).
    L = 20
    m = _fake_model(L=L, values=np.zeros(2 * L + 1))
    s = m.depth
    vals = np.where(s < 0.25, 0.0, np.where(s < 0.75, s - 0.25, 0.5 + 3 * (s - 0.75)))
    sl = phase_slopes(m, vals, (0.25, 0.75))
    assert np.allclose(sl, [0.0, 0.1, 0.3], atol=1e-9)                          # per 10% of the depth


@pytest.mark.mps
@requires_mps
def test_grad_recorder_matches_autograd(mps):
    """Gradients captured at the norm inputs equal autograd's gradient of the residual stream (skip + branch)."""
    from prenorm_probe.backward import GradRecorder

    torch.manual_seed(0)
    d, T = 8, 5
    norms = [nn.LayerNorm(d).to(mps) for _ in range(3)]
    lins = [nn.Linear(d, d).to(mps) for _ in range(2)]
    rec = GradRecorder(make_sites(norms, types=["pre_attn", "pre_mlp", "pre_final"]), mps)
    x0 = torch.randn(1, T, d, device=mps, requires_grad=True)
    with rec:
        rec.begin(T)
        x1 = x0 + lins[0](torch.tanh(norms[0](x0)))
        x2 = x1 + lins[1](torch.tanh(norms[1](x1)))
        loss = norms[2](x2).pow(3).sum()
        x1.retain_grad()
        x2.retain_grad()
        loss.backward()
    for s, x in enumerate((x0, x1, x2)):
        g = x.grad[0]
        assert torch.allclose(rec.cur["g_l2"][s], g.norm(dim=-1), rtol=1e-5)
        xhat = x[0].detach() / x[0].detach().norm(dim=-1, keepdim=True)
        assert torch.allclose(rec.cur["g_radial"][s], (g * xhat).sum(-1), rtol=1e-4, atol=1e-6)
        assert torch.allclose(rec.cur["x_l2"][s], x[0].detach().norm(dim=-1))
    cos01 = torch.nn.functional.cosine_similarity(x0.grad[0], x1.grad[0], dim=-1)
    assert torch.allclose(rec.cur["g_cos_step"][0], cos01, atol=1e-5)
    assert torch.isnan(rec.cur["g_cos_step"][2]).all() and rec.order_breaks == 0
    assert rec.calls_fwd == 3 and rec.calls_bwd == 3
