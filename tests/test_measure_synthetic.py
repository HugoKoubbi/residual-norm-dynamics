"""Checks 1, 2, 5, 6 of the brief on synthetic tensors and a tiny explicit pre-norm model."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from prenorm_probe.adapters import Site
from prenorm_probe.analyze import derived_quantities, masked_stats, nan_quantile
from prenorm_probe.data import TokenizedSample, make_batches
from prenorm_probe.measure import (
    MeasurementError, NormRecorder, first_numerical_failure, measure_batch, select_eligible,
)

from conftest import make_sites, requires_mps

pytestmark = [pytest.mark.mps, requires_mps]


def _record(modules, inputs, mask, width):
    """Call each module on its input inside one recorder batch."""
    with NormRecorder(make_sites(modules), width) as rec:
        rec.begin_batch(mask)
        for m, x in zip(modules, inputs):
            m(x)
        return rec.end_batch()


# ---- 1. known tensor ----------------------------------------------------------
def test_known_tensor(mps):
    a, b = nn.Identity(), nn.Identity()
    x = torch.tensor([[[3.0, 4.0], [0.0, 0.0]]], device=mps)  # [B=1, T=2, d=2]
    mask = torch.ones(1, 2, dtype=torch.long, device=mps)
    bm = _record([a, b], [x, 2 * x], mask, width=2)
    assert bm.l2.shape == (2, 1, 2) and bm.l2.device.type == "mps"
    sel = select_eligible(bm)
    assert sel["l2"].shape == (2, 2)
    assert torch.equal(sel["l2"][0].cpu(), torch.tensor([5.0, 0.0]))
    d = derived_quantities(sel["l2"], sel["activation_nonfinite"], 2, 1e-12)
    assert torch.allclose(d["rms"][0].cpu(), torch.tensor([5.0 / math.sqrt(2.0), 0.0]))
    # Amplification: token 0 doubles; token 1 has a zero initial norm, so its ratio is missing (not regularised).
    assert d["amp"][1, 0].item() == pytest.approx(2.0)
    assert not d["ratio_valid"][1, 1].item() and math.isnan(d["amp"][1, 1].item())
    assert torch.equal(sel["position"].cpu(), torch.tensor([0, 1]))
    # Squared velocity between the two sites: ||2x - x||^2 = ||x||^2 -> [25, 0].
    assert torch.equal(sel["dx2_step"].cpu(), torch.tensor([[25.0, 0.0]]))
    # Direction: 2x has the same direction as x (change 0); a zero vector has no direction (NaN, not 0).
    assert sel["du2_step"][0, 0].item() == pytest.approx(0.0, abs=1e-12)
    assert math.isnan(sel["du2_step"][0, 1].item())


def test_direction_change_known_angle(mps):
    a, b = nn.Identity(), nn.Identity()
    x = torch.tensor([[[3.0, 0.0], [1.0, 1.0]]], device=mps)
    y = torch.tensor([[[0.0, 7.0], [-2.0, -2.0]]], device=mps)  # 90 degrees; 180 degrees (scaled)
    bm = _record([a, b], [x, y], torch.ones(1, 2, dtype=torch.long, device=mps), width=2)
    du2 = select_eligible(bm)["du2_step"][0].cpu()
    assert torch.allclose(du2, torch.tensor([2.0, 4.0]), atol=1e-6)  # 2(1 - cos θ)


# ---- 2. correct side of the norm ------------------------------------------------
class TinyPreNorm(nn.Module):
    """Explicit pre-norm residual stack that traces (norm input, norm output) for every norm call."""

    def __init__(self, d=8, L=3, vocab=17):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.emb = nn.Embedding(vocab, d)
        self.ln1 = nn.ModuleList(nn.LayerNorm(d) for _ in range(L))
        self.ln2 = nn.ModuleList(nn.LayerNorm(d) for _ in range(L))
        self.attn = nn.ModuleList(nn.Linear(d, d) for _ in range(L))
        self.mlp = nn.ModuleList(nn.Linear(d, d) for _ in range(L))
        self.ln_f = nn.LayerNorm(d)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn(vocab, d, generator=g) * 5)
            for ln in [*self.ln1, *self.ln2, self.ln_f]:
                ln.weight.fill_(0.1)  # normalised outputs are far from the inputs' norms
        self.trace = []

    def forward(self, input_ids, attention_mask=None, **_):
        self.trace = []
        x = self.emb(input_ids)
        for l1, a, l2, m in zip(self.ln1, self.attn, self.ln2, self.mlp):
            n1 = l1(x)
            self.trace.append((x.clone(), n1.clone()))  # pre_attn: x_ell
            u = x + a(n1)
            n2 = l2(u)
            self.trace.append((u.clone(), n2.clone()))  # pre_mlp: u_ell
            x = u + m(n2)
        nf = self.ln_f(x)
        self.trace.append((x.clone(), nf.clone()))  # pre_final: x_L
        return SimpleNamespace(last_hidden_state=nf)


def test_correct_side_of_norm(mps):
    model = TinyPreNorm().to(mps).eval()
    L = len(model.ln1)
    sites = []
    for ell in range(L):
        for st, mod in (("pre_attn", model.ln1[ell]), ("pre_mlp", model.ln2[ell])):
            sites.append(Site(len(sites), f"{st}.{ell:02d}", st, ell, f"{st}{ell}", "LayerNorm", "LayerNorm",
                              1e-5, "gamma = weight", module=mod))
    sites.append(Site(len(sites), "pre_final", "pre_final", L, "ln_f", "LayerNorm", "LayerNorm", 1e-5,
                      "gamma = weight", module=model.ln_f))
    ids = torch.tensor([[1, 5, 9, 2]], device=mps)
    with torch.inference_mode(), NormRecorder(sites, 8) as rec:
        bm = measure_batch(model, ids, torch.ones_like(ids), rec)
    assert len(model.trace) == 2 * L + 1
    for i, (norm_in, norm_out) in enumerate(model.trace):
        expected = norm_in.square().sum(-1).sqrt()
        assert torch.allclose(bm.l2[i], expected, rtol=1e-6, atol=0)
        # The normalised output has a visibly different norm, so an output-hook mistake cannot pass.
        assert not torch.allclose(bm.l2[i], norm_out.square().sum(-1).sqrt(), rtol=0.1)
    # Velocity: consecutive-site and block-input finite differences of the residual vectors.
    states = [t[0] for t in model.trace]
    for i in range(len(states) - 1):
        assert torch.allclose(bm.dx2_step[i], (states[i + 1] - states[i]).square().sum(-1), rtol=1e-5)
    block_states = states[0::2]  # x_0, x_1, ..., x_L (pre_final)
    assert bm.dx2_block.shape[0] == L
    for ell in range(L):
        assert torch.allclose(bm.dx2_block[ell], (block_states[ell + 1] - block_states[ell]).square().sum(-1), rtol=1e-5)
    unit = [h / h.norm(dim=-1, keepdim=True) for h in states]
    for i in range(len(unit) - 1):
        assert torch.allclose(bm.du2_step[i], (unit[i + 1] - unit[i]).square().sum(-1), rtol=1e-4, atol=1e-6)
    ublock = unit[0::2]
    for ell in range(L):
        assert torch.allclose(bm.du2_block[ell], (ublock[ell + 1] - ublock[ell]).square().sum(-1), rtol=1e-4, atol=1e-6)


# ---- 5. padding and aggregation -------------------------------------------------
def test_padding_excluded_and_eos_pad_eligible(mps):
    a = nn.Identity()
    x = torch.ones(2, 4, 3, device=mps)
    x[1, 2:] = 1e30  # huge values at padded positions of row 1 (overflow if measured)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], device=mps)
    bm = _record([a], [x], mask, width=3)
    sel = select_eligible(bm)
    assert sel["l2"].shape == (1, 6)
    assert torch.isfinite(sel["l2"]).all()
    assert torch.allclose(sel["l2"], torch.full((1, 6), math.sqrt(3.0), device=mps))
    assert first_numerical_failure(sel["l2"], sel["activation_nonfinite"]) is None

    # EOS == PAD: a genuine EOS token is eligible; eligibility comes only from the mask.
    eos = 7
    samples = [TokenizedSample(0, "a", None, [3, 4, eos], 3), TokenizedSample(1, "b", None, [5], 1)]
    batch = make_batches(samples, 2, pad_id=eos, special_ids={eos})[0]
    assert batch.input_ids.tolist() == [[3, 4, eos], [5, eos, eos]]
    assert batch.attention_mask.tolist() == [[1, 1, 1], [1, 0, 0]]
    assert batch.attention_mask[0, 2] == 1 and batch.is_special[0, 2]


def test_energy_and_weighting(mps):
    # sample 0: one token with RMS 1; sample 1: three tokens with RMS 3.
    rms = torch.tensor([[1.0, 3.0, 3.0, 3.0]], device=mps)
    sidx = torch.tensor([0, 1, 1, 1], device=mps)
    mask = torch.ones_like(rms, dtype=torch.bool)
    st = masked_stats(rms, mask, sidx, 2, "rms")
    assert st["rms_mean_token_weighted"].item() == pytest.approx(2.5)
    assert st["rms_mean_of_sample_means"].item() == pytest.approx(2.0)
    e = masked_stats(rms * rms, mask, sidx, 2, "e")
    # Energy is averaged before the square root: sqrt(mean r^2) = sqrt(7) != mean r = 2.5.
    assert e["e_mean_token_weighted"].sqrt().item() == pytest.approx(math.sqrt(7.0))
    assert st["rms_std_population"].item() == pytest.approx(float(np.std([1, 3, 3, 3])))


def test_quantile_known_values(mps):
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0, float("nan")]], device=mps)
    q = nan_quantile(x, [0.0, 0.05, 0.5, 0.95, 1.0], dim=1)[:, 0].cpu()
    assert torch.allclose(q, torch.tensor([1.0, 1.15, 2.5, 3.85, 4.0]), atol=1e-6)
    r = torch.randn(3, 1001, device=mps)
    ours = nan_quantile(r, [0.05, 0.5, 0.95], dim=1)
    ref = torch.quantile(r, torch.tensor([0.05, 0.5, 0.95], device=mps), dim=1)
    assert torch.allclose(ours, ref, atol=1e-6)
    assert math.isnan(nan_quantile(torch.full((1, 3), float("nan"), device=mps), [0.5], dim=1).item())


# ---- 6. failure visibility ------------------------------------------------------
def test_nonfinite_activation_and_overflow_flagged(mps):
    a = nn.Identity()
    x = torch.ones(1, 3, 2, device=mps)
    x[0, 1, 0] = float("inf")
    x[0, 2] = 3e38  # finite activations whose squared norm overflows float32
    bm = _record([a], [x], torch.ones(1, 3, dtype=torch.long, device=mps), width=2)
    sel = select_eligible(bm)
    assert sel["activation_nonfinite"].cpu().tolist() == [[0, 1, 0]]
    assert not torch.isfinite(sel["l2"][0, 1]) and not torch.isfinite(sel["l2"][0, 2])
    bad = first_numerical_failure(sel["l2"], sel["activation_nonfinite"])
    assert bad is not None and bad[0].cpu().tolist() == [0, 1] and bad.shape[0] == 2


def test_missing_duplicate_and_device_mismatch(mps):
    a, b = nn.Identity(), nn.Identity()
    x = torch.ones(1, 2, 2, device=mps)
    mask = torch.ones(1, 2, dtype=torch.long, device=mps)
    with NormRecorder(make_sites([a, b]), 2) as rec:
        rec.begin_batch(mask)
        a(x)
        with pytest.raises(MeasurementError, match="not invoked"):
            rec.end_batch()
    with NormRecorder(make_sites([a, b]), 2) as rec:
        rec.begin_batch(mask)
        a(x)
        with pytest.raises(MeasurementError, match="more than once"):
            a(x)
    with NormRecorder(make_sites([a]), 2) as rec:
        rec.begin_batch(torch.ones(1, 2, dtype=torch.long))
        with pytest.raises(MeasurementError, match="expected mps"):
            a(torch.ones(1, 2, 2))  # CPU activation
    with NormRecorder(make_sites([a]), 3) as rec:
        rec.begin_batch(mask)
        with pytest.raises(MeasurementError, match="shape"):
            a(x)  # wrong width
    with pytest.raises(MeasurementError, match="Duplicate|distinct"):
        NormRecorder(make_sites([a, a]), 2)
    assert not a._forward_pre_hooks and not b._forward_pre_hooks


def test_hooks_removed_after_exception(mps):
    a = nn.Identity()
    with pytest.raises(RuntimeError, match="boom"):
        with NormRecorder(make_sites([a]), 2):
            assert len(a._forward_pre_hooks) == 1
            raise RuntimeError("boom")
    assert not a._forward_pre_hooks


# ---- norm evolution: log growth and the exact radial / angular split -----------------
def test_norm_evolution_identity_and_growth(mps):
    from prenorm_probe.analyze import norm_evolution_summary

    g = torch.Generator().manual_seed(1)
    L, N, d = 4, 50, 16
    xs = [torch.randn(N, d, generator=g) * (1.0 + 0.7 * ell) for ell in range(L + 1)]  # block inputs x_0..x_L
    mids = [0.5 * (xs[ell] + xs[ell + 1]) for ell in range(L)]                      # stand-ins for u_l
    seq = [v for ell in range(L) for v in (xs[ell], mids[ell])] + [xs[L]]
    site_rows = [{"site_id": f"s{i}", "site_type": ("pre_attn" if i % 2 == 0 else "pre_mlp") if i < 2 * L
                  else "pre_final", "layer": i // 2} for i in range(2 * L + 1)]
    l2 = torch.stack([v.norm(dim=-1) for v in seq])
    unit = [v / v.norm(dim=-1, keepdim=True) for v in xs]
    arrs = {
        "l2": l2.numpy(),
        "dx2_block": torch.stack([(xs[i + 1] - xs[i]).square().sum(-1) for i in range(L)]).numpy(),
        "du2_block": torch.stack([(unit[i + 1] - unit[i]).square().sum(-1) for i in range(L)]).numpy(),
    }
    pos = torch.arange(N, device=mps) % 10  # several position-0 tokens
    inp, steps, hist = norm_evolution_summary(arrs, site_rows, d, pos, 1e-12, mps)
    all_steps = [r for r in steps if r["group"] == "all_nonpad"]
    assert len(all_steps) == L and len([r for r in inp if r["group"] == "all_nonpad"]) == L + 1
    for ell, r in enumerate(all_steps):
        n0, n1 = xs[ell].norm(dim=-1), xs[ell + 1].norm(dim=-1)
        assert r["log_growth_median"] == pytest.approx(float(np.quantile(np.log((n1 / n0).numpy()), 0.5)), rel=1e-4)
        rad = (n1 - n0) ** 2
        dx2 = (xs[ell + 1] - xs[ell]).square().sum(-1)
        assert r["radial_share"] == pytest.approx(float(rad.sum() / dx2.sum()), rel=1e-4)
        assert r["radial_share"] + r["angular_share"] == pytest.approx(1.0, abs=1e-4)
        assert r["identity_max_rel_residual"] < 1e-5
        assert r["radial_fraction_median"] == pytest.approx(float(np.quantile((rad / dx2).numpy(), 0.5)), rel=1e-4)
    assert hist["fraction"].shape == (L + 1, len(hist["edges"]) - 1)
    assert np.allclose(hist["fraction"].sum(1), 1.0, atol=1e-5)
