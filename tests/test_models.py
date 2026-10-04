"""Checks 3, 4 and the hybrid part of 6 on real locked checkpoints, on MPS."""

import pytest
import torch

from prenorm_probe.adapters import REGISTRY, excluded_internal_norms, resolve_sites
from prenorm_probe.check_model import continuity_check, isolation_check, text_route_reference, wrapper_agreement
from prenorm_probe.load_models import load_model, release
from prenorm_probe.measure import NormRecorder, measure_batch

from conftest import locked_entry, requires_mps

pytestmark = [pytest.mark.mps, pytest.mark.model, requires_mps]

TEXT = "The lighthouse keeper wrote the tide tables by hand each evening."
# Hooks only read inputs, so the instrumented forward should be bit-identical. The documented
# float32 tolerance is atol=1e-6, rtol=0 in case a future kernel reorders work between calls.
NONINTERFERENCE_ATOL = 1e-6


@pytest.fixture
def gpt2():
    loaded = load_model("openai-community/gpt2", locked_entry("openai-community/gpt2"))
    yield loaded
    release(loaded)


def test_gpt2_noninterference_and_cleanup(gpt2, mps):
    sm = resolve_sites(gpt2.model, gpt2.spec)
    ids = torch.tensor([gpt2.tokenizer(TEXT, add_special_tokens=False)["input_ids"]], device=mps)
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        ref = sm.backbone(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True).last_hidden_state
        with NormRecorder(sm.sites, sm.width) as rec:
            bm, hooked = measure_batch(sm.backbone, ids, mask, rec, return_last_hidden_state=True)
            assert rec.total_hook_calls == len(sm.sites) == 25
        assert torch.allclose(hooked, ref, atol=NONINTERFERENCE_ATOL, rtol=0)
        assert rec.hooks_attached() == 0
        assert all(not s.module._forward_pre_hooks for s in sm.sites)
        # A later uninstrumented forward adds no calls.
        sm.backbone(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True)
        assert rec.total_hook_calls == 25
        # Hooks are removed after an exception inside the forward, too.
        with pytest.raises(Exception):
            with NormRecorder(sm.sites, sm.width) as rec2:
                measure_batch(sm.backbone, ids[:, :0], mask[:, :0], rec2)  # empty input fails in the model
        assert rec2.hooks_attached() == 0
        assert all(not s.module._forward_pre_hooks for s in sm.sites)
    assert bm.l2.shape == (25, 1, ids.shape[1])


@pytest.mark.parametrize("model_id", list(REGISTRY))
def test_real_architecture_sites(model_id, mps):
    entry = locked_entry(model_id)
    loaded = load_model(model_id, entry)
    try:
        spec = loaded.spec
        sm = resolve_sites(loaded.model, spec)
        L = spec.num_layers
        assert len(sm.sites) == 2 * L + 1 and sm.num_layers == L and sm.width == spec.width
        first = "pre_mixer" if spec.hybrid else "pre_attn"
        expected_order = [f"{t}.{ell:02d}" for ell in range(L) for t in (first, "pre_mlp")] + ["pre_final"]
        assert [s.site_id for s in sm.sites] == expected_order
        assert [s.layer for s in sm.sites][-1] == L
        paths = [s.module_path for s in sm.sites]
        assert not any("q_norm" in p or "k_norm" in p or "linear_attn.norm" in p for p in paths)
        if spec.family == "qwen3":
            assert any(n.endswith("self_attn.q_norm") for n in excluded_internal_norms(loaded.model))
        if spec.hybrid:
            bts = [s.block_type for s in sm.sites if s.site_type == "pre_mixer"]
            assert set(bts) == {"linear_attention", "full_attention"}
            assert bts == list(loaded.model.config.layer_types)
            assert sm.sites[0].scale_parameterization.startswith("gamma = 1 + weight")

        ids = torch.tensor([loaded.tokenizer(TEXT, add_special_tokens=False)["input_ids"]], device=mps)
        mask = torch.ones_like(ids)
        with torch.inference_mode(), NormRecorder(sm.sites, sm.width) as rec:
            bm = measure_batch(sm.backbone, ids, mask, rec)
        assert bm.l2.shape == (2 * L + 1, 1, ids.shape[1]) and bm.l2.device.type == "mps"
        assert torch.isfinite(bm.l2).all()

        with torch.inference_mode():
            cont = continuity_check(sm, ids, mask)
        assert all(t.device.type == "mps" for t in cont.pop("site_inputs").values())
        assert cont["passed"], cont["per_boundary_max_abs_diff"]

        if spec.hybrid:
            iso = isolation_check(sm, loaded.tokenizer, mps)
            assert iso["passed"], iso
            text_ref = text_route_reference(sm, entry["snapshot_path"], ids, mask)
            assert text_ref["text_route_vs_checkpoint"]["passed"], text_ref["text_route_vs_checkpoint"]
            del sm
            release(loaded)
            agree = wrapper_agreement(model_id, entry, {"model_dtype": "float32", "attention": "eager", "device": "mps"},
                                      ids, mask, text_ref)
            assert agree["passed"], {k: v for k, v in agree.items() if k != "wrapper_loading_info"}
    finally:
        release(loaded)


def test_gpt2_right_padding_matches_unpadded(gpt2, mps):
    """A right-padded batch gives the same eligible-token norms as separate unpadded forwards."""
    from prenorm_probe.data import TokenizedSample, make_batches
    from prenorm_probe.measure import select_eligible

    tok = gpt2.tokenizer
    sm = resolve_sites(gpt2.model, gpt2.spec)
    texts = [TEXT, "Short one."]
    samples = [TokenizedSample(i, f"s{i}", None, tok(t, add_special_tokens=False)["input_ids"], 0)
               for i, t in enumerate(texts)]
    batch = make_batches(samples, 2, pad_id=tok.eos_token_id, special_ids=set(tok.all_special_ids))[0]
    with torch.inference_mode(), NormRecorder(sm.sites, sm.width) as rec:
        padded = select_eligible(measure_batch(sm.backbone, torch.from_numpy(batch.input_ids).to(mps),
                                               torch.from_numpy(batch.attention_mask).to(mps), rec))
        singles = []
        for s in samples:
            ids = torch.tensor([s.input_ids], device=mps)
            singles.append(select_eligible(measure_batch(sm.backbone, ids, torch.ones_like(ids), rec))["l2"])
    assert padded["l2"].shape[1] == sum(s.length for s in samples)
    assert torch.allclose(padded["l2"], torch.cat(singles, dim=1), rtol=1e-4, atol=1e-4)
