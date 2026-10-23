import numpy as np
import pytest
import torch

from prenorm_probe.certainty import BoundaryRecorder, distribution_metrics, select_positions


def test_position_selection():
    a = select_positions(15, 8, 3)
    np.testing.assert_array_equal(a, select_positions(15, 8, 3))
    assert len(np.unique(a)) == 8 and a.min() >= 1 and a.max() <= 13
    np.testing.assert_array_equal(select_positions(4, 8, 0), [1, 2])
    assert select_positions(2, 8, 0).size == 0


def test_distribution_limits_and_targets(mps):
    logits = torch.zeros(2, 32, device=mps)
    targets = torch.tensor([1, 2], device=mps)
    r = distribution_metrics(logits, targets, logits.log_softmax(-1))
    torch.testing.assert_close(r['entropy'], torch.full((2,), np.log(32), device=mps))
    torch.testing.assert_close(r['top1'], torch.full((2,), 1/32, device=mps))
    torch.testing.assert_close(r['certainty'], torch.zeros(2, device=mps))
    torch.testing.assert_close(r['js_final'], torch.zeros(2, device=mps))
    logits[0, 1] = 50
    logits[1, 2] = 50
    r = distribution_metrics(logits, targets, torch.zeros_like(logits).log_softmax(-1))
    assert torch.all(r['accuracy'] == 1) and torch.all(r['entropy'] < 1e-15)
    assert torch.all(r['js_final'] > 0) and torch.all(r['js_final'] <= np.log(2))


def test_hooks_final_layer_and_cleanup(mps):
    from transformers import GPT2Config, GPT2LMHeadModel
    from prenorm_probe.adapters import resolve_sites
    model = GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=2, n_embd=16, vocab_size=32,
                                      attn_implementation='eager')).to(mps).eval()
    sm = resolve_sites(model)
    rec = BoundaryRecorder(sm.sites)
    ids = torch.tensor([[1, 2, 3, 4, 5]], device=mps)
    with torch.inference_mode(), rec:
        rec.begin(torch.tensor([1, 3], device=mps))
        native = model(ids, use_cache=False).logits[0, [1, 3]]
        rec.active = False
        lens = model.lm_head(model.transformer.ln_f(rec.states[-1]))
        torch.testing.assert_close(lens, native)
        assert len(rec.states) == 3
    assert not rec.handles
    assert all(not s.module._forward_pre_hooks for s in rec.sites)


def test_depth_confound_removed():
    from prenorm_probe.certainty_report import associations, stable_onset
    rng = np.random.default_rng(1)
    trend = np.arange(30)[:, None]
    x = trend + rng.normal(size=(30, 200)) * .1
    y = trend + rng.normal(size=(30, 200)) * .1
    r = associations(x, y)
    assert r[0] > .99
    assert np.max(np.abs(r[1:])) < .05
    np.testing.assert_array_equal(stable_onset(np.array([[1, 0], [0, 1], [1, 1]])), [2, 1])


def test_crossing_interpolates_and_skips_layer_zero():
    from prenorm_probe.certainty_report import crossing
    y = np.array([1.0, 0.0, 0.2, 0.6, 1.0])            # layer 0 (copying) is ignored by start=1
    assert crossing(y, .5, start=1) == pytest.approx(2.75)
    assert crossing(np.array([.7, .7, .3, .1]), .5, start=2, rising=False) == pytest.approx(1.5)
    assert crossing(np.zeros(4), 1.0, start=1) == 3.0   # never reached: last layer


def test_emergence_and_phase_slopes():
    from prenorm_probe.certainty_report import emergence, phase_slopes
    L = 20
    s = np.arange(L + 1) / L
    acc = np.clip((s - .6) / .4, 0, 1) * .4              # zero until 60% of depth, then linear to 0.4
    curves = {'accuracy': acc, 'entropy': 3 - 2 * acc, 'rms': np.exp(2 * s), 'js_final': .6 * (1 - acc / .4),
              'top1': .2 + acc, 'copy_rate': np.r_[1.0, np.zeros(L)]}
    m = {'num_layers': L, 'curves': {k: (v, v, v) for k, v in curves.items()}}
    e = emergence(m)
    assert e['s_acc50'] == pytest.approx(.8)             # half of 0.4 reached at 80% of depth
    assert e['s_js50'] == pytest.approx(.8)
    assert e['s_norm50'] == pytest.approx(.525)          # log-norm linear from block 1 (s = .05) to 1
    assert e['tied_copy'] and e['last_daccuracy'] > 0
    sl = phase_slopes(m, 'accuracy', (.3, .6))
    assert sl[0] == pytest.approx(0) and sl[1] == pytest.approx(0) and sl[2] == pytest.approx(.1)
