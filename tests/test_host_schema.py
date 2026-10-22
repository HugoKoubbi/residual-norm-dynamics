"""Pure file/schema/config checks (host only; no tensors on a device)."""

import json

import numpy as np
import pytest

import prenorm_probe.device as device_mod
from prenorm_probe.config import DEFAULTS, _merge, validate_config
from prenorm_probe.data import filter_rows, load_corpus, select_rows
from prenorm_probe.results import read_token_norms, write_token_norms


def _arrays(S=3, N=5):
    return {
        "l2": np.ones((S, N), np.float32), "activation_nonfinite_count": np.zeros((S, N), np.int32),
        "sample_index": np.zeros(N, np.int64), "position": np.arange(N), "input_ids": np.arange(N),
        "is_special": np.zeros(N, bool),
    }


def test_npz_roundtrip_without_pickle(tmp_path):
    p = tmp_path / "token_norms.npz"
    write_token_norms(p, _arrays())
    out = read_token_norms(p)
    assert out["l2"].dtype == np.float32 and out["l2"].shape == (3, 5)
    with np.load(p, allow_pickle=False) as z:
        assert all(z[k].dtype != object for k in z.files)


def test_npz_rejects_misaligned_token_axis(tmp_path):
    a = _arrays()
    a["position"] = np.arange(4)
    with pytest.raises(ValueError):
        write_token_norms(tmp_path / "x.npz", a)


def test_filter_and_selection_rule():
    rows = ["", " = Heading = ", " = = Sub = = ", "short text", "x" * 300, "  " + "y" * 256 + "  "]
    kept = filter_rows(rows, 256)
    assert [i for i, _ in kept] == [4, 5] and kept[1][1] == "y" * 256
    sel = select_rows([(i, str(i)) for i in range(100)], 10, seed=0)
    assert [i for i, _ in sel] == sorted(i for i, _ in sel) and len({i for i, _ in sel}) == 10
    assert sel == select_rows([(i, str(i)) for i in range(100)], 10, seed=0)
    with pytest.raises(ValueError, match="not changed silently"):
        select_rows(kept, 3, seed=0)


def test_corpus_validation(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text(json.dumps({"id": "a", "text": "t"}) + "\n" + json.dumps({"id": "a", "text": "u"}) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_corpus(p)


def _cfg(**over):
    cfg = _merge(DEFAULTS, {"name": "t", "models": ["openai-community/gpt2"], "corpus": {"path": "x.jsonl"}})
    cfg.update(over)
    return cfg


@pytest.mark.parametrize("over", [{"device": "cpu"}, {"model_dtype": "float16"}, {"model_dtype": "float64"},
                                  {"use_cache": True}, {"attention": "sdpa"}, {"sites": ["pre_attn"]}])
def test_config_rejects_unsupported_settings(over):
    validate_config(_cfg())
    with pytest.raises(ValueError):
        validate_config(_cfg(**over))


def test_no_cpu_substitute_when_mps_unavailable(monkeypatch):
    monkeypatch.setattr(device_mod.torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(device_mod.MPSUnavailableError):
        device_mod.require_mps()


def test_fallback_env_rejected(monkeypatch):
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    with pytest.raises(RuntimeError, match="forbidden"):
        device_mod.enforce_fallback_policy()


def test_cuda_profile_fails_visibly_without_cuda(monkeypatch):
    monkeypatch.setattr(device_mod.torch.cuda, "is_available", lambda: False)
    with pytest.raises(device_mod.CUDAUnavailableError):
        device_mod.require_device("cuda")
    with pytest.raises(ValueError):
        device_mod.require_device("cpu")


def test_low_precision_requires_validation_proxies():
    with pytest.raises(ValueError, match="dtype_validation"):
        validate_config(_cfg(model_dtype="bfloat16"))
    with pytest.raises(ValueError, match="missing"):
        validate_config(_cfg(model_dtype="bfloat16", dtype_validation={"proxies": {"other/model": "x/y"}}))
    validate_config(_cfg(model_dtype="bfloat16",
                         dtype_validation={"proxies": {"openai-community/gpt2": "openai-community/gpt2"}}))


def test_dtype_report_matching(tmp_path):
    import json as _json

    from prenorm_probe.dtype_validation import find_passing_dtype_report

    cfg = _cfg(model_dtype="bfloat16", dtype_report_dir=str(tmp_path), device="mps")
    pk = {"torch": "2.14.0", "transformers": "5.17.0"}

    def write(name, **kw):
        d = tmp_path / name
        d.mkdir()
        rep = {"status": "passed", "proxy": "a/b", "dtype": "bfloat16", "device": "mps", "packages": pk}
        rep.update(kw)
        (d / "report.json").write_text(_json.dumps(rep))

    assert find_passing_dtype_report(cfg, "a/b", pk) is None
    write("a__b_bfloat16_mps_20260101-000000", status="failed")
    write("a__b_bfloat16_mps_20260101-000001", packages={"torch": "2.13.0", "transformers": "5.17.0"})
    assert find_passing_dtype_report(cfg, "a/b", pk) is None
    write("a__b_bfloat16_mps_20260101-000002")
    assert find_passing_dtype_report(cfg, "a/b", pk).parent.name.endswith("000002")
    assert find_passing_dtype_report(dict(cfg, device="cuda"), "a/b", pk) is None
