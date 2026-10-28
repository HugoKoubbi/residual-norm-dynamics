"""Offline model/tokenizer loading from locked snapshots, and MPS placement.

* ``local_files_only=True`` from the recorded snapshot path (immutable SHA);
* ``trust_remote_code=False``, safetensors only, no quantization, no
  ``device_map``, no kernel replacement (``use_kernels=False``);
* ``attn_implementation="eager"``, explicit dtype, then the whole model on one
  explicit device (MPS: ``.to("mps")``; CUDA: ``device_map={"": "cuda"}``; never
  "auto", never offload), then an audit of every parameter and buffer.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

from .adapters import ModelSpec, spec_for
from .device import assert_module_on_device, empty_cache, require_device, resolve_dtype, synchronize


class LoadingError(RuntimeError):
    pass


@dataclass
class LoadedModel:
    model: nn.Module
    tokenizer: object
    spec: ModelSpec
    lock_entry: dict
    loader_route: str
    loading_info: dict
    device_audit: dict
    parameter_count: int
    load_seconds: float
    extra: dict = field(default_factory=dict)
    device_type: str = "mps"


def read_lock(lock_path: Path) -> dict:
    if not lock_path.exists():
        raise LoadingError(f"{lock_path} not found. Run prenorm-download --config <config> first.")
    return json.loads(lock_path.read_text())


def lock_entry_for(lock: dict, model_id: str) -> dict:
    entry = lock.get("models", {}).get(model_id)
    if entry is None:
        raise LoadingError(f"{model_id} is not in the lock file. Run prenorm-download for its configuration.")
    path = Path(entry["snapshot_path"])
    if entry["resolved_sha"] not in str(path):
        raise LoadingError(f"Snapshot path {path} does not match locked SHA {entry['resolved_sha']}.")
    missing = [f for f in entry["files"] if not (path / f).exists()]
    if missing:
        raise LoadingError(f"Locked snapshot for {model_id} is incomplete: {missing}")
    return entry


def _dtype_kwarg() -> str:
    """Resolve the dtype-loading keyword for the pinned Transformers version."""
    import inspect

    import transformers
    from transformers import PreTrainedModel

    major = int(transformers.__version__.split(".")[0])
    src = inspect.getsource(PreTrainedModel.from_pretrained)
    return "dtype" if (major >= 5 or '"dtype"' in src) else "torch_dtype"


_ALLOWED_UNEXPECTED = {
    # The multimodal Qwen3.5 checkpoint also stores a vision tower and a multi-token-prediction
    # head; the text-only class declares both as ignorable. Nothing else may be unexpected.
    "qwen3_5_text": [r"^mtp\.", r"^model\.visual\.", r"^visual\."],
    "qwen3_5_wrapper": [r"^mtp\."],
    "causal_lm": [r"\.attn\.bias$", r"\.attn\.masked_bias$"],
}


def _check_loading_info(info: dict, route: str) -> dict:
    clean = {k: sorted(map(str, v)) if isinstance(v, (list, set, tuple)) else str(v) for k, v in info.items()}
    missing = clean.get("missing_keys", [])
    mismatched = clean.get("mismatched_keys", [])
    unexpected = clean.get("unexpected_keys", [])
    errors = clean.get("error_msgs", [])
    allowed = [re.compile(p) for p in _ALLOWED_UNEXPECTED[route]]
    bad_unexpected = [k for k in unexpected if not any(p.search(k) for p in allowed)]
    problems = []
    if missing:
        problems.append(f"missing/reinitialised weights: {missing[:8]}")
    if mismatched:
        problems.append(f"shape-mismatched weights: {mismatched[:8]}")
    if bad_unexpected:
        problems.append(f"unexpected checkpoint weights (possible mapping failure): {bad_unexpected[:8]}")
    if errors:
        problems.append(f"loader errors: {errors[:4]}")
    clean["unexpected_keys_count"] = len(unexpected)
    clean["unexpected_keys_preview"] = unexpected[:20]
    clean.pop("unexpected_keys", None)
    clean["problems"] = problems
    if problems:
        raise LoadingError("Loading diagnostics failed: " + "; ".join(problems))
    return clean


def load_tokenizer(snapshot_path: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(snapshot_path, local_files_only=True, trust_remote_code=False)


def load_model(model_id: str, lock_entry: dict, model_dtype: str = "float32", attention: str = "eager",
               route: str | None = None, device: str = "mps", init: str = "pretrained", seed: int = 0) -> LoadedModel:
    """Load the locked snapshot and place the *whole* wrapper on the configured device.

    init="random": the same architecture, built from the snapshot's configuration and initialised by Transformers'
    own ``_init_weights`` for that class (``config.initializer_range``), after ``torch.manual_seed(seed)``; no
    weights are read. The parameters are created and initialised directly on the device."""
    device = require_device(device)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never fetch a newer model while measuring
    spec = spec_for(model_id)
    route = route or spec.loader
    dtype = resolve_dtype(model_dtype)
    snapshot = lock_entry["snapshot_path"]

    import transformers

    if route == "causal_lm":
        cls = transformers.AutoModelForCausalLM
    elif route == "qwen3_5_text":
        cls = transformers.Qwen3_5ForCausalLM
    elif route == "qwen3_5_wrapper":
        cls = transformers.Qwen3_5ForConditionalGeneration
    else:
        raise LoadingError(f"Unknown loader route {route!r}.")

    kwargs = {
        _dtype_kwarg(): dtype,
        "local_files_only": True,
        "trust_remote_code": False,
        "use_safetensors": True,
        "attn_implementation": attention,
        "output_loading_info": True,
        "use_kernels": False,
    }
    if device.type == "cuda":
        # One explicit device for every module (never "auto", never CPU offload): weights are
        # materialised directly on the GPU, avoiding a full float32 copy in host RAM (14B = 59 GB).
        # Not used on MPS: Transformers' threaded loading then runs concurrent bf16->float32 cast
        # copies on MPS, which hung (spinning in MetalShaderLibrary) with torch 2.14. On MPS the
        # model is built on the host and moved with .to("mps"), parameter by parameter.
        kwargs["device_map"] = {"": str(device)}
    t0 = time.perf_counter()
    if init == "random":
        cfg_cls = transformers.AutoConfig if route == "causal_lm" else cls.config_class
        config = cfg_cls.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
        torch.manual_seed(seed)
        build = cls.from_config if route == "causal_lm" else cls._from_config
        with torch.device(device):
            model = build(config, attn_implementation=attention, **{_dtype_kwarg(): dtype})
        loading_info = {"init": "random", "seed": seed, "initializer_range": getattr(config, "initializer_range", None),
                        "scheme": f"{type(model).__name__}._init_weights, transformers {transformers.__version__}"}
    else:
        model, info = cls.from_pretrained(snapshot, **kwargs)
        loading_info = _check_loading_info(info, route)
    if getattr(model, "_use_kernels", False):
        raise LoadingError("Hub kernels were enabled on the model; this project uses native implementations only.")
    if getattr(model, "is_gradient_checkpointing", False):
        model.gradient_checkpointing_disable()
    model.to(device)
    model.eval()
    synchronize(device)
    load_seconds = time.perf_counter() - t0
    audit = assert_module_on_device(model, device.type)
    wrong_dtype = {k: v for k, v in audit["parameter_dtypes"].items() if k != str(dtype)}
    if wrong_dtype:
        raise LoadingError(f"Parameters not in {dtype} after loading: {wrong_dtype}")
    attn_impl = getattr(model.config, "_attn_implementation", None)
    if attn_impl != attention:
        raise LoadingError(f"attn_implementation resolved to {attn_impl!r}, expected {attention!r}.")

    tokenizer = load_tokenizer(snapshot)
    param_count = sum(p.numel() for p in model.parameters())
    raw_cfg = json.loads((Path(snapshot) / "config.json").read_text())
    stored = raw_cfg.get("torch_dtype") or raw_cfg.get("dtype") or raw_cfg.get("text_config", {}).get("dtype")
    return LoadedModel(
        model=model, tokenizer=tokenizer, spec=spec, lock_entry=lock_entry, loader_route=route,
        loading_info=loading_info, device_audit=audit, parameter_count=int(param_count),
        load_seconds=round(load_seconds, 3), device_type=device.type,
        extra={"model_class": type(model).__name__, "attn_implementation": attn_impl,
               "dtype_kwarg": _dtype_kwarg(), "checkpoint_stored_dtype": stored,
               "upcast_note": None if stored in (None, "float32") else
               f"checkpoint stored as {stored}; loaded in {dtype}. Upcasting does not recover precision "
               "absent from the saved values."},
    )


def release(loaded: LoadedModel | None) -> None:
    """Drop references between models (the runner also isolates models in processes)."""
    if loaded is None:
        return
    loaded.model = None
    import gc

    gc.collect()
    empty_cache(loaded.device_type)
