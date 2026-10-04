"""Short native-MPS compatibility and site audit for each model in a config.

``prenorm-check-model --config configs/recent_hybrid.yaml`` loads each model
exactly as the runner does, then on a tiny text-only input:

1. resolves the 2L+1 sites and checks classes, order, block types and the
   absence of attention/mixer-internal norms;
2. runs the backbone under the recorder on MPS;
3. validates continuity: each block's output equals the next block's first-site
   input, and the last block's output equals the pre-final input (tensors are
   captured temporarily here only; the main run never stores vectors);
4. checks the recorder against norms computed independently from the captured
   tensors;
5. checks sample isolation (repeat a sample after an unrelated input);
6. for Qwen3.5: records that no accelerated-kernel package is importable (so the
   PyTorch reference path runs), loads the official
   ``Qwen3_5ForConditionalGeneration`` wrapper, compares every text weight, and
   compares its text path with the direct backbone call.

Any failure is saved with the exception, traceback, versions and dtype, and the
model is marked unsupported in this environment. Nothing falls back to CPU,
swaps implementations, or patches kernels.
"""

from __future__ import annotations

import argparse
import logging
import sys
import traceback
from pathlib import Path

import torch

from .config import load_config, resolve_path, safe_model_dirname
from .results import now_iso, write_json

PROBE_TEXTS = [
    "The lighthouse keeper wrote the tide tables by hand each evening, checking them twice.",
    "Seven small boats left the harbour before dawn, and only three returned by noon.",
]


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def capture_site_inputs_and_layer_outputs(sitemap, input_ids, attention_mask):
    """Temporarily clone every site input and every block output (tiny inputs only)."""
    site_inputs, layer_outputs, handles = {}, {}, []

    def pre(site_id):
        def hook(module, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            site_inputs[site_id] = x.detach().clone()
        return hook

    def post(idx):
        def hook(module, args, output):
            out = output[0] if isinstance(output, tuple) else output
            layer_outputs[idx] = out.detach().clone()
        return hook

    try:
        for s in sitemap.sites:
            handles.append(s.module.register_forward_pre_hook(pre(s.site_id), with_kwargs=True))
        for i, layer in enumerate(sitemap.layers):
            handles.append(layer.register_forward_hook(post(i)))
        out = sitemap.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
                               output_attentions=False, output_hidden_states=False, return_dict=True)
    finally:
        for h in handles:
            h.remove()
    return site_inputs, layer_outputs, out.last_hidden_state


def continuity_check(sitemap, input_ids, attention_mask) -> dict:
    site_inputs, layer_outputs, _ = capture_site_inputs_and_layer_outputs(sitemap, input_ids, attention_mask)
    first = sitemap.first_site_type
    diffs = {}
    for ell in range(sitemap.num_layers):
        nxt = f"{first}.{ell + 1:02d}" if ell + 1 < sitemap.num_layers else "pre_final"
        diffs[f"block{ell:02d}.out->{nxt}"] = float((layer_outputs[ell] - site_inputs[nxt]).abs().max())
    worst = max(diffs.values())
    return {"max_abs_diff": worst, "passed": worst == 0.0, "per_boundary_max_abs_diff": diffs,
            "site_inputs": site_inputs}


def _dev(sitemap) -> str:
    return next(sitemap.backbone.parameters()).device.type


def recorder_matches_direct(sitemap, input_ids, attention_mask, site_inputs) -> dict:
    from .measure import NormRecorder, measure_batch

    with torch.inference_mode(), NormRecorder(sitemap.sites, sitemap.width, _dev(sitemap)) as rec:
        bm = measure_batch(sitemap.backbone, input_ids, attention_mask, rec)
    worst = 0.0
    for i, s in enumerate(sitemap.sites):
        direct = site_inputs[s.site_id].to(torch.float32).square().sum(-1).sqrt()
        rel = ((bm.l2[i] - direct).abs() / direct.clamp(min=1e-12)).max()
        worst = max(worst, float(rel))
    ids_order = [s.site_id for s in sitemap.sites]
    v_worst = u_worst = 0.0
    for i in range(len(ids_order) - 1):
        a = site_inputs[ids_order[i]].to(torch.float32)
        b = site_inputs[ids_order[i + 1]].to(torch.float32)
        direct = (b - a).square().sum(-1)
        v_worst = max(v_worst, float(((bm.dx2_step[i] - direct).abs() / direct.clamp(min=1e-12)).max()))
        ud = (b / b.norm(dim=-1, keepdim=True) - a / a.norm(dim=-1, keepdim=True)).square().sum(-1)
        u_worst = max(u_worst, float((bm.du2_step[i] - ud).abs().max()))
    return {"max_rel_diff": worst, "velocity_max_rel_diff": v_worst, "direction_max_abs_diff": u_worst,
            "passed": worst <= 1e-6 and v_worst <= 1e-5 and u_worst <= 1e-5, "shape": list(bm.l2.shape),
            "device": str(bm.l2.device), "hooks_attached_after_exit": rec.hooks_attached()}


def isolation_check(sitemap, tok, device) -> dict:
    """Measure A, then an unrelated B, then A again: A must reproduce (no leaked state)."""
    from .measure import NormRecorder, measure_batch

    def enc(text):
        ids = torch.tensor([tok(text, add_special_tokens=False)["input_ids"]], device=device)
        return ids, torch.ones_like(ids)

    a, b = enc(PROBE_TEXTS[0]), enc(PROBE_TEXTS[1])
    with torch.inference_mode(), NormRecorder(sitemap.sites, sitemap.width, _dev(sitemap)) as rec:
        first = measure_batch(sitemap.backbone, *a, rec).l2
        measure_batch(sitemap.backbone, *b, rec)
        again = measure_batch(sitemap.backbone, *a, rec).l2
    rel = float(((first - again).abs() / first.clamp(min=1e-12)).max())
    return {"max_rel_diff": rel, "passed": rel <= 1e-5, "tolerance": 1e-5}


def _checkpoint_mismatches(module, snapshot_path: str, prefix: str) -> dict:
    """Compare every parameter of ``module`` with the checkpoint tensor ``prefix + name``.

    Tensors are read one at a time from the safetensors files (memory-mapped), cast to the
    parameter's dtype and compared with a host copy of that one parameter, so this needs no
    second copy of the model.
    """
    from safetensors import safe_open

    files = sorted(Path(snapshot_path).glob("*.safetensors"))
    where = {}
    for f in files:
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                where[k] = f
    missing, unequal, n = [], [], 0
    handles = {}
    try:
        for name, p in module.named_parameters():
            key = prefix + name
            n += 1
            if key not in where:
                missing.append(key)
                continue
            f = where[key]
            if f not in handles:
                handles[f] = safe_open(str(f), "pt")
            # Weight-equality audit on host copies (not a measurement): casting bf16 -> float32 while
            # copying to MPS is pathologically slow, so cast on the host and compare there.
            ref = handles[f].get_tensor(key).to(dtype=p.dtype)
            if not torch.equal(p.detach().cpu(), ref):
                unequal.append(key)
            del ref
    finally:
        handles.clear()
    return {"compared": n, "missing_in_checkpoint": missing[:10], "not_equal": unequal[:10],
            "passed": n > 0 and not missing and not unequal}


def text_route_reference(sitemap, snapshot_path, input_ids, attention_mask) -> dict:
    """Qwen3.5, text-only route: checkpoint equality of every text weight, plus a reference output."""
    ckpt = _checkpoint_mismatches(sitemap.backbone, snapshot_path, "model.language_model.")
    with torch.inference_mode():
        out = sitemap.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
                               return_dict=True).last_hidden_state
    return {"text_route_vs_checkpoint": ckpt, "last_hidden_state_cpu": out.detach().cpu()}


def wrapper_agreement(model_id, entry, cfg, input_ids, attention_mask, text_ref: dict) -> dict:
    """Qwen3.5: load the official multimodal wrapper *after* the text model was released and
    compare its text weights (against the checkpoint) and its text-path output (against the
    text route's saved output). Peak memory is one model."""
    from .load_models import load_model, release

    wrapper = load_model(model_id, entry, cfg["model_dtype"], cfg["attention"], route="qwen3_5_wrapper",
                         device=cfg["device"])
    try:
        lm = wrapper.model.model.language_model
        ckpt = _checkpoint_mismatches(lm, entry["snapshot_path"], "model.language_model.")
        with torch.inference_mode():
            via = wrapper.model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
                                      return_dict=True).last_hidden_state.detach().cpu()
        direct = text_ref["last_hidden_state_cpu"]
        diff = float((direct - via).abs().max())
        scale = float(direct.abs().max())
        tr = text_ref["text_route_vs_checkpoint"]
        return {
            "wrapper_class": type(wrapper.model).__name__,
            "wrapper_parameter_count": wrapper.parameter_count,
            "wrapper_loading_info": wrapper.loading_info,
            "text_route_vs_checkpoint": tr,
            "wrapper_text_vs_checkpoint": ckpt,
            "hidden_state_max_abs_diff": diff,
            "hidden_state_max_abs": scale,
            "passed": tr["passed"] and ckpt["passed"] and diff <= 1e-5 * max(1.0, scale),
        }
    finally:
        release(wrapper)


def check_one(cfg: dict, model_id: str) -> dict:
    from .adapters import excluded_internal_norms, resolve_sites
    from .device import accelerated_kernel_status, device_memory, environment_report, require_device
    from .load_models import lock_entry_for, load_model, read_lock, release

    env = environment_report()
    report = {"model_id": model_id, "checked_at": now_iso(), "packages": env["packages"], "environment": env,
              "dtype": cfg["model_dtype"], "device": cfg["device"], "attention": cfg["attention"], "status": "running",
              "checks": {}}
    tf_logger = logging.getLogger("transformers")
    cap = _Capture()
    tf_logger.addHandler(cap)
    loaded = None
    try:
        device = require_device(cfg["device"])
        entry = lock_entry_for(read_lock(resolve_path(cfg["models_lock"])), model_id)
        report["resolved_sha"] = entry["resolved_sha"]
        loaded = load_model(model_id, entry, cfg["model_dtype"], cfg["attention"], device=cfg["device"])
        report["loading"] = {"route": loaded.loader_route, "loading_info": loaded.loading_info,
                             "parameter_count": loaded.parameter_count, "device_audit": loaded.device_audit,
                             **loaded.extra}
        sitemap = resolve_sites(loaded.model, loaded.spec)
        report["sites"] = {
            "num_sites": len(sitemap.sites), "expected": 2 * sitemap.num_layers + 1,
            "order": [s.site_id for s in sitemap.sites], "classes": sorted({s.module_class for s in sitemap.sites}),
            "module_paths": [s.module_path for s in sitemap.sites], "block_types": sitemap.block_types,
            "scale_parameterization": sitemap.sites[0].scale_parameterization,
            "excluded_internal_norms_count": len(excluded_internal_norms(loaded.model)),
            "backbone_path": sitemap.backbone_path, "backbone_class": sitemap.backbone_class,
        }
        if sitemap.hybrid:
            report["accelerated_kernel_packages"] = accelerated_kernel_status()
            if any(v != "absent" for v in report["accelerated_kernel_packages"].values()):
                raise RuntimeError("An accelerated-kernel package is importable; the reference path is required. "
                                   f"{report['accelerated_kernel_packages']}")

        tok = loaded.tokenizer
        ids = torch.tensor([tok(PROBE_TEXTS[0], add_special_tokens=False)["input_ids"]], device=device)
        mask = torch.ones_like(ids)
        with torch.inference_mode():
            cont = continuity_check(sitemap, ids, mask)
            site_inputs = cont.pop("site_inputs")
            report["checks"]["activations_on_device"] = all(t.device.type == device.type for t in site_inputs.values())
            report["checks"]["continuity"] = cont
        report["checks"]["recorder_vs_direct"] = recorder_matches_direct(sitemap, ids, mask, site_inputs)
        del site_inputs
        report["checks"]["sample_isolation"] = isolation_check(sitemap, tok, device)
        if sitemap.hybrid:
            text_ref = text_route_reference(sitemap, entry["snapshot_path"], ids, mask)
            report["memory_text_route"] = device_memory(device.type)
            # Release the text model before loading the wrapper: one model in memory at a time.
            del sitemap
            release(loaded)
            loaded = None
            report["checks"]["official_wrapper_agreement"] = wrapper_agreement(model_id, entry, cfg, ids, mask, text_ref)
        report["memory"] = device_memory(device.type)
        report["transformers_log"] = cap.messages[-20:]
        report["reference_path_warnings"] = [m for m in cap.messages if "reference PyTorch implementation" in m]

        failed = [k for k, v in report["checks"].items() if (v is False) or (isinstance(v, dict) and not v.get("passed", True))]
        if report["sites"]["num_sites"] != report["sites"]["expected"]:
            failed.append("site_count")
        report["failed_checks"] = failed
        report["status"] = "supported" if not failed else "unsupported"
    except BaseException as exc:  # noqa: BLE001 - record the exact failure
        tb = traceback.format_exc()
        report.update({"status": "unsupported", "error": {"type": type(exc).__name__, "message": str(exc),
                                                         "traceback": tb}})
        # The innermost frame names the operation that failed.
        frames = traceback.extract_tb(exc.__traceback__)
        if frames:
            f = frames[-1]
            report["error"]["failing_frame"] = f"{f.filename}:{f.lineno} in {f.name}: {f.line}"
        report["transformers_log"] = cap.messages[-20:]
    finally:
        tf_logger.removeHandler(cap)
        from .load_models import release as _release

        _release(loaded)
    return report


def main(argv: list[str] | None = None) -> int:
    from .device import enforce_fallback_policy

    enforce_fallback_policy()
    parser = argparse.ArgumentParser(description="Native MPS compatibility and site audit.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    out_dir = resolve_path(cfg["compat_report_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = True
    for model_id in cfg["models"]:
        print(f"== checking {model_id}", flush=True)
        rep = check_one(cfg, model_id)
        stamp = rep["checked_at"].replace(":", "").replace("+", "p")
        path = out_dir / f"{safe_model_dirname(model_id)}_{stamp}.json"
        write_json(path, rep)
        print(f"   status: {rep['status']}  report: {path}")
        if rep["status"] != "supported":
            ok = False
            if "error" in rep:
                print(f"   error: {rep['error']['type']}: {rep['error']['message']}", file=sys.stderr)
            else:
                print(f"   failed checks: {rep['failed_checks']}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
