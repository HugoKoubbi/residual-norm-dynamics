"""Orchestration: one fresh worker process per model, warm-up, inference loop.

``prenorm-run --config C`` creates a new run directory, then spawns
``python -m prenorm_probe.run --worker ...`` once per model so each model's
memory is fully released with its process. The worker writes the model's
manifest (status ``running`` -> ``complete`` | ``failed``), sites, samples and
compact token norms. Summaries and figures come from prenorm-analyze/plot.
"""

from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from .config import load_config, requested_revision, resolve_path, safe_model_dirname
from .results import (
    SCHEMA_VERSION, code_state, new_run_dir, now_iso, read_json, write_json, write_jsonl, write_token_norms,
)


# ----------------------------------------------------------------------------
# Compatibility gate (hybrid profile)
# ----------------------------------------------------------------------------

def find_passing_compat_report(cfg: dict, model_id: str, sha: str, packages: dict) -> Path | None:
    report_dir = resolve_path(cfg["compat_report_dir"])
    if not report_dir.exists():
        return None
    keys = ("torch", "transformers")
    for path in sorted(report_dir.glob(f"{safe_model_dirname(model_id)}_*.json"), reverse=True):
        rep = read_json(path)
        if rep.get("model_id") == model_id and rep.get("resolved_sha") == sha and rep.get("status") == "supported" \
                and rep.get("dtype", "float32") == cfg["model_dtype"] and rep.get("device", "mps") == cfg["device"] \
                and all(rep.get("packages", {}).get(k) == packages.get(k) for k in keys):
            return path
    return None


# ----------------------------------------------------------------------------
# Worker
# ----------------------------------------------------------------------------

def _is_oom(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return "out of memory" in text or "mps backend out of memory" in text


def run_model_worker(cfg: dict, model_id: str, model_dir: Path, validation_run: bool = False) -> int:
    import torch

    from .adapters import excluded_internal_norms, resolve_sites
    from .data import load_corpus, make_batches, resolve_pad_token_id, tokenize_corpus
    from .device import device_memory, environment_report, require_device, synchronize
    from .load_models import lock_entry_for, load_model, read_lock
    from .measure import NormRecorder, first_numerical_failure, measure_batch, select_eligible

    model_dir.mkdir(parents=True, exist_ok=False)
    env = environment_report()
    manifest: dict = {
        "schema": SCHEMA_VERSION,
        "status": "running",
        "model_id": model_id,
        "started_at": now_iso(),
        "resolved_config": {k: v for k, v in cfg.items() if k != "config_raw"},
        "config_overrides_in_file": cfg["config_raw"],
        "environment": env,
        "code": code_state(),
        "seed": cfg["seed"],
        "init": {"weights": cfg["init"], "seed": cfg["seed"]},
        "device": cfg["device"],
        "model_dtype": cfg["model_dtype"],
        "measurement_dtype": cfg["measurement_dtype"],
        "attention_implementation": cfg["attention"],
        "ratio_denominator_min": cfg["ratio_denominator_min"],
    }
    manifest_path = model_dir / "manifest.json"
    write_json(manifest_path, manifest)

    try:
        device = require_device(cfg["device"])
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])

        lock = read_lock(resolve_path(cfg["models_lock"]))
        entry = lock_entry_for(lock, model_id)
        if entry["requested_revision"] != requested_revision(cfg, model_id):
            raise RuntimeError(f"Lock has revision {entry['requested_revision']!r} but the config requests "
                               f"{requested_revision(cfg, model_id)!r}; re-run prenorm-download.")
        manifest["model_revision"] = {k: entry[k] for k in ("requested_revision", "resolved_sha", "snapshot_path", "files")}

        if cfg["require_compatibility_report"]:
            rep = find_passing_compat_report(cfg, model_id, entry["resolved_sha"], env["packages"])
            if rep is None:
                raise RuntimeError(
                    f"No passing compatibility report for {model_id}@{entry['resolved_sha']} with these "
                    "torch/transformers versions. Run prenorm-check-model --config <this config> first.")
            manifest["compatibility_report"] = str(rep)

        if cfg["model_dtype"] != "float32":
            if validation_run:
                manifest["dtype_validation"] = "this run is one arm of a float32-vs-low-precision validation"
            else:
                from .dtype_validation import find_passing_dtype_report

                proxy = cfg["dtype_validation"]["proxies"][model_id]
                rep = find_passing_dtype_report(cfg, proxy, env["packages"])
                if rep is None:
                    raise RuntimeError(
                        f"model_dtype={cfg['model_dtype']} for {model_id} needs a passing dtype-validation report for "
                        f"its float32 proxy {proxy} on device={cfg['device']} with these torch/transformers versions. "
                        "Run prenorm-validate-dtype --config <this config> first.")
                manifest["dtype_validation"] = {"proxy": proxy, "report": str(rep)}

        loaded = load_model(model_id, entry, cfg["model_dtype"], cfg["attention"], device=cfg["device"],
                            init=cfg["init"], seed=cfg["seed"])
        mem_after_load = device_memory(device.type)
        sitemap = resolve_sites(loaded.model, loaded.spec)
        backbone = sitemap.backbone
        sites_json = sitemap.to_json()
        sites_json["excluded_internal_norms"] = excluded_internal_norms(loaded.model)
        write_json(model_dir / "sites.json", sites_json)

        tok = loaded.tokenizer
        corpus_path = resolve_path(cfg["corpus"]["path"])
        records, corpus_sha = load_corpus(corpus_path)
        if len(records) < cfg["num_samples"]:
            raise RuntimeError(f"Corpus has {len(records)} records; num_samples={cfg['num_samples']}.")
        records = records[: cfg["num_samples"]]
        samples = tokenize_corpus(records, tok, cfg["max_length"], cfg["add_special_tokens"])
        pad_id, pad_rule = resolve_pad_token_id(tok)
        special_ids = set(int(i) for i in tok.all_special_ids)
        batches = make_batches(samples, cfg["batch_size"], pad_id, special_ids)

        manifest.update({
            "architecture": {
                "family": sitemap.family, "norm_kind": sitemap.norm_kind, "num_layers": sitemap.num_layers,
                "width": sitemap.width, "hybrid": sitemap.hybrid, "block_types": sitemap.block_types,
                "wrapper_class": sitemap.wrapper_class, "backbone_class": sitemap.backbone_class,
                "backbone_path": sitemap.backbone_path, "num_sites": len(sitemap.sites),
                "first_site_type": sitemap.first_site_type,
                "config_model_type": getattr(loaded.model.config, "model_type", None),
            },
            "model_loading": {
                "route": loaded.loader_route, "loading_info": loaded.loading_info,
                "device_audit": loaded.device_audit, "parameter_count_loaded": loaded.parameter_count,
                "backbone_parameter_count": int(sum(p.numel() for p in backbone.parameters())),
                "load_seconds": loaded.load_seconds,
                "training_stage": loaded.spec.training_stage if cfg["init"] == "pretrained"
                else "untrained (random initialisation)",
                **loaded.extra,
            },
            "tokenizer": {
                "class": type(tok).__name__, "add_special_tokens": cfg["add_special_tokens"],
                "truncation": "right", "max_length": cfg["max_length"], "padding_side": "right",
                "pad_token_id_used": pad_id, "pad_rule": pad_rule,
                "eos_token_id": tok.eos_token_id, "bos_token_id": tok.bos_token_id,
                "special_token_ids": sorted(special_ids), "chat_template_applied": False,
                "snapshot": entry["resolved_sha"],
            },
            "corpus": {
                "path": str(corpus_path), "sha256": corpus_sha, "num_records_used": len(records),
                "selected_ids": [r["id"] for r in records],
                "selected_source_rows": [r.get("source_row") for r in records],
                "meta": read_json(corpus_path.with_suffix(".meta.json")) if corpus_path.with_suffix(".meta.json").exists() else None,
            },
            "position_ids": "not passed; each backbone uses its default 0..T-1 (valid for right padding)",
            "state_isolation": "use_cache=False; no past_key_values / cache_params passed between forwards; "
                               "each sample starts from an empty (zero) cache and recurrent state",
            "eligibility": "attention_mask == 1 (never token_id != pad_id)",
            "velocity": "finite differences along depth computed on MPS inside the hooks from the float32 site "
                        "inputs: dx2_step[s] = ||h_{s+1} - h_s||^2 for consecutive sites, dx2_block[l] = "
                        "||x_{l+1} - x_l||^2 for consecutive block inputs (x_L = pre_final input); unit step per block. "
                        "du2_step / du2_block: the same for unit directions x/||x|| (= 2(1 - cos theta)); NaN where "
                        "a norm is <= 1e-12",
        })
        write_json(manifest_path, manifest)

        S = len(sitemap.sites)
        l2_parts, nf_parts, sidx_parts, pos_parts, ids_parts, spec_parts = [], [], [], [], [], []
        dstep_parts, dblock_parts, ustep_parts, ublock_parts = [], [], [], []
        forward_seconds = []
        first_failure = None

        with torch.inference_mode():
            # Warm-up without the recorder attached.
            w = batches[0].input_ids[:1, : cfg["warmup_tokens"]]
            w_ids = torch.from_numpy(w).to(device)
            w_mask = torch.ones_like(w_ids)
            synchronize(device)
            t0 = time.perf_counter()
            backbone(input_ids=w_ids, attention_mask=w_mask, use_cache=False, output_attentions=False,
                     output_hidden_states=False, return_dict=True)
            synchronize(device)
            warmup_seconds = time.perf_counter() - t0
            del w_ids, w_mask

            with NormRecorder(sitemap.sites, sitemap.width, device.type, torch.float32,
                              direction_norm_min=float(cfg["ratio_denominator_min"])) as rec:
                for b_idx, batch in enumerate(batches):
                    ids = torch.from_numpy(batch.input_ids).to(device)
                    mask = torch.from_numpy(batch.attention_mask).to(device)
                    synchronize(device)
                    t0 = time.perf_counter()
                    bm = measure_batch(backbone, ids, mask, rec)
                    sel = select_eligible(bm)
                    synchronize(device)
                    forward_seconds.append(time.perf_counter() - t0)

                    bad = first_numerical_failure(sel["l2"], sel["activation_nonfinite"])
                    rows = sel["batch_row"].cpu().numpy()
                    pos = sel["position"].cpu().numpy()
                    if bad is not None and first_failure is None:
                        s_i, tok_j = (int(v) for v in bad[0].cpu())
                        first_failure = {
                            "site_id": sitemap.sites[s_i].site_id,
                            "sample_id": batch.samples[rows[tok_j]].sample_id,
                            "position": int(pos[tok_j]),
                            "num_bad_site_token_pairs_in_batch": int(bad.shape[0]),
                        }
                    # Host copies of already-reduced scalar arrays only.
                    l2_parts.append(sel["l2"].cpu().numpy())
                    nf_parts.append(sel["activation_nonfinite"].cpu().numpy())
                    dstep_parts.append(sel["dx2_step"].cpu().numpy())
                    dblock_parts.append(sel["dx2_block"].cpu().numpy())
                    ustep_parts.append(sel["du2_step"].cpu().numpy())
                    ublock_parts.append(sel["du2_block"].cpu().numpy())
                    sidx_parts.append(np.array([batch.samples[r].sample_index for r in rows], dtype=np.int64))
                    pos_parts.append(pos.astype(np.int64))
                    ids_parts.append(batch.input_ids[rows, pos])
                    spec_parts.append(batch.is_special[rows, pos])
                    del ids, mask, bm, sel
                expected_calls = S * len(batches)
                if rec.total_hook_calls != expected_calls:
                    raise RuntimeError(f"Hook call audit failed: {rec.total_hook_calls} calls, expected {expected_calls}.")
                calls_audit = {"hook_calls": rec.total_hook_calls, "expected": expected_calls,
                               "batches": rec.batches_completed}
            if rec.hooks_attached() != 0:
                raise RuntimeError("Hooks remain attached after the recorder exited.")

        l2 = np.concatenate(l2_parts, axis=1)
        nf = np.concatenate(nf_parts, axis=1)
        write_token_norms(model_dir / "token_norms.npz", {
            "l2": l2, "activation_nonfinite_count": nf,
            "sample_index": np.concatenate(sidx_parts), "position": np.concatenate(pos_parts),
            "input_ids": np.concatenate(ids_parts), "is_special": np.concatenate(spec_parts),
            "dx2_step": np.concatenate(dstep_parts, axis=1), "dx2_block": np.concatenate(dblock_parts, axis=1),
            "du2_step": np.concatenate(ustep_parts, axis=1), "du2_block": np.concatenate(ublock_parts, axis=1),
        })
        write_jsonl(model_dir / "samples.jsonl", [
            {
                "sample_index": s.sample_index, "sample_id": s.sample_id, "source_row": s.source_row,
                "n_tokens": s.length, "untruncated_length": s.untruncated_length,
                "truncated": s.untruncated_length > s.length,
                "first_token": {"position": 0, "id": s.input_ids[0], "text": tok.decode([s.input_ids[0]])},
                "last_token": {"position": s.length - 1, "id": s.input_ids[-1], "text": tok.decode([s.input_ids[-1]])},
                "corpus_sha256": corpus_sha,
            }
            for s in samples
        ])

        n_nonfinite_act = int((nf > 0).sum())
        n_nonfinite_norm = int((~np.isfinite(l2)).sum())
        manifest.update({
            "status": "complete",
            "finished_at": now_iso(),
            "num_samples": len(samples),
            "num_tokens": int(l2.shape[1]),
            "hook_audit": calls_audit,
            "numerical_status": {
                "valid": first_failure is None,
                "site_token_pairs_with_nonfinite_activations": n_nonfinite_act,
                "site_token_pairs_with_nonfinite_norm": n_nonfinite_norm,
                "first_failure": first_failure,
                "note": "Nonfinite activations and nonfinite norms (e.g. squared-norm overflow) are tracked separately; "
                        "nothing is clamped or dropped.",
            },
            "timing": {
                "load_seconds": loaded.load_seconds,
                "warmup_seconds": round(warmup_seconds, 4),
                "measured_forward_seconds_total": round(sum(forward_seconds), 4),
                "measured_forward_seconds_per_batch": [round(x, 5) for x in forward_seconds],
                "note": "Measured time includes hook work; the device is synchronised before and after each forward.",
            },
            "memory": {"after_load": mem_after_load, "after_run": device_memory(device.type)},
        })
        write_json(manifest_path, manifest)
        print(f"[{model_id}] complete: {len(samples)} samples, {l2.shape[1]} tokens, {S} sites -> {model_dir}")
        return 0
    except BaseException as exc:  # noqa: BLE001 - record every failure, then re-signal via exit code
        manifest.update({
            "status": "failed",
            "finished_at": now_iso(),
            "error": {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc(),
                      "out_of_memory": _is_oom(exc)},
        })
        if _is_oom(exc):
            manifest["error"]["proposal"] = (
                f"Out of memory. Proposed named smaller configuration: {cfg.get('smaller_fallback_config')}. "
                "Nothing was changed automatically; a smaller run gets its own manifest.")
        try:
            from .device import device_memory as _mem
            manifest["memory_at_failure"] = _mem(cfg["device"])
        except Exception:  # noqa: BLE001
            pass
        write_json(manifest_path, manifest)
        print(f"[{model_id}] FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1


# ----------------------------------------------------------------------------
# Orchestrator
# ----------------------------------------------------------------------------

def orchestrate(cfg_path: str, corpus: str | None = None) -> int:
    from .corpora import apply_corpus
    from .device import enforce_fallback_policy, environment_report, require_device

    enforce_fallback_policy()
    cfg, tag = apply_corpus(load_config(cfg_path), corpus)
    require_device(cfg["device"])  # fail before creating anything if the device is unavailable
    run_dir = new_run_dir(resolve_path(cfg["output_root"]), cfg["name"] + (f"_{tag}" if tag else ""))
    run_manifest = {
        "schema": SCHEMA_VERSION, "run_id": run_dir.name, "status": "running", "started_at": now_iso(),
        "config_path": cfg["config_path"], "resolved_config": {k: v for k, v in cfg.items() if k != "config_raw"},
        "environment": environment_report(), "code": code_state(), "models": {},
    }
    write_json(run_dir / "run_manifest.json", run_manifest)
    print(f"Run directory: {run_dir}", flush=True)

    env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0", HF_HUB_OFFLINE="1")
    for model_id in cfg["models"]:
        model_dir = run_dir / "models" / safe_model_dirname(model_id)
        print(f"== {model_id} (fresh worker process)", flush=True)
        proc = subprocess.run(
            [sys.executable, "-m", "prenorm_probe.run", "--worker", "--config", cfg["config_path"],
             "--model-id", model_id, "--model-dir", str(model_dir)] + (["--corpus", corpus] if tag else []),
            env=env,
        )
        status = read_json(model_dir / "manifest.json")["status"] if (model_dir / "manifest.json").exists() else "not started"
        if proc.returncode != 0 and status == "running":
            status = "incomplete (worker exited abnormally)"
        run_manifest["models"][model_id] = {"dir": str(model_dir.relative_to(run_dir)), "status": status,
                                            "returncode": proc.returncode}
        write_json(run_dir / "run_manifest.json", run_manifest)

    statuses = [m["status"] for m in run_manifest["models"].values()]
    run_manifest["status"] = "complete" if all(s == "complete" for s in statuses) else "incomplete"
    run_manifest["finished_at"] = now_iso()
    write_json(run_dir / "run_manifest.json", run_manifest)
    print(f"Run {run_manifest['status']}: {run_dir}")
    for mid, m in run_manifest["models"].items():
        print(f"  {mid}: {m['status']}")
    return 0 if run_manifest["status"] == "complete" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure pre-normalization residual norms on MPS.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--corpus", help="Corpus name (see prenorm_probe.corpora.CORPORA) or JSONL path replacing the "
                                         "configuration's corpus; the run directory is named after it.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model-id", help=argparse.SUPPRESS)
    parser.add_argument("--model-dir", help=argparse.SUPPRESS)
    parser.add_argument("--dtype-override", help=argparse.SUPPRESS)
    parser.add_argument("--num-samples-override", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--validation-run", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        from .device import enforce_fallback_policy

        enforce_fallback_policy()
        from .corpora import apply_corpus

        cfg, _ = apply_corpus(load_config(args.config), args.corpus)
        if args.dtype_override:
            cfg = dict(cfg, model_dtype=args.dtype_override)
        if args.num_samples_override:
            cfg = dict(cfg, num_samples=args.num_samples_override)
        return run_model_worker(cfg, args.model_id, Path(args.model_dir), validation_run=args.validation_run)
    return orchestrate(args.config, args.corpus)


if __name__ == "__main__":
    raise SystemExit(main())
