"""Layerwise next-token distributions through the frozen final-norm logit lens.

No generation or truncated-vocabulary softmax: all probabilities use the full
vocabulary at temperature 1. Hidden states are sampled at block boundaries.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from .config import load_config, resolve_path, safe_model_dirname
from .results import code_state, new_run_dir, now_iso, write_json, write_jsonl

PROTOCOL = "certainty/v1"
CONFIGS = ("ref_gpt2", "ref_smollm2", "ref_qwen2_5", "ref_qwen3", "ref_qwen3_5", "recent_larger", "mac_bf16_large")


def select_positions(length, count, seed):
    """Uniform without replacement; exclude position zero and the unlabelled last token."""
    eligible = np.arange(1, length - 1)
    return np.sort(np.random.default_rng(seed).choice(eligible, min(count, len(eligible)), replace=False))


def distribution_metrics(logits, targets, final_logp):
    """Float32 reductions, with a shared final distribution for JS and agreement."""
    logp = logits.float().log_softmax(-1)
    p = logp.exp()
    entropy = -(p * logp).sum(-1)
    top, ids = p.topk(min(20, p.shape[-1]), dim=-1)
    q = final_logp.exp()
    logm = torch.logaddexp(logp, final_logp) - np.log(2.)
    js = .5 * ((p * (logp - logm)).sum(-1) + (q * (final_logp - logm)).sum(-1))
    nll = -logp.gather(-1, targets[..., None]).squeeze(-1)
    return {
        "entropy": entropy, "certainty": 1 - entropy / np.log(p.shape[-1]),
        "top1": top[..., 0], "top5": top[..., :5].sum(-1), "top20": top.sum(-1),
        "nll": nll, "accuracy": (ids[..., 0] == targets).float(),
        "js_final": js.clamp(min=0),
        "agreement": (ids[..., 0] == final_logp.argmax(-1)).float(),
        "argmax": ids[..., 0],
    }


class BoundaryRecorder:
    def __init__(self, sites):
        self.sites = [s for s in sites if s.site_type in (sites[0].site_type, "pre_final")]
        self.handles = []
        self.active = False

    def begin(self, positions):
        self.positions = positions
        self.states = [None] * len(self.sites)
        self.active = True

    def hook(self, i):
        def capture(module, args, kwargs):
            if self.active:
                if self.states[i] is not None:
                    raise RuntimeError(f"Duplicate boundary hook {i}")
                x = args[0] if args else kwargs["hidden_states"]
                self.states[i] = x[0].index_select(0, self.positions).detach().clone()
        return capture

    def __enter__(self):
        for i, s in enumerate(self.sites):
            self.handles.append(s.module.register_forward_pre_hook(self.hook(i), with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []


def certainty_worker(cfg, model_id, model_dir, positions_per_text=8):
    from .adapters import resolve_sites
    from .data import load_corpus, tokenize_corpus
    from .device import device_memory, environment_report, require_device, synchronize
    from .load_models import load_model, lock_entry_for, read_lock
    from .run import find_passing_compat_report

    model_dir.mkdir(parents=True, exist_ok=False)
    man = dict(status="running", protocol=PROTOCOL, model_id=model_id, started_at=now_iso(),
               config=cfg, environment=environment_report(), code=code_state(),
               model_dtype=cfg["model_dtype"], positions_per_text=positions_per_text,
               temperature=1., top_k=None, top_p=1., position_policy="uniform without replacement from 1..T-2",
               lens="softmax(output_head(final_norm(block_boundary_state)))")
    write_json(model_dir / "manifest.json", man)
    try:
        device = require_device(cfg["device"])
        torch.manual_seed(cfg["seed"])
        entry = lock_entry_for(read_lock(resolve_path(cfg["models_lock"])), model_id)
        if cfg["require_compatibility_report"]:
            rep = find_passing_compat_report(cfg, model_id, entry["resolved_sha"], man["environment"]["packages"])
            if rep is None:
                raise RuntimeError("Missing passing compatibility report")
            man["compatibility_report"] = str(rep)
        if cfg["model_dtype"] != "float32":
            from .dtype_validation import find_passing_dtype_report
            rep = find_passing_dtype_report(cfg, cfg["dtype_validation"]["proxies"][model_id], man["environment"]["packages"])
            if rep is None:
                raise RuntimeError("Missing passing forward dtype validation")
            man["dtype_validation"] = str(rep)
            man["dtype_caveat"] = "Forward norm proxy validation only; certainty metrics not separately validated in float32."
        loaded = load_model(model_id, entry, cfg["model_dtype"], cfg["attention"], device=cfg["device"])
        sm = resolve_sites(loaded.model, loaded.spec)
        head, norm = loaded.model.get_output_embeddings(), sm.sites[-1].module
        records, sha = load_corpus(resolve_path(cfg["corpus"]["path"]))
        if len(records) < cfg["num_samples"]:
            raise ValueError("Requested more texts than corpus contains")
        samples = tokenize_corpus(records[:cfg["num_samples"]], loaded.tokenizer, cfg["max_length"], False)
        collected, metadata, examples = {}, [], {}
        rec = BoundaryRecorder(sm.sites)
        t0 = time.perf_counter()
        max_final_error = 0.
        with torch.inference_mode(), rec:
            for k, sample in enumerate(samples):
                pos = select_positions(sample.length, positions_per_text, cfg["seed"] + k)
                if len(pos) == 0:
                    raise ValueError(f"Text {sample.sample_id} has no eligible next-token positions")
                idx = torch.as_tensor(pos, device=device)
                ids = torch.tensor([sample.input_ids], device=device)
                target = ids[0, idx + 1]
                rec.begin(idx)
                out = sm.backbone(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                                  output_attentions=False, output_hidden_states=False, return_dict=True)
                rec.active = False
                if any(v is None for v in rec.states):
                    raise RuntimeError("Missing boundary hook")
                states = torch.stack(rec.states)
                # Independent reference from the real backbone's post-final-norm output.
                final_logits = head(out.last_hidden_state[0].index_select(0, idx)).float()
                final_lp = final_logits.log_softmax(-1)
                lens_final = head(norm(states[-1])).float()
                error = (lens_final - final_logits).abs().max().item()
                max_final_error = max(max_final_error, error)
                if not torch.allclose(lens_final, final_logits, atol=1e-4, rtol=1e-4):
                    raise RuntimeError(f"Final lens does not reproduce native logits: max error {error}")
                values = {"rms": states.float().square().mean(-1).sqrt()}
                chunks = {}
                # At most 32 position-vocabulary rows per projection chunk.
                stride = max(1, 32 // len(pos))
                candidate = final_logits[-1].topk(5).indices
                candidate = torch.unique(torch.cat([candidate, target[-1:]]))
                example_probs, example_top = [], []
                for start in range(0, len(states), stride):
                    logits = head(norm(states[start:start + stride])).float()
                    metrics = distribution_metrics(logits, target.expand(logits.shape[:-1]), final_lp)
                    for key, val in metrics.items():
                        chunks.setdefault(key, []).append(val)
                    if k == 0:
                        example_probs.append(logits[:, -1].softmax(-1)[:, candidate].cpu().numpy())
                        example_top.extend(metrics["argmax"][:, -1].cpu().tolist())
                values.update({key: torch.cat(v) for key, v in chunks.items()})
                for key, val in values.items():
                    if not torch.isfinite(val).all():
                        raise RuntimeError(f"Nonfinite {key}")
                    collected.setdefault(key, []).append(val.cpu().numpy())
                if k == 0:
                    examples = dict(example_prob=np.concatenate(example_probs), example_ids=candidate.cpu().numpy(),
                                    example_tokens=np.array([loaded.tokenizer.decode([i]) for i in candidate.cpu().tolist()]),
                                    example_top_tokens=np.array([loaded.tokenizer.decode([i]) for i in example_top]),
                                    example_prefix=np.array(loaded.tokenizer.decode(sample.input_ids[:int(pos[-1]) + 1])),
                                    example_target=np.array(loaded.tokenizer.decode([int(target[-1])])),
                                    example_position=np.array(pos[-1]))
                metadata.append(dict(sample_id=sample.sample_id, sample_index=k, positions=pos.tolist(),
                                     token_ids=[sample.input_ids[p] for p in pos],
                                     target_ids=[sample.input_ids[p+1] for p in pos],
                                     token_count=sample.length, untruncated_length=sample.untruncated_length))
                if (k + 1) % 8 == 0:
                    print(f"[{model_id}] {k+1}/{len(samples)} texts, {time.perf_counter()-t0:.1f}s", flush=True)
                del out, states, logits, final_logits, final_lp, lens_final, values, chunks
        synchronize(device)
        arrays = {key: np.concatenate(v, axis=1) for key, v in collected.items()}
        arrays.update(sample_index=np.concatenate([np.full(len(m["positions"]), m["sample_index"]) for m in metadata]),
                      position=np.concatenate([m["positions"] for m in metadata]),
                      target_ids=np.concatenate([m["target_ids"] for m in metadata]),
                      layer=np.arange(sm.num_layers + 1), **examples)
        np.savez_compressed(model_dir / "certainty.npz", **arrays)
        write_jsonl(model_dir / "samples.jsonl", metadata)
        write_json(model_dir / "sites.json", sm.to_json())
        man.update(status="complete", finished_at=now_iso(), num_layers=sm.num_layers, width=sm.width,
                   parameter_count=loaded.parameter_count, family=sm.family, model_revision=entry["resolved_sha"],
                   corpus_sha256=sha, n_sequences=len(samples), n_tokens=len(arrays["position"]),
                   vocab_size=head.weight.shape[0], final_logit_max_abs_error=max_final_error,
                   seconds=round(time.perf_counter()-t0, 2), memory=device_memory(device.type))
        write_json(model_dir / "manifest.json", man)
        return 0
    except Exception as exc:
        man.update(status="failed", error=str(exc), traceback=traceback.format_exc(), finished_at=now_iso())
        write_json(model_dir / "manifest.json", man)
        traceback.print_exc()
        return 1


def main(argv=None):
    from .corpora import apply_corpus
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--config")
    group.add_argument("--all-local", action="store_true", help="All 20 models in the seven Mac profiles, deduplicated")
    p.add_argument("--corpus")
    p.add_argument("--positions-per-text", type=int, default=8)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--model-id", help=argparse.SUPPRESS)
    p.add_argument("--model-dir", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.positions_per_text < 1:
        p.error("--positions-per-text must be positive")
    configs = [resolve_path(f"configs/{c}.yaml") for c in CONFIGS] if args.all_local else [Path(args.config)]
    if args.worker:
        cfg, _ = apply_corpus(load_config(args.config), args.corpus)
        return certainty_worker(cfg, args.model_id, Path(args.model_dir), args.positions_per_text)
    jobs, seen = [], set()
    for path in configs:
        cfg, _ = apply_corpus(load_config(path), args.corpus)
        for mid in cfg["models"]:
            if mid not in seen:
                jobs.append((cfg, mid))
                seen.add(mid)
    run = new_run_dir(resolve_path(jobs[0][0]["output_root"]), "certainty_all_local" if args.all_local else "certainty_"+jobs[0][0]["name"])
    manifest = dict(kind="certainty", protocol=PROTOCOL, status="running", started_at=now_iso(),
                    models=[m for _, m in jobs], positions_per_text=args.positions_per_text)
    write_json(run / "run_manifest.json", manifest)
    print(f"Run directory: {run}", flush=True)
    failed = []
    for cfg, mid in jobs:
        cmd = [sys.executable, "-m", "prenorm_probe.certainty", "--worker", "--config", cfg["config_path"],
               "--model-id", mid, "--model-dir", str(run / "models" / safe_model_dirname(mid)),
               "--positions-per-text", str(args.positions_per_text)]
        if args.corpus:
            cmd += ["--corpus", args.corpus]
        proc = subprocess.run(cmd, env=dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0", HF_HUB_OFFLINE="1"))
        if proc.returncode:
            failed.append(mid)
    manifest.update(status="complete" if not failed else "incomplete", failed_models=failed, finished_at=now_iso())
    write_json(run / "run_manifest.json", manifest)
    print(f"{manifest['status']}: {run}", flush=True)
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
