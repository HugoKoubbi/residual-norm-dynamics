"""Rank profiles of the next-token distribution at every block boundary (``prenorm-logit-ranks``).

For each model, text and sampled position (the same positions as ``prenorm-certainty``: 8 per text,
seed = config seed + text index), the residual vector x at every block boundary is decoded by the
model's output embedding in two ways:

* ``lens``:   z = W_U · final_norm(x) (+ bias)  — the logit lens; equal to the real output at the last boundary;
* ``direct``: z = W_U · x                       — the output embedding applied to the raw vector, without the
  final normalisation, so that the scale of x is kept.

Logits are defined only up to an additive constant (the softmax ignores it), so the profile stored is
log p = log_softmax(z), sorted in decreasing order: log p_(r) = z_(r) − logsumexp(z). A log-log plot of
p_(r) against r is therefore the plot of the sorted logits against log r, with the arbitrary constant
removed. The full vocabulary is sorted on MPS; only ~64 log-spaced ranks (1 … V) are kept.

Saved per model (``logit_ranks.npz``): ``ranks`` [R], ``logp_lens`` and ``logp_direct`` [L+1, N, R]
(float32), ``rms`` [L+1, N] (RMS norm of x), ``sample_index``, ``position``.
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

from .certainty import CONFIGS, BoundaryRecorder, select_positions
from .config import load_config, resolve_path, safe_model_dirname
from .results import code_state, new_run_dir, now_iso, write_json

PROTOCOL = "logit-ranks/v1"
N_RANKS = 64


def rank_grid(vocab: int, n: int = N_RANKS) -> np.ndarray:
    """Log-spaced integer ranks from 1 to the vocabulary size (1-based, unique)."""
    return np.unique(np.round(np.logspace(0, np.log10(vocab), n)).astype(np.int64))


def sorted_logp(z: torch.Tensor, ranks0: torch.Tensor) -> torch.Tensor:
    """log_softmax over the last axis, sorted in decreasing order, kept at the given 0-based ranks."""
    return z.float().log_softmax(-1).sort(-1, descending=True).values.index_select(-1, ranks0)


def ranks_worker(cfg, model_id, model_dir, positions_per_text=8):
    from .adapters import resolve_sites
    from .data import load_corpus, tokenize_corpus
    from .device import device_memory, environment_report, require_device, synchronize
    from .load_models import load_model, lock_entry_for, read_lock

    model_dir.mkdir(parents=True, exist_ok=False)
    man = dict(status="running", protocol=PROTOCOL, model_id=model_id, started_at=now_iso(), model_dtype=cfg["model_dtype"],
               environment=environment_report(), code=code_state(), config_path=cfg["config_path"],
               corpus_path=cfg["corpus"]["path"], positions_per_text=positions_per_text,
               lenses={"lens": "log_softmax(W_U final_norm(x) + b)", "direct": "log_softmax(W_U x)"})
    write_json(model_dir / "manifest.json", man)
    try:
        device = require_device(cfg["device"])
        torch.manual_seed(cfg["seed"])
        entry = lock_entry_for(read_lock(resolve_path(cfg["models_lock"])), model_id)
        if cfg["model_dtype"] != "float32":
            from .dtype_validation import find_passing_dtype_report

            rep = find_passing_dtype_report(cfg, cfg["dtype_validation"]["proxies"][model_id],
                                            man["environment"]["packages"])
            if rep is None:
                raise RuntimeError("Missing passing forward dtype validation")
            man["dtype_validation"] = str(rep)
        loaded = load_model(model_id, entry, cfg["model_dtype"], cfg["attention"], device=cfg["device"])
        sm = resolve_sites(loaded.model, loaded.spec)
        head, norm = loaded.model.get_output_embeddings(), sm.sites[-1].module
        W = head.weight
        bias = head.bias if getattr(head, "bias", None) is not None else None
        V = W.shape[0]
        ranks = rank_grid(V)
        ranks0 = torch.as_tensor(ranks - 1, device=device)
        records, sha = load_corpus(resolve_path(cfg["corpus"]["path"]))
        samples = tokenize_corpus(records[:cfg["num_samples"]], loaded.tokenizer, cfg["max_length"], False)
        out = {"logp_lens": [], "logp_direct": [], "rms": []}
        sidx, pos_all = [], []
        rec = BoundaryRecorder(sm.sites)
        t0 = time.perf_counter()
        max_err = 0.0
        with torch.inference_mode(), rec:
            for k, sample in enumerate(samples):
                pos = select_positions(sample.length, positions_per_text, cfg["seed"] + k)
                idx = torch.as_tensor(pos, device=device)
                ids = torch.tensor([sample.input_ids], device=device)
                rec.begin(idx)
                o = sm.backbone(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                                output_attentions=False, output_hidden_states=False, return_dict=True)
                rec.active = False
                states = torch.stack(rec.states)                        # [L+1, P, d]
                native = head(o.last_hidden_state[0].index_select(0, idx)).float()
                err = (head(norm(states[-1])).float() - native).abs().max().item()
                max_err = max(max_err, err)
                if not torch.allclose(head(norm(states[-1])).float(), native, atol=1e-4, rtol=1e-4):
                    raise RuntimeError(f"Final lens does not reproduce the native logits: max error {err}")
                lens, direct = [], []
                for start in range(0, len(states), 4):                 # bounded memory: 4 boundaries at a time
                    x = states[start:start + 4]
                    lens.append(sorted_logp(head(norm(x)), ranks0))
                    direct.append(sorted_logp(x.float() @ W.float().T, ranks0))
                out["logp_lens"].append(torch.cat(lens).cpu().numpy())
                out["logp_direct"].append(torch.cat(direct).cpu().numpy())
                out["rms"].append(states.float().square().mean(-1).sqrt().cpu().numpy())
                sidx.append(np.full(len(pos), k))
                pos_all.append(pos)
                del o, states, native, lens, direct
                if (k + 1) % 16 == 0:
                    print(f"[{model_id}] {k + 1}/{len(samples)} texts, {time.perf_counter() - t0:.0f}s", flush=True)
        synchronize(device)
        arrays = {key: np.concatenate(v, axis=1).astype(np.float32) for key, v in out.items()}
        for key, v in arrays.items():
            if not np.isfinite(v).all():
                raise RuntimeError(f"Nonfinite values in {key}")
        np.savez_compressed(model_dir / "logit_ranks.npz", ranks=ranks, **arrays,
                            sample_index=np.concatenate(sidx), position=np.concatenate(pos_all))
        man.update(status="complete", finished_at=now_iso(), num_layers=sm.num_layers, width=sm.width, vocab_size=V,
                   parameter_count=loaded.parameter_count, family=sm.family, model_revision=entry["resolved_sha"],
                   corpus_sha256=sha, n_sequences=len(samples), n_tokens=int(arrays["rms"].shape[1]),
                   final_logit_max_abs_error=max_err, head_bias=bias is not None,
                   seconds=round(time.perf_counter() - t0, 2), memory=device_memory(device.type))
        write_json(model_dir / "manifest.json", man)
        print(f"[{model_id}] logit ranks: {man['n_tokens']} positions, {sm.num_layers + 1} boundaries, V={V}, "
              f"{man['seconds']} s", flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001
        man.update(status="failed", error=str(exc), traceback=traceback.format_exc(), finished_at=now_iso())
        write_json(model_dir / "manifest.json", man)
        traceback.print_exc()
        return 1


def main(argv=None):
    from .corpora import apply_corpus
    from .device import enforce_fallback_policy

    enforce_fallback_policy()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--config")
    g.add_argument("--all-local", action="store_true", help="All 20 models of the seven Mac profiles")
    p.add_argument("--max-params", type=float, default=None,
                   help="Skip models with more parameters than this (in billions), to keep memory low.")
    p.add_argument("--corpus")
    p.add_argument("--positions-per-text", type=int, default=8)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--model-id", help=argparse.SUPPRESS)
    p.add_argument("--model-dir", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker:
        cfg, _ = apply_corpus(load_config(args.config), args.corpus)
        return ranks_worker(cfg, args.model_id, Path(args.model_dir), args.positions_per_text)
    from .results import read_json
    from .stat import select_model_dirs

    known = {mid: read_json(d / "manifest.json")["model_loading"]["parameter_count_loaded"]
             for mid, d in select_model_dirs(resolve_path("runs")).items()}
    configs = [resolve_path(f"configs/{c}.yaml") for c in CONFIGS] if args.all_local else [Path(args.config)]
    jobs, seen = [], set()
    for path in configs:
        cfg, _ = apply_corpus(load_config(path), args.corpus)
        for mid in cfg["models"]:
            if mid in seen:
                continue
            seen.add(mid)
            n = known.get(mid)
            if args.max_params and n and n / 1e9 > args.max_params:
                print(f"[{mid}] skipped (--max-params {args.max_params})", flush=True)
                continue
            jobs.append((cfg, mid))
    run = new_run_dir(resolve_path(jobs[0][0]["output_root"]), "logit_ranks" + ("_all_local" if args.all_local else
                                                                                   "_" + jobs[0][0]["name"]))
    manifest = dict(kind="logit_ranks", protocol=PROTOCOL, status="running", started_at=now_iso(),
                    models=[m for _, m in jobs], positions_per_text=args.positions_per_text)
    write_json(run / "run_manifest.json", manifest)
    print(f"Run directory: {run}", flush=True)
    failed = []
    for cfg, mid in jobs:
        cmd = [sys.executable, "-m", "prenorm_probe.logit_ranks", "--worker", "--config", cfg["config_path"],
               "--model-id", mid, "--model-dir", str(run / "models" / safe_model_dirname(mid)),
               "--positions-per-text", str(args.positions_per_text)] + (["--corpus", args.corpus] if args.corpus else [])
        if subprocess.run(cmd, env=dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0", HF_HUB_OFFLINE="1")).returncode:
            failed.append(mid)
    manifest.update(status="complete" if not failed else "incomplete", failed_models=failed, finished_at=now_iso())
    write_json(run / "run_manifest.json", manifest)
    print(f"{manifest['status']}: {run}", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
