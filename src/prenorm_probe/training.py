"""How the norm profile forms during training: intermediate checkpoints (``prenorm-training``).

Measures the token norms at every **block input** of the intermediate checkpoints of one training run, with the
corpus, tokenization and token selection of ``stat/`` (WikiText-2, 64 texts, 512 tokens, no special tokens,
position 0 excluded, float32). ``prenorm-training-report`` turns the saved arrays into ``training/``.

Suites (one training run each, several checkpoints of it):

* **SmolLM2** 135M / 360M / 1.7B and **SmolLM3** 3B (``HuggingFaceTB/*-intermediate-checkpoints``,
  ``HuggingFaceTB/SmolLM3-3B-checkpoints``): Llama-type sequential pre-norm blocks, the architecture of the models
  already studied (SmolLM2 and SmolLM3-3B are among them). First checkpoint after ~250B (SmolLM2) or 94B (SmolLM3)
  tokens: no early training.
* **Pythia** 14M (smoke test) / 160M / 410M / 1.4B / 2.8B (``EleutherAI/pythia-*``): GPT-NeoX blocks with a
  **parallel** residual, x_{t+1} = x_t + Attn(LN₁ x_t) + MLP(LN₂ x_t). Both norms read the same block input x_t, so the
  norm profile ‖x_t‖ (t = 0..L) is defined exactly as for the sequential models; only the intermediate site
  x_t + a_t (input of the second norm) does not exist. Checkpoints at steps 0 (the actual initialisation), 1, 2, 4,
  ..., 512, then every 1000 steps (2.1M tokens per step).

Per checkpoint and per token (position 0 excluded), saved to ``<out>/<revision>.npz``:

* ``r`` [L+1, N]: ‖x_t‖ at the input of block t (t < L) and of the final norm (t = L);
* ``dx2`` [L, N]: ‖x_{t+1} − x_t‖²; ``du2`` [L, N]: ‖x̂_{t+1} − x̂_t‖² (unit directions);
* ``a2``, ``m2`` [L, N]: ‖a_t‖², ‖m_t‖² of the attention and MLP outputs added to the residual in block t;
* ``ar``, ``mr`` [L, N]: their radial parts ⟨a_t, x̂_t⟩, ⟨m_t, x̂_t⟩ (what changes the norm at first order);
* ``sample_index``, ``position`` [N];
* ``xbar`` [L+1, d], ``abar``, ``mbar`` [L, d]: the mean over all tokens of x_t, a_t and m_t (the part common to
  all tokens; ``prenorm-training-report`` measures how it aligns from block to block).

Per checkpoint, in ``<revision>.json``: the resolved commit, training step and tokens, shapes, the Frobenius norms
of each block's output matrices (attention output projection, MLP down projection), the mean gain of both norms of
each block, the median row norm of the input embedding, and two checks of the hooks (x_{t+1} − x_t = a_t + m_t, and
x_t against ``output_hidden_states``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import REPO_ROOT, resolve_path

CORPUS = "data/wikitext2_test_64.jsonl"
MAX_LENGTH = 512
NUM_SAMPLES = 64

PYTHIA_STEPS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 24000,
                33000, 48000, 66000, 99000, 143000)


@dataclass(frozen=True)
class Suite:
    key: str
    repo: str
    label: str
    family: str              # gpt_neox | llama | smollm3
    tokens_per_step: int
    revisions: tuple[str, ...]
    tokenizer_revision: str
    note: str = ""


def _pythia(size: str) -> Suite:
    return Suite(f"pythia-{size}", f"EleutherAI/pythia-{size}", f"Pythia {size.upper()}",
                 "gpt_neox", 2_097_152, tuple(f"step{s}" for s in PYTHIA_STEPS), "step143000",
                 "GPT-NeoX, parallel attention and MLP; step 0 is the initialisation used for training")


SUITES = {s.key: s for s in [
    _pythia("14m"), _pythia("160m"), _pythia("410m"), _pythia("1.4b"), _pythia("2.8b"),
    Suite("smollm2-135m", "HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints", "SmolLM2 135M", "llama", 1_048_576,
          tuple(f"step-{240_000 * k}" for k in range(1, 9)), "step-1920000"),
    Suite("smollm2-360m", "HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints", "SmolLM2 360M", "llama", 1_572_864,
          tuple(f"step-{160_000 * k}" for k in range(1, 17)), "step-2560000"),
    Suite("smollm2-1.7b", "HuggingFaceTB/SmolLM2-1.7B-intermediate-checkpoints", "SmolLM2 1.7B", "llama", 2_097_152,
          tuple(f"step-{125_000 * k}" for k in (1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 32, 36, 41)), "step-5125000"),
    Suite("smollm3-3b", "HuggingFaceTB/SmolLM3-3B-checkpoints", "SmolLM3 3B", "smollm3", 2_359_296,
          tuple(f"stage1-step-{s}" for s in (40_000, 80_000, 160_000, 320_000, 640_000, 1_280_000, 2_000_000,
                                             2_800_000, 3_440_000))
          + ("stage2-step-3840000", "stage2-step-4200000", "stage3-step-4480000", "stage3-step-4720000"),
          "stage3-step-4720000", "stage 1: 0–3.45M steps; stage 2 (new data mixture): to 4.2M; stage 3 (decay): to 4.72M"),
]}


def step_of(revision: str) -> int:
    nums = re.findall(r"\d+", revision)
    return int(nums[-1]) if nums else -1


# ----------------------------------------------------------------------------
# Download (one checkpoint at a time, deleted after measurement)
# ----------------------------------------------------------------------------

def weight_patterns(repo: str, revision: str) -> tuple[list[str], str]:
    """The weight files to fetch, and the commit sha. A single model.safetensors is preferred when the revision
    also holds a sharded copy (Pythia 2.8B step 0 has both); no pickle files."""
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo, revision=revision)
    files = {s.rfilename for s in info.siblings}
    if "model.safetensors" in files:
        weights = ["model.safetensors"]
    elif "model.safetensors.index.json" in files:
        weights = ["model.safetensors.index.json", "model-*-of-*.safetensors"]
    else:
        raise RuntimeError(f"{repo}@{revision}: no safetensors weights ({sorted(files)[:10]}).")
    return ["config.json", *weights], info.sha


def download(repo: str, revision: str, dest: Path) -> tuple[Path, str, float]:
    from huggingface_hub import snapshot_download

    patterns, sha = weight_patterns(repo, revision)
    t0 = time.time()
    path = snapshot_download(repo, revision=sha, allow_patterns=patterns, local_dir=dest)
    return Path(path), sha, time.time() - t0


def download_tokenizer(suite: Suite, dest: Path) -> tuple[Path, str]:
    from huggingface_hub import HfApi, snapshot_download

    sha = HfApi().model_info(suite.repo, revision=suite.tokenizer_revision).sha
    path = snapshot_download(suite.repo, revision=sha, local_dir=dest,
                             allow_patterns=["tokenizer*", "special_tokens_map.json", "vocab.json", "merges.txt",
                                             "config.json"])
    return Path(path), sha


# ----------------------------------------------------------------------------
# Model structure
# ----------------------------------------------------------------------------

_NORMS = {"gpt_neox": {"LayerNorm"}, "llama": {"LlamaRMSNorm"}, "smollm3": {"SmolLM3RMSNorm"}}


def locate(model) -> dict:
    """Block list, final norm, attention/MLP modules and output matrices, by explicit paths per family."""
    mt = model.config.model_type
    if mt == "gpt_neox":
        bb = model.gpt_neox
        layers, final, embed = bb.layers, bb.final_layer_norm, bb.embed_in
        attn = [l.attention for l in layers]
        mlp = [l.mlp for l in layers]
        w_attn = [l.attention.dense.weight for l in layers]
        w_mlp = [l.mlp.dense_4h_to_h.weight for l in layers]
        parallel = bool(model.config.use_parallel_residual)
    elif mt in ("llama", "smollm3"):
        bb = model.model
        layers, final, embed = bb.layers, bb.norm, bb.embed_tokens
        attn = [l.self_attn for l in layers]
        mlp = [l.mlp for l in layers]
        w_attn = [l.self_attn.o_proj.weight for l in layers]
        w_mlp = [l.mlp.down_proj.weight for l in layers]
        parallel = False
    else:
        raise RuntimeError(f"model_type {mt!r} has no adapter here.")
    norms = [(l.input_layernorm, l.post_attention_layernorm) for l in layers] + [(final,)]
    for group in norms:
        for n in group:
            if type(n).__name__ not in _NORMS[mt]:
                raise RuntimeError(f"Unexpected norm class {type(n).__name__} in {mt}.")
    return {"model_type": mt, "layers": layers, "final": final, "embed": embed, "attn": attn, "mlp": mlp,
            "w_attn": w_attn, "w_mlp": w_mlp, "norms": norms, "parallel": parallel}


def weight_stats(loc: dict) -> dict:
    import torch

    with torch.no_grad():
        f = lambda w: float(w.detach().float().norm())                                    # noqa: E731
        gain = lambda n: float(n.weight.detach().float().mean()) if getattr(n, "weight", None) is not None \
            else None                                                                     # noqa: E731
        emb = loc["embed"].weight.detach().float()
        return {"w_attn_fro": [f(w) for w in loc["w_attn"]], "w_mlp_fro": [f(w) for w in loc["w_mlp"]],
                "gain_attn": [gain(g[0]) for g in loc["norms"][:-1]],
                "gain_mlp": [gain(g[1]) for g in loc["norms"][:-1]],
                "gain_final": gain(loc["final"]),
                "embed_row_norm_median": float(emb.norm(dim=1).median()),
                "embed_shape": list(emb.shape)}


# ----------------------------------------------------------------------------
# Measurement
# ----------------------------------------------------------------------------

def _first(out):
    return out[0] if isinstance(out, tuple) else out


def record(model, loc: dict, samples, device) -> tuple[dict, dict]:
    """One causal forward per text (batch size 1, no padding). Returns the per-token arrays and the hook checks."""
    import torch

    states, A, M = [], [], []

    def pre(_m, args, kwargs):
        states.append((args[0] if args else kwargs["hidden_states"]).detach())

    handles = [m.register_forward_pre_hook(pre, with_kwargs=True) for m in list(loc["layers"]) + [loc["final"]]]
    handles += [m.register_forward_hook(lambda _m, _i, o: A.append(_first(o).detach())) for m in loc["attn"]]
    handles += [m.register_forward_hook(lambda _m, _i, o: M.append(_first(o).detach())) for m in loc["mlp"]]
    L = len(loc["layers"])
    cols = {k: [] for k in ("r", "dx2", "du2", "a2", "m2", "ar", "mr")}
    sidx, pos = [], []
    sums = {"xbar": 0.0, "abar": 0.0, "mbar": 0.0}       # sums over all tokens -> mean vectors (float64)
    checks = {"sum_rel_err_max": 0.0, "hidden_states_rel_err_max": None}
    try:
        with torch.no_grad():
            for j, s in enumerate(samples):
                states.clear(), A.clear(), M.clear()
                ids = torch.tensor([s.input_ids], device=device)
                out = model(input_ids=ids, use_cache=False, output_hidden_states=(j == 0))
                if len(states) != L + 1 or len(A) != L or len(M) != L:
                    raise RuntimeError(f"hooks fired {len(states)}/{len(A)}/{len(M)} times, expected {L + 1}/{L}/{L}")
                X = torch.stack([h[0, 1:] for h in states]).float()                  # [L+1, n, d]
                a = torch.stack([h[0, 1:] for h in A]).float()                       # [L, n, d]
                m = torch.stack([h[0, 1:] for h in M]).float()
                if j == 0:
                    hs = out.hidden_states
                    err = max(float((hs[t][0, 1:].float() - X[t]).norm() / X[t].norm()) for t in range(L))
                    checks["hidden_states_rel_err_max"] = err
                r = X.norm(dim=-1)
                D = X[1:] - X[:-1]
                rel = float(((D - a - m).norm(dim=-1) / D.norm(dim=-1).clamp(min=1e-30)).max())
                checks["sum_rel_err_max"] = max(checks["sum_rel_err_max"], rel)
                u = X / r[..., None]
                xh = u[:-1]
                vals = {"r": r, "dx2": (D ** 2).sum(-1), "du2": ((u[1:] - u[:-1]) ** 2).sum(-1),
                        "a2": (a ** 2).sum(-1), "m2": (m ** 2).sum(-1), "ar": (a * xh).sum(-1),
                        "mr": (m * xh).sum(-1)}
                for k, v in vals.items():
                    cols[k].append(v.cpu().numpy().astype(np.float32))
                for k, v in (("xbar", X), ("abar", a), ("mbar", m)):
                    sums[k] = sums[k] + v.sum(1).cpu().numpy().astype(np.float64)
                n = X.shape[1]
                sidx.append(np.full(n, s.sample_index, dtype=np.int32))
                pos.append(np.arange(1, n + 1, dtype=np.int32))
    finally:
        for h in handles:
            h.remove()
    arrays = {k: np.concatenate(v, axis=1) for k, v in cols.items()}
    arrays["sample_index"] = np.concatenate(sidx)
    arrays["position"] = np.concatenate(pos)
    for k, v in sums.items():                                # [L+1, d] / [L, d], mean over all tokens
        arrays[k] = (v / arrays["r"].shape[1]).astype(np.float32)
    return arrays, checks


def measure_revision(suite: Suite, revision: str, tokenizer, samples, out_dir: Path, work: Path, device,
                     keep: bool = False) -> dict:
    import torch
    import transformers

    from .device import empty_cache, synchronize

    dest = work / f"{suite.key}__{revision}"
    path, sha, dl = download(suite.repo, revision, dest)
    t0 = time.time()
    # On CUDA the weights go straight to the GPU (Colab's host RAM, ~12.7 GB, cannot hold Pythia 2.8B in float32
    # next to its file); on MPS the model is built on the host and moved (device_map hung on MPS, see load_models).
    extra = {"device_map": {"": str(device)}} if device.type == "cuda" else {}
    model, info = transformers.AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        attn_implementation="eager", output_loading_info=True, **extra)
    missing = list(info.get("missing_keys", []))
    if missing or info.get("mismatched_keys"):
        raise RuntimeError(f"{suite.repo}@{revision}: missing {missing[:5]} mismatched {info.get('mismatched_keys')}")
    model.to(device).eval()
    loc = locate(model)
    arrays, checks = record(model, loc, samples, device)
    synchronize(device)
    raw_cfg = json.loads((path / "config.json").read_text())
    meta = {"suite": suite.key, "repo": suite.repo, "revision": revision, "sha": sha, "step": step_of(revision),
            "tokens": step_of(revision) * suite.tokens_per_step, "model_type": loc["model_type"],
            "parallel_residual": loc["parallel"], "L": len(loc["layers"]), "d": int(model.config.hidden_size),
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "stored_dtype": raw_cfg.get("torch_dtype") or raw_cfg.get("dtype"), "dtype": "float32",
            "device": str(device), "unexpected_keys": len(info.get("unexpected_keys", [])), "checks": checks,
            "weights": weight_stats(loc), "download_seconds": round(dl, 1),
            "measure_seconds": round(time.time() - t0, 1), "num_tokens": int(arrays["r"].shape[1])}
    np.savez_compressed(out_dir / f"{revision}.npz", **arrays)
    (out_dir / f"{revision}.json").write_text(json.dumps(meta, indent=2))
    del model, loc
    empty_cache(device.type)
    if not keep:
        shutil.rmtree(dest, ignore_errors=True)
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--suite", required=True, choices=sorted(SUITES))
    ap.add_argument("--revisions", nargs="*", help="override the suite's checkpoint list ('all': every branch)")
    ap.add_argument("--out", help="output directory (default runs/<stamp>_training_<suite>); rerun to resume")
    ap.add_argument("--work", default=None, help="download directory (default <out>/_download), emptied as it goes")
    ap.add_argument("--device", default="mps", choices=["mps", "cuda"])
    ap.add_argument("--keep", action="store_true", help="keep the downloaded weights")
    ap.add_argument("--no-xet", action="store_true", help="plain HTTPS downloads (HF_HUB_DISABLE_XET=1)")
    args = ap.parse_args(argv)
    if args.no_xet:
        os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ.pop("HF_HUB_OFFLINE", None)

    from .data import load_corpus, tokenize_corpus
    from .device import require_device

    suite = SUITES[args.suite]
    device = require_device(args.device)
    out = resolve_path(args.out) if args.out else \
        REPO_ROOT / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}_training_{suite.key}"
    out.mkdir(parents=True, exist_ok=True)
    work = Path(args.work) if args.work else out / "_download"
    work.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    tok_path, tok_sha = download_tokenizer(suite, work / "_tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(tok_path, local_files_only=True, trust_remote_code=False)
    records, corpus_sha = load_corpus(resolve_path(CORPUS))
    samples = tokenize_corpus(records[:NUM_SAMPLES], tokenizer, MAX_LENGTH, False)
    (out / "suite.json").write_text(json.dumps(
        {"suite": suite.key, "repo": suite.repo, "label": suite.label, "family": suite.family,
         "tokens_per_step": suite.tokens_per_step, "tokenizer_revision": suite.tokenizer_revision,
         "tokenizer_sha": tok_sha, "corpus": CORPUS, "corpus_sha256": corpus_sha, "num_samples": NUM_SAMPLES,
         "max_length": MAX_LENGTH, "add_special_tokens": False, "position_0": "excluded", "note": suite.note},
        indent=2))
    revisions = args.revisions or list(suite.revisions)
    if revisions == ["all"]:                 # every checkpoint the repository holds, in training order
        from huggingface_hub import HfApi

        refs = [b.name for b in HfApi().list_repo_refs(suite.repo).branches if b.name != "main"]
        revisions = sorted(refs, key=step_of)
    print(f"[{suite.key}] {len(revisions)} checkpoints -> {out}", flush=True)
    for rev in revisions:
        if (out / f"{rev}.json").exists():
            print(f"  {rev}: done, skipped", flush=True)
            continue
        try:
            meta = measure_revision(suite, rev, tokenizer, samples, out, work, device, args.keep)
        except Exception as exc:  # keep going: one missing checkpoint does not invalidate the others
            print(f"  {rev}: FAILED {type(exc).__name__}: {exc}", flush=True)
            (out / f"{rev}.failed.txt").write_text(f"{type(exc).__name__}: {exc}\n")
            continue
        c = meta["checks"]
        print(f"  {rev}: L={meta['L']} N={meta['num_tokens']} download {meta['download_seconds']} s, "
              f"measure {meta['measure_seconds']} s, checks {c['sum_rel_err_max']:.1e} / "
              f"{c['hidden_states_rel_err_max']:.1e}", flush=True)
    shutil.rmtree(work, ignore_errors=True) if not args.keep else None
    return 0


if __name__ == "__main__":
    sys.exit(main())
