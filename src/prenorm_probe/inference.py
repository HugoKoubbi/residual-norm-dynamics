"""Run the locked checkpoints locally (``prenorm-inference``): continue a prompt, or type prompts one after the
other in an interactive session.

The weights are the snapshots recorded in ``models.lock.json``: nothing is downloaded and no remote code is run.
Where the recorded path does not exist (another machine, for example Windows), the same locked revision is looked
up in the local Hugging Face cache; ``--download`` fetches it if it is missing. Runs on CUDA, Apple MPS or the CPU.

Every checkpoint here is a base model: it continues a text, it does not follow instructions. Prompt it with the
beginning of the text you want ("The capital of France is"), not with a question addressed to it.

    prenorm-inference --list                                 # the models, their size and whether they are here
    prenorm-inference qwen3-1.7b --prompt "The theory of relativity"
    prenorm-inference gpt2                                   # interactive: one prompt per line, :q to quit
    prenorm-inference --ui                                   # the same in a small page in the browser
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import resolve_path

DTYPE_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}
HELP = "One prompt per line; the model continues it. :q (or Ctrl-D) quits, Ctrl-C stops a generation."


# ----------------------------------------------------------------------------
# Models, weights and memory
# ----------------------------------------------------------------------------

def read_models() -> dict:
    return json.loads(resolve_path("models.lock.json").read_text())["models"]


def resolve_model(name: str, models: dict) -> str:
    """A model id from the lock: exact id, exact name after the '/', or a unique substring (case-insensitive)."""
    if name in models:
        return name
    low = name.lower()
    exact = [m for m in models if m.split("/")[-1].lower() == low]
    hits = exact or [m for m in models if low in m.lower()]
    if len(hits) == 1:
        return hits[0]
    raise SystemExit(f"{name!r} matches {len(hits)} models{': ' + ', '.join(hits) if hits else ''}. "
                     "Use prenorm-inference --list for the names.")


def snapshot_for(entry: dict, download: bool = False) -> Path | None:
    """The local snapshot of the locked revision: the recorded path, else the local Hugging Face cache (downloaded
    first if `download`). None if it is not on this machine."""
    path = Path(entry["snapshot_path"])
    if path.exists() and all((path / f).exists() for f in entry["files"]):
        return path
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(entry["model_id"], revision=entry["resolved_sha"], local_files_only=not download,
                                      allow_patterns=entry["files"]))
    except Exception:          # not in the local cache (or the download failed): reported by the caller
        return None


def stored_dtype(snapshot: Path) -> str:
    cfg = json.loads((snapshot / "config.json").read_text())
    return str(cfg.get("torch_dtype") or cfg.get("dtype") or cfg.get("text_config", {}).get("dtype") or "float32")


def parameter_estimate(snapshot: Path) -> float:
    """Number of parameters from the size of the safetensors files and the dtype they are stored in."""
    size = sum(f.stat().st_size for f in snapshot.glob("*.safetensors"))
    return size / DTYPE_BYTES.get(stored_dtype(snapshot), 4)


def available_memory(device) -> int | None:
    """Bytes the model can use: free GPU memory on CUDA, available system memory otherwise (MPS shares it)."""
    import torch

    if device.type == "cuda":
        return int(torch.cuda.mem_get_info()[0])
    try:
        import psutil
    except ImportError:
        return None
    return int(psutil.virtual_memory().available)


def memory_need(snapshot: Path, dtype: str) -> float:
    """Bytes to load the model in `dtype`: the weights plus 20% for the activations."""
    return parameter_estimate(snapshot) * DTYPE_BYTES[dtype] * 1.2


def pick_device(name: str):
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda, but no CUDA GPU is available.")
    if name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("--device mps, but MPS is not available (Apple Silicon only).")
    return torch.device(name)


def pick_dtype(name: str, device) -> str:
    if name == "auto":
        return "float32" if device.type == "cpu" else "bfloat16"
    return name


def load(model_id: str, snapshot: Path, device, dtype: str):
    """Model and tokenizer from the snapshot, on `device`, in `dtype`, ready for generation."""
    import torch
    import transformers

    from .adapters import REGISTRY
    from .load_models import _dtype_kwarg

    transformers.logging.set_verbosity_error()        # notices (e.g. reference kernels) would land inside the text
    route = REGISTRY[model_id].loader if model_id in REGISTRY else "causal_lm"
    cls = transformers.Qwen3_5ForCausalLM if route == "qwen3_5_text" else transformers.AutoModelForCausalLM
    kwargs = {_dtype_kwarg(): getattr(torch, dtype), "local_files_only": True, "trust_remote_code": False,
              "use_safetensors": True}
    if device.type == "cuda":
        kwargs["device_map"] = {"": str(device)}       # straight to the GPU (on MPS: built on the host, then moved)
    try:
        model = cls.from_pretrained(snapshot, attn_implementation="sdpa", **kwargs)
    except (ValueError, NotImplementedError):          # an architecture without SDPA support
        model = cls.from_pretrained(snapshot, attn_implementation="eager", **kwargs)
    model.to(device).eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    return model, tokenizer


# ----------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------

def sampling_kwargs(tokenizer, max_new_tokens: int, temperature: float, top_p: float, top_k: int,
                    repetition_penalty: float) -> dict:
    """Arguments of model.generate: sampling at `temperature`, or greedy decoding at 0."""
    kwargs = {"max_new_tokens": max_new_tokens, "repetition_penalty": repetition_penalty,
              "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id}
    if temperature > 0:
        return kwargs | {"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": top_k}
    return kwargs | {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}


def generate(model, tokenizer, prompt: str, args, device) -> None:
    """Print the prompt and stream the model's continuation, then the speed."""
    import torch
    from transformers import TextStreamer

    ids = tokenizer(prompt, return_tensors="pt").to(device)
    if ids["input_ids"].shape[1] == 0:
        print("(the prompt is empty after tokenisation)")
        return
    kwargs = sampling_kwargs(tokenizer, args.max_new_tokens, args.temperature, args.top_p, args.top_k,
                             args.repetition_penalty)
    kwargs["streamer"] = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    print(prompt, end="", flush=True)
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            out = model.generate(**ids, **kwargs)
    except KeyboardInterrupt:
        print("\n(stopped)")
        return
    n = out.shape[1] - ids["input_ids"].shape[1]
    dt = time.perf_counter() - t0
    print(f"\n[{n} tokens in {dt:.1f} s, {n / dt:.1f} tokens/s]", flush=True)


def list_models(models: dict) -> None:
    """Parameters are estimated from the size of the weight files (multimodal checkpoints include their vision
    weights, which are not loaded)."""
    print(f"{'model':36s} {'≈ params':>10s} {'stored':>9s}  {'GB bf16':>7s} {'GB fp32':>7s}  here")
    for mid, entry in models.items():
        snap = snapshot_for(entry)
        if snap is None:
            print(f"{mid:36s} {'':>10s} {'':>9s}  {'':>7s} {'':>7s}  no")
            continue
        n = parameter_estimate(snap)
        print(f"{mid:36s} {n / 1e9:9.2f}B {stored_dtype(snap):>9s}  {2 * n / 1e9:7.1f} {4 * n / 1e9:7.1f}  yes")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=HELP)
    p.add_argument("model", nargs="?", help="Model id or part of it (e.g. qwen3-1.7b, gpt2-medium).")
    p.add_argument("--list", action="store_true", help="List the locked models and exit.")
    p.add_argument("--prompt", help="Continue this text once and exit (without it: interactive session).")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.7, help="0 = greedy decoding (always the likeliest token).")
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument("--seed", type=int, help="Fix the sampling for reproducible outputs.")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"],
                   help="auto: bfloat16 on a GPU, float32 on the CPU.")
    p.add_argument("--download", action="store_true",
                   help="Download the locked revision if it is not on this machine (otherwise nothing is fetched).")
    p.add_argument("--force", action="store_true", help="Load even if the model looks too large for the free memory.")
    p.add_argument("--ui", action="store_true", help="Open a small web page in the browser to choose the model and "
                                                     "prompt (served on this computer only).")
    p.add_argument("--port", type=int, default=8765, help="Port of the --ui page.")
    p.add_argument("--no-browser", action="store_true", help="With --ui: do not open the browser.")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")    # model text on a Windows console
    if args.ui:
        from .inference_ui import serve

        serve(pick_device(args.device), args.dtype, args.port, not args.no_browser, args.download,
              args.model and resolve_model(args.model, read_models()))
        return 0

    models = read_models()
    if args.list or not args.model:
        list_models(models)
        return 0
    model_id = resolve_model(args.model, models)
    snapshot = snapshot_for(models[model_id], args.download)
    if snapshot is None:
        raise SystemExit(f"{model_id} is not on this machine. Run again with --download to fetch the locked revision.")
    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    need = memory_need(snapshot, dtype)
    free = available_memory(device)
    if free is None:
        print("(psutil is not installed: the free memory is not checked)")
    elif need > 0.8 * free and not args.force:
        raise SystemExit(f"{model_id} needs about {need / 1e9:.1f} GB in {dtype}, and {free / 1e9:.1f} GB are free. "
                         "Close other applications, choose a smaller model, or pass --force.")
    print(f"Loading {model_id} on {device.type} in {dtype} (about {need / 1e9:.1f} GB) ...", flush=True)
    t0 = time.perf_counter()
    model, tokenizer = load(model_id, snapshot, device, dtype)
    print(f"Loaded in {time.perf_counter() - t0:.1f} s.", flush=True)

    if args.prompt is not None:
        generate(model, tokenizer, args.prompt, args, device)
        return 0
    print(HELP)
    while True:
        try:
            line = input("\nprompt> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if line.strip() in (":q", ":quit", "exit"):
            break
        if line.strip():
            generate(model, tokenizer, line, args, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
