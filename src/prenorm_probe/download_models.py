"""Resolve model revisions to immutable commit SHAs and download exact snapshots.

Acquisition is separate from execution: measurement code only ever loads the
locked local snapshot with ``local_files_only=True``. Only top-level config,
tokenizer and safetensors files are fetched; other framework formats (ONNX,
TF, Flax, PyTorch ``.bin``) are skipped.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import time
from pathlib import Path

from .adapters import spec_for
from .config import load_config, requested_revision, resolve_path

INCLUDE_PATTERNS = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "tokenizer.model",
    "chat_template.jinja",
    "*.safetensors",
    "model.safetensors.index.json",
]


# Native (non-Transformers) duplicates of the weights, e.g. Mistral's consolidated.safetensors.
EXCLUDE_PATTERNS = ["consolidated*.safetensors"]


def select_files(repo_files: list[str]) -> list[str]:
    chosen = [f for f in repo_files if "/" not in f and any(fnmatch.fnmatch(f, p) for p in INCLUDE_PATTERNS)
              and not any(fnmatch.fnmatch(f, p) for p in EXCLUDE_PATTERNS)]
    if not any(f.endswith(".safetensors") for f in chosen):
        raise RuntimeError("Repository has no top-level safetensors weights; other formats are not used.")
    if "config.json" not in chosen:
        raise RuntimeError("Repository has no config.json.")
    return sorted(chosen)


def load_lock(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"schema": "prenorm-probe/models.lock/v1", "models": {}}


def download_one(model_id: str, revision: str) -> dict:
    from huggingface_hub import HfApi, snapshot_download

    spec_for(model_id)  # refuse unregistered models early
    api = HfApi()
    info = api.model_info(model_id, revision=revision)
    sha = info.sha
    if not sha or len(sha) != 40:
        raise RuntimeError(f"Could not resolve {model_id}@{revision} to a full commit SHA (got {sha!r}).")
    files = select_files([s.rfilename for s in info.siblings])
    t0 = time.time()
    local = snapshot_download(model_id, revision=sha, allow_patterns=files)
    elapsed = time.time() - t0
    missing = [f for f in files if not (Path(local) / f).exists()]
    if missing:
        raise RuntimeError(f"Snapshot for {model_id} is missing {missing}.")
    if sha not in str(local):
        raise RuntimeError(f"Snapshot path {local} does not correspond to commit {sha}.")
    return {
        "model_id": model_id,
        "requested_revision": revision,
        "resolved_sha": sha,
        "snapshot_path": str(local),
        "files": files,
        "gated": bool(getattr(info, "gated", False)),
        "download_seconds": round(elapsed, 2),
        "resolved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download locked snapshots for the models in a configuration.")
    parser.add_argument("--config", required=True, action="append",
                        help="Configuration(s) whose models to download; repeatable.")
    parser.add_argument("--lock", default=None, help="Lock file (default: the config's models_lock).")
    args = parser.parse_args(argv)

    for cfg_path in args.config:
        cfg = load_config(cfg_path)
        lock_path = resolve_path(args.lock or cfg["models_lock"])
        lock = load_lock(lock_path)
        for model_id in cfg["models"]:
            rev = requested_revision(cfg, model_id)
            existing = lock["models"].get(model_id)
            if existing and existing["requested_revision"] == rev and Path(existing["snapshot_path"]).exists() \
                    and all((Path(existing["snapshot_path"]) / f).exists() for f in existing["files"]):
                print(f"[lock] {model_id} already locked at {existing['resolved_sha']} (cached).")
                continue
            print(f"[download] {model_id}@{rev} ...", flush=True)
            entry = download_one(model_id, rev)
            lock["models"][model_id] = entry
            lock_path.write_text(json.dumps(lock, indent=2) + "\n")
            print(f"[lock] {model_id} -> {entry['resolved_sha']} ({len(entry['files'])} files, "
                  f"{entry['download_seconds']} s)")
        print(f"Lock file: {lock_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
