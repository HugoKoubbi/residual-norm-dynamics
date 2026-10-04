"""Result schemas, compact array serialization and manifests.

Layout of one invocation::

    runs/<RUN_ID>/
        run_manifest.json
        models/<org>__<name>/
            manifest.json  sites.json  samples.jsonl  token_norms.npz
            summary.csv  position_summary.csv  trajectories.npz   (prenorm-analyze)
            report.md  figures/                                  (prenorm-analyze / prenorm-plot)

``token_norms.npz`` (no pickled objects; read with ``allow_pickle=False``)::

    l2                           float32 [S, N]  per-token L2 norm at each site
    activation_nonfinite_count   int32   [S, N]  nonfinite input components
    sample_index, position, input_ids   int64 [N]
    is_special                   bool    [N]
    dx2_step                     float32 [S-1, N]  ||h_{s+1} - h_s||^2, consecutive sites (optional)
    dx2_block                    float32 [L, N]    ||x_{l+1} - x_l||^2, consecutive block inputs (optional)
    du2_step, du2_block          float32           same, for unit directions x/||x|| (= 2(1 - cos)) (optional)

The token axis N is shared by every site: column j is the same token
(sample_index[j], position[j]) at all 2L+1 sites.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import subprocess
import time
from pathlib import Path

import numpy as np

from .config import REPO_ROOT

SCHEMA_VERSION = "prenorm-probe/results/v1"
NPZ_KEYS = ("l2", "activation_nonfinite_count", "sample_index", "position", "input_ids", "is_special")
NPZ_OPTIONAL_KEYS = ("dx2_step", "dx2_block", "du2_step", "du2_block")


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def new_run_dir(output_root: Path, name: str) -> Path:
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{name}_{secrets.token_hex(3)}"
    path = output_root / run_id
    path.mkdir(parents=True, exist_ok=False)  # never reuse or overwrite silently
    return path


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_token_norms(path: Path, arrays: dict[str, np.ndarray]) -> None:
    if not set(NPZ_KEYS) <= set(arrays) <= set(NPZ_KEYS) | set(NPZ_OPTIONAL_KEYS):
        raise ValueError(f"token_norms keys {sorted(arrays)} do not match the schema {NPZ_KEYS} + {NPZ_OPTIONAL_KEYS}")
    l2 = np.asarray(arrays["l2"], dtype=np.float32)
    nf = np.asarray(arrays["activation_nonfinite_count"], dtype=np.int32)
    n = l2.shape[1]
    if nf.shape != l2.shape:
        raise ValueError("l2 and activation_nonfinite_count shapes differ.")
    for key in ("sample_index", "position", "input_ids", "is_special"):
        if np.asarray(arrays[key]).shape != (n,):
            raise ValueError(f"{key} must have shape ({n},)")
    extra = {}
    for key in NPZ_OPTIONAL_KEYS:
        if key in arrays:
            a = np.asarray(arrays[key], dtype=np.float32)
            if a.ndim != 2 or a.shape[1] != n:
                raise ValueError(f"{key} must have shape (K, {n})")
            extra[key] = a
    np.savez_compressed(
        path,
        **extra,
        l2=l2,
        activation_nonfinite_count=nf,
        sample_index=np.asarray(arrays["sample_index"], dtype=np.int64),
        position=np.asarray(arrays["position"], dtype=np.int64),
        input_ids=np.asarray(arrays["input_ids"], dtype=np.int64),
        is_special=np.asarray(arrays["is_special"], dtype=bool),
    )


def read_token_norms(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as npz:
        out = {k: npz[k] for k in npz.files}
    missing = set(NPZ_KEYS) - set(out)
    if missing:
        raise ValueError(f"{path} lacks arrays {sorted(missing)}")
    return out


def source_tree_hash() -> str:
    h = hashlib.sha256()
    for p in sorted((REPO_ROOT / "src").rglob("*.py")):
        h.update(str(p.relative_to(REPO_ROOT)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def code_state() -> dict:
    state = {"source_tree_sha256": source_tree_hash()}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True,
                               text=True, check=True).stdout.strip()
        state.update({"git_commit": commit, "uncommitted_changes": bool(dirty)})
    except Exception:  # noqa: BLE001
        state.update({"git_commit": None,
                      "uncommitted_changes": "not a git repository; see source_tree_sha256"})
    return state


def model_dirs(run_dir: Path) -> list[Path]:
    root = Path(run_dir) / "models"
    return sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []


def is_complete(model_dir: Path) -> bool:
    m = model_dir / "manifest.json"
    return m.exists() and read_json(m).get("status") == "complete"
