"""Norms and isotropy of the token embedding vectors (``prenorm-embeddings``).

Reads the input embedding matrix W_E (and the output embedding W_U when it is a separate matrix) of every
locked model directly from its safetensors files, without building the model. For the rows of the real
vocabulary (padding rows beyond the tokenizer's size are counted separately), it measures:

* the norm of every embedding vector;
* the share of the vectors' energy along their common mean vector, ‖μ‖² / mean ‖e‖²;
* the mean cosine between all pairs of vectors (exact, from the sum of the unit vectors);
* the spectrum of the covariance of the vectors (centred), and of their directions (unit vectors): the
  effective number of directions (participation ratio (Σλ)²/Σλ²) and the share of the top direction.

An isotropic cloud (every direction equally likely) has a mean cosine of 0, no common direction, and an
effective number of directions close to d (exactly d/(1 + d/V) for V Gaussian vectors in dimension d).
Reductions run on MPS in chunks of rows; only the d×d covariance matrices are diagonalised on the host.
Writes ``runs/<ts>_embeddings/<model>.npz`` and the report ``embeddings/``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import torch

from .config import REPO_ROOT, resolve_path, safe_model_dirname
from .results import new_run_dir, now_iso, write_json

INPUT_KEYS = ("wte.weight", "embed_tokens.weight")
OUTPUT_KEYS = ("lm_head.weight",)
CHUNK = 32768


def find_tensor(snapshot: str, suffixes) -> tuple[str, str] | None:
    from safetensors import safe_open

    for f in sorted(glob.glob(os.path.join(snapshot, "*.safetensors"))):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                if k.endswith(suffixes) and "visual" not in k:
                    return f, k
    return None


def load_tensor(path: str, key: str) -> torch.Tensor:
    from safetensors import safe_open

    with safe_open(path, "pt") as h:
        return h.get_tensor(key)


def embedding_stats(W: torch.Tensor, n_real: int, device: torch.device) -> dict:
    """Statistics of the first n_real rows of W (vocabulary), chunked reductions on the device."""
    V, d = n_real, W.shape[1]
    # Each chunk is reduced in float32 on the device (MPS has no float64); chunk results are summed in float64.
    norms, s, su = [], np.zeros(d), np.zeros(d)
    G, Gu = np.zeros((d, d)), np.zeros((d, d))
    for start in range(0, V, CHUNK):
        x = W[start:min(V, start + CHUNK)].to(device=device, dtype=torch.float32)
        n = x.norm(dim=1)
        u = x / n.clamp(min=1e-30)[:, None]
        norms.append(n.cpu())
        s += x.sum(0).cpu().numpy()
        su += u.sum(0).cpu().numpy()
        G += (x.T @ x).cpu().numpy()
        Gu += (u.T @ u).cpu().numpy()
        del x, u, n
    norms = torch.cat(norms).numpy().astype(np.float64)
    mu, mu_u = s / V, su / V
    cov = G / V - np.outer(mu, mu)
    cov_u = Gu / V - np.outer(mu_u, mu_u)
    lam = np.clip(np.linalg.eigvalsh(cov)[::-1], 0, None)
    lam_u = np.clip(np.linalg.eigvalsh(cov_u)[::-1], 0, None)
    sumu2 = float((su ** 2).sum())
    return {
        "norms": norms, "eig": lam, "eig_dir": lam_u,
        "mean_dir_share": float((mu ** 2).sum() / np.mean(norms ** 2)),
        "mean_cos": (sumu2 - V) / (V * (V - 1)),
        "pr": float(lam.sum() ** 2 / (lam ** 2).sum()), "pr_dir": float(lam_u.sum() ** 2 / (lam_u ** 2).sum()),
        "top1_share": float(lam[0] / lam.sum()), "top1_share_dir": float(lam_u[0] / lam_u.sum()),
        "pr_isotropic": d / (1 + d / V), "d": d, "V": V,
    }


def tokenizer_size(snapshot: str) -> int | None:
    try:
        from transformers import AutoTokenizer

        return len(AutoTokenizer.from_pretrained(snapshot))
    except Exception:  # noqa: BLE001
        return None


def measure(out_run: Path, device: torch.device) -> None:
    from .load_models import read_lock

    lock = read_lock(resolve_path("models.lock.json"))
    for mid, entry in lock["models"].items():
        snap = entry["snapshot_path"]
        if not os.path.isdir(snap):
            print(f"[{mid}] no local snapshot, skipped", flush=True)
            continue
        n_tok = tokenizer_size(snap)
        res = {"model_id": mid, "tokenizer_size": n_tok}
        for which, suffixes in (("input", INPUT_KEYS), ("output", OUTPUT_KEYS)):
            found = find_tensor(snap, suffixes)
            if found is None:
                continue
            W = load_tensor(*found)
            rows = W.shape[0]
            n_real = min(rows, n_tok) if n_tok else rows
            st = embedding_stats(W, n_real, device)
            pad = None
            if rows > n_real:
                pad = W[n_real:].float().norm(dim=1).numpy()
            res[which] = {k: v for k, v in st.items()}
            res[which].update(tensor=found[1], rows=rows, dtype=str(W.dtype), padding_norms=pad)
            del W
            if device.type == "mps":
                torch.mps.empty_cache()
        np.savez_compressed(out_run / f"{safe_model_dirname(mid)}.npz",
                            **{f"{w}_{k}": (np.asarray(v) if v is not None else np.array([]))
                               for w in ("input", "output") if w in res for k, v in res[w].items()},
                            model_id=np.array(mid), tokenizer_size=np.array(n_tok or -1))
        msg = ", ".join(f"{w}: V={res[w]['V']}, d={res[w]['d']}, mean cos {res[w]['mean_cos']:.3f}, "
                        f"PR/d {res[w]['pr'] / res[w]['d']:.2f}" for w in ("input", "output") if w in res)
        print(f"[{mid}] {msg}", flush=True)


def main(argv=None) -> int:
    from .device import enforce_fallback_policy, require_device

    enforce_fallback_policy()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--report-only", type=Path, help="Make the report from an existing runs/*_embeddings directory")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "embeddings")
    args = p.parse_args(argv)
    if args.report_only:
        run = resolve_path(args.report_only).resolve()
    else:
        device = require_device("mps")
        run = new_run_dir(resolve_path("runs"), "embeddings")
        write_json(run / "run_manifest.json", {"kind": "embeddings", "started_at": now_iso()})
        measure(run, device)
    from .embeddings_report import report

    report(run, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
