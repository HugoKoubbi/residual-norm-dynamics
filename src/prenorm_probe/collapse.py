"""Collapse geometry of the residual stream, measured at every pre-normalization site.

``prenorm-collapse --config C`` runs every model of a configuration (fresh worker
process per model, same loading, sites, corpus and MPS policy as ``prenorm-run``)
and records, at every site, how the *cloud of token vectors* is arranged. All
quantities use unit vectors x̂ = x/‖x‖ (geometry only; the norms were studied
before) and exclude position 0 (the first token, an "attention sink" with a huge
norm) unless stated.

Per text (sequence) and site, from the n = T − 1 unit vectors U (n × d):

* ``mean_cos``: average cosine between all pairs of tokens,
  (‖Σ x̂_i‖² − n) / (n(n − 1)). 1 = all tokens point the same way (full collapse).
* ``mean_cos_with0``: the same including position 0.
* ``pr_centered``: participation ratio (tr G)² / tr(G²) of the centred Gram
  matrix G = (U − ū)(U − ū)ᵀ, an effective number of directions the tokens
  spread over (1 = a line, n − 1 = all directions equally).
* ``mean_dir_share``: ‖ū‖², the share of the (unit) tokens' energy that lies along
  their common mean direction (0 = no common direction, 1 = all identical).
* per token: ``cos_to_mean``, the cosine between each token and its text's mean
  direction (saved per token, like the norms, for distribution plots).

Across the corpus, per site ("neural collapse" statistics, NC1-style ratio
tr Σ_W / tr Σ_B on unit vectors, for the K most frequent classes):

* classes = the token itself (current token id): low within/between means every
  occurrence of a word looks alike; growth with depth = contextualisation;
* classes = the next token: low within/between means tokens that precede the
  same next token are grouped together, the "linguistic collapse" of
  next-token prediction;
* a random-label control for each (every labelled token gets a class drawn at
  random with the corpus class frequencies), the value expected with no class
  structure.

For one example text, the full token-token cosine matrix and a 2-D principal-
component projection (orthogonal iteration on the Gram matrix) are kept at five
relative depths for the figures.

Every reduction runs on MPS with matrix products only (``eigh``/``svd`` would
fall back to the CPU for these sizes and are not used); only the reduced arrays
are copied to the host.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from .config import load_config, requested_revision, resolve_path, safe_model_dirname
from .results import code_state, new_run_dir, now_iso, read_json, write_json

N_CLASSES = 40          # most frequent classes kept for the NC statistics
MIN_PER_CLASS = 10      # occurrences required per class
EXAMPLE_DEPTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
EXAMPLE_TOKENS = 96     # tokens kept in the example similarity matrices (including position 0)


def _top_classes(labels: list[np.ndarray], k: int, min_count: int, seed: int) -> np.ndarray:
    allv = np.concatenate([v[v >= 0] for v in labels])
    ids, counts = np.unique(allv, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    ids, counts = ids[order], counts[order]
    return ids[counts >= min_count][:k]


def _orthogonal_iteration(G: torch.Tensor, k: int = 2, iters: int = 60, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k eigenpairs of a symmetric PSD matrix with matrix products and Gram-Schmidt only (stays on MPS)."""
    gen = torch.Generator().manual_seed(seed)
    Q = torch.randn(G.shape[0], k, generator=gen).to(G.device)
    for _ in range(iters):
        Q = G @ Q
        for j in range(k):
            for i in range(j):
                Q[:, j] = Q[:, j] - (Q[:, i] @ Q[:, j]) * Q[:, i]
            Q[:, j] = Q[:, j] / Q[:, j].norm().clamp(min=1e-30)
    lam = torch.stack([Q[:, j] @ (G @ Q[:, j]) for j in range(k)])
    return lam, Q


class CollapseRecorder:
    """Pre-hooks computing per-sequence collapse metrics and corpus class sums at every site (batch size 1)."""

    def __init__(self, sites, width: int, n_sites_example: dict, class_ids_cur: np.ndarray,
                 class_ids_next: np.ndarray, class_freq_cur: np.ndarray, class_freq_next: np.ndarray,
                 device: torch.device, seed: int = 0):
        self.sites = sites
        self.width = width
        self.device = device
        self.example_sites = n_sites_example  # site index -> example slot
        S = len(sites)
        self.map_cur = {int(c): i for i, c in enumerate(class_ids_cur)}
        self.map_next = {int(c): i for i, c in enumerate(class_ids_next)}
        self.Kc, self.Kn = len(class_ids_cur), len(class_ids_next)
        self.freq = {"cur": class_freq_cur / class_freq_cur.sum(), "next": class_freq_next / class_freq_next.sum()}
        # One extra "dump" row per accumulator collects unlabelled tokens, so the hooks never need a host sync.
        z = lambda k: torch.zeros(S, k + 1, width, device=device)  # noqa: E731
        self.sums = {"cur": z(self.Kc), "cur_shuf": z(self.Kc), "next": z(self.Kn), "next_shuf": z(self.Kn)}
        self.cnts = {k: torch.zeros(v.shape[1], device=device) for k, v in self.sums.items()}
        self.handles = []
        self.rows: dict[str, list] = {k: [] for k in ("mean_cos", "mean_cos_with0", "pr_centered", "mean_dir_share")}
        self.cos_to_mean: list[torch.Tensor] = []
        self.example = {}
        self.rng = np.random.default_rng(seed)
        self._cur = None
        self.calls = 0

    # --- per sequence ----------------------------------------------------------
    def begin(self, ids: np.ndarray, is_example: bool):
        T = len(ids)
        cur = np.full(T, self.Kc)          # dump row by default
        nxt = np.full(T, self.Kn)
        for t in range(1, T):
            cur[t] = self.map_cur.get(int(ids[t]), self.Kc)
            if t + 1 < T:
                nxt[t] = self.map_next.get(int(ids[t + 1]), self.Kn)
        lab = {"cur": cur, "next": nxt,
               "cur_shuf": self._random_labels(cur, self.Kc, "cur"), "next_shuf": self._random_labels(nxt, self.Kn, "next")}
        self._cur = {k: torch.as_tensor(v[1:], device=self.device) for k, v in lab.items()}
        self._cur.update({"is_example": is_example, "vals": [None] * len(self.sites), "ctm": [None] * len(self.sites)})
        for k in ("cur", "next", "cur_shuf", "next_shuf"):
            self.cnts[k].index_add_(0, self._cur[k], torch.ones(T - 1, device=self.device))

    def _random_labels(self, labels: np.ndarray, K: int, kind: str) -> np.ndarray:
        """Control with no class structure: every labelled token gets a class drawn at random with the corpus class
        frequencies, independently of its representation."""
        out = labels.copy()
        idx = np.nonzero(labels < K)[0]
        idx = idx[idx >= 1]
        out[idx] = self.rng.choice(K, size=idx.size, p=self.freq[kind])
        return out

    def end(self):
        vals = self._cur["vals"]
        for k in self.rows:
            self.rows[k].append(torch.stack([v[k] for v in vals]))
        self.cos_to_mean.append(torch.stack(self._cur["ctm"]))  # [S, n]
        self._cur = None

    # --- hooks -----------------------------------------------------------------
    def _make_hook(self, s_idx: int):
        def hook(module, args, kwargs):
            self.calls += 1
            x = args[0] if args else kwargs.get("hidden_states")
            if x is None or x.ndim != 3 or x.shape[0] != 1:
                raise RuntimeError(f"collapse hook at site {s_idx}: expected [1, T, d], got {getattr(x, 'shape', None)}")
            if x.device.type != self.device.type:
                raise RuntimeError(f"collapse hook at site {s_idx}: activation on {x.device}")
            xf = x[0].detach().to(torch.float32)                      # [T, d]
            U_all = xf / xf.norm(dim=-1, keepdim=True).clamp(min=1e-30)
            U = U_all[1:]                                               # exclude position 0
            n = U.shape[0]
            su = U.sum(0)
            mean_cos = (su @ su - n) / (n * (n - 1))
            sa = U_all.sum(0)
            mean_cos0 = (sa @ sa - (n + 1)) / ((n + 1) * n)
            ubar = su / n
            Uc = U - ubar
            Gc = Uc @ Uc.T
            pr = Gc.diagonal().sum() ** 2 / (Gc * Gc).sum().clamp(min=1e-30)
            mdir = ubar / ubar.norm().clamp(min=1e-30)
            ctm = U @ mdir
            self._cur["vals"][s_idx] = {"mean_cos": mean_cos, "mean_cos_with0": mean_cos0,
                                        "pr_centered": pr, "mean_dir_share": ubar @ ubar}
            self._cur["ctm"][s_idx] = ctm
            # corpus class sums (positions 1..T-1; unlabelled tokens go to the dump row)
            for k in ("cur", "next", "cur_shuf", "next_shuf"):
                self.sums[k][s_idx].index_add_(0, self._cur[k], U)
            if self._cur["is_example"] and s_idx in self.example_sites:
                m = min(EXAMPLE_TOKENS, U_all.shape[0])
                Ue = U_all[:m]
                lam, Q = _orthogonal_iteration(Gc, 2)
                scores = Q * lam.clamp(min=0).sqrt()
                self.example[s_idx] = {"cos_matrix": (Ue @ Ue.T).half(), "pca": scores, "pca_var": lam,
                                       "pca_total": Gc.diagonal().sum()}
            return None
        return hook

    def __enter__(self):
        for i, s in enumerate(self.sites):
            self.handles.append(s.module.register_forward_pre_hook(self._make_hook(i), with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []

    # --- corpus statistics -----------------------------------------------------
    def class_stats(self) -> dict:
        """NC1-style tr Σ_W / tr Σ_B on unit vectors, real and shuffled labels, and NC2 class-mean geometry."""
        out = {}
        for name in ("cur", "next"):
            for tag, key in (("", name), ("_shuffled", name + "_shuf")):
                sums, cnt = self.sums[key][:, :-1], self.cnts[key][:-1]   # drop the dump row
                ok = cnt > 0
                c = cnt[ok]
                N = c.sum().clamp(min=1)
                S_ = sums[:, ok]
                M = S_ / c[None, :, None]                                  # [S, K, d] class means
                mu = S_.sum(1) / N                                         # [S, d] mean of the labelled tokens
                within = (N - (S_.square().sum(-1) / c[None]).sum(-1)) / N  # Σ‖u‖² = 1 per token
                between = (c[None] * (M - mu[:, None]).square().sum(-1)).sum(-1) / N
                out[f"nc1_{name}{tag}"] = within / between.clamp(min=1e-30)
                if tag == "":
                    Mc = M - mu[:, None]
                    norms = Mc.norm(dim=-1)                              # [S, K]
                    out[f"nc2_equinorm_{name}"] = norms.std(-1) / norms.mean(-1).clamp(min=1e-30)
                    Mn = Mc / norms[..., None].clamp(min=1e-30)
                    C = Mn @ Mn.transpose(1, 2)                          # [S, K, K]
                    Kk = C.shape[-1]
                    off = ~torch.eye(Kk, dtype=torch.bool, device=C.device)
                    offv = C[:, off].reshape(C.shape[0], -1)
                    out[f"nc2_cos_mean_{name}"] = offv.mean(-1)
                    out[f"nc2_cos_std_{name}"] = offv.std(-1)
                    out[f"nc2_simplex_cos_{name}"] = torch.full_like(norms[:, 0], -1.0 / max(Kk - 1, 1))
                    out[f"n_classes_{name}"] = ok.sum()
                    out[f"n_tokens_{name}"] = N
        return out


def collapse_worker(cfg: dict, model_id: str, model_dir: Path) -> int:
    from .adapters import resolve_sites
    from .data import load_corpus, tokenize_corpus
    from .device import device_memory, environment_report, require_device, synchronize
    from .load_models import load_model, lock_entry_for, read_lock

    model_dir.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "running", "model_id": model_id, "started_at": now_iso(), "device": cfg["device"],
                "model_dtype": cfg["model_dtype"], "environment": environment_report(), "code": code_state(),
                "config_path": cfg["config_path"], "n_classes": N_CLASSES, "min_per_class": MIN_PER_CLASS,
                "position0": "excluded from every statistic except mean_cos_with0 and the example matrices",
                "geometry": "unit vectors x/||x|| (cosine geometry)"}
    write_json(model_dir / "manifest.json", manifest)
    try:
        device = require_device(cfg["device"])
        torch.manual_seed(cfg["seed"])
        entry = lock_entry_for(read_lock(resolve_path(cfg["models_lock"])), model_id)
        if cfg["model_dtype"] != "float32":
            from .dtype_validation import find_passing_dtype_report

            rep = find_passing_dtype_report(cfg, cfg["dtype_validation"]["proxies"][model_id],
                                            manifest["environment"]["packages"])
            if rep is None:
                raise RuntimeError(f"No passing dtype-validation report for {model_id}; run prenorm-validate-dtype.")
            manifest["dtype_validation"] = str(rep)
        loaded = load_model(model_id, entry, cfg["model_dtype"], cfg["attention"], device=cfg["device"])
        sm = resolve_sites(loaded.model, loaded.spec)
        records, corpus_sha = load_corpus(resolve_path(cfg["corpus"]["path"]))
        samples = tokenize_corpus(records[: cfg["num_samples"]], loaded.tokenizer, cfg["max_length"], False)
        ids = [np.array(s.input_ids) for s in samples]
        cur_lab = [v.copy() for v in ids]
        for v in cur_lab:
            v[0] = -1
        next_lab = [np.concatenate([v[1:], [-1]]) for v in ids]
        for v in next_lab:
            v[0] = -1
        cls_cur = _top_classes(cur_lab, N_CLASSES, MIN_PER_CLASS, cfg["seed"])
        cls_next = _top_classes(next_lab, N_CLASSES, MIN_PER_CLASS, cfg["seed"])

        def freq(labels, cls):
            allv = np.concatenate(labels)
            return np.array([(allv == c).sum() for c in cls], dtype=float)
        first = sm.sites[0].site_type
        bidx = [i for i, s in enumerate(sm.sites) if s.site_type in (first, "pre_final")]
        L = sm.num_layers
        ex_sites = {}
        for j, sdepth in enumerate(EXAMPLE_DEPTHS):
            ex_sites[bidx[int(round(sdepth * L))]] = j
        rec = CollapseRecorder(sm.sites, sm.width, ex_sites, cls_cur, cls_next, freq(cur_lab, cls_cur),
                               freq(next_lab, cls_next), device, cfg["seed"])
        t0 = time.perf_counter()
        with torch.inference_mode(), rec:
            for k, v in enumerate(ids):
                if len(v) < 4:
                    continue
                inp = torch.as_tensor(v[None], device=device)
                rec.begin(v, is_example=(k == 0))
                sm.backbone(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False,
                            output_attentions=False, output_hidden_states=False, return_dict=True)
                rec.end()
        synchronize(device)
        stats = rec.class_stats()
        arrays = {k: torch.stack(v, 1).cpu().numpy().astype(np.float32) for k, v in rec.rows.items()}  # [S, n_seq]
        ctm = torch.cat(rec.cos_to_mean, dim=1).cpu().numpy().astype(np.float16)                       # [S, N]
        corpus = {k: (v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v)) for k, v in stats.items()}
        ex_order = sorted(ex_sites, key=lambda s_: ex_sites[s_])
        np.savez_compressed(
            model_dir / "collapse.npz",
            **arrays, cos_to_mean=ctm,
            **{f"corpus_{k}": np.asarray(v, dtype=np.float32) for k, v in corpus.items()},
            site_layer=np.array([s.layer for s in sm.sites]), site_is_block_input=np.isin(np.arange(len(sm.sites)), bidx),
            site_type=np.array([s.site_type for s in sm.sites]).astype("U12"),
            example_sites=np.array(ex_order), example_depths=np.array(EXAMPLE_DEPTHS, dtype=np.float32),
            example_cos=np.stack([rec.example[s_]["cos_matrix"].cpu().numpy() for s_ in ex_order]),
            example_pca=np.stack([rec.example[s_]["pca"].cpu().numpy() for s_ in ex_order]).astype(np.float32),
            example_pca_var=np.stack([rec.example[s_]["pca_var"].cpu().numpy() for s_ in ex_order]).astype(np.float32),
            example_pca_total=np.array([float(rec.example[s_]["pca_total"]) for s_ in ex_order], dtype=np.float32),
            example_token_ids=ids[0][:EXAMPLE_TOKENS], example_tokens=np.array(
                [loaded.tokenizer.decode([int(i)]) for i in ids[0][:EXAMPLE_TOKENS]]).astype("U32"),
            class_ids_cur=cls_cur, class_ids_next=cls_next,
            class_tokens_cur=np.array([loaded.tokenizer.decode([int(i)]) for i in cls_cur]).astype("U32"),
            class_tokens_next=np.array([loaded.tokenizer.decode([int(i)]) for i in cls_next]).astype("U32"),
        )
        expected = len(sm.sites) * sum(1 for v in ids if len(v) >= 4)
        if rec.calls != expected:
            raise RuntimeError(f"hook calls {rec.calls} != expected {expected}")
        manifest.update({
            "status": "complete", "finished_at": now_iso(), "num_layers": L, "width": sm.width, "num_sites": len(sm.sites),
            "family": sm.family, "norm_kind": sm.norm_kind, "hybrid": sm.hybrid, "block_types": sm.block_types,
            "n_sequences": len(rec.rows["mean_cos"]), "n_tokens": int(ctm.shape[1]),
            "model_revision": entry["resolved_sha"], "corpus_sha256": corpus_sha,
            "parameter_count": loaded.parameter_count, "seconds": round(time.perf_counter() - t0, 2),
            "memory": device_memory(device.type),
            "classes_cur": [loaded.tokenizer.decode([int(i)]) for i in cls_cur],
            "classes_next": [loaded.tokenizer.decode([int(i)]) for i in cls_next],
        })
        write_json(model_dir / "manifest.json", manifest)
        print(f"[{model_id}] collapse metrics: {manifest['n_sequences']} texts, {len(sm.sites)} sites, "
              f"{manifest['seconds']} s")
        return 0
    except BaseException as exc:  # noqa: BLE001
        manifest.update({"status": "failed", "finished_at": now_iso(),
                         "error": {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}})
        write_json(model_dir / "manifest.json", manifest)
        print(f"[{model_id}] FAILED: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1


def main(argv: list[str] | None = None) -> int:
    from .device import enforce_fallback_policy, require_device

    enforce_fallback_policy()
    parser = argparse.ArgumentParser(description="Collapse geometry of the residual stream at every site.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--corpus", help="Corpus name (see prenorm_probe.corpora.CORPORA) or JSONL path replacing the "
                                         "configuration's corpus.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model-id", help=argparse.SUPPRESS)
    parser.add_argument("--model-dir", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    from .corpora import apply_corpus

    cfg, tag = apply_corpus(load_config(args.config), args.corpus)
    if args.worker:
        return collapse_worker(cfg, args.model_id, Path(args.model_dir))
    require_device(cfg["device"])
    run_dir = new_run_dir(resolve_path(cfg["output_root"]), f"collapse_{cfg['name']}" + (f"_{tag}" if tag else ""))
    write_json(run_dir / "run_manifest.json", {"kind": "collapse", "config": cfg["config_path"], "started_at": now_iso(),
                                               "models": cfg["models"], "corpus": cfg["corpus"]["path"]})
    print(f"Run directory: {run_dir}", flush=True)
    env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0", HF_HUB_OFFLINE="1")
    ok = True
    for mid in cfg["models"]:
        proc = subprocess.run([sys.executable, "-m", "prenorm_probe.collapse", "--worker", "--config", cfg["config_path"],
                               "--model-id", mid, "--model-dir", str(run_dir / "models" / safe_model_dirname(mid))]
                              + (["--corpus", args.corpus] if tag else []),
                              env=env)
        ok = ok and proc.returncode == 0
    print(f"Run {'complete' if ok else 'incomplete'}: {run_dir}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
