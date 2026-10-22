"""Backward pass: the gradient of the next-token loss at every pre-normalization site, token by token.

``prenorm-backward --config C [--corpus NAME]`` runs every model of a
configuration (fresh worker process per model, same loading, sites, corpus and
MPS policy as ``prenorm-run``). For each text (batch size 1):

* the token embeddings are computed and marked as requiring a gradient; the
  model parameters are frozen (no weight gradient is ever formed);
* loss = Σ_i CE(logits_i, token_{i+1}) over the T − 1 predicted positions. The
  *sum* (not the mean) is used so that the gradient of one token's own loss is
  of order 1 whatever the text length;
* one backward pass. At every site s, a tensor hook on the normalization input
  x_s (the residual stream, the same tensor that the skip connection carries)
  receives g_s = ∂loss/∂x_s, the total gradient through the norm *and* the skip.

Saved per token (``backward.npz``; float32 reductions of the gradients):

* ``g_l2[s, n]``      ‖g‖, the size of the error signal at that site;
* ``g_radial[s, n]``  g·x̂, the component along the token's own direction:
  −g·x̂ > 0 means the loss would decrease if that vector were made longer;
* ``x_l2[s, n]``      ‖x‖ in the same pass (so ‖g‖·‖x‖, the loss change for a
  relative perturbation of x, can be formed);
* ``g_cos_step[s, n]`` cos(g_s, g_{s+1}) between the gradient at a site and at
  the next site (how much one sublayer turns the error signal backward);
  NaN for the last site;
* ``loss[n]``         the token's own next-token cross-entropy (nats);
* ``position``, ``sample_index``, ``input_ids``.

The last position of a text predicts nothing and every other position is before
it, so no loss depends on it: its gradient is exactly 0 everywhere. It is kept
with NaN gradients (and NaN loss) and excluded by the analysis.

Memory. Each decoder layer is wrapped in non-reentrant activation checkpointing
(``torch.utils.checkpoint``): only the layer inputs are kept during the forward
pass and each layer's activations are recomputed during the backward pass. The
gradients are the same (the recomputation is exact); without it, the float32
4B models exceeded the 32 GB of unified memory. The site pre-hooks ignore the
recomputation (they record the original forward pass only).

Lower precision. A bfloat16 model is accepted only when its float32 proxy (same
``dtype_validation.proxies`` as the forward runs) has a passing *backward*
report: ``prenorm-backward --config C --validate-dtype`` runs the proxy in both
dtypes on the configuration's corpus and compares the quantities the figures
show against ``THRESHOLDS`` (fixed before any comparison was run).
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
from .results import code_state, new_run_dir, now_iso, read_json, write_json

# Fixed before any comparison was run. Relative differences are |low − f32| / |f32|.
THRESHOLDS = {
    # per site, median over tokens of ||g|| (gradient-norm figures)
    "site_median_grad_max_rel_diff": 0.10,
    # per site, median over tokens of cos(−g, x) (radial-share figure), absolute
    "site_median_radial_cos_max_abs_diff": 0.05,
    # mean next-token loss over all predicted tokens
    "mean_loss_rel_diff": 0.02,
}


class GradRecorder:
    """Forward pre-hooks that attach a gradient hook to each site's input (batch size 1)."""

    def __init__(self, sites, device: torch.device):
        self.sites = sites
        self.device = device
        self.handles = []
        self.calls_fwd = 0
        self.calls_bwd = 0
        self.order_breaks = 0
        self._x = {}
        self._prev = None  # (site index, normalized gradient) of the site whose gradient arrived last
        self.cur = {}
        self.recomputing = False  # True during backward: checkpoint recomputation re-runs the forward pre-hooks

    def begin(self, T: int):
        S = len(self.sites)
        nan = lambda: torch.full((S, T), float("nan"), device=self.device)  # noqa: E731
        self.cur = {"g_l2": nan(), "g_radial": nan(), "x_l2": nan(), "g_cos_step": nan()}
        self._x, self._prev = {}, None

    def _make_pre_hook(self, s_idx: int):
        def pre_hook(module, args, kwargs):
            if self.recomputing:
                return None
            self.calls_fwd += 1
            x = args[0] if args else kwargs.get("hidden_states")
            if x is None or x.ndim != 3 or x.shape[0] != 1:
                raise RuntimeError(f"backward pre-hook at site {s_idx}: expected [1, T, d], got {getattr(x, 'shape', None)}")
            if x.device.type != self.device.type:
                raise RuntimeError(f"backward pre-hook at site {s_idx}: activation on {x.device}")
            if not x.requires_grad:
                raise RuntimeError(f"site {s_idx}: the residual stream does not require a gradient")
            xf = x[0].detach().to(torch.float32)
            n = xf.norm(dim=-1)
            self.cur["x_l2"][s_idx] = n
            self._x[s_idx] = xf / n.clamp(min=1e-30)[:, None]
            x.register_hook(self._make_grad_hook(s_idx))
            return None
        return pre_hook

    def _make_grad_hook(self, s_idx: int):
        def grad_hook(g):
            self.calls_bwd += 1
            gf = g[0].detach().to(torch.float32)                      # [T, d]
            gn = gf.norm(dim=-1)
            self.cur["g_l2"][s_idx] = gn
            self.cur["g_radial"][s_idx] = (gf * self._x[s_idx]).sum(-1)
            ghat = gf / gn.clamp(min=1e-30)[:, None]
            if self._prev is not None and self._prev[0] == s_idx + 1:
                self.cur["g_cos_step"][s_idx] = (ghat * self._prev[1]).sum(-1)
            elif self._prev is not None:
                self.order_breaks += 1
            self._prev = (s_idx, ghat)
            return None
        return grad_hook

    def __enter__(self):
        for i, s in enumerate(self.sites):
            self.handles.append(s.module.register_forward_pre_hook(self._make_pre_hook(i), with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []


def checkpoint_layers(model, sites) -> int:
    """Wrap every decoder layer (the parent module of each block-input norm) in non-reentrant checkpointing."""
    import functools

    from torch.utils.checkpoint import checkpoint

    parents = {id(child): parent for parent in model.modules() for child in parent.children()}
    first = sites[0].site_type
    n = 0
    for site in sites:
        if site.site_type != first:
            continue
        layer = parents[id(site.module)]
        orig = layer.forward

        @functools.wraps(orig)
        def forward(*args, _orig=orig, **kwargs):
            return checkpoint(_orig, *args, use_reentrant=False, **kwargs)

        layer.forward = forward
        n += 1
    return n


def backward_worker(cfg: dict, model_id: str, model_dir: Path, max_texts: int | None = None,
                    use_checkpoint: bool = True) -> int:
    from .adapters import resolve_sites
    from .data import load_corpus, tokenize_corpus
    from .device import device_memory, environment_report, require_device, synchronize
    from .load_models import load_model, lock_entry_for, read_lock

    model_dir.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "running", "model_id": model_id, "started_at": now_iso(), "device": cfg["device"],
                "model_dtype": cfg["model_dtype"], "environment": environment_report(), "code": code_state(),
                "config_path": cfg["config_path"], "corpus_path": cfg["corpus"]["path"],
                "loss": "sum over positions 0..T-2 of the next-token cross-entropy (nats), float32 logits",
                "gradient": "d loss / d x at every site input (residual stream), parameters frozen"}
    write_json(model_dir / "manifest.json", manifest)
    try:
        device = require_device(cfg["device"])
        torch.manual_seed(cfg["seed"])
        entry = lock_entry_for(read_lock(resolve_path(cfg["models_lock"])), model_id)
        if cfg["model_dtype"] != "float32":
            rep = find_passing_backward_report(cfg, cfg["dtype_validation"]["proxies"][model_id],
                                               manifest["environment"]["packages"])
            if rep is None:
                raise RuntimeError(f"No passing backward dtype report for {model_id}; run prenorm-backward "
                                   "--validate-dtype on this configuration.")
            manifest["dtype_validation"] = str(rep)
        loaded = load_model(model_id, entry, cfg["model_dtype"], cfg["attention"], device=cfg["device"])
        model = loaded.model
        model.eval()
        model.requires_grad_(False)
        sm = resolve_sites(model, loaded.spec)
        manifest["activation_checkpointing"] = (f"{checkpoint_layers(model, sm.sites)} decoder layers"
                                                if use_checkpoint else "off")
        records, corpus_sha = load_corpus(resolve_path(cfg["corpus"]["path"]))
        n_texts = cfg["num_samples"] if max_texts is None else min(max_texts, cfg["num_samples"])
        samples = tokenize_corpus(records[:n_texts], loaded.tokenizer, cfg["max_length"], False)
        embed = model.get_input_embeddings()
        rec = GradRecorder(sm.sites, device)
        rows = {k: [] for k in ("g_l2", "g_radial", "x_l2", "g_cos_step")}
        loss_tok, pos, sidx, ids_all = [], [], [], []
        t0 = time.perf_counter()
        with rec:
            for k, s in enumerate(samples):
                v = np.array(s.input_ids)
                if len(v) < 4:
                    continue
                inp = torch.as_tensor(v[None], device=device)
                rec.begin(len(v))
                with torch.enable_grad():
                    emb = embed(inp).detach().requires_grad_(True)
                    out = model(inputs_embeds=emb, attention_mask=torch.ones_like(inp), use_cache=False,
                                return_dict=True)
                    logits = out.logits[0, :-1].to(torch.float32)
                    ce = torch.nn.functional.cross_entropy(logits, inp[0, 1:], reduction="none")
                    rec.recomputing = True
                    try:
                        ce.sum().backward()
                    finally:
                        rec.recomputing = False
                last = len(v) - 1
                for key in rows:
                    r = rec.cur[key]
                    r[:, last] = float("nan")          # predicts nothing; no loss depends on it
                    rows[key].append(r)
                loss_tok.append(torch.cat([ce.detach(), torch.full((1,), float("nan"), device=device)]))
                pos.append(np.arange(len(v)))
                sidx.append(np.full(len(v), k))
                ids_all.append(v)
                del out, logits, ce, emb
                if device.type == "mps":
                    torch.mps.empty_cache()
        synchronize(device)
        expected = len(sm.sites) * len(rows["g_l2"])
        if rec.calls_fwd != expected or rec.calls_bwd != expected:
            raise RuntimeError(f"hook calls fwd {rec.calls_fwd} / bwd {rec.calls_bwd} != expected {expected}")
        arrays = {k: torch.cat(v, dim=1).cpu().numpy().astype(np.float32) for k, v in rows.items()}
        loss = torch.cat(loss_tok).cpu().numpy().astype(np.float32)
        first = sm.sites[0].site_type
        bidx = [i for i, st in enumerate(sm.sites) if st.site_type in (first, "pre_final")]
        np.savez_compressed(
            model_dir / "backward.npz", **arrays, loss=loss, position=np.concatenate(pos),
            sample_index=np.concatenate(sidx), input_ids=np.concatenate(ids_all),
            site_layer=np.array([st.layer for st in sm.sites]),
            site_is_block_input=np.isin(np.arange(len(sm.sites)), bidx),
            site_type=np.array([st.site_type for st in sm.sites]).astype("U12"))
        finite = np.isfinite(loss)
        manifest.update({
            "status": "complete", "finished_at": now_iso(), "num_layers": sm.num_layers, "width": sm.width,
            "num_sites": len(sm.sites), "family": sm.family, "norm_kind": sm.norm_kind, "hybrid": sm.hybrid,
            "block_types": sm.block_types, "n_sequences": len(rows["g_l2"]), "n_tokens": int(loss.size),
            "mean_loss_nats": float(loss[finite].mean()), "model_revision": entry["resolved_sha"],
            "corpus_sha256": corpus_sha, "parameter_count": loaded.parameter_count,
            "gradient_order_breaks": rec.order_breaks, "seconds": round(time.perf_counter() - t0, 2),
            "memory": device_memory(device.type),
        })
        write_json(model_dir / "manifest.json", manifest)
        print(f"[{model_id}] backward: {manifest['n_sequences']} texts, {len(sm.sites)} sites, mean loss "
              f"{manifest['mean_loss_nats']:.3f} nats, {manifest['seconds']} s", flush=True)
        return 0
    except BaseException as exc:  # noqa: BLE001
        manifest.update({"status": "failed", "finished_at": now_iso(),
                         "error": {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}})
        write_json(model_dir / "manifest.json", manifest)
        print(f"[{model_id}] FAILED: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1


# ----------------------------------------------------------------------------
# Lower-precision validation (backward)
# ----------------------------------------------------------------------------

def _site_summary(model_dir: Path) -> dict:
    with np.load(model_dir / "backward.npz") as z:
        keep = (z["position"] > 0) & np.isfinite(z["loss"])
        g, x, gr = z["g_l2"][:, keep], z["x_l2"][:, keep], z["g_radial"][:, keep]
        loss = z["loss"][keep]
    return {"grad": np.median(g, axis=1), "radial_cos": np.median(-gr / np.maximum(g, 1e-30), axis=1),
            "loss": float(loss.mean())}


def compare_backward(ref_dir: Path, low_dir: Path) -> dict:
    a, b = _site_summary(ref_dir), _site_summary(low_dir)
    rel = np.abs(b["grad"] - a["grad"]) / np.maximum(np.abs(a["grad"]), 1e-30)
    dcos = np.abs(b["radial_cos"] - a["radial_cos"])
    vals = {"site_median_grad_max_rel_diff": (float(rel.max()), int(rel.argmax())),
            "site_median_radial_cos_max_abs_diff": (float(dcos.max()), int(dcos.argmax())),
            "mean_loss_rel_diff": (abs(b["loss"] - a["loss"]) / a["loss"], None)}
    out = {k: {"value": v, "at_site": i, "threshold": THRESHOLDS[k], "pass": v <= THRESHOLDS[k]}
           for k, (v, i) in vals.items()}
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    return out


def _report_root(cfg: dict) -> Path:
    return resolve_path(cfg["dtype_report_dir"])


def find_passing_backward_report(cfg: dict, proxy: str, packages: dict) -> Path | None:
    root = _report_root(cfg)
    for path in sorted(root.glob(f"backward_{safe_model_dirname(proxy)}_{cfg['model_dtype']}_{cfg['device']}_*/"
                                 "report.json"), reverse=True):
        r = read_json(path)
        if (r.get("pass") and r.get("packages", {}).get("torch") == packages.get("torch")
                and r.get("packages", {}).get("transformers") == packages.get("transformers")):
            return path
    return None


def validate_dtype(cfg: dict, env: dict) -> int:
    from .device import environment_report

    proxies = sorted(set(cfg["dtype_validation"]["proxies"].values()))
    packages = environment_report()["packages"]
    ok_all = True
    for proxy in proxies:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        rdir = _report_root(cfg) / f"backward_{safe_model_dirname(proxy)}_{cfg['model_dtype']}_{cfg['device']}_{stamp}"
        rdir.mkdir(parents=True, exist_ok=False)
        dirs = {}
        for dtype in ("float32", cfg["model_dtype"]):
            dirs[dtype] = rdir / dtype
            proc = subprocess.run([sys.executable, "-m", "prenorm_probe.backward", "--worker", "--config",
                                   cfg["config_path"], "--model-id", proxy, "--model-dir", str(dirs[dtype]),
                                   "--dtype-override", dtype], env=env)
            if proc.returncode != 0:
                raise RuntimeError(f"backward validation worker failed for {proxy} ({dtype})")
        cmp = compare_backward(dirs["float32"], dirs[cfg["model_dtype"]])
        report = {"proxy": proxy, "dtype": cfg["model_dtype"], "device": cfg["device"], "created_at": now_iso(),
                  "packages": {k: packages.get(k) for k in ("torch", "transformers")}, "thresholds": THRESHOLDS,
                  "comparison": cmp, "pass": cmp["pass"], "corpus": cfg["corpus"]["path"],
                  "note": "evidence about the proxy, not a proof for the larger target"}
        write_json(rdir / "report.json", report)
        print(f"[{proxy}] backward {cfg['model_dtype']} vs float32: {'PASS' if cmp['pass'] else 'FAIL'} "
              + ", ".join(f"{k}={v['value']:.4f}" for k, v in cmp.items() if isinstance(v, dict)), flush=True)
        ok_all = ok_all and cmp["pass"]
    return 0 if ok_all else 1


def main(argv: list[str] | None = None) -> int:
    from .corpora import apply_corpus
    from .device import enforce_fallback_policy, require_device

    enforce_fallback_policy()
    parser = argparse.ArgumentParser(description="Gradient of the next-token loss at every pre-normalization site.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--corpus", help="Corpus name (see prenorm_probe.corpora.CORPORA) or JSONL path replacing the "
                                         "configuration's corpus.")
    parser.add_argument("--validate-dtype", action="store_true",
                        help="Compare float32 and the configuration's low dtype on each proxy (backward pass).")
    parser.add_argument("--max-texts", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--no-checkpoint", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--skip-models", default="", help="Comma-separated model ids of the configuration to skip "
                                                           "(e.g. when another process holds part of the memory).")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model-id", help=argparse.SUPPRESS)
    parser.add_argument("--model-dir", help=argparse.SUPPRESS)
    parser.add_argument("--dtype-override", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    cfg, tag = apply_corpus(load_config(args.config), args.corpus)
    if args.worker:
        if args.dtype_override:
            cfg = dict(cfg, model_dtype=args.dtype_override)
        return backward_worker(cfg, args.model_id, Path(args.model_dir), args.max_texts, not args.no_checkpoint)
    require_device(cfg["device"])
    env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0", HF_HUB_OFFLINE="1")
    if args.validate_dtype:
        return validate_dtype(cfg, env)
    run_dir = new_run_dir(resolve_path(cfg["output_root"]), f"backward_{cfg['name']}" + (f"_{tag}" if tag else ""))
    write_json(run_dir / "run_manifest.json", {"kind": "backward", "config": cfg["config_path"], "started_at": now_iso(),
                                               "models": cfg["models"], "corpus": cfg["corpus"]["path"]})
    print(f"Run directory: {run_dir}", flush=True)
    ok = True
    skip = {m for m in args.skip_models.split(",") if m}
    for mid in cfg["models"]:
        if mid in skip:
            print(f"[{mid}] skipped (--skip-models)", flush=True)
            continue
        cmd = [sys.executable, "-m", "prenorm_probe.backward", "--worker", "--config", cfg["config_path"],
               "--model-id", mid, "--model-dir", str(run_dir / "models" / safe_model_dirname(mid))]
        cmd += (["--corpus", args.corpus] if tag else []) + (["--max-texts", str(args.max_texts)] if args.max_texts else [])
        ok = subprocess.run(cmd, env=env).returncode == 0 and ok
    print(f"Run {'complete' if ok else 'incomplete'}: {run_dir}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
