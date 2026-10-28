"""Why does the token norm grow? A random walk, a constant amplitude, or exponential growth (``prenorm-growth``).

In a pre-norm block x_{t+1} = x_t + F_t(Norm(x_t)) the update does not see ‖x_t‖: its size is set by the weights of
block t. With r_t = ‖x_t‖, three simple laws:

* **random walk** (random weights): updates of fixed size orthogonal to x_t, so r_t² = α + βt and dr/dt ∝ 1/r;
* **constant amplitude** (the same weights in every block, a token at a fixed direction): the update is λ x_t/‖x_t‖,
  x_{t+1} = x_t (1 + λ/‖x_t‖), so r_{t+1} = r_t + λ, linear growth and dr/dt constant;
* **exponential**: updates proportional to r_t, dr/dt ∝ r.

All three are dr/dt = c r^γ with γ = −1, 0, 1, solved by r_t = r_2 (1 + k (t − 2))^{1/(1−γ)} (exponential at
γ = 1, a blow-up in finite depth for γ > 1). The exponent is fitted on the median norm, and read off the increments
r_{t+1} − r_t against r_t.

Three kinds of networks: the trained checkpoints and the untrained networks of the saved runs, and networks with
**constant parameters** measured here (``--measure``): one block of a trained checkpoint applied L times
(k = L/4, L/2, 3L/4), one block of the untrained network applied L times, and the unchanged checkpoint as a check of
the measurement. Raw per-token arrays go to ``runs/<stamp>_tied/`` (not versioned); the page to ``growth/``.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .config import REPO_ROOT, resolve_path
from .stat import FAMILIES, FORM_BY_KEY, family_of, regime_params, select_model_dirs, size_label, solve_form
from .untrained import random_walk

GAMMAS = (-1.0, 0.0, 1.0)
GAMMA_GRID = np.round(np.arange(-3.0, 4.0001, 0.05), 3)
CORPUS = "data/wikitext2_test_64.jsonl"


# ----------------------------------------------------------------------------
# Laws dr/dt = c r^γ
# ----------------------------------------------------------------------------

def gamma_curve(s: np.ndarray, gamma: float, k: float) -> np.ndarray:
    """log(r / r_2) at s = t − 2 for dr/dt = c r^γ (k = (1 − γ) c r_2^(γ−1); for γ = 1, k = c)."""
    if abs(gamma - 1) < 1e-9:
        return k * s
    return np.log1p(k * s) / (1 - gamma)


def fit_gamma(t: np.ndarray, R: np.ndarray, gamma: float) -> tuple[float, float, float]:
    """Least squares on log r for a fixed γ: grid over k, level by least squares. Returns (rss, k, log r_2)."""
    s, ly = t - 2.0, np.log(R)
    if abs(gamma - 1) < 1e-9:
        X = np.column_stack([np.ones_like(s), s])
        b = np.linalg.lstsq(X, ly, rcond=None)[0]
        return float(((X @ b - ly) ** 2).sum()), float(b[1]), float(b[0])
    # γ < 1: k > 0 (growth); γ > 1: −1/s_max < k < 0 (blow-up after the last layer). Grid in log |k|, then three
    # finer grids around the best point.
    sign, lo, hi = (1.0, -4.0, 3.0) if gamma < 1 else (-1.0, -4.0, float(np.log10(0.999 / s.max())))
    best = None
    for _ in range(4):
        lk = np.linspace(lo, hi, 400)
        Z = np.log1p(np.outer(sign * 10 ** lk, s)) / (1 - gamma)        # [K, n]
        lb = (ly[None] - Z).mean(1)
        rss = ((lb[:, None] + Z - ly[None]) ** 2).sum(1)
        i = int(np.argmin(rss))
        best = (float(rss[i]), float(sign * 10 ** lk[i]), float(lb[i]))
        step = lk[1] - lk[0]
        lo, hi = lk[i] - step, min(lk[i] + step, hi)
    return best


def _aicc(rss: float, n: int, p: int) -> float:
    return n * math.log(rss / n) + 2 * p + 2 * p * (p + 1) / (n - p - 1)


def gamma_laws(t: np.ndarray, R: np.ndarray) -> dict:
    """The three fixed laws (2 parameters each) and the best γ on a grid (3 parameters), all scored on log r."""
    n, ly = len(t), np.log(R)
    tss = float(((ly - ly.mean()) ** 2).sum())
    out = {}
    for g in GAMMAS:
        rss, k, lb = fit_gamma(t, R, g)
        out[g] = {"r2": 1 - rss / tss, "aicc": _aicc(rss, n, 2), "k": k, "lb": lb}
    fits = [(fit_gamma(t, R, g), g) for g in GAMMA_GRID]
    (rss, k, lb), g = min(fits, key=lambda f: f[0][0])
    out["free"] = {"gamma": float(g), "r2": 1 - rss / tss, "aicc": _aicc(rss, n, 3), "k": k, "lb": lb}
    return out


def increment_slope(R: np.ndarray, DR: np.ndarray, L: int) -> float:
    """Slope of log(r_{t+1} − r_t) against log r_t over the steps inside the fit range (2 ≤ t < t+1 ≤ L − 1)."""
    s = np.arange(2, L - 1)
    ok = DR[s] > 0
    return float(np.polyfit(np.log(R[s][ok]), np.log(DR[s][ok]), 1)[0]) if ok.sum() >= 4 else float("nan")


def three_phases(t: np.ndarray, R: np.ndarray) -> dict:
    form = FORM_BY_KEY["exp_3"]
    (cand,), (beta,) = solve_form(form, t.astype(float), np.log(R)[None])
    return regime_params(cand, beta)


def walk_phase_rates(t: np.ndarray, R: np.ndarray, L: int, ph: dict) -> tuple[list, list]:
    """Per-layer rate of each fitted phase, and the rate a random walk fitted to the whole curve has over the same
    layers: (log r(τ_b) − log r(τ_a)) / (τ_b − τ_a) with r² = α + βt."""
    w = random_walk(t, R, L)
    a, b = w["alpha"], w["beta"]
    edges = [2.0, ph["tau1"], ph["tau2"], float(L - 1)]
    pred = [(0.5 * math.log(a + b * hi) - 0.5 * math.log(a + b * lo)) / (hi - lo) for lo, hi in zip(edges, edges[1:])]
    return [ph["lam1"], ph["lam2"], ph["lam3"]], pred


# ----------------------------------------------------------------------------
# Per-token arrays
# ----------------------------------------------------------------------------

def load_run(model_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Norms at the block inputs r [L+1, N] and squared updates ‖x_{t+1} − x_t‖² [L, N]; position 0 excluded."""
    sites = json.loads((model_dir / "sites.json").read_text())["sites"]
    first = sites[0]["site_type"]
    bidx = [i for i, s in enumerate(sites) if s["site_type"] in (first, "pre_final")]
    with np.load(model_dir / "token_norms.npz", allow_pickle=False) as z:
        keep = z["position"] > 0
        r = z["l2"][bidx][:, keep].astype(np.float64)
        p2 = np.clip(z["dx2_block"][:, keep].astype(np.float64), 0, None)
    return r, p2


def summarise(r: np.ndarray, p2: np.ndarray, clus: np.ndarray | None = None) -> dict:
    """Median curves over tokens and every statistic of the page for one network."""
    L = r.shape[0] - 1
    a = (r[1:] ** 2 - r[:-1] ** 2 - p2) / (2 * r[:-1])                  # update along x_t: ‖Δx‖ cos(x_t, Δx)
    cos = a / np.sqrt(np.where(p2 > 0, p2, np.nan))
    R = np.median(r, 1)
    t = np.arange(L + 1)
    sel = (t >= 2) & (t <= L - 1)
    out = {"L": L, "R": R, "DR": np.median(r[1:] - r[:-1], 1), "A": np.median(a, 1),
           "rel_a": np.median(a / r[:-1], 1), "cos": np.nanmedian(cos, 1), "P": np.median(np.sqrt(p2), 1),
           "laws": gamma_laws(t[sel].astype(float), R[sel])}
    out["slope"] = increment_slope(R, out["DR"], L)
    late_t = (t >= L // 2) & (t <= L - 1)
    out["gamma_late"] = gamma_laws(t[late_t].astype(float), R[late_t])["free"]["gamma"]
    # Orthogonal steps of the measured sizes, from block 2, per token: r_t² = r_2² + Σ ‖Δx_s‖².
    rhat = np.sqrt(r[2] ** 2 + np.concatenate([np.zeros((1, r.shape[1])), np.cumsum(p2[2:L - 1], 0)]))
    out["orth_err"] = float(np.max(np.abs(np.median(rhat, 1) / R[2:L] - 1)))
    out["growth"] = float(R[L - 1] / R[2])
    late = slice(max(2, (2 * L) // 3), L - 1)
    dr = out["DR"][late]
    out["late_cv"] = float(np.std(dr) / np.mean(dr)) if np.all(dr > 0) else float("nan")
    out["late_cos"] = float(np.median(out["cos"][late]))
    if clus is not None:
        out["clus"] = np.median(clus, 1)
    return out


# ----------------------------------------------------------------------------
# Networks with constant parameters
# ----------------------------------------------------------------------------

def _record(model, sitemap, sequence, samples, device, batch_size: int = 4) -> dict:
    """Run every text through the backbone with its blocks replaced by `sequence` (list of block modules); record
    every token's vector at each block input and at the final norm. Returns r [L+1, N], p2 [L, N] and the cosine of
    each token with its text's mean direction [L+1, N]; position 0 excluded. Texts are batched with right padding:
    every model here is causal, so the padding never reaches a real token, and padded positions are dropped."""
    import torch

    backbone = sitemap.backbone
    name = next(n for n, c in backbone.named_children() if c is sitemap.layers)
    final = sitemap.sites[-1].module
    states: list = []

    def hook(_mod, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        states.append(h.detach().float())                                # [B, T, d]

    setattr(backbone, name, torch.nn.ModuleList(sequence))
    handles = [m.register_forward_pre_hook(hook, with_kwargs=True) for m in {id(m): m for m in sequence}.values()]
    handles.append(final.register_forward_pre_hook(hook, with_kwargs=True))
    R, P2, C = [], [], []
    try:
        with torch.no_grad():
            for i in range(0, len(samples), batch_size):
                chunk = samples[i:i + batch_size]
                T = max(s.length for s in chunk)
                ids = torch.zeros((len(chunk), T), dtype=torch.long)
                mask = torch.zeros((len(chunk), T), dtype=torch.long)
                for b, s in enumerate(chunk):
                    ids[b, :s.length] = torch.tensor(s.input_ids)
                    mask[b, :s.length] = 1
                states.clear()
                model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False)
                Xb = torch.stack(states)                                   # [L+1, B, T, d]
                for b, s in enumerate(chunk):
                    X = Xb[:, b, 1:s.length]                                # [L+1, n, d], position 0 excluded
                    R.append(X.norm(dim=-1).cpu().numpy())
                    P2.append(((X[1:] - X[:-1]) ** 2).sum(-1).cpu().numpy())
                    u = X / X.norm(dim=-1, keepdim=True)
                    mean = u.mean(1, keepdim=True)
                    C.append((u * mean).sum(-1).div(mean.norm(dim=-1)).cpu().numpy())
    finally:
        for h in handles:
            h.remove()
        setattr(backbone, name, sitemap.layers)
    return {"r": np.concatenate(R, 1), "p2": np.concatenate(P2, 1), "clus": np.concatenate(C, 1)}


def tied_blocks(L: int) -> list[int]:
    return [L // 4, L // 2, (3 * L) // 4]


def measure_one(mid: str, out_dir: Path, device: str = "mps", seed: int = 0) -> None:
    import torch

    from .adapters import resolve_sites
    from .data import load_corpus, tokenize_corpus
    from .load_models import load_model, lock_entry_for, read_lock, release

    entry = lock_entry_for(read_lock(resolve_path("models.lock.json")), mid)
    records, sha = load_corpus(resolve_path(CORPUS))
    arrays, info = {}, {"model_id": mid, "corpus_sha256": sha, "device": device, "seed": seed, "batch_size": 4}
    t0 = time.time()
    for init in ("pretrained", "random"):
        loaded = load_model(mid, entry, "float32", "eager", device=device, init=init, seed=seed)
        sm = resolve_sites(loaded.model, loaded.spec)
        samples = tokenize_corpus(records[:64], loaded.tokenizer, 512, False)
        L = sm.num_layers
        info.update(L=L, width=sm.width, n_params=loaded.parameter_count, blocks=tied_blocks(L),
                    block_types=sm.block_types or None)
        runs = ({"original": list(sm.layers)} | {f"tied_{k}": [sm.layers[k]] * L for k in tied_blocks(L)}
                if init == "pretrained" else {f"random_tied_{L // 2}": [sm.layers[L // 2]] * L})
        for name, seq in runs.items():
            for key, v in _record(loaded.model, sm, seq, samples, device).items():
                arrays[f"{name}__{key}"] = v.astype(np.float32)
        release(loaded)
        del loaded, sm
        if device == "mps":
            torch.mps.empty_cache()
    info["seconds"] = round(time.time() - t0, 1)
    slug = mid.replace("/", "__")
    np.savez_compressed(out_dir / f"{slug}.npz", **arrays)
    (out_dir / f"{slug}.json").write_text(json.dumps(info, indent=2))
    print(f"[{mid}] {info['seconds']} s", flush=True)


def free_memory_percent() -> float | None:
    """macOS: the system-wide free memory percentage reported by memory_pressure (None elsewhere)."""
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    line = [x for x in out.splitlines() if "free percentage" in x]
    return float(line[0].split(":")[1].strip().rstrip("%")) if line else None


def latest_tied(runs_root: Path) -> Path | None:
    dirs = sorted(runs_root.glob("*_tied"))
    return dirs[-1] if dirs else None


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------

def _meta(mid: str, model_dir: Path) -> dict:
    man = json.loads((model_dir / "manifest.json").read_text())
    n = man["model_loading"]["parameter_count_loaded"]
    return {"model_id": mid, "family": family_of(mid), "size": size_label(n), "n_params": n}


def analyse(runs_root: Path) -> dict:
    trained = select_model_dirs(runs_root, "wikitext")
    untrained = select_model_dirs(runs_root, "wikitext", init="random")
    res = {"trained": [], "untrained": [], "tied": []}
    for kind, dirs in (("trained", trained), ("untrained", untrained)):
        for mid, d in dirs.items():
            r, p2 = load_run(d)
            s = summarise(r, p2) | _meta(mid, d)
            if kind == "untrained":
                t = np.arange(s["L"] + 1)
                sel = (t >= 2) & (t <= s["L"] - 1)
                ph = three_phases(t[sel], s["R"][sel])
                s["phase_fit"], s["phase_walk"] = walk_phase_rates(t, s["R"], s["L"], ph)
                s["phases"], s["walk"] = ph, random_walk(t, s["R"], s["L"])
                b, a = np.polyfit(t[sel], s["R"][sel] ** 2, 1)            # ‖x_t‖² = β (t − t0), unconstrained
                s["t0"] = float(-a / b)
            res[kind].append(s)
    tied_dir = latest_tied(runs_root)
    if tied_dir is not None:
        res["tied_dir"] = tied_dir.name
        for f in sorted(tied_dir.glob("*.npz")):
            info = json.loads(f.with_suffix(".json").read_text())
            mid = info["model_id"]
            with np.load(f) as z:
                names = sorted({k.split("__")[0] for k in z.files})
                nets = {n: summarise(z[f"{n}__r"].astype(np.float64), z[f"{n}__p2"].astype(np.float64),
                                     z[f"{n}__clus"].astype(np.float64)) for n in names}
            ref = summarise(*load_run(trained[mid]))
            check = float(np.max(np.abs(nets["original"]["R"] / ref["R"] - 1)))
            res["tied"].append({**_meta(mid, trained[mid]), "L": info["L"], "blocks": info["blocks"],
                                "block_types": info["block_types"], "nets": nets, "check": check})
    order = [f for f, _ in FAMILIES]
    for k in ("trained", "untrained", "tied"):
        res[k].sort(key=lambda m: (order.index(m["family"]), m["n_params"]))
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "growth")
    p.add_argument("--measure", action="store_true",
                   help="Measure the networks with constant parameters (the untrained runs' architectures, one "
                        "fresh process per model), then write the page.")
    p.add_argument("--measure-one", help=argparse.SUPPRESS)
    p.add_argument("--tied-dir", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--device", default="mps", choices=["mps", "cuda", "cpu"])
    p.add_argument("--max-params", type=float, default=1.0, help="Measure models up to this size (billions).")
    p.add_argument("--min-free-memory", type=float, default=20.0,
                   help="Stop measuring when the system's free memory falls below this percentage (macOS).")
    args = p.parse_args(argv)
    if args.measure_one:
        measure_one(args.measure_one, args.tied_dir, args.device)
        return 0
    if args.measure:
        out_dir = args.tied_dir or args.runs_root / f"{time.strftime('%Y%m%d-%H%M%S')}_tied"
        out_dir.mkdir(parents=True, exist_ok=True)
        for mid, d in select_model_dirs(args.runs_root, "wikitext", init="random").items():
            n = json.loads((d / "manifest.json").read_text())["model_loading"]["parameter_count_loaded"]
            if n > args.max_params * 1e9 or (out_dir / f"{mid.replace('/', '__')}.npz").exists():
                continue
            free = free_memory_percent()
            if free is not None and free < args.min_free_memory:
                print(f"Stopping before {mid}: {free:.0f}% of memory free (< {args.min_free_memory:.0f}%).", flush=True)
                break
            cmd = [sys.executable, "-m", "prenorm_probe.growth", "--measure-one", mid, "--tied-dir", str(out_dir),
                   "--device", args.device]
            if subprocess.run(cmd).returncode != 0:
                print(f"[{mid}] failed", flush=True)
    from .growth_report import report

    report(analyse(args.runs_root), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
