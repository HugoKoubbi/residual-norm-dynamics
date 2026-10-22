"""Float32-vs-low-precision validation, required before any bfloat16/float16 run.

The brief allows lower precision only after an actual forward on the target
hardware and a recorded comparison against float32. Models that need low
precision are, by definition, too large to run in float32 on that hardware, so
the comparison is made on a *proxy*: a smaller model of the same family that
does fit in float32 (configured per target in ``dtype_validation.proxies``).

``prenorm-validate-dtype --config C`` does, for each proxy, on C's device:

1. the compatibility/site audit (``prenorm-check-model``) at float32 and at the
   low dtype, if no matching report exists;
2. two measurement runs on the same corpus, one per dtype, each in a fresh
   worker process (same code path as ``prenorm-run``);
3. the analysis of both runs, then a comparison of the quantities the figures
   report, against thresholds fixed in advance (``THRESHOLDS``).

The report is ``dtype_reports/<proxy>_<dtype>_<device>_<time>/report.json``.
The runner accepts a low-precision model only when a passing report exists for
its proxy with the same dtype, device and torch/transformers versions. This is
evidence about the proxy, not a proof for the larger target; it is recorded as
such in every manifest.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .config import load_config, resolve_path, safe_model_dirname
from .results import now_iso, read_json, write_json

# Fixed before any comparison was run. Relative differences are |low - f32| / |f32|.
THRESHOLDS = {
    # per site, median token RMS (the rms_vs_depth curves)
    "site_median_rms_max_rel_diff": 0.02,
    # per block, median direction change ||x̂_{l+1} - x̂_l|| (direction figure)
    "direction_median_max_rel_diff": 0.05,
    # per block, mean squared velocity per coordinate excluding position 0 (velocity figure)
    "velocity_excl_pos0_max_rel_diff": 0.10,
    # per block, median log growth of the norm, absolute (norm_evolution figure)
    "log_growth_median_max_abs_diff": 0.02,
    # final/initial amplification, median over tokens
    "final_amp_median_rel_diff": 0.05,
}


def _rows(path: Path, **match) -> list[dict]:
    with open(path) as fh:
        return [r for r in csv.DictReader(fh) if all(r.get(k) == v for k, v in match.items())]


def _max_rel(a: list[float], b: list[float]) -> tuple[float, int]:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    rel = np.abs(b - a) / np.maximum(np.abs(a), 1e-30)
    i = int(np.nanargmax(rel))
    return float(rel[i]), i


def compare_runs(ref_dir: Path, low_dir: Path, device) -> dict:
    """Compare the analysed float32 run (ref) with the low-precision run of the same model."""
    import torch

    from .results import read_token_norms

    out: dict = {}
    sites = read_json(ref_dir / "sites.json")["sites"]
    # Summary-level quantities (what the figures show).
    r_sum = _rows(ref_dir / "summary.csv", group="all_nonpad")
    l_sum = _rows(low_dir / "summary.csv", group="all_nonpad")
    v, i = _max_rel([float(r["rms_median"]) for r in r_sum], [float(r["rms_median"]) for r in l_sum])
    out["site_median_rms_max_rel_diff"] = {"value": v, "at": sites[i]["site_id"]}

    r_dir = _rows(ref_dir / "direction_summary.csv", group="all_nonpad", kind="block")
    l_dir = _rows(low_dir / "direction_summary.csv", group="all_nonpad", kind="block")
    v, i = _max_rel([float(r["dir_change_median"]) for r in r_dir], [float(r["dir_change_median"]) for r in l_dir])
    out["direction_median_max_rel_diff"] = {"value": v, "at": f"block {i}"}

    r_vel = _rows(ref_dir / "velocity_summary.csv", group="excl_position0", kind="block")
    l_vel = _rows(low_dir / "velocity_summary.csv", group="excl_position0", kind="block")
    v, i = _max_rel([float(r["mean_sq_velocity_per_coord"]) for r in r_vel],
                    [float(r["mean_sq_velocity_per_coord"]) for r in l_vel])
    out["velocity_excl_pos0_max_rel_diff"] = {"value": v, "at": f"block {i}"}

    r_g = _rows(ref_dir / "norm_evolution_steps.csv", group="all_nonpad")
    l_g = _rows(low_dir / "norm_evolution_steps.csv", group="all_nonpad")
    diffs = [abs(float(b["log_growth_median"]) - float(a["log_growth_median"])) for a, b in zip(r_g, l_g)]
    i = int(np.nanargmax(diffs))
    out["log_growth_median_max_abs_diff"] = {"value": float(diffs[i]), "at": f"block {i}"}

    a_ref = read_json(ref_dir / "analysis.json")["findings"]["final_over_initial_amplification_median"]
    a_low = read_json(low_dir / "analysis.json")["findings"]["final_over_initial_amplification_median"]
    out["final_amp_median_rel_diff"] = {"value": abs(a_low - a_ref) / abs(a_ref), "f32": a_ref, "low": a_low}

    # Per-token, per-site differences (reported, not gated: individual trajectories can
    # diverge more than the summaries the figures show).
    ra = read_token_norms(ref_dir / "token_norms.npz")
    la = read_token_norms(low_dir / "token_norms.npz")
    if not (np.array_equal(ra["input_ids"], la["input_ids"]) and np.array_equal(ra["position"], la["position"])):
        raise RuntimeError("The two runs did not measure the same tokens.")
    from .analyze import nan_quantile

    a = torch.from_numpy(ra["l2"]).to(device)
    b = torch.from_numpy(la["l2"]).to(device)
    rel = ((b - a).abs() / a.clamp(min=1e-30)).flatten()
    q = nan_quantile(rel[None, :], [0.5, 0.99], dim=1)[:, 0].cpu().numpy()
    out["per_token_l2_rel_diff"] = {"median": float(q[0]), "p99": float(q[1]), "max": float(rel.max())}
    return out


def find_passing_dtype_report(cfg: dict, proxy: str, packages: dict) -> Path | None:
    root = resolve_path(cfg["dtype_report_dir"])
    if not root.exists():
        return None
    for path in sorted(root.glob(f"{safe_model_dirname(proxy)}_{cfg['model_dtype']}_{cfg['device']}_*/report.json"),
                       reverse=True):
        rep = read_json(path)
        if rep.get("status") == "passed" and rep.get("proxy") == proxy and rep.get("dtype") == cfg["model_dtype"] \
                and rep.get("device") == cfg["device"] \
                and all(rep.get("packages", {}).get(k) == packages.get(k) for k in ("torch", "transformers")):
            return path
    return None


def _ensure_compat(cfg: dict, proxy: str, dtype: str, log: list) -> None:
    """Run the compatibility/site audit for the proxy at this dtype unless a matching report exists."""
    from .check_model import check_one
    from .device import environment_report
    from .load_models import lock_entry_for, read_lock
    from .run import find_passing_compat_report

    c = dict(cfg, model_dtype=dtype)
    sha = lock_entry_for(read_lock(resolve_path(cfg["models_lock"])), proxy)["resolved_sha"]
    packages = environment_report()["packages"]
    if find_passing_compat_report(c, proxy, sha, packages):
        log.append(f"compat report exists for {proxy} ({dtype})")
        return
    rep = check_one(c, proxy)
    out_dir = resolve_path(cfg["compat_report_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = rep["checked_at"].replace(":", "").replace("+", "p")
    write_json(out_dir / f"{safe_model_dirname(proxy)}_{stamp}.json", rep)
    log.append(f"compat audit {proxy} ({dtype}): {rep['status']}")
    if rep["status"] != "supported":
        raise RuntimeError(f"Compatibility audit failed for proxy {proxy} at {dtype}: "
                           f"{rep.get('error') or rep.get('failed_checks')}")


def validate_proxy(cfg: dict, proxy: str, targets: list[str]) -> dict:
    from .analyze import analyze_model
    from .device import environment_report, require_device

    device = require_device(cfg["device"])
    dtype = cfg["model_dtype"]
    thresholds = dict(THRESHOLDS, **((cfg.get("dtype_validation") or {}).get("thresholds") or {}))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = resolve_path(cfg["dtype_report_dir"]) / f"{safe_model_dirname(proxy)}_{dtype}_{cfg['device']}_{stamp}"
    base.mkdir(parents=True, exist_ok=False)
    env = environment_report()
    report = {"proxy": proxy, "targets": targets, "dtype": dtype, "reference_dtype": "float32",
              "device": cfg["device"], "config": cfg["config_path"], "num_samples": cfg["num_samples"],
              "max_length": cfg["max_length"], "corpus": cfg["corpus"]["path"], "packages": env["packages"],
              "started_at": now_iso(), "thresholds": thresholds, "status": "running", "log": []}
    write_json(base / "report.json", report)
    try:
        for d in ("float32", dtype):
            _ensure_compat(cfg, proxy, d, report["log"])
        envv = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0", HF_HUB_OFFLINE="1")
        for d in ("float32", dtype):
            proc = subprocess.run(
                [sys.executable, "-m", "prenorm_probe.run", "--worker", "--config", cfg["config_path"],
                 "--model-id", proxy, "--model-dir", str(base / d), "--dtype-override", d, "--validation-run"],
                env=envv)
            m = read_json(base / d / "manifest.json")
            if proc.returncode != 0 or m.get("status") != "complete":
                raise RuntimeError(f"{d} run of {proxy} did not complete: {m.get('error', {}).get('message')}")
            if not m["numerical_status"]["valid"]:
                raise RuntimeError(f"{d} run of {proxy} is numerically invalid: {m['numerical_status']}")
            analyze_model(base / d, device, cfg.get("trajectory_tokens", 24), cfg.get("seed", 0))
            report["log"].append(f"{d} run complete ({m['timing']['measured_forward_seconds_total']} s forward)")
        metrics = compare_runs(base / "float32", base / dtype, device)
        report["metrics"] = metrics
        failed = [k for k, t in thresholds.items() if not (metrics[k]["value"] <= t)]
        report["failed"] = failed
        report["status"] = "passed" if not failed else "failed"
    except BaseException as exc:  # noqa: BLE001 - recorded, then re-signalled by the status
        import traceback

        report.update({"status": "error", "error": {"type": type(exc).__name__, "message": str(exc),
                                                     "traceback": traceback.format_exc()}})
    report["finished_at"] = now_iso()
    write_json(base / "report.json", report)
    return {"path": base / "report.json", **report}


def main(argv: list[str] | None = None) -> int:
    from .device import enforce_fallback_policy, environment_report

    enforce_fallback_policy()
    parser = argparse.ArgumentParser(description="Validate a low-precision model_dtype against float32 on proxies.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true", help="Re-validate even if a passing report exists.")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if cfg["model_dtype"] == "float32":
        print("model_dtype is float32: nothing to validate.")
        return 0
    proxies: dict[str, list[str]] = {}
    for target, proxy in cfg["dtype_validation"]["proxies"].items():
        if target in cfg["models"]:
            proxies.setdefault(proxy, []).append(target)
    packages = environment_report()["packages"]
    ok = True
    for proxy, targets in proxies.items():
        existing = find_passing_dtype_report(cfg, proxy, packages)
        if existing and not args.force:
            print(f"[{proxy}] passing report exists: {existing}")
            continue
        print(f"== validating {cfg['model_dtype']} on proxy {proxy} (for {', '.join(targets)}) on {cfg['device']}",
              flush=True)
        rep = validate_proxy(cfg, proxy, targets)
        print(f"   status: {rep['status']}  report: {rep['path']}")
        for k, v in (rep.get("metrics") or {}).items():
            thr = rep["thresholds"].get(k)
            print(f"   {k:34s} {v.get('value', v)!s:>24}" + (f"  (threshold {thr})" if thr is not None else ""))
        if rep["status"] != "passed":
            ok = False
            print(f"   NOT PASSED: {rep.get('failed') or rep.get('error', {}).get('message')}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
