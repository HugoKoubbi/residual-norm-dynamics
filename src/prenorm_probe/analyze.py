"""Summaries from saved scalars and manifests, computed on MPS.

Never reloads weights. Loads ``token_norms.npz`` (``allow_pickle=False``),
moves the compact arrays to MPS, and computes per-site/group statistics,
per-position summaries, a seeded trajectory subset and a Markdown report.

Quantiles use the "linear" definition (NumPy's default, type 7): for sorted
finite values x_0..x_{n-1}, Q(p) = x_lo + (x_hi - x_lo) * (h - lo), with
h = (n - 1) p, lo = floor(h), hi = ceil(h). It is implemented with MPS sort
and gather in float32, so it does not depend on torch.quantile's size limit.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch

from .results import is_complete, model_dirs, read_json, read_jsonl, read_token_norms, write_json

QUANTILE_CONVENTION = "linear interpolation between order statistics (NumPy 'linear', Hyndman-Fan type 7), float32"
GROUPS = ("all_nonpad", "non_special")


# ----------------------------------------------------------------------------
# Numerical primitives (MPS)
# ----------------------------------------------------------------------------

def nan_quantile(x: torch.Tensor, qs: list[float], dim: int = -1) -> torch.Tensor:
    """Linear-interpolation quantiles along ``dim``, ignoring NaN. Returns [len(qs), ...rest].

    Entries with no finite values are NaN. Works on MPS in float32.
    """
    x = x.to(torch.float32).movedim(dim, -1)
    valid = ~torch.isnan(x)
    count = valid.sum(dim=-1)  # [...]
    # NaNs are replaced by +inf so they sort last; they are never indexed below count.
    xs, _ = torch.sort(torch.where(valid, x, torch.full_like(x, float("inf"))), dim=-1)
    out = []
    for q in qs:
        h = (count.clamp(min=1) - 1).to(torch.float32) * float(q)
        lo = torch.floor(h)
        hi = torch.ceil(h)
        lo_i = lo.to(torch.int64).unsqueeze(-1)
        hi_i = hi.to(torch.int64).unsqueeze(-1)
        x_lo = torch.gather(xs, -1, lo_i).squeeze(-1)
        x_hi = torch.gather(xs, -1, hi_i).squeeze(-1)
        val = x_lo + (x_hi - x_lo) * (h - lo)
        # When lo == hi the product may be inf * 0 for an inf-free row; guard explicitly.
        val = torch.where(hi == lo, x_lo, val)
        out.append(torch.where(count > 0, val, torch.full_like(val, float("nan"))))
    return torch.stack(out)


def masked_stats(values: torch.Tensor, mask: torch.Tensor, sample_index: torch.Tensor, n_samples: int,
                 prefix: str) -> dict[str, torch.Tensor]:
    """Per-row statistics of ``values`` [S, N] over entries where ``mask`` [S, N] is true.

    Returns tensors of shape [S]: pooled (token-weighted) mean, mean of per-sample means,
    median, population std, p05, p95, max, count.
    """
    v = torch.where(mask, values, torch.zeros_like(values))
    cnt = mask.sum(dim=1).to(torch.float32)
    mean = v.sum(dim=1) / cnt.clamp(min=1)
    var = (torch.where(mask, (values - mean[:, None]) ** 2, torch.zeros_like(values))).sum(dim=1) / cnt.clamp(min=1)
    q = nan_quantile(torch.where(mask, values, torch.full_like(values, float("nan"))), [0.05, 0.5, 0.95], dim=1)
    mx = torch.where(mask, values, torch.full_like(values, -float("inf"))).max(dim=1).values
    # Sample-weighted: each sample's own mean, then the unweighted mean over samples with >= 1 token.
    S = values.shape[0]
    s_sum = torch.zeros(S, n_samples, device=values.device, dtype=torch.float32)
    s_cnt = torch.zeros(S, n_samples, device=values.device, dtype=torch.float32)
    idx = sample_index[None, :].expand(S, -1)
    s_sum.scatter_add_(1, idx, v)
    s_cnt.scatter_add_(1, idx, mask.to(torch.float32))
    has = s_cnt > 0
    s_mean = torch.where(has, s_sum / s_cnt.clamp(min=1), torch.zeros_like(s_sum))
    mean_of_means = s_mean.sum(dim=1) / has.sum(dim=1).clamp(min=1).to(torch.float32)
    nan = torch.full_like(mean, float("nan"))
    empty = cnt == 0
    return {
        f"{prefix}_mean_token_weighted": torch.where(empty, nan, mean),
        f"{prefix}_mean_of_sample_means": torch.where(empty, nan, mean_of_means),
        f"{prefix}_median": q[1],
        f"{prefix}_std_population": torch.where(empty, nan, var.sqrt()),
        f"{prefix}_p05": q[0],
        f"{prefix}_p95": q[2],
        f"{prefix}_max": torch.where(empty, nan, mx),
    }


# ----------------------------------------------------------------------------
# Model-level analysis
# ----------------------------------------------------------------------------

def derived_quantities(l2: torch.Tensor, nonfinite: torch.Tensor, width: int, ratio_min: float) -> dict:
    """RMS, mean-squared-RMS energy, amplification and validity masks (all [S, N], MPS)."""
    finite_norm = torch.isfinite(l2)
    rms = l2 / math.sqrt(width)
    energy = rms * rms  # q = r^2, the per-coordinate mean square
    den = l2[0:1, :]  # the token's own first pre-attention / pre-mixer input
    ratio_valid = torch.isfinite(l2) & torch.isfinite(den) & (den > ratio_min)
    amp = torch.where(ratio_valid, l2 / torch.where(ratio_valid, den, torch.ones_like(den)),
                      torch.full_like(l2, float("nan")))
    return {"finite_norm": finite_norm, "rms": rms, "energy": energy, "amp": amp, "ratio_valid": ratio_valid,
            "activation_ok": nonfinite == 0}


def analyze_model(model_dir: Path, device: torch.device, trajectory_tokens: int = 24, seed: int = 0) -> dict:
    manifest = read_json(model_dir / "manifest.json")
    sites = read_json(model_dir / "sites.json")
    samples = read_jsonl(model_dir / "samples.jsonl")
    arrs = read_token_norms(model_dir / "token_norms.npz")
    width = int(sites["width"])
    site_rows = sites["sites"]
    S = len(site_rows)
    if arrs["l2"].shape[0] != S:
        raise ValueError(f"{model_dir}: token_norms has {arrs['l2'].shape[0]} sites, sites.json has {S}.")
    ratio_min = float(manifest["ratio_denominator_min"])
    n_samples = len(samples)

    l2 = torch.from_numpy(arrs["l2"]).to(device)
    nf = torch.from_numpy(arrs["activation_nonfinite_count"]).to(device)
    sidx = torch.from_numpy(arrs["sample_index"]).to(device)
    pos = torch.from_numpy(arrs["position"]).to(device)
    special = torch.from_numpy(arrs["is_special"]).to(device)
    d = derived_quantities(l2, nf, width, ratio_min)

    summary_rows = []
    for group in GROUPS:
        gmask = torch.ones_like(special) if group == "all_nonpad" else ~special
        gm = gmask[None, :].expand(S, -1)
        norm_ok = gm & d["finite_norm"]
        stats = {}
        stats.update(masked_stats(l2, norm_ok, sidx, n_samples, "l2"))
        stats.update(masked_stats(d["rms"], norm_ok, sidx, n_samples, "rms"))
        e = masked_stats(d["energy"], norm_ok, sidx, n_samples, "energy")
        stats["mean_squared_rms_token_weighted"] = e["energy_mean_token_weighted"]
        stats["sqrt_of_mean_squared_rms"] = e["energy_mean_token_weighted"].sqrt()  # energy averaged, then sqrt
        amp_ok = gm & d["ratio_valid"]
        aq = nan_quantile(torch.where(amp_ok, d["amp"], torch.full_like(d["amp"], float("nan"))), [0.5, 0.95], dim=1)
        stats["amp_median"] = aq[0]
        stats["amp_p95"] = aq[1]
        counts = {
            "n_eligible_tokens": gm.sum(dim=1),
            "n_finite_norm": norm_ok.sum(dim=1),
            "n_invalid_norm": (gm & ~d["finite_norm"]).sum(dim=1),
            "n_tokens_with_nonfinite_activation": (gm & ~d["activation_ok"]).sum(dim=1),
            "n_valid_amp_ratio": amp_ok.sum(dim=1),
            "n_invalid_amp_ratio": (gm & ~d["ratio_valid"]).sum(dim=1),
        }
        host = {k: v.cpu().numpy() for k, v in {**stats, **counts}.items()}
        for i, s in enumerate(site_rows):
            row = {"group": group, "site_index": i, "site_id": s["site_id"], "site_type": s["site_type"],
                   "layer": s["layer"], "block_type": s.get("block_type") or ""}
            for k in counts:
                row[k] = int(host[k][i])
            for k in stats:
                row[k] = float(host[k][i])
            summary_rows.append(row)

    # ----- per-position summary (all non-padding tokens) ---------------------
    T = int(pos.max().item()) + 1
    dense_rms = torch.full((S, n_samples, T), float("nan"), device=device)
    dense_l2 = torch.full((S, n_samples, T), float("nan"), device=device)
    rms_f = torch.where(d["finite_norm"], d["rms"], torch.full_like(d["rms"], float("nan")))
    l2_f = torch.where(d["finite_norm"], l2, torch.full_like(l2, float("nan")))
    dense_rms[:, sidx, pos] = rms_f
    dense_l2[:, sidx, pos] = l2_f
    present = torch.zeros((n_samples, T), dtype=torch.bool, device=device)
    present[sidx, pos] = True
    n_present = present.sum(dim=0)  # samples contributing to each position
    finite_cnt = (~torch.isnan(dense_rms)).sum(dim=1)
    rms_mean = torch.nansum(dense_rms, dim=1) / finite_cnt.clamp(min=1)
    l2_mean = torch.nansum(dense_l2, dim=1) / finite_cnt.clamp(min=1)
    rms_med = nan_quantile(dense_rms, [0.5], dim=1)[0]
    l2_med = nan_quantile(dense_l2, [0.5], dim=1)[0]
    empty = finite_cnt == 0
    rms_mean = torch.where(empty, torch.full_like(rms_mean, float("nan")), rms_mean)
    l2_mean = torch.where(empty, torch.full_like(l2_mean, float("nan")), l2_mean)
    host_pos = {k: v.cpu().numpy() for k, v in dict(rms_mean=rms_mean, rms_median=rms_med, l2_mean=l2_mean,
                                                     l2_median=l2_med, n_finite=finite_cnt).items()}
    n_present_h = n_present.cpu().numpy()
    position_rows = []
    for i, s in enumerate(site_rows):
        for t in range(T):
            position_rows.append({
                "site_index": i, "site_id": s["site_id"], "site_type": s["site_type"], "layer": s["layer"],
                "position": t, "n_samples_present": int(n_present_h[t]),
                "n_samples_finite": int(host_pos["n_finite"][i, t]),
                "rms_mean": float(host_pos["rms_mean"][i, t]), "rms_median": float(host_pos["rms_median"][i, t]),
                "l2_mean": float(host_pos["l2_mean"][i, t]), "l2_median": float(host_pos["l2_median"][i, t]),
            })

    # ----- mean squared velocity along depth (finite differences) --------------
    velocity_rows = velocity_summary(arrs, site_rows, width, sidx, pos, n_samples, device) if "dx2_step" in arrs else []
    direction_rows = []
    if "du2_step" in arrs:
        direction_rows, hist = direction_summary(arrs, site_rows, sidx, pos, n_samples, device)
        np.savez_compressed(model_dir / "direction_hist.npz", **hist)
    norm_in_rows, norm_step_rows, norm_hist = norm_evolution_summary(arrs, site_rows, width, pos, ratio_min, device)
    np.savez_compressed(model_dir / "norm_hist.npz", **norm_hist)

    # ----- trajectory subset: seeded, independent of observed values ----------
    rng = np.random.default_rng(seed)
    n_tok = arrs["l2"].shape[1]
    first_last = []
    for sample in samples[: min(3, n_samples)]:
        m = np.nonzero(arrs["sample_index"] == sample["sample_index"])[0]
        first_last += [int(m[np.argmin(arrs["position"][m])]), int(m[np.argmax(arrs["position"][m])])]
    pool = np.setdiff1d(np.arange(n_tok), first_last)
    k = max(0, min(trajectory_tokens, pool.size))
    random_pick = rng.choice(pool, size=k, replace=False).tolist() if k else []
    traj_idx = np.array(first_last + sorted(random_pick), dtype=np.int64)
    traj_kind = np.array(["first_or_last"] * len(first_last) + ["random"] * len(random_pick))
    t_idx = torch.from_numpy(traj_idx).to(device)
    traj_rms = d["rms"][:, t_idx].cpu().numpy()
    np.savez_compressed(model_dir / "trajectories.npz", token_index=traj_idx, rms=traj_rms.astype(np.float32),
                        sample_index=arrs["sample_index"][traj_idx], position=arrs["position"][traj_idx],
                        kind=traj_kind.astype("U16"))

    # ----- descriptive findings for the report ------------------------------
    findings = describe(summary_rows, sites, d, device, arrs, samples)
    if velocity_rows:
        allg = [r for r in velocity_rows if r["group"] == "all_nonpad"]
        blocks = [r for r in allg if r["kind"] == "block"]
        msv = [r["mean_sq_velocity_per_coord"] for r in blocks]
        rel = [r["mean_relative_sq_velocity"] for r in blocks]
        mix = [r for r in allg if r["kind"] in ("attn_update", "mixer_update")]
        mlp = [r for r in allg if r["kind"] == "mlp_update"]
        ex = [r["mean_sq_velocity_per_coord"] for r in velocity_rows
              if r["group"] == "excl_position0" and r["kind"] == "block"]

        findings["velocity"] = {
            "block_first": msv[0], "block_last": msv[-1],
            "block_peak_layer": int(np.nanargmax(msv)), "block_peak": float(np.nanmax(msv)),
            "relative_first": rel[0], "relative_last": rel[-1],
            "relative_peak_layer": int(np.nanargmax(rel)), "relative_peak": float(np.nanmax(rel)),
            "mixer_kind": mix[0]["kind"],
            "blocks_where_mlp_update_larger": int(sum(b["mean_sq_velocity_per_coord"] > a["mean_sq_velocity_per_coord"]
                                                     for a, b in zip(mix, mlp))),
            "num_blocks": len(blocks),
            "excl_pos0_first": ex[0], "excl_pos0_last": ex[-1],
            "excl_pos0_peak_layer": int(np.nanargmax(ex)), "excl_pos0_peak": float(np.nanmax(ex)),
        }

    _write_csv(model_dir / "summary.csv", summary_rows)
    _write_csv(model_dir / "position_summary.csv", position_rows)
    if velocity_rows:
        _write_csv(model_dir / "velocity_summary.csv", velocity_rows)
    if direction_rows:
        _write_csv(model_dir / "direction_summary.csv", direction_rows)
    _write_csv(model_dir / "norm_evolution_inputs.csv", norm_in_rows)
    _write_csv(model_dir / "norm_evolution_steps.csv", norm_step_rows)
    steps_all = [r for r in norm_step_rows if r["group"] == "all_nonpad"]
    steps_ex = [r for r in norm_step_rows if r["group"] == "excl_position0"]
    gmed = [r["log_growth_median"] for r in steps_all]
    findings["norm_evolution"] = {
        "num_blocks": len(steps_all),
        "growth_median_first": gmed[0], "growth_median_last": gmed[-1],
        "growth_median_max_layer": int(np.nanargmax(gmed)), "growth_median_max": float(np.nanmax(gmed)),
        "growth_median_min_layer": int(np.nanargmin(gmed)), "growth_median_min": float(np.nanmin(gmed)),
        "blocks_with_negative_median_growth": int(sum(v < 0 for v in gmed)),
        "fraction_decreasing_max": float(np.nanmax([r["fraction_norm_decreasing"] for r in steps_all])),
        "fraction_decreasing_max_layer": int(np.nanargmax([r["fraction_norm_decreasing"] for r in steps_all])),
    }
    if steps_ex and "radial_share" in steps_ex[0]:
        rs = [r["radial_share"] for r in steps_ex]
        rf = [r["radial_fraction_median"] for r in steps_ex]
        findings["norm_evolution"].update({
            "radial_share_excl_pos0_first": rs[0], "radial_share_excl_pos0_last": rs[-1],
            "radial_share_excl_pos0_median_over_layers": float(np.nanmedian(rs)),
            "radial_fraction_median_first": rf[0], "radial_fraction_median_last": rf[-1],
            "radial_fraction_median_over_layers": float(np.nanmedian(rf)),
            "radial_share_excl_pos0_max": float(np.nanmax(rs)), "radial_share_excl_pos0_max_layer": int(np.nanargmax(rs)),
            "identity_max_rel_residual": float(np.nanmax([r["identity_max_rel_residual"] for r in norm_step_rows])),
        })
    analysis = {
        "model_id": manifest["model_id"], "quantile_convention": QUANTILE_CONVENTION,
        "analysis_device": str(device), "ratio_denominator_min": ratio_min, "findings": findings,
        "num_tokens": n_tok, "num_samples": n_samples,
    }
    if direction_rows:
        blk = [r for r in direction_rows if r["group"] == "all_nonpad" and r["kind"] == "block"]
        med = [r["dir_change_median"] for r in blk]
        findings["direction"] = {
            "first_median": med[0], "first_angle": blk[0]["median_angle_deg"],
            "last_median": med[-1], "last_angle": blk[-1]["median_angle_deg"],
            "min_layer": int(np.nanargmin(med)), "min_median": float(np.nanmin(med)),
            "min_angle": blk[int(np.nanargmin(med))]["median_angle_deg"],
            "max_layer_after_0": int(np.nanargmax(med[1:])) + 1, "max_median_after_0": float(np.nanmax(med[1:])),
            "num_blocks": len(blk),
        }
    write_json(model_dir / "analysis.json", analysis)
    write_model_report(model_dir, manifest, sites, summary_rows, findings)
    return analysis


VELOCITY_GROUPS = ("all_nonpad", "excl_position0")
DIRECTION_HIST_EDGES = np.concatenate([[0.0], np.geomspace(1e-3, 2.0, 61)]).astype(np.float32)


def _step_specs(site_rows, step, block):
    """(kind, layer, values [N], from_site, to_site) for block steps, then per-site updates."""
    first_type = site_rows[0]["site_type"]
    block_idx = [i for i, s in enumerate(site_rows) if s["site_type"] in (first_type, "pre_final")]
    L = len(block_idx) - 1
    if block.shape[0] != L or step.shape[0] != len(site_rows) - 1:
        raise ValueError("Finite-difference arrays do not match the site list.")
    mixer = "mixer_update" if first_type == "pre_mixer" else "attn_update"
    specs = []
    for ell in range(L):
        a, b = block_idx[ell], block_idx[ell + 1]
        specs.append(("block", ell, block[ell], site_rows[a]["site_id"], site_rows[b]["site_id"]))
    for i in range(len(site_rows) - 1):
        kind = mixer if site_rows[i]["site_type"] == first_type else "mlp_update"
        specs.append((kind, site_rows[i]["layer"], step[i], site_rows[i]["site_id"], site_rows[i + 1]["site_id"]))
    return specs


def direction_summary(arrs, site_rows, sidx, pos, n_samples, device):
    """Change of each token's unit direction x/||x|| along depth (MPS).

    ||Δx̂_k|| = ||x_{k+1}/||x_{k+1}|| - x_k/||x_k||||, which equals 2 sin(θ_k / 2) for the
    angle θ_k between consecutive states; it lies in [0, 2] and ignores any change of norm.
    Per kind/layer/group: token mean and quantiles of ||Δx̂||, the mean of ||Δx̂||^2
    (= 2(1 - mean cos)), and the median angle in degrees. Also a per-layer histogram of
    ||Δx̂|| for block steps on fixed log-spaced edges.
    """
    du_step = torch.from_numpy(arrs["du2_step"]).to(device)
    du_block = torch.from_numpy(arrs["du2_block"]).to(device)
    specs = _step_specs(site_rows, du_step, du_block)
    du2 = torch.stack([sp[2] for sp in specs])
    dun = du2.clamp(min=0).sqrt()
    rows = []
    for group in VELOCITY_GROUPS:
        g = torch.ones_like(pos, dtype=torch.bool) if group == "all_nonpad" else pos != 0
        gm = g[None, :].expand_as(du2)
        ok = torch.isfinite(du2) & gm
        nan = torch.full_like(dun, float("nan"))
        q = nan_quantile(torch.where(ok, dun, nan), [0.05, 0.25, 0.5, 0.75, 0.95], dim=1)
        st = masked_stats(dun, ok, sidx, n_samples, "u")
        sq = masked_stats(du2, ok, sidx, n_samples, "u2")
        med_angle = torch.rad2deg(2 * torch.asin((q[2] / 2).clamp(max=1.0)))
        host = {k: v.cpu().numpy() for k, v in {
            "mean": st["u_mean_token_weighted"], "mean_sw": st["u_mean_of_sample_means"],
            "p05": q[0], "p25": q[1], "median": q[2], "p75": q[3], "p95": q[4], "max": st["u_max"],
            "mean_sq": sq["u2_mean_token_weighted"], "angle": med_angle,
            "n_valid": ok.sum(1), "n_tokens": gm.sum(1)}.items()}
        for j, (kind, layer, _, a, b) in enumerate(specs):
            rows.append({
                "group": group, "kind": kind, "layer": layer, "from_site": a, "to_site": b,
                "n_tokens": int(host["n_tokens"][j]), "n_valid": int(host["n_valid"][j]),
                "dir_change_mean": float(host["mean"][j]), "dir_change_mean_sample_weighted": float(host["mean_sw"][j]),
                "dir_change_p05": float(host["p05"][j]), "dir_change_p25": float(host["p25"][j]),
                "dir_change_median": float(host["median"][j]), "dir_change_p75": float(host["p75"][j]),
                "dir_change_p95": float(host["p95"][j]), "dir_change_max": float(host["max"][j]),
                "dir_change_mean_sq": float(host["mean_sq"][j]),
                "median_angle_deg": float(host["angle"][j]),
            })
    # Per-layer histogram (block steps, all non-padding tokens), counts on fixed edges.
    edges = torch.from_numpy(DIRECTION_HIST_EDGES).to(device)
    blocks = dun[[i for i, sp in enumerate(specs) if sp[0] == "block"]]
    nb = len(DIRECTION_HIST_EDGES) - 1
    counts = torch.zeros(blocks.shape[0], nb, device=device)
    finite = torch.isfinite(blocks)
    idx = (torch.bucketize(torch.where(finite, blocks, torch.zeros_like(blocks)), edges, right=True) - 1).clamp(0, nb - 1)
    counts.scatter_add_(1, idx, finite.to(torch.float32))
    frac = counts / counts.sum(dim=1, keepdim=True).clamp(min=1)
    hist = {"edges": DIRECTION_HIST_EDGES, "counts": counts.cpu().numpy().astype(np.int64),
            "fraction": frac.cpu().numpy().astype(np.float32),
            "layers": np.arange(blocks.shape[0])}
    return rows, hist


NORM_GROUPS = ("all_nonpad", "excl_position0", "position0")


def _group_mask(group: str, pos: torch.Tensor) -> torch.Tensor:
    if group == "all_nonpad":
        return torch.ones_like(pos, dtype=torch.bool)
    return pos != 0 if group == "excl_position0" else pos == 0


def norm_evolution_summary(arrs, site_rows, width, pos, ratio_min, device):
    """Evolution of each token's norm along depth (MPS).

    Block inputs x_0 ... x_L (first-site inputs, x_L = pre_final input). Per block step:
      * log growth g_l = log(||x_{l+1}|| / ||x_l||) (missing when a norm is nonfinite or
        <= ratio_min, never regularised);
      * the exact split of the squared velocity into a radial and an angular part,
            ||x_{l+1} - x_l||^2 = (||x_{l+1}|| - ||x_l||)^2 + ||x_{l+1}|| ||x_l|| ||x̂_{l+1} - x̂_l||^2,
        reported per token (median / IQR of radial/||Δx||^2, the typical token) and as ratios of sums
        sum(radial)/sum(||Δx||^2), sum(angular)/sum(||Δx||^2) (dominated by the largest moves, e.g.
        a few tokens that acquire very large norms), with the largest relative residual of the
        identity as a numerical check.
    Groups: all non-padding tokens, excluding position 0, and position 0 only.
    Returns (input_rows, step_rows, histogram dict).
    """
    l2 = torch.from_numpy(arrs["l2"]).to(device)
    first_type = site_rows[0]["site_type"]
    bidx = [i for i, s in enumerate(site_rows) if s["site_type"] in (first_type, "pre_final")]
    n = l2[bidx]  # [L+1, N]
    L = n.shape[0] - 1
    n0, n1 = n[:-1], n[1:]
    finite_n = torch.isfinite(n)
    valid_g = torch.isfinite(n0) & torch.isfinite(n1) & (n0 > ratio_min) & (n1 > ratio_min)
    nan = float("nan")
    growth = torch.where(valid_g, torch.log(torch.where(valid_g, n1 / n0, torch.ones_like(n0))),
                         torch.full_like(n0, nan))
    have_v = "dx2_block" in arrs and "du2_block" in arrs
    if have_v:
        dx2 = torch.from_numpy(arrs["dx2_block"]).to(device)
        du2 = torch.from_numpy(arrs["du2_block"]).to(device)
        radial = (n1 - n0) ** 2
        angular = n1 * n0 * du2
        ok_v = torch.isfinite(dx2) & torch.isfinite(radial) & torch.isfinite(angular)
        scale = (dx2.abs() + radial + angular).clamp(min=1e-30)
        resid = torch.where(ok_v, (radial + angular - dx2).abs() / scale, torch.zeros_like(dx2))
        # Per-token radial fraction radial/||Δx||^2 in [0, 1] (undefined when the token does not move).
        ok_f = ok_v & (dx2 > 0)
        rfrac = torch.where(ok_f, (radial / torch.where(ok_f, dx2, torch.ones_like(dx2))).clamp(0.0, 1.0),
                            torch.full_like(dx2, nan))

    input_rows, step_rows = [], []
    for group in NORM_GROUPS:
        g = _group_mask(group, pos)[None, :]
        # ---- block inputs: distribution of ||x_l|| ----
        m_in = finite_n & g
        vals = torch.where(m_in, n, torch.full_like(n, nan))
        q = nan_quantile(vals, [0.05, 0.25, 0.5, 0.75, 0.95], dim=1)
        cnt = m_in.sum(1)
        mean = torch.where(m_in, n, torch.zeros_like(n)).sum(1) / cnt.clamp(min=1)
        mx = torch.where(m_in, n, torch.full_like(n, -float("inf"))).max(1).values
        h = {k: v.cpu().numpy() for k, v in dict(q=q, cnt=cnt, mean=mean, mx=mx, tot=g.expand_as(n).sum(1)).items()}
        for ell in range(L + 1):
            c = int(h["cnt"][ell])
            input_rows.append({
                "group": group, "layer": ell, "site_id": site_rows[bidx[ell]]["site_id"],
                "n_tokens": int(h["tot"][ell]), "n_finite": c,
                "l2_mean": float(h["mean"][ell]) if c else nan, "l2_p05": float(h["q"][0][ell]),
                "l2_p25": float(h["q"][1][ell]), "l2_median": float(h["q"][2][ell]),
                "l2_p75": float(h["q"][3][ell]), "l2_p95": float(h["q"][4][ell]),
                "l2_max": float(h["mx"][ell]) if c else nan,
                "rms_median": float(h["q"][2][ell]) / math.sqrt(width),
            })
        # ---- block steps: log growth and radial / angular split ----
        m_g = valid_g & g
        gq = nan_quantile(torch.where(m_g, growth, torch.full_like(growth, nan)), [0.05, 0.25, 0.5, 0.75, 0.95], dim=1)
        gc = m_g.sum(1)
        gmean = torch.where(m_g, growth, torch.zeros_like(growth)).sum(1) / gc.clamp(min=1)
        dec = (m_g & (growth < 0)).sum(1)
        hs = {k: v.cpu().numpy() for k, v in dict(gq=gq, gc=gc, gmean=gmean, dec=dec,
                                                   tot=g.expand_as(growth).sum(1)).items()}
        if have_v:
            m_v = ok_v & g
            z = torch.zeros_like(dx2)
            sdx = torch.where(m_v, dx2, z).sum(1)
            rq = nan_quantile(torch.where(ok_f & g, rfrac, torch.full_like(rfrac, nan)), [0.25, 0.5, 0.75], dim=1)
            hv = {k: v.cpu().numpy() for k, v in dict(
                rq=rq,
                rad=torch.where(m_v, radial, z).sum(1) / sdx.clamp(min=1e-30),
                ang=torch.where(m_v, angular, z).sum(1) / sdx.clamp(min=1e-30),
                res=torch.where(m_v, resid, z).max(1).values, nv=m_v.sum(1)).items()}
        for ell in range(L):
            c = int(hs["gc"][ell])
            row = {
                "group": group, "layer": ell, "from_site": site_rows[bidx[ell]]["site_id"],
                "to_site": site_rows[bidx[ell + 1]]["site_id"], "n_tokens": int(hs["tot"][ell]),
                "n_valid_growth": c,
                "log_growth_mean": float(hs["gmean"][ell]) if c else nan,
                "log_growth_p05": float(hs["gq"][0][ell]), "log_growth_p25": float(hs["gq"][1][ell]),
                "log_growth_median": float(hs["gq"][2][ell]), "log_growth_p75": float(hs["gq"][3][ell]),
                "log_growth_p95": float(hs["gq"][4][ell]),
                "fraction_norm_decreasing": float(hs["dec"][ell]) / c if c else nan,
            }
            if have_v:
                row.update({"n_valid_velocity": int(hv["nv"][ell]),
                            "radial_fraction_p25": float(hv["rq"][0][ell]),
                            "radial_fraction_median": float(hv["rq"][1][ell]),
                            "radial_fraction_p75": float(hv["rq"][2][ell]),
                            "radial_share": float(hv["rad"][ell]),
                            "angular_share": float(hv["ang"][ell]),
                            "identity_max_rel_residual": float(hv["res"][ell])})
            step_rows.append(row)

    # Per-layer histogram of ||x_l|| (all tokens) on log-spaced edges spanning the observed range.
    pos_vals = n[finite_n & (n > 0)]
    lo = math.floor(math.log10(float(pos_vals.min()))) if pos_vals.numel() else -3
    hi = math.ceil(math.log10(float(pos_vals.max()))) if pos_vals.numel() else 3
    edges_np = np.geomspace(10.0 ** lo, 10.0 ** hi, 61).astype(np.float32)
    edges = torch.from_numpy(edges_np).to(device)
    nb = len(edges_np) - 1
    ok = finite_n & (n > 0)
    idx = (torch.bucketize(torch.where(ok, n, edges[:1].expand_as(n)), edges, right=True) - 1).clamp(0, nb - 1)
    counts = torch.zeros(L + 1, nb, device=device)
    counts.scatter_add_(1, idx, ok.to(torch.float32))
    frac = counts / counts.sum(1, keepdim=True).clamp(min=1)
    hist = {"edges": edges_np, "counts": counts.cpu().numpy().astype(np.int64),
            "fraction": frac.cpu().numpy().astype(np.float32), "layers": np.arange(L + 1)}
    return input_rows, step_rows, hist


def velocity_summary(arrs, site_rows, width, sidx, pos, n_samples, device) -> list[dict]:
    """Squared finite-difference velocity of each token along depth, unit step per block.

    * ``block``:        v_l = x_{l+1} - x_l between consecutive block inputs (x_L = pre_final input);
    * ``mixer_update``: u_l - x_l (attention / DeltaNet update of block l);
    * ``mlp_update``:   x_{l+1} - u_l (MLP update of block l).

    Reported per coordinate, ||v||^2 / d ("mean squared velocity" = its token mean), and
    relative to the starting state, ||v||^2 / ||h_start||^2. Nonfinite values are excluded
    and counted. Groups: all non-padding tokens, and the same without position 0 (whose
    rare, very large first-token updates can dominate a mean).
    """
    l2 = torch.from_numpy(arrs["l2"]).to(device)
    step = torch.from_numpy(arrs["dx2_step"]).to(device)
    block = torch.from_numpy(arrs["dx2_block"]).to(device)
    first_type = site_rows[0]["site_type"]
    block_idx = [i for i, s in enumerate(site_rows) if s["site_type"] in (first_type, "pre_final")]
    L = len(block_idx) - 1
    if block.shape[0] != L or step.shape[0] != len(site_rows) - 1:
        raise ValueError("Velocity arrays do not match the site list.")
    mixer = "mixer_update" if first_type == "pre_mixer" else "attn_update"
    specs = []  # (kind, layer, dx2 [N], start-site L2 [N], from_site, to_site)
    for ell in range(L):
        a, b = block_idx[ell], block_idx[ell + 1]
        specs.append(("block", ell, block[ell], l2[a], site_rows[a]["site_id"], site_rows[b]["site_id"]))
    for i in range(len(site_rows) - 1):
        kind = mixer if site_rows[i]["site_type"] == first_type else "mlp_update"
        specs.append((kind, site_rows[i]["layer"], step[i], l2[i], site_rows[i]["site_id"], site_rows[i + 1]["site_id"]))
    dx2 = torch.stack([sp[2] for sp in specs])
    start = torch.stack([sp[3] for sp in specs])
    per_coord = dx2 / width
    rel = dx2 / (start * start)
    rows = []
    for group in VELOCITY_GROUPS:
        g = torch.ones_like(pos, dtype=torch.bool) if group == "all_nonpad" else pos != 0
        gm = g[None, :].expand_as(dx2)
        ok = torch.isfinite(dx2) & gm
        rel_ok = ok & torch.isfinite(start) & (start > 0)
        st = masked_stats(per_coord, ok, sidx, n_samples, "msv")
        rs = masked_stats(rel, rel_ok, sidx, n_samples, "rel")
        raw = masked_stats(dx2, ok, sidx, n_samples, "raw")
        host = {k: v.cpu().numpy() for k, v in {**st, **rs, **raw, "n_valid": ok.sum(1), "n_valid_rel": rel_ok.sum(1),
                                                "n_tokens": gm.sum(1)}.items()}
        rows += _velocity_rows(group, specs, host)
    return rows


def _velocity_rows(group, specs, host) -> list[dict]:
    rows = []
    for j, (kind, layer, _, _, a, b) in enumerate(specs):
        rows.append({
            "group": group, "kind": kind, "layer": layer, "from_site": a, "to_site": b,
            "n_tokens": int(host["n_tokens"][j]), "n_valid": int(host["n_valid"][j]),
            "mean_sq_velocity_per_coord": float(host["msv_mean_token_weighted"][j]),
            "mean_sq_velocity_per_coord_sample_weighted": float(host["msv_mean_of_sample_means"][j]),
            "sq_velocity_per_coord_median": float(host["msv_median"][j]),
            "sq_velocity_per_coord_p05": float(host["msv_p05"][j]),
            "sq_velocity_per_coord_p95": float(host["msv_p95"][j]),
            "mean_sq_velocity_l2": float(host["raw_mean_token_weighted"][j]),
            "n_valid_relative": int(host["n_valid_rel"][j]),
            "mean_relative_sq_velocity": float(host["rel_mean_token_weighted"][j]),
            "relative_sq_velocity_median": float(host["rel_median"][j]),
        })
    return rows


def describe(summary_rows, sites, d, device, arrs, samples) -> dict:
    """Measured, non-extrapolating descriptors used by the report."""
    rows = [r for r in summary_rows if r["group"] == "all_nonpad"]
    first, final = rows[0], rows[-1]
    growth = {}
    for stat in ("rms_p05", "rms_median", "rms_p95", "rms_mean_token_weighted"):
        a, b = first[stat], final[stat]
        growth[stat] = (b / a) if (a and math.isfinite(a) and a > 0 and math.isfinite(b)) else None

    rms = d["rms"]
    finite = torch.isfinite(rms).all(dim=0)
    first_type = sites["sites"][0]["site_type"]
    stream_idx = [i for i, s in enumerate(sites["sites"]) if s["site_type"] in (first_type, "pre_final")]
    idx_t = torch.tensor(stream_idx, device=device)
    stream = rms[idx_t]  # [L+1, N]: block inputs plus final input
    steps = stream[1:] - stream[:-1]
    monotone = ((steps >= 0).all(dim=0) & finite)
    argmax_site = torch.where(torch.isfinite(rms), rms, torch.full_like(rms, -float("inf"))).argmax(dim=0)
    argmax_counts = torch.bincount(argmax_site, minlength=rms.shape[0])
    n_dec = (steps < 0).sum(dim=0)

    # Global maximum location.
    flat = torch.where(torch.isfinite(rms), rms, torch.full_like(rms, -float("inf")))
    gi = int(flat.argmax().item())
    g_site, g_tok = divmod(gi, rms.shape[1])
    g_sample = int(arrs["sample_index"][g_tok])
    # Position-0 contrast: tokens at position 0 vs the rest, median RMS at the final site.
    pos = torch.from_numpy(arrs["position"]).to(device)
    fin = rms[-1]
    p0 = fin[pos == 0]
    rest = fin[pos != 0]
    med_p0 = float(nan_quantile(p0, [0.5])[0]) if p0.numel() else float("nan")
    med_rest = float(nan_quantile(rest, [0.5])[0]) if rest.numel() else float("nan")
    # The same contrast at every site: where is position 0 most different from the rest?
    p0_all = nan_quantile(torch.where(torch.isfinite(rms[:, pos == 0]), rms[:, pos == 0], torch.nan), [0.5], dim=1)[0]
    rest_all = nan_quantile(torch.where(torch.isfinite(rms[:, pos != 0]), rms[:, pos != 0], torch.nan), [0.5], dim=1)[0]
    contrast = (p0_all / rest_all).cpu().numpy()
    c_i = int(np.nanargmax(contrast)) if np.isfinite(contrast).any() else 0
    # Peak site of the median curve.
    med_curve = [r["rms_median"] for r in rows]
    peak_i = int(np.nanargmax(med_curve))
    n_tok = rms.shape[1]
    top = torch.topk(argmax_counts, k=min(3, rms.shape[0]))
    return {
        "first_site": first["site_id"], "final_site": final["site_id"],
        "growth_first_to_final": growth,
        "final_over_initial_amplification_median": final["amp_median"],
        "final_over_initial_amplification_p95": final["amp_p95"],
        "fraction_tokens_monotone_nondecreasing_block_inputs": float(monotone.sum().item()) / n_tok,
        "median_number_of_decreases_along_block_inputs": float(nan_quantile(n_dec.to(torch.float32), [0.5])[0]),
        "median_curve_peak_site": rows[peak_i]["site_id"],
        "median_curve_peak_value": med_curve[peak_i],
        "per_token_argmax_site_top3": [
            {"site_id": sites["sites"][int(i)]["site_id"], "fraction_of_tokens": float(c) / n_tok}
            for c, i in zip(top.values.tolist(), top.indices.tolist())
        ],
        "global_max": {"site_id": sites["sites"][g_site]["site_id"], "rms": float(rms[g_site, g_tok]),
                       "sample_id": samples[g_sample]["sample_id"], "position": int(arrs["position"][g_tok])},
        "final_site_median_rms_position0": med_p0,
        "final_site_median_rms_other_positions": med_rest,
        "n_position0_tokens": int(p0.numel()),
        "position0_contrast_max": {"site_id": sites["sites"][c_i]["site_id"], "ratio_of_medians": float(contrast[c_i]),
                                   "position0_median_rms": float(p0_all[c_i]), "other_median_rms": float(rest_all[c_i])},
        "num_tokens": n_tok,
    }


def _fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}g}" if abs(x) < 1e4 else f"{x:.3e}"


def write_model_report(model_dir: Path, manifest: dict, sites: dict, rows: list[dict], f: dict) -> None:
    arch = manifest["architecture"]
    rev = manifest["model_revision"]["resolved_sha"]
    ns = manifest["numerical_status"]
    first_label = "pre-mixer" if arch["hybrid"] else "pre-attention"
    g = f["growth_first_to_final"]
    lines = [
        f"# {manifest['model_id']} — residual norms before normalization",
        "",
        f"Revision `{rev}` · {arch['norm_kind']} · L={arch['num_layers']}, d={arch['width']} · "
        f"{manifest['model_dtype']} on MPS · {manifest['num_samples']} samples, {manifest['num_tokens']} tokens · "
        f"{arch['num_sites']} sites.",
        "",
        "All numbers below are measured on this checkpoint's actual layers. A finite checkpoint cannot establish "
        "divergence as depth tends to infinity; nothing here is extrapolated.",
        "",
        "## Checks",
        "",
        f"- Numerical status: **{'valid' if ns['valid'] else 'INVALID'}** "
        f"(nonfinite-activation site/token pairs: {ns['site_token_pairs_with_nonfinite_activations']}, "
        f"nonfinite norms: {ns['site_token_pairs_with_nonfinite_norm']}"
        + (f"; first failure {ns['first_failure']}" if ns["first_failure"] else "") + ").",
        f"- Hook audit: {manifest['hook_audit']['hook_calls']} calls for {manifest['hook_audit']['batches']} "
        f"forwards × {arch['num_sites']} sites (expected {manifest['hook_audit']['expected']}).",
        f"- Device audit: {manifest['model_loading']['device_audit']['parameters_checked']} parameters and "
        f"{manifest['model_loading']['device_audit']['buffers_checked']} buffers on MPS; loading problems: "
        f"{manifest['model_loading']['loading_info']['problems'] or 'none'}.",
        f"- Loaded parameters: {manifest['model_loading']['parameter_count_loaded']:,} "
        f"(backbone {manifest['model_loading']['backbone_parameter_count']:,}); stage: {manifest['model_loading']['training_stage']}.",
        "",
        "## Measured findings",
        "",
        f"- Median token RMS goes from {_fmt(rows[0]['rms_median'])} at `{f['first_site']}` to "
        f"{_fmt([r for r in rows if r['group']=='all_nonpad'][-1]['rms_median'])} at `{f['final_site']}` "
        f"(×{_fmt(g['rms_median'])}). The p05 and p95 grow by ×{_fmt(g['rms_p05'])} and ×{_fmt(g['rms_p95'])}: "
        + ("growth is broad across the token distribution." if _broad(g) else
           "growth is uneven across the distribution (compare the tails with the median)."),
        f"- Per-token final/initial amplification: median ×{_fmt(f['final_over_initial_amplification_median'])}, "
        f"p95 ×{_fmt(f['final_over_initial_amplification_p95'])} (median of per-token ratios, not a ratio of medians).",
        f"- Mean growth is not monotonicity of individual tokens: {100*f['fraction_tokens_monotone_nondecreasing_block_inputs']:.1f}% "
        f"of tokens have non-decreasing RMS across all block inputs ({first_label} sites plus pre-final); the median "
        f"token has {_fmt(f['median_number_of_decreases_along_block_inputs'])} decrease(s).",
        f"- The median curve peaks at `{f['median_curve_peak_site']}` ({_fmt(f['median_curve_peak_value'])}). Sites where "
        "individual tokens reach their own maximum: "
        + ", ".join(f"`{t['site_id']}` {100*t['fraction_of_tokens']:.1f}%" for t in f["per_token_argmax_site_top3"]) + ".",
        f"- Isolated maximum: RMS {_fmt(f['global_max']['rms'])} at `{f['global_max']['site_id']}`, sample "
        f"`{f['global_max']['sample_id']}`, position {f['global_max']['position']}.",
        f"- Position contrast at the final site: median RMS {_fmt(f['final_site_median_rms_position0'])} at position 0 vs "
        f"{_fmt(f['final_site_median_rms_other_positions'])} elsewhere. The largest position-0 contrast is at "
        f"`{f['position0_contrast_max']['site_id']}`: median {_fmt(f['position0_contrast_max']['position0_median_rms'])} "
        f"at position 0 vs {_fmt(f['position0_contrast_max']['other_median_rms'])} elsewhere "
        f"(×{_fmt(f['position0_contrast_max']['ratio_of_medians'])}; {f['n_position0_tokens']} position-0 tokens).",
    ]
    v = f.get("velocity")
    if v:
        mixer_name = "mixer" if v["mixer_kind"] == "mixer_update" else "attention"
        lines += [
            f"- Mean squared velocity per coordinate, ⟨‖x_(ℓ+1) − x_ℓ‖²⟩/d: {_fmt(v['block_first'])} for block 0, "
            f"{_fmt(v['block_last'])} for block {v['num_blocks'] - 1}; largest at block {v['block_peak_layer']} "
            f"({_fmt(v['block_peak'])}). Relative to the incoming state, ⟨‖Δx‖²/‖x‖²⟩ goes "
            f"{_fmt(v['relative_first'])} → {_fmt(v['relative_last'])} (largest at block {v['relative_peak_layer']}, "
            f"{_fmt(v['relative_peak'])}). The MLP update is larger than the {mixer_name} update in "
            f"{v['blocks_where_mlp_update_larger']} of {v['num_blocks']} blocks (`velocity_summary.csv`). "
            f"Without the position-0 tokens the mean squared velocity goes {_fmt(v['excl_pos0_first'])} → "
            f"{_fmt(v['excl_pos0_last'])}, largest at block {v['excl_pos0_peak_layer']} ({_fmt(v['excl_pos0_peak'])}); "
            "where the two differ, a few first-token updates dominate the all-token mean.",
        ]
    ne = f.get("norm_evolution")
    if ne:
        line = (f"- Norm evolution per block, g_ℓ = log(‖x_(ℓ+1)‖/‖x_ℓ‖): median {_fmt(ne['growth_median_first'])} at block 0 "
                f"(×{_fmt(math.exp(ne['growth_median_first']))}), {_fmt(ne['growth_median_last'])} at block {ne['num_blocks'] - 1}; "
                f"largest at block {ne['growth_median_max_layer']} ({_fmt(ne['growth_median_max'])}), smallest at block "
                f"{ne['growth_median_min_layer']} ({_fmt(ne['growth_median_min'])}). The median token's norm decreases in "
                f"{ne['blocks_with_negative_median_growth']} of {ne['num_blocks']} blocks; at most "
                f"{100 * ne['fraction_decreasing_max']:.0f}% of tokens shrink in one block (block {ne['fraction_decreasing_max_layer']}).")
        if "radial_fraction_median_over_layers" in ne:
            line += (f" Split of ‖Δx‖² into length change (‖x_(ℓ+1)‖ − ‖x_ℓ‖)² and rotation: for the median token the "
                     f"radial fraction is {100 * ne['radial_fraction_median_first']:.0f}% at block 0, "
                     f"{100 * ne['radial_fraction_median_last']:.0f}% at the last block, and a median "
                     f"{100 * ne['radial_fraction_median_over_layers']:.0f}% over blocks. As a ratio of sums over tokens other "
                     f"than position 0 (dominated by the largest moves) it peaks at "
                     f"{100 * ne['radial_share_excl_pos0_max']:.0f}% at block {ne['radial_share_excl_pos0_max_layer']}. "
                     f"Identity residual ≤ {ne['identity_max_rel_residual']:.1e}. (`norm_evolution_*.csv`)")
        lines.append(line)
    dd = f.get("direction")
    if dd:
        lines += [
            f"- Direction change per block, ‖x̂_(ℓ+1) − x̂_ℓ‖ with x̂ = x/‖x‖ (= 2 sin(θ/2)): median {_fmt(dd['first_median'])} "
            f"(θ ≈ {dd['first_angle']:.1f}°) at block 0 and {_fmt(dd['last_median'])} (θ ≈ {dd['last_angle']:.1f}°) at block "
            f"{dd['num_blocks'] - 1}; smallest at block {dd['min_layer']} ({_fmt(dd['min_median'])}, θ ≈ {dd['min_angle']:.1f}°); "
            f"after block 0, largest at block {dd['max_layer_after_0']} ({_fmt(dd['max_median_after_0'])}) "
            "(`direction_summary.csv`).",
        ]
    lines += [
        "",
        "## Figures",
        "",
    ]
    for name, caption in FIGURE_CAPTIONS.items():
        if (name == "velocity" and not v) or (name == "direction" and not dd):
            continue
        lines.append(f"- [{name}](figures/{name}.png) ([pdf](figures/{name}.pdf)) — {caption}")
    lines += [
        "",
        "## Caveats",
        "",
        "- The p05–p95 bands are token distributions, not confidence intervals.",
        "- Token positions from different tokenizers are not matched tokens; cross-model plots compare RMS at "
        "relative depth only. Width, training data, tokenizer and architecture all differ between models.",
        f"- {'RMSNorm does not remove the coordinate mean (LayerNorm does).' if 'RMS' in arch['norm_kind'] else 'LayerNorm removes the coordinate mean before rescaling (RMSNorm does not).'} "
        "The normalization type does not change the definition of the incoming raw norm measured here.",
        "- A large residual norm does not by itself imply numerical instability, worse language modelling, or "
        "separation between token directions.",
        "",
        f"Statistics: `summary.csv` (groups: {', '.join(GROUPS)}), `position_summary.csv`. Quantiles: {QUANTILE_CONVENTION}.",
    ]
    if arch["hybrid"]:
        lines.insert(4, "")
        lines.insert(5, f"First site of each block is **pre_mixer** (Gated DeltaNet `linear_attention` or "
                        f"`full_attention`); block types: {', '.join(sorted(set(arch['block_types'])))}.")
    (model_dir / "report.md").write_text("\n".join(lines) + "\n")


def _broad(g: dict) -> bool:
    vals = [g.get("rms_p05"), g.get("rms_median"), g.get("rms_p95")]
    if any(v is None for v in vals):
        return False
    return max(vals) / min(vals) < 1.5


FIGURE_CAPTIONS = {
    "rms_vs_depth": "mean and median token RMS per block, pre-attention/pre-mixer and pre-MLP series, pre-final at L; p05–p95 token band",
    "l2_vs_depth": "the same for raw L2 norms (log scale)",
    "amplification": "median and p95 per-token amplification relative to the token's first block input",
    "position_heatmap": "mean RMS by depth and token position, with the number of contributing samples",
    "trajectories": "individual token RMS trajectories for a fixed seeded subset plus first/last positions",
    "velocity": "mean squared finite-difference velocity ||x_{l+1} - x_l||^2 / d per block, with the mixer and MLP "
                "update components, and the same relative to ||x_l||^2",
    "norm_evolution": "each token's norm ||x_l|| across block inputs (per-layer distribution, position 0 apart), its "
                      "per-block log growth, and the radial vs angular split of the squared velocity",
    "direction": "change of each token's unit direction ||x_{l+1}/||x_{l+1}|| - x_l/||x_l|| || per block: quantiles, "
                 "update components, and the per-layer distribution",
}


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in r.items()})


def write_run_report(run_dir: Path, analyses: dict, skipped: dict) -> None:
    lines = [f"# Run {run_dir.name}", "", "## Final/initial amplification and numerical status", "",
             "| Model | Norm | L | d | median RMS first → final | amp. median | amp. p95 | numerical status | first failure |",
             "| --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- |"]
    for mdir, a in analyses.items():
        m = read_json(mdir / "manifest.json")
        arch = m["architecture"]
        rows = list(csv.DictReader(open(mdir / "summary.csv")))
        rows = [r for r in rows if r["group"] == "all_nonpad"]
        ns = m["numerical_status"]
        ff = ns["first_failure"]
        lines.append(
            f"| [{m['model_id']}](models/{mdir.name}/report.md) | {arch['norm_kind']} | {arch['num_layers']} | {arch['width']} | "
            f"{_fmt(float(rows[0]['rms_median']))} → {_fmt(float(rows[-1]['rms_median']))} | "
            f"{_fmt(a['findings']['final_over_initial_amplification_median'])} | "
            f"{_fmt(a['findings']['final_over_initial_amplification_p95'])} | {'valid' if ns['valid'] else 'INVALID'} | "
            f"{(ff['site_id'] + ' / ' + ff['sample_id'] + ' / pos ' + str(ff['position'])) if ff else '—'} |")
    if skipped:
        lines += ["", "## Excluded (not complete)", ""]
        lines += [f"- {k}: {v}" for k, v in skipped.items()]
    lines += ["", "Cross-model figure: [cross_model_rms](figures/cross_model_rms.png). Models differ in width, training, "
              "tokenizer and architecture at once; comparisons are descriptive."]
    (run_dir / "run_report.md").write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    from .device import require_device

    parser = argparse.ArgumentParser(description="Summaries from saved scalars (no model loading).")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--device", default="mps", choices=["mps", "cuda"],
                        help="Device for the summary computations (mps on the Mac; cuda on Colab).")
    parser.add_argument("--include-incomplete", action="store_true",
                        help="Analyse models whose manifest is not complete (excluded by default).")
    args = parser.parse_args(argv)
    device = require_device(args.device)
    run_manifest = read_json(args.run_dir / "run_manifest.json")
    cfg = run_manifest["resolved_config"]
    analyses, skipped = {}, {}
    for mdir in model_dirs(args.run_dir):
        if not is_complete(mdir) and not args.include_incomplete:
            status = read_json(mdir / "manifest.json").get("status") if (mdir / "manifest.json").exists() else "missing"
            skipped[mdir.name] = f"status={status}"
            print(f"skip {mdir.name}: {skipped[mdir.name]}")
            continue
        analyses[mdir] = analyze_model(mdir, device, cfg.get("trajectory_tokens", 24), cfg.get("seed", 0))
        print(f"analysed {mdir.name}: summary.csv, position_summary.csv, trajectories.npz, report.md")
    write_run_report(args.run_dir, analyses, skipped)
    print(f"Run report: {args.run_dir / 'run_report.md'}")
    return 0 if analyses else 1


if __name__ == "__main__":
    raise SystemExit(main())
