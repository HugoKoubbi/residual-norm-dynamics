#!/usr/bin/env bash
# Larger models on the 32 GB Mac, end to end (run where the network is fast: ~72 GB to download).
#   bash scripts/run_large_mac.sh            # download, audit, validate, measure, analyse, plot, compare
#   PUSH=1 bash scripts/run_large_mac.sh     # ... and commit + push the new runs to GitHub
#   HF_HUB_DISABLE_XET=1 bash scripts/run_large_mac.sh   # if Hub (Xet) transfers stall
#
# 1. SmolLM3-3B-Base (float32, ~12 GB)            -> configs/recent_larger.yaml
# 2. Qwen2.5-7B, Mistral-7B, Qwen3.5-9B -> configs/mac_bf16_large.yaml (bfloat16, gated by
#    prenorm-validate-dtype on float32 proxies; the passing reports in dtype_reports/ are reused).
#    Qwen3-8B is not here: its proxy failed the bf16 gate, so it runs in float32 on Colab (colab_7b).
#
# Keep the lid open and the Mac on power: closing the lid forces sleep, which pauses the runs.
set -euo pipefail
# Prevent idle/system sleep while this script runs (does not override clamshell sleep).
if [[ -z "${CAFFEINATED:-}" ]] && command -v caffeinate >/dev/null; then
  CAFFEINATED=1 exec caffeinate -is "$0" "$@"
fi
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
export PATH="${REPO_ROOT}/.venv/bin:${PATH}"
MPS="bash scripts/run_mps.sh"
NEW_RUNS=()

run_profile() {  # $1 = config name; prints the run directory on success
  local cfg="configs/$1.yaml" out run
  ${MPS} prenorm-check-model --config "${cfg}" || echo "some models failed the audit (see compat_reports/)" >&2
  # A model that fails (e.g. out of memory) is recorded in its manifest; the others still run and are analysed.
  out=$(${MPS} prenorm-run --config "${cfg}" 2>&1 | tee /dev/stderr || true)
  run=$(echo "${out}" | grep -oE "runs/[0-9]{8}-[0-9]{6}_$1_[0-9a-f]{6}" | head -1)
  [[ -n "${run}" ]] || { echo "no run directory for $1" >&2; return 1; }
  ${MPS} prenorm-analyze --run-dir "${run}"
  prenorm-plot --run-dir "${run}"
  NEW_RUNS+=("${run}")
}

latest() { ls -d runs/*_"$1"_[0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f] 2>/dev/null | sort | tail -1; }

echo "== 1/4 download (models.lock.json pins each snapshot to its commit SHA)"
prenorm-download --config configs/recent_larger.yaml --config configs/mac_bf16_large.yaml

echo "== 2/4 float32-vs-bfloat16 validation on the proxies"
${MPS} prenorm-validate-dtype --config configs/mac_bf16_large.yaml

echo "== 3/4 measurements"
run_profile recent_larger || echo "recent_larger failed (see its manifest); continuing" >&2
run_profile mac_bf16_large || echo "mac_bf16_large failed (see its manifest); continuing" >&2

echo "== 4/4 size-family comparisons (float32 runs + the bf16 model of each family)"
BIG=$(latest mac_bf16_large)
if [[ -n "${BIG}" ]]; then
  stamp=$(date +%Y%m%d-%H%M%S)
  for fam in "qwen2_5:Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-3B Qwen/Qwen2.5-7B:ref_qwen2_5" \
             "qwen3_5:Qwen/Qwen3.5-0.8B-Base Qwen/Qwen3.5-2B-Base Qwen/Qwen3.5-4B-Base Qwen/Qwen3.5-9B-Base:ref_qwen3_5"; do
    IFS=: read -r name models ref <<< "${fam}"
    out="runs/compare_${name}_${stamp}"
    # shellcheck disable=SC2086
    prenorm-compare --run-dirs "$(latest "${ref}")" "${BIG}" --models ${models} --out "${out}" \
      && NEW_RUNS+=("${out}") || echo "compare ${name} skipped (a model is missing)" >&2
  done
fi

echo "New result directories:"; printf '  %s\n' "${NEW_RUNS[@]}"
if [[ "${PUSH:-0}" == "1" && ${#NEW_RUNS[@]} -gt 0 ]]; then
  MESSAGE="Add larger-model runs (SmolLM3-3B float32; 7-9B bfloat16 on MPS) and size-family comparisons" \
    bash scripts/publish_runs.sh "${NEW_RUNS[@]}"
fi
