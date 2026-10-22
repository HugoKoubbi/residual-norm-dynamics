#!/usr/bin/env bash
# Every experiment (forward norms, collapse geometry, backward gradients) for all 20 models, on the
# reference corpus and on the alternative corpora of prenorm_probe.corpora. Each stage can be run alone:
#
#   bash scripts/run_all_experiments.sh                       # all stages, in this order
#   bash scripts/run_all_experiments.sh backward forward      # selected stages
#
# Stages: backward (WikiText), validate (bf16 backward on the proxies), forward, collapse,
# backward_corpora (the last three on the alternative corpora). BACKWARD_SKIP=<model ids, comma-separated>
# leaves models out of the backward stages (their float32 backward needs ~24 GB on a 32 GB Mac). A failing model does not stop the rest;
# grep the log for FAILED. CONFIGS=... and CORPORA=... override the lists. Keep the Mac awake (caffeinate) and the lid open: several hours in total.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
CONFIGS="${CONFIGS:-ref_gpt2 ref_smollm2 ref_qwen2_5 ref_qwen3 ref_qwen3_5 recent_larger mac_bf16_large}"
CORPORA="${CORPORA:-wikitext_fr code stories instructions shuffled}"
STAGES="${*:-backward validate forward collapse backward_corpora}"

run() {
  echo "######## $*"
  bash scripts/run_mps.sh "$@" || echo "FAILED: $*"
}

.venv/bin/prenorm-prepare-corpora
for stage in $STAGES; do
  case "$stage" in
    backward)
      for c in $CONFIGS; do
        [[ $c == mac_bf16_large ]] && continue  # needs the bf16 backward validation first
        run .venv/bin/prenorm-backward --config "configs/$c.yaml" --skip-models "${BACKWARD_SKIP:-}"
      done ;;
    validate)
      run .venv/bin/prenorm-backward --config configs/mac_bf16_large.yaml --validate-dtype
      run .venv/bin/prenorm-backward --config configs/mac_bf16_large.yaml ;;
    forward)
      for k in $CORPORA; do for c in $CONFIGS; do
        run .venv/bin/prenorm-run --config "configs/$c.yaml" --corpus "$k"
      done; done ;;
    collapse)
      for k in $CORPORA; do for c in $CONFIGS; do
        run .venv/bin/prenorm-collapse --config "configs/$c.yaml" --corpus "$k"
      done; done ;;
    backward_corpora)
      for k in $CORPORA; do for c in $CONFIGS; do
        [[ $c == mac_bf16_large && -n "${BACKWARD_SKIP:-}" ]] && continue
        run .venv/bin/prenorm-backward --config "configs/$c.yaml" --corpus "$k" --skip-models "${BACKWARD_SKIP:-}"
      done; done ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
done
echo ALL_DONE
