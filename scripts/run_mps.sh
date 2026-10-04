#!/usr/bin/env bash
# Run a command with the MPS policy applied *before* Python (and torch) start:
# unsupported MPS operations must fail visibly, never fall back to the CPU.
set -euo pipefail
if [[ $# -eq 0 ]]; then
  echo "usage: bash scripts/run_mps.sh <command> [args...]" >&2
  exit 2
fi
if [[ -n "${PYTORCH_ENABLE_MPS_FALLBACK:-}" && "${PYTORCH_ENABLE_MPS_FALLBACK}" != "0" ]]; then
  echo "note: overriding inherited PYTORCH_ENABLE_MPS_FALLBACK=${PYTORCH_ENABLE_MPS_FALLBACK} with 0" >&2
fi
export PYTORCH_ENABLE_MPS_FALLBACK=0
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${VIRTUAL_ENV:-}" && -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  export PATH="${REPO_ROOT}/.venv/bin:${PATH}"
fi
exec "$@"
