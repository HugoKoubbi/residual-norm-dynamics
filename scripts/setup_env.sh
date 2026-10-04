#!/usr/bin/env bash
# Create or refresh the project-local .venv with a native arm64 Python 3.12.
# Rerunnable: a valid existing environment is preserved and only (re)installed into.
#   PYTHON=/path/to/python3.12 bash scripts/setup_env.sh   # choose an interpreter explicitly
#   LOCKED=0 bash scripts/setup_env.sh                     # resolve from pyproject ranges instead of the lock
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
VENV=".venv"
LOCK="requirements-macos-arm64.lock"

fail() { echo "setup_env: $*" >&2; exit 1; }

if [[ "$(uname -s)" != "Darwin" ]]; then fail "this project targets macOS on Apple Silicon."; fi
if [[ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" != "1" ]]; then fail "not an Apple Silicon Mac."; fi

find_python() {
  if [[ -n "${PYTHON:-}" ]]; then echo "${PYTHON}"; return; fi
  for cand in python3.12 /opt/homebrew/bin/python3.12 "${HOME}/.local/bin/python3.12"; do
    if command -v "${cand}" >/dev/null 2>&1; then command -v "${cand}"; return; fi
  done
  if command -v uv >/dev/null 2>&1 && uv python find 3.12 >/dev/null 2>&1; then uv python find 3.12; return; fi
  echo ""
}

check_python() {  # $1 = interpreter; prints problems, returns non-zero if unusable
  "$1" - <<'PY'
import platform, sys
problems = []
if sys.version_info[:2] != (3, 12):
    problems.append(f"Python {platform.python_version()} (need 3.12)")
if platform.machine() != "arm64":
    problems.append(f"architecture {platform.machine()} (need native arm64, not Rosetta/x86)")
if problems:
    print("; ".join(problems)); sys.exit(1)
PY
}

if [[ -x "${VENV}/bin/python" ]]; then
  if msg=$(check_python "${VENV}/bin/python"); then
    echo "Existing ${VENV} is valid ($(${VENV}/bin/python -c 'import sys,platform;print(sys.version.split()[0], platform.machine())')); reusing it."
  else
    fail "existing ${VENV} is unusable: ${msg}. Remove it yourself (rm -rf ${VENV}) and rerun."
  fi
else
  PY="$(find_python)"
  if [[ -z "${PY}" ]]; then
    cat >&2 <<'MSG'
setup_env: no native arm64 Python 3.12 found. Install one (this script never modifies system Python):
  brew install python@3.12            # Homebrew in /opt/homebrew (arm64)
  # or
  uv python install 3.12              # standalone CPython build under ~/.local/share/uv
  # or the macOS universal2 installer from https://www.python.org/downloads/
Then rerun, optionally with PYTHON=/path/to/python3.12.
MSG
    exit 1
  fi
  msg=$(check_python "${PY}") || fail "${PY} is unusable: ${msg}"
  echo "Creating ${VENV} with ${PY}"
  "${PY}" -m venv "${VENV}"
fi

"${VENV}/bin/python" -m pip install --upgrade pip
if [[ "${LOCKED:-1}" == "1" && -f "${LOCK}" ]]; then
  echo "Installing the validated lock ${LOCK}"
  "${VENV}/bin/python" -m pip install -r "${LOCK}"
  "${VENV}/bin/python" -m pip install --no-deps -e '.[dev]'
else
  "${VENV}/bin/python" -m pip install -e '.[dev]'
fi
echo
echo "Done. Next:  source ${VENV}/bin/activate && bash scripts/run_mps.sh prenorm-check-env"
