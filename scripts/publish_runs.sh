#!/usr/bin/env bash
# Version the given run directories (reports, CSVs, figures, manifests; never token_norms.npz) plus
# dtype/compatibility reports, commit, and push to the configured remote.
#   bash scripts/publish_runs.sh runs/<RUN_A> runs/<RUN_B> ...   [MESSAGE="..."]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
if [[ $# -eq 0 ]]; then echo "usage: bash scripts/publish_runs.sh runs/<RUN> ..." >&2; exit 2; fi
for d in "$@"; do
  d="${d%/}"
  [[ -d "$d" ]] || { echo "not a directory: $d" >&2; exit 1; }
  name="$(basename "$d")"
  case "$d" in
    runs/*) grep -qxF "!runs/${name}/" .gitignore || echo "!runs/${name}/" >> .gitignore ;;
  esac
  git add -- "$d"
done
git add .gitignore
[[ -d dtype_reports ]] && git add dtype_reports
[[ -d compat_reports ]] && git add compat_reports
[[ -f models.lock.json ]] && git add models.lock.json
if git diff --cached --quiet; then echo "Nothing new to commit."; exit 0; fi
MESSAGE="${MESSAGE:-Add measurement runs: $(for d in "$@"; do basename "${d%/}"; done | tr '\n' ' ')}"
git commit -q -m "${MESSAGE}"
git push
echo "Pushed: $(git log --oneline -1)"
