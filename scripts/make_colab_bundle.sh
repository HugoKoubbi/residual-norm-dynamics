#!/usr/bin/env bash
# Package the code, configs and the hashed corpus for Google Colab: dist/prenorm_probe_colab.zip.
# Upload that zip to Colab (or to Google Drive) and open notebooks/prenorm_colab.ipynb.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p dist
OUT="dist/prenorm_probe_colab.zip"
rm -f "${OUT}"
zip -qr "${OUT}" pyproject.toml README.md requirements-macos-arm64.lock src configs data docs scripts tests \
  -x '*/__pycache__/*' '*.egg-info/*' '*.DS_Store'
echo "Wrote ${OUT} ($(du -h "${OUT}" | cut -f1)). Corpus sha256: $(shasum -a 256 data/wikitext2_test_64.jsonl | cut -d' ' -f1)"
