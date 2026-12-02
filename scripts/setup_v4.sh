#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python}"
export POLARS_FORCE_PKG=compat
[[ -x "$PYTHON_BIN" ]] || { printf '%s\n' 'Use the existing shared Python environment first.' >&2; exit 1; }
# Preserve the evaluated PyTorch/CUDA and headless OpenCV installation.
bash scripts/setup_matching_v3.sh
"$PYTHON_BIN" -m pip install --no-deps \
  'lightglue @ git+https://github.com/cvg/LightGlue.git@5a650c444718caffc2669dc0094cde908f42dd73' \
  'kornia==0.8.2' 'kornia-rs==0.1.9'
"$PYTHON_BIN" scripts/cache_v4_assets.py
"$PYTHON_BIN" -c 'import torch, torchvision, lightglue, kornia; print("V4 imports OK", torch.__version__, torchvision.__version__)'
printf '%s\n' 'V4 assets cached. Training/inference run offline on allocated nodes.'
