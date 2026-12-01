#!/usr/bin/env bash
# Existing project environment; preserve CUDA/PyTorch, NumPy and headless OpenCV.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python}"
[[ -x "$PYTHON_BIN" ]] || { printf '%s\n' 'Run scripts/setup_cluster.sh first.' >&2; exit 1; }
"$PYTHON_BIN" -m pip install --no-deps 'ultralytics==8.3.231' 'ultralytics-thop==2.0.18'
"$PYTHON_BIN" -m pip install 'polars>=0.20,<2' 'psutil>=5.8,<8'
"$PYTHON_BIN" scripts/cache_v3_assets.py
"$PYTHON_BIN" scripts/v3_preflight.py
