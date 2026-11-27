#!/usr/bin/env bash
# Environment setup/download only. Never starts model training on a login node.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3.13}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
TORCH_VERSION="${TORCH_VERSION:-2.11.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.26.0}"
"$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3,10), "Python >=3.10 is required; load an appropriate cluster module first."'
if [[ ! -x .venv/bin/python ]]; then
  "$PYTHON_BIN" -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip
# Cluster inspected: L40S, NVIDIA driver 570.181, Python3.13 available.
# Pin an official torch/torchvision pair with CPython3.13 CUDA12.8 wheels.
.venv/bin/python -m pip install "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url "$TORCH_INDEX_URL"
.venv/bin/python -m pip install -e '.[neural,download,dev]'
.venv/bin/python -m pip freeze > environment-cluster.lock.txt
.venv/bin/python -m forgery --help
printf '%s\n' 'Environment ready. Cache public model weights with: .venv/bin/python scripts/cache_weights.py'
