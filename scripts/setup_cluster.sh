#!/usr/bin/env bash
# Environment setup/download only. Never starts model training on a login node.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  bash "$PROJECT_ROOT/scripts/bootstrap_shared_python.sh"
  read -r PYTHON_BIN < "$PROJECT_ROOT/.python/interpreter-path"
fi
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
TORCH_VERSION="${TORCH_VERSION:-2.11.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.26.0}"
"$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3,10), "Python >=3.10 is required; load an appropriate cluster module first."'
if [[ -d .venv ]]; then
  existing_base="$(.venv/bin/python -c 'import sys; print(sys.base_prefix)' 2>/dev/null || true)"
  requested_base="$("$PYTHON_BIN" -c 'import sys; print(sys.base_prefix)')"
  if [[ "$existing_base" != "$requested_base" ]]; then
    printf '%s\n' 'Existing .venv uses another or unavailable Python. Preserve it by renaming the directory before rerunning setup.' >&2
    exit 1
  fi
fi
if [[ ! -x .venv/bin/python ]]; then
  "$PYTHON_BIN" -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip
# Cluster inspected: L40S, NVIDIA driver 570.181; managed Python3.13 in shared storage.
# Pin an official torch/torchvision pair with CPython3.13 CUDA12.8 wheels.
.venv/bin/python -m pip install "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url "$TORCH_INDEX_URL"
.venv/bin/python -m pip install -e '.[neural,download,dev]'
.venv/bin/python -m pip freeze > environment-cluster.lock.txt
.venv/bin/python -m forgery --help
printf '%s\n' 'Environment ready. Cache public model weights with: .venv/bin/python scripts/cache_weights.py'
