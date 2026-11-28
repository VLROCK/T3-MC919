#!/usr/bin/env bash
# Install the runtime in shared storage; system Python is used only to bootstrap uv.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
BOOTSTRAP_PYTHON_BIN="${BOOTSTRAP_PYTHON_BIN:-/usr/bin/python3.13}"
export UV_PYTHON_INSTALL_DIR="$PROJECT_ROOT/.python"
export UV_PYTHON_BIN_DIR="$PROJECT_ROOT/.bootstrap/bin"
export UV_CACHE_DIR="$PROJECT_ROOT/.cache/uv"
UV_BIN="$PROJECT_ROOT/.bootstrap/uv/bin/uv"
if [[ ! -x "$UV_BIN" ]]; then
  "$BOOTSTRAP_PYTHON_BIN" -m venv "$PROJECT_ROOT/.bootstrap/uv"
  "$PROJECT_ROOT/.bootstrap/uv/bin/python" -m pip install 'uv>=0.9,<1'
fi
"$UV_BIN" python install --no-bin 3.13
"$UV_BIN" python find --managed-python 3.13 > "$PROJECT_ROOT/.python/interpreter-path"
printf '%s\n' 'Shared Python installed; interpreter recorded in .python/interpreter-path.'
