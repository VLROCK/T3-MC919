#!/usr/bin/env bash
# Frozen, label-free inference for a folder of uniquely named images.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"
exec "${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}" -m forgery.pipeline_cli predict-images "$@"
