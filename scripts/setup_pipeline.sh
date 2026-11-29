#!/usr/bin/env bash
# Reuses the working shared environment; never trains on the login node.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  printf '%s\n' 'First run bash scripts/setup_cluster.sh with the shared Python runtime.' >&2
  exit 1
fi
"$PYTHON_BIN" -m pip install -e '.[neural,dev]'
if [[ "${INSTALL_LIGHTGLUE:-0}" == 1 ]]; then
  "$PYTHON_BIN" -m pip install -e '.[matching]'
fi
"$PYTHON_BIN" -m pip freeze > environment-cluster.lock.txt
"$PYTHON_BIN" -m forgery.pipeline_cli --help
printf '%s\n' 'Pipeline environment ready. No data or training jobs were started.'
