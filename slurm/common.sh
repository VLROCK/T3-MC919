#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data/raw}"
SPLIT_DIR="${SPLIT_DIR:-$PROJECT_ROOT/splits}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs}"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
if [[ ! -x "$PYTHON_BIN" ]]; then
  printf 'Python is unavailable on node %s: %s\nProject: %s\n' "$(hostname)" "$PYTHON_BIN" "$PROJECT_ROOT" >&2
  ls -l "$PROJECT_ROOT/.venv/bin/python"* >&2 || true
  printf '%s\n' 'Check the venv target interpreter; headnode system Python may not exist on compute nodes. Use the shared Python setup.' >&2
  exit 1
fi
"$PYTHON_BIN" --version
if [[ ! -d "$DATA_ROOT/train_images" || ! -d "$DATA_ROOT/train_masks" ]]; then
  printf 'Training data not found in %s. Run scripts/download_data.py or set DATA_ROOT.\n' "$DATA_ROOT" >&2
  exit 1
fi
mkdir -p "$OUTPUT_ROOT"
