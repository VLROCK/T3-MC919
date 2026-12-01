#!/usr/bin/env bash
# Export on the headnode; one short GPU job checks the exact portable package.
set -euo pipefail
export PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data/raw}"
export KAGGLE_V31_DIR="${KAGGLE_V31_DIR:-$PROJECT_ROOT/outputs/kaggle}"
export POLARS_FORCE_PKG=compat
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"$PYTHON_BIN" scripts/export_kaggle_v31.py --experiment "${V31_OUT:-outputs/matching_v31}" \
  --source-dir "${SOURCE_V3_OUT:-outputs/matching_v3}" --output "$KAGGLE_V31_DIR/hybrid_v31.zip"
"$PYTHON_BIN" scripts/kaggle_parity.py prepare --data-root "$DATA_ROOT" --val-csv "${SPLIT_DIR:-splits}/val.csv" \
  --reference "${V31_OUT:-outputs/matching_v31}/reports/val_selective_predictions.csv" \
  --output "$KAGGLE_V31_DIR/v31_parity_input" --samples 32
mkdir -p logs
job="$(sbatch --parsable --partition="${PARTITION:-a5000}" --account="${ACCOUNT:-recod}" \
  --chdir="$PROJECT_ROOT" --export=ALL slurm/v31_parity.sbatch)"
printf 'Parity job: %s\nTrack: squeue -j %s\nLog: logs/t3-v31-parity-%s.out\n' "${job%%;*}" "${job%%;*}" "${job%%;*}"
printf '%s\n' 'After COMPLETED, transfer hybrid_v31.zip and parity_v31_cluster.zip from outputs/kaggle/.'
