#!/usr/bin/env bash
# One bounded GPU job, offline inference only; no training or test evaluation.
set -euo pipefail
export PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data/raw}"
export SPLIT_DIR="${SPLIT_DIR:-$PROJECT_ROOT/splits}"
export EXTRAS_MODE="${MODE:-all}"
export EXTRAS_SAMPLES="${SAMPLES:-64}"
export EXTRAS_MAPS="${MAPS:-8}"
export EXTRAS_CNN="${CNN_CHECKPOINT:-auto}"
export EXTRAS_OUT="${EXTRAS_OUT:-$PROJECT_ROOT/outputs/extras_v1}"
export EXTRAS_REPORTS="${EXTRAS_REPORTS:-$PROJECT_ROOT/results/extras_v1}"
export EXTRAS_PACKAGE="${EXTRAS_PACKAGE:-$PROJECT_ROOT/outputs/kaggle/hybrid_v31.zip}"
export POLARS_FORCE_PKG=compat
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
if [[ "$EXTRAS_MODE" == maps ]]; then
  wall=00:20:00
  export EXTRAS_MAX_SECONDS=900
else
  wall=01:30:00
  export EXTRAS_MAX_SECONDS=4800
fi
"$PYTHON_BIN" scripts/run_extras.py --preflight-only --mode "$EXTRAS_MODE" --package "$EXTRAS_PACKAGE" \
  --data-root "$DATA_ROOT" --manifest "$SPLIT_DIR/val.csv" --samples "$EXTRAS_SAMPLES" \
  --maps "$EXTRAS_MAPS" --cnn-checkpoint "$EXTRAS_CNN" --output-dir "$EXTRAS_OUT" --threads 2
mkdir -p logs
job="$(sbatch --parsable --partition="${PARTITION:-a5000}" --account="${ACCOUNT:-recod}" \
  --chdir="$PROJECT_ROOT" --export=ALL --time="$wall" slurm/extras.sbatch)"
printf 'Extras job: %s\nLog: logs/t3-extras-%s.out\n' "${job%%;*}" "${job%%;*}"
printf 'At most one GPU, 4 CPUs, 16 GiB; wall limit %s. No retraining or reserved-test evaluation.\n' "$wall"
printf 'Reports after completion: %s\n' "$EXTRAS_REPORTS"
