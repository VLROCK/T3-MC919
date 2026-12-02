#!/usr/bin/env bash
#SBATCH --job-name=t3-extras
#SBATCH --account=recod
#SBATCH --partition=a5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
export POLARS_FORCE_PKG=compat
# Collect complete reports even if the soft budget triggers; never hide the exit code.
collect() {
  status=$?
  if ! "$PYTHON_BIN" scripts/collect_extras.py --source "$EXTRAS_OUT" --output "$EXTRAS_REPORTS"; then
    if [[ "$status" -eq 0 ]]; then status=1; fi
  fi
  exit "$status"
}
trap collect EXIT
"$PYTHON_BIN" scripts/run_extras.py --mode "$EXTRAS_MODE" --package "$EXTRAS_PACKAGE" \
  --data-root "$DATA_ROOT" --manifest "$SPLIT_DIR/val.csv" --output-dir "$EXTRAS_OUT" \
  --samples "$EXTRAS_SAMPLES" --maps "$EXTRAS_MAPS" --cnn-checkpoint "$EXTRAS_CNN" \
  --device cuda --threads "$SLURM_CPUS_PER_TASK" --max-seconds "${EXTRAS_MAX_SECONDS:-4800}"
