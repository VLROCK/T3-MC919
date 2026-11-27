#!/usr/bin/env bash
#SBATCH --job-name=t3-calibrate
#SBATCH --account=recod
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
# Only cached validation probabilities are used. Do not reserve a GPU for this
# CPU-only grid search; CNN and ViT calibration run sequentially in one job.
for method in cnn vit; do
  "$PYTHON_BIN" -m forgery calibrate --data-root "$DATA_ROOT" --manifest "$SPLIT_DIR/val.csv" \
    --cache-dir "$OUTPUT_ROOT/$method/validation_probabilities" --output-dir "$OUTPUT_ROOT/$method/calibrated"
done
