#!/usr/bin/env bash
#SBATCH --job-name=t3-prepare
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
# CPU-only: no GPU requested.
"$PYTHON_BIN" -m forgery prepare --data-root "$DATA_ROOT" --split-dir "$SPLIT_DIR" --seed 42
"$PYTHON_BIN" -m forgery eda --data-root "$DATA_ROOT" --manifest "$SPLIT_DIR/train.csv" --output-dir "$OUTPUT_ROOT/eda" --examples 24
