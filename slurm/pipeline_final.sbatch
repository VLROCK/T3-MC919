#!/usr/bin/env bash
#SBATCH --job-name=t3-pipe-final
#SBATCH --account=recod
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
: "${PIPELINE_BUNDLE:?Set PIPELINE_BUNDLE to the reviewed frozen bundle; this consumes the holdout once.}"
: "${PIPELINE_FINAL_OUT:?Set a new PIPELINE_FINAL_OUT directory.}"
"$PYTHON_BIN" -m forgery.pipeline_cli final-test --data-root "$DATA_ROOT" \
  --bundle "$PIPELINE_BUNDLE" --output-dir "$PIPELINE_FINAL_OUT" --device cuda
