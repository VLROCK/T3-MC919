#!/usr/bin/env bash
#SBATCH --job-name=t3-pipe-final-cpu
#SBATCH --account=recod
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
: "${PIPELINE_BUNDLE:?Set the reviewed frozen pipeline bundle.}"
: "${PIPELINE_FINAL_OUT:?Set a new final output directory.}"
"$PYTHON_BIN" -m forgery.pipeline_cli final-test --data-root "$DATA_ROOT" \
  --bundle "$PIPELINE_BUNDLE" --output-dir "$PIPELINE_FINAL_OUT" --device cpu
