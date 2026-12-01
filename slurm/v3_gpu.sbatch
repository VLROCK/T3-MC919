#!/usr/bin/env bash
#SBATCH --job-name=t3-v3-gpu
#SBATCH --account=recod
#SBATCH --partition=a5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
nvidia-smi --query-gpu=name --format=csv,noheader
"$PYTHON_BIN" -m forgery.pipeline_v3 "${V3_STAGE:?}" --data-root "$DATA_ROOT" --split-dir "$SPLIT_DIR" \
  --config "$V3_CONFIG" --output-dir "$V3_OUT" --threads "$SLURM_CPUS_PER_TASK" --device 0
