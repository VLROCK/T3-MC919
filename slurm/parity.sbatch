#!/usr/bin/env bash
#SBATCH --job-name=t3-parity
#SBATCH --account=recod
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
"$PYTHON_BIN" scripts/kaggle_parity.py run --package "${PARITY_PACKAGE:-outputs/kaggle/hybrid_v1.zip}" \
  --input "${PARITY_INPUT:-outputs/parity_v1}" --output "${PARITY_OUTPUT:-outputs/parity_cluster.csv}" --device cuda
