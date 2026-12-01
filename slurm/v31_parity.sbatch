#!/usr/bin/env bash
#SBATCH --job-name=t3-v31-parity
#SBATCH --account=recod
#SBATCH --partition=a5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
export POLARS_FORCE_PKG=compat
base="${KAGGLE_V31_DIR:-$PROJECT_ROOT/outputs/kaggle}"
"$PYTHON_BIN" scripts/check_kaggle_v31.py --package "$base/hybrid_v31.zip" \
  --input "$base/v31_parity_input" --output-dir "$base/v31_check" \
  --transfer "$base/parity_v31_cluster.zip" --device cuda
