#!/usr/bin/env bash
#SBATCH --job-name=t3-probe
#SBATCH --account=recod
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:02:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
"${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/.venv/bin/python" --version
