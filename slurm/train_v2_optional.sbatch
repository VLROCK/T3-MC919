#!/usr/bin/env bash
# Optional ONE supervised retraining run. Never submitted by submit_v2.sh.
#SBATCH --job-name=t3-v2-retrain
#SBATCH --account=recod
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
: "${TRAIN_CONFIG:?Set TRAIN_CONFIG to a *_v2_training.yaml}"
: "${TRAIN_OUT:?Set a new TRAIN_OUT directory, preserving the old checkpoints}"
"$PYTHON_BIN" -c 'import sys; from forgery.cli import read_config; c=read_config(sys.argv[1]); assert c.get("augmentation",{}).get("version")==2' "$TRAIN_CONFIG"
"$PYTHON_BIN" scripts/cache_weights.py --configs "$TRAIN_CONFIG" --check-only
extra=()
if [[ -n "${TRAIN_RESUME:-}" ]]; then extra+=(--resume "$TRAIN_RESUME"); fi
"$PYTHON_BIN" -m forgery train --data-root "$DATA_ROOT" --train-csv "$SPLIT_DIR/train.csv" \
  --val-csv "$SPLIT_DIR/val.csv" --config "$TRAIN_CONFIG" --output-dir "$TRAIN_OUT" \
  --workers 2 --device cuda "${extra[@]}"
