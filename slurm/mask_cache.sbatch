#!/usr/bin/env bash
#SBATCH --job-name=t3-mask-cache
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
if [[ "${MASK_STAGE:-initial}" == initial ]]; then
  if [[ "${RUN_PARITY:-0}" == 1 ]]; then
    if [[ ! -d "$PARITY_INPUT" ]]; then
      "$PYTHON_BIN" scripts/kaggle_parity.py prepare --data-root "$DATA_ROOT" --output "$PARITY_INPUT"
    fi
    if [[ ! -f "$PARITY_OUTPUT" ]]; then
      "$PYTHON_BIN" scripts/kaggle_parity.py run --package "$PARITY_PACKAGE" --input "$PARITY_INPUT" --output "$PARITY_OUTPUT" --device cuda
    else
      "$PYTHON_BIN" scripts/kaggle_parity.py compare --input "$PARITY_INPUT" --actual "$PARITY_OUTPUT" --report "${PARITY_OUTPUT%.csv}.parity.json"
    fi
    if [[ ! -f "$PROJECT_ROOT/outputs/parity_v1_cluster.zip" ]]; then
      "$PYTHON_BIN" scripts/kaggle_parity.py bundle-cluster --input "$PARITY_INPUT" --actual "$PARITY_OUTPUT"
    fi
  fi
  "$PYTHON_BIN" -m forgery.mask_study cache --data-root "$DATA_ROOT" --split-dir "$SPLIT_DIR" \
    --v2 "$V2_OUT" --config "$V2_CONFIG" --output "$MASK_OUT" --device cuda
  if [[ -f "$LEJEPA_CHECKPOINT" && ! -f "$MASK_OUT/panel_retrieval/summary.json" ]]; then
    "$PYTHON_BIN" scripts/probe_panel_retrieval.py --data-root "$DATA_ROOT" --split-dir "$SPLIT_DIR" \
      --config "$V2_CONFIG" --adapted "$LEJEPA_CHECKPOINT" --output "$MASK_OUT/panel_retrieval" --device cuda
  fi
else
  "$PYTHON_BIN" -m forgery.mask_study cache --data-root "$DATA_ROOT" --split-dir "$SPLIT_DIR" \
    --v2 "$V2_OUT" --config "$V2_CONFIG" --output "$MASK_OUT" --models cnn_panel_aug \
    --checkpoint "cnn_panel_aug=$TRAIN_OUT/best.pt" --device cuda
fi
