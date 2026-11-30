#!/usr/bin/env bash
#SBATCH --job-name=t3-mask-analyze
#SBATCH --account=recod
#SBATCH --partition=a5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
extra=()
if [[ "${MASK_STAGE:-initial}" == retrained ]]; then
  extra+=(--models cnn_panel_aug --checkpoint "cnn_panel_aug=$TRAIN_OUT/best.pt")
fi
"$PYTHON_BIN" -m forgery.mask_study analyze --data-root "$DATA_ROOT" --split-dir "$SPLIT_DIR" \
  --v2 "$V2_OUT" --config "$V2_CONFIG" --output "$MASK_OUT" "${extra[@]}"
"$PYTHON_BIN" scripts/collect_mask_study.py --study "$MASK_OUT" --training "$TRAIN_OUT" --output "$MASK_REPORTS"
