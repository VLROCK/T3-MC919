#!/usr/bin/env bash
# Optional experiment. Prefetch generic weights on the headnode before sbatch.
#SBATCH --job-name=t3-lejepa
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
LEJEPA_CONFIG="${LEJEPA_CONFIG:-configs/lejepa.yaml}"
LEJEPA_INITIAL="${LEJEPA_INITIAL:-.cache/lejepa/resnet18_imagenet.pt}"
LEJEPA_OUT="${LEJEPA_OUT:-$OUTPUT_ROOT/lejepa_v1}"
"$PYTHON_BIN" scripts/cache_lejepa_weights.py --config "$LEJEPA_CONFIG" --output "$LEJEPA_INITIAL" --check-only
options=()
if [[ -n "${LEJEPA_RESUME:-}" ]]; then options+=(--resume "$LEJEPA_RESUME"); fi
"$PYTHON_BIN" -m forgery.ssl_lejepa --config "$LEJEPA_CONFIG" --data-root "$DATA_ROOT" \
  --train-csv "$SPLIT_DIR/train.csv" --split-dir "$SPLIT_DIR" --initial-weights "$LEJEPA_INITIAL" \
  --output-dir "$LEJEPA_OUT" --device cuda "${options[@]}"
