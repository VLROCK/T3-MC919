#!/usr/bin/env bash
#SBATCH --job-name=t3-pipe-dino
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
PIPELINE_OUT="${PIPELINE_OUT:-$OUTPUT_ROOT/pipeline_v1}"
DINO_CONFIG="${DINO_CONFIG:-configs/dino.yaml}"
HYBRID_CONFIG="${HYBRID_CONFIG:-configs/hybrid.yaml}"
"$PYTHON_BIN" -c 'import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count()==1; print(torch.cuda.get_device_name(0))'
"$PYTHON_BIN" scripts/cache_weights.py --configs "$DINO_CONFIG" --check-only
"$PYTHON_BIN" -m forgery.pipeline_cli probe --config "$DINO_CONFIG" --device cuda --output "$PIPELINE_OUT/memory_probe.json"
options=()
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then options+=(--resume "$RESUME_CHECKPOINT"); fi
"$PYTHON_BIN" -m forgery train --data-root "$DATA_ROOT" --train-csv "$SPLIT_DIR/train.csv" \
  --val-csv "$SPLIT_DIR/val.csv" --config "$DINO_CONFIG" --device cuda \
  --workers "${DATALOADER_WORKERS:-2}" --output-dir "$PIPELINE_OUT/dino" "${options[@]}"
"$PYTHON_BIN" -m forgery.pipeline_cli profile --data-root "$DATA_ROOT" --manifest "$SPLIT_DIR/val.csv" \
  --config "$HYBRID_CONFIG" --checkpoint "$PIPELINE_OUT/dino/best.pt" --device cuda --samples 8 \
  --output "$PIPELINE_OUT/prototype_profile.json"
diagnostic="$PIPELINE_OUT/domain_protocol/diagnostic.csv"
if [[ -s "$diagnostic" ]] && [[ "$(wc -l < "$diagnostic")" -gt 1 ]]; then
  "$PYTHON_BIN" -m forgery.pipeline_cli cache --data-root "$DATA_ROOT" --manifest "$diagnostic" \
    --config "$HYBRID_CONFIG" --branch neural --checkpoint "$PIPELINE_OUT/dino/best.pt" --device cuda \
    --allow-diagnostic --output-dir "$PIPELINE_OUT/evidence_domain/neural"
fi
