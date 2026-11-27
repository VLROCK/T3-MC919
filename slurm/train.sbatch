#!/usr/bin/env bash
#SBATCH --job-name=t3-neural
#SBATCH --account=recod
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --array=0-1%1
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
methods=(cnn vit)
method="${methods[${SLURM_ARRAY_TASK_ID:-0}]}"
if [[ "$method" != cnn && "$method" != vit ]]; then exit 2; fi
# Fail promptly rather than spending a GPU allocation training on CPU.
"$PYTHON_BIN" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable: verify the installed PyTorch wheel and node driver"; assert torch.cuda.device_count()==1, "Expected exactly one allocated visible GPU"; print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)'
options=()
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then options+=(--resume "$RESUME_CHECKPOINT"); fi
"$PYTHON_BIN" -m forgery train --data-root "$DATA_ROOT" --train-csv "$SPLIT_DIR/train.csv" \
  --val-csv "$SPLIT_DIR/val.csv" --config "configs/$method.yaml" --output-dir "$OUTPUT_ROOT/$method" \
  --device cuda --batch-size "${BATCH_SIZE:-2}" --accumulation-steps "${ACCUMULATION_STEPS:-8}" \
  --workers "${DATALOADER_WORKERS:-2}" --epochs "${EPOCHS:-30}" "${options[@]}"
# The cached-probability grid search runs in a dependent CPU-only job, so this
# GPU allocation ends as soon as training and its validation cache finish.
