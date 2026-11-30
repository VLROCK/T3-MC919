#!/usr/bin/env bash
#SBATCH --job-name=t3-v2-neural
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
V2_OUT="${V2_OUT:-$OUTPUT_ROOT/pipeline_v2}"
V2_CONFIG="${V2_CONFIG:-configs/pipeline_v2_db.yaml}"
"$PYTHON_BIN" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1; print(torch.cuda.get_device_name(0))'
for model in cnn vit dino; do
  case "$model" in
    cnn) checkpoint="${CNN_CHECKPOINT:-$OUTPUT_ROOT/cnn/best.pt}";;
    vit) checkpoint="${VIT_CHECKPOINT:-$OUTPUT_ROOT/vit/best.pt}";;
    dino) checkpoint="${DINO_CHECKPOINT:-$OUTPUT_ROOT/pipeline_v1/dino/best.pt}";;
  esac
  "$PYTHON_BIN" -m forgery.pipeline_v2_cli cache --data-root "$DATA_ROOT" --manifest "$SPLIT_DIR/val.csv" \
    --config "$V2_CONFIG" --branch neural --checkpoint "$checkpoint" --device cuda --output-dir "$V2_OUT/evidence/val/$model" \
    --classical-context-cache "$V2_OUT/evidence/val/classical"
  for name in supplemental negative_control; do
    root="$DATA_ROOT"
    if [[ "$name" == negative_control ]]; then root="$V2_OUT/controls/$name"; fi
    "$PYTHON_BIN" -m forgery.pipeline_v2_cli cache --data-root "$root" --manifest "$V2_OUT/controls/$name/diagnostic.csv" \
      --config "$V2_CONFIG" --branch neural --checkpoint "$checkpoint" --device cuda --allow-diagnostic \
      --output-dir "$V2_OUT/evidence/$name/$model" --classical-context-cache "$V2_OUT/evidence/$name/classical"
  done
done
