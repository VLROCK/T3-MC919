#!/usr/bin/env bash
#SBATCH --job-name=t3-v2-analyze
#SBATCH --account=recod
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
V2_OUT="${V2_OUT:-$OUTPUT_ROOT/pipeline_v2}"
V2_CONFIG="${V2_CONFIG:-configs/pipeline_v2_db.yaml}"
calibration=(--data-root "$DATA_ROOT" --manifest "$SPLIT_DIR/val.csv" --config "$V2_CONFIG"
  --classical-cache "$V2_OUT/evidence/val/classical" --output-dir "$V2_OUT/calibration")
for model in cnn vit dino; do
  case "$model" in
    cnn) checkpoint="${CNN_CHECKPOINT:-$OUTPUT_ROOT/cnn/best.pt}";;
    vit) checkpoint="${VIT_CHECKPOINT:-$OUTPUT_ROOT/vit/best.pt}";;
    dino) checkpoint="${DINO_CHECKPOINT:-$OUTPUT_ROOT/pipeline_v1/dino/best.pt}";;
  esac
  calibration+=(--checkpoint "$model=$checkpoint" --neural-cache "$model=$V2_OUT/evidence/val/$model")
done
if [[ -f "$V2_OUT/calibration/selected.json" ]]; then
  "$PYTHON_BIN" -c 'import sys; from forgery.pipeline_v2_cli import verified_selection; verified_selection(sys.argv[1])' "$V2_OUT/calibration/selected.json"
else
  "$PYTHON_BIN" -m forgery.pipeline_v2_cli calibrate "${calibration[@]}"
fi
for name in supplemental negative_control; do
  root="$DATA_ROOT"
  if [[ "$name" == negative_control ]]; then root="$V2_OUT/controls/$name"; fi
  for model in classical cnn vit dino; do
    extra=()
    if [[ "$model" != classical ]]; then extra+=(--neural-cache "$V2_OUT/evidence/$name/$model"); fi
    "$PYTHON_BIN" -m forgery.pipeline_v2_cli evaluate --data-root "$root" --manifest "$V2_OUT/controls/$name/diagnostic.csv" \
      --selected "$V2_OUT/calibration/selected.json" --classical-cache "$V2_OUT/evidence/$name/classical" \
      --variant "$model" "${extra[@]}" --output-dir "$V2_OUT/diagnostics/$name/$model"
  done
done
"$PYTHON_BIN" scripts/summarize_v2_runtime.py --experiment "$V2_OUT"
predictions=()
for model in classical cnn vit dino; do predictions+=("v2_$model=$V2_OUT/calibration/$model/predictions.csv"); done
for model in sift cnn vit; do
  subdir=calibrated; if [[ "$model" == sift ]]; then subdir=val; fi
  path="$OUTPUT_ROOT/$model/$subdir/predictions.csv"
  if [[ -f "$path" ]]; then predictions+=("baseline_$model=$path"); fi
done
"$PYTHON_BIN" -m forgery.pipeline_cli analyze --data-root "$DATA_ROOT" --manifest "$SPLIT_DIR/val.csv" \
  --predictions "${predictions[@]}" --max-examples 8 --output-dir "$V2_OUT/analysis_val"
printf '%s\n' 'V2 validation and mandatory domain/negative diagnostics complete. No retraining, test evaluation or Kaggle submission performed.'
