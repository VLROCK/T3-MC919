#!/usr/bin/env bash
#SBATCH --job-name=t3-pipe-analyze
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
PIPELINE_OUT="${PIPELINE_OUT:-$OUTPUT_ROOT/pipeline_v1}"
HYBRID_CONFIG="${HYBRID_CONFIG:-configs/hybrid.yaml}"
checkpoint="$PIPELINE_OUT/dino/best.pt"
"$PYTHON_BIN" -m forgery.pipeline_cli cache --data-root "$DATA_ROOT" --manifest "$SPLIT_DIR/val.csv" \
  --config "$HYBRID_CONFIG" --branch neural --checkpoint "$checkpoint" \
  --from-neural-cache "$PIPELINE_OUT/dino/validation_probabilities" --output-dir "$PIPELINE_OUT/evidence_val/neural"
"$PYTHON_BIN" -m forgery.pipeline_cli calibrate --data-root "$DATA_ROOT" --manifest "$SPLIT_DIR/val.csv" \
  --config "$HYBRID_CONFIG" --classical-cache "$PIPELINE_OUT/evidence_val/classical" \
  --neural-cache "$PIPELINE_OUT/evidence_val/neural" --checkpoint "$checkpoint" --output-dir "$PIPELINE_OUT/calibration"
predictions=()
for method in classical neural hybrid_no_graph hybrid; do
  predictions+=("$method=$PIPELINE_OUT/calibration/$method/predictions.csv")
done
for method in sift cnn vit; do
  subdir=calibrated
  if [[ "$method" == sift ]]; then subdir=val; fi
  path="$OUTPUT_ROOT/$method/$subdir/predictions.csv"
  if [[ -f "$path" ]]; then predictions+=("baseline_$method=$path"); fi
done
"$PYTHON_BIN" -m forgery.pipeline_cli analyze --data-root "$DATA_ROOT" --manifest "$SPLIT_DIR/val.csv" \
  --predictions "${predictions[@]}" --output-dir "$PIPELINE_OUT/analysis_val"
diagnostic="$PIPELINE_OUT/domain_protocol/diagnostic.csv"
if [[ -s "$diagnostic" ]] && [[ "$(wc -l < "$diagnostic")" -gt 1 ]]; then
  "$PYTHON_BIN" -m forgery.pipeline_cli evaluate-cache --data-root "$DATA_ROOT" --manifest "$diagnostic" \
    --calibrated "$PIPELINE_OUT/calibration/calibrated.json" --checkpoint "$checkpoint" \
    --classical-cache "$PIPELINE_OUT/evidence_domain/classical" --neural-cache "$PIPELINE_OUT/evidence_domain/neural" \
    --allow-diagnostic --output-dir "$PIPELINE_OUT/domain_evaluation"
  "$PYTHON_BIN" -m forgery.pipeline_cli analyze --data-root "$DATA_ROOT" --manifest "$diagnostic" \
    --predictions "selected=$PIPELINE_OUT/domain_evaluation/predictions.csv" --allow-diagnostic \
    --output-dir "$PIPELINE_OUT/analysis_domain"
fi
printf '%s\n' 'Validation ablations and separate domain diagnostics complete. Reserved test was not evaluated.'
