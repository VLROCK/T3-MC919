#!/usr/bin/env bash
#SBATCH --job-name=t3-pipe-prepare
#SBATCH --account=recod
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
PIPELINE_OUT="${PIPELINE_OUT:-$OUTPUT_ROOT/pipeline_v1}"
HYBRID_CONFIG="${HYBRID_CONFIG:-configs/hybrid.yaml}"
"$PYTHON_BIN" -m forgery.pipeline_cli prepare --data-root "$DATA_ROOT" --split-dir "$SPLIT_DIR" \
  --output-dir "$PIPELINE_OUT/domain_protocol"
"$PYTHON_BIN" -m forgery.pipeline_cli cache --data-root "$DATA_ROOT" --manifest "$SPLIT_DIR/val.csv" \
  --config "$HYBRID_CONFIG" --branch classical --device cpu --output-dir "$PIPELINE_OUT/evidence_val/classical"
diagnostic="$PIPELINE_OUT/domain_protocol/diagnostic.csv"
if [[ -s "$diagnostic" ]] && [[ "$(wc -l < "$diagnostic")" -gt 1 ]]; then
  "$PYTHON_BIN" -m forgery.pipeline_cli cache --data-root "$DATA_ROOT" --manifest "$diagnostic" \
    --config "$HYBRID_CONFIG" --branch classical --device cpu --allow-diagnostic \
    --output-dir "$PIPELINE_OUT/evidence_domain/classical"
fi
