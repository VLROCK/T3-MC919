#!/usr/bin/env bash
#SBATCH --job-name=t3-v2-classical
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
"$PYTHON_BIN" -m forgery.pipeline_v2_cli prepare --data-root "$DATA_ROOT" --split-dir "$SPLIT_DIR" --output-dir "$V2_OUT/controls"
"$PYTHON_BIN" -m forgery.pipeline_v2_cli cache --data-root "$DATA_ROOT" --manifest "$SPLIT_DIR/val.csv" \
  --config "$V2_CONFIG" --branch classical --output-dir "$V2_OUT/evidence/val/classical"
for name in supplemental negative_control; do
  root="$DATA_ROOT"
  if [[ "$name" == negative_control ]]; then root="$V2_OUT/controls/$name"; fi
  "$PYTHON_BIN" -m forgery.pipeline_v2_cli cache --data-root "$root" --manifest "$V2_OUT/controls/$name/diagnostic.csv" \
    --config "$V2_CONFIG" --branch classical --allow-diagnostic --output-dir "$V2_OUT/evidence/$name/classical"
done
