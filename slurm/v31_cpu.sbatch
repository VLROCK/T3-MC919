#!/usr/bin/env bash
#SBATCH --job-name=t3-v31-cpu
#SBATCH --account=recod
#SBATCH --partition=a5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
stage="${V31_STAGE:?V31_STAGE missing}"
options=()
if [[ "$stage" == match ]]; then options+=(--shard "${SLURM_ARRAY_TASK_ID:?}"); fi
"$PYTHON_BIN" -m forgery.pipeline_v31 "$stage" --source-dir "$SOURCE_V3_OUT" --output-dir "$V31_OUT" \
  --data-root "$DATA_ROOT" --split-dir "$SPLIT_DIR" --config "$V31_CONFIG" \
  --shards "$V31_SHARDS" --threads "$SLURM_CPUS_PER_TASK" "${options[@]}"
if [[ "$stage" == analyze ]]; then
  "$PYTHON_BIN" scripts/collect_v31_results.py --source "$V31_OUT" --output "$V31_REPORTS"
fi
