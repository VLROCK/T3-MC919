#!/usr/bin/env bash
#SBATCH --job-name=t3-v3-cpu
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
stage="${V3_STAGE:?V3_STAGE missing}"
options=()
if [[ "$stage" == match ]]; then options+=(--shards "${V3_SHARDS:-7}" --shard "${SLURM_ARRAY_TASK_ID:?}"); fi
"$PYTHON_BIN" -m forgery.pipeline_v3 "$stage" --data-root "$DATA_ROOT" --split-dir "$SPLIT_DIR" \
  --config "$V3_CONFIG" --output-dir "$V3_OUT" --threads "$SLURM_CPUS_PER_TASK" "${options[@]}"
if [[ "$stage" == analyze ]]; then
  "$PYTHON_BIN" scripts/collect_v3_results.py --source "$V3_OUT" --output "$V3_REPORTS"
fi
