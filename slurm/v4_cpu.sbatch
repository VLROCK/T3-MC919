#!/usr/bin/env bash
#SBATCH --job-name=t3-v4-cpu
#SBATCH --account=recod
#SBATCH --partition=a5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
export POLARS_FORCE_PKG=compat
collect() {
  status=$?
  "$PYTHON_BIN" scripts/collect_v4_results.py --source "$V4_OUT" --output "$V4_REPORTS" || { [[ "$status" -ne 0 ]] || status=1; }
  exit "$status"
}
trap collect EXIT
extra=()
[[ -z "${V4_ANNOTATIONS:-}" ]] || extra+=(--annotations "$V4_ANNOTATIONS")
"$PYTHON_BIN" -m forgery.pipeline_v4 "$V4_STAGE" --data-root "$DATA_ROOT" --split-dir "$SPLIT_DIR" \
  --parent-v3 "$V4_PARENT_V3" --parent-v31 "$V4_PARENT_V31" --output-dir "$V4_OUT" \
  --config "$V4_CONFIG" --assets "$V4_ASSETS" --threads "$SLURM_CPUS_PER_TASK" --device cpu \
  --shards "$V4_SHARDS" "${extra[@]}"
