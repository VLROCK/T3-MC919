#!/usr/bin/env bash
# Full serial chain; concurrent use never exceeds one GPU / four CPUs / 32 GiB.
set -euo pipefail
export PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data/raw}"
export SPLIT_DIR="${SPLIT_DIR:-$PROJECT_ROOT/splits}"
export V4_PARENT_V3="${V4_PARENT_V3:-$PROJECT_ROOT/outputs/matching_v3}"
export V4_PARENT_V31="${V4_PARENT_V31:-$PROJECT_ROOT/outputs/matching_v31}"
export V4_OUT="${V4_OUT:-$PROJECT_ROOT/outputs/pipeline_v4}"
export V4_REPORTS="${V4_REPORTS:-$PROJECT_ROOT/results/pipeline_v4}"
export V4_CONFIG="${V4_CONFIG:-$PROJECT_ROOT/configs/pipeline_v4.yaml}"
export V4_ASSETS="${V4_ASSETS:-$PROJECT_ROOT/.cache/matching_v4}"
export V4_SHARDS="${V4_SHARDS:-8}"
export POLARS_FORCE_PKG=compat
[[ "$V4_SHARDS" =~ ^[1-9][0-9]*$ && "$V4_SHARDS" -le 32 ]] || { printf 'Use V4_SHARDS=1..32\n' >&2; exit 1; }
"$PYTHON_BIN" scripts/cache_v4_assets.py --directory "$V4_ASSETS" --check-only
"$PYTHON_BIN" -m forgery.pipeline_v4 preflight --data-root "$DATA_ROOT" --split-dir "$SPLIT_DIR" \
  --parent-v3 "$V4_PARENT_V3" --parent-v31 "$V4_PARENT_V31" --output-dir "$V4_OUT" --config "$V4_CONFIG" --assets "$V4_ASSETS"
mkdir -p logs
options=(--partition="${PARTITION:-a5000}" --account="${ACCOUNT:-recod}" --chdir="$PROJECT_ROOT" --export=ALL)
[[ -z "${EXCLUDE:-}" ]] || options+=(--exclude="$EXCLUDE")
submitted=()
cleanup() { status=$?; if [[ "$status" -ne 0 && "${#submitted[@]}" -gt 0 ]]; then scancel "${submitted[@]}" || true; fi; }
trap cleanup EXIT
submit() {
  local result
  result="$(sbatch --parsable "${options[@]}" "$@")"
  JOB="${result%%;*}"; [[ "$JOB" =~ ^[0-9]+$ ]]; submitted+=("$JOB")
}
export V4_STAGE=prepare
submit --job-name=t3-v4-prepare slurm/v4_cpu.sbatch; previous="$JOB"
for stage in train-panel train-lane train-visual train-blot; do
  export V4_STAGE="$stage"
  submit --dependency="afterok:$previous" --kill-on-invalid-dep=yes --job-name="t3-v4-$stage" slurm/v4_gpu.sbatch
  previous="$JOB"
done
export V4_STAGE=infer
submit --dependency="afterok:$previous" --kill-on-invalid-dep=yes --job-name=t3-v4-infer \
  --time=12:00:00 --array="0-$((V4_SHARDS-1))%1" slurm/v4_gpu.sbatch; previous="$JOB"
export V4_STAGE=analyze
submit --dependency="afterok:$previous" --kill-on-invalid-dep=yes --job-name=t3-v4-analyze slurm/v4_cpu.sbatch; previous="$JOB"
export V4_STAGE=robust-infer
submit --dependency="afterok:$previous" --kill-on-invalid-dep=yes --job-name=t3-v4-robust \
  --time=12:00:00 slurm/v4_gpu.sbatch; previous="$JOB"
export V4_STAGE=robust-analyze
submit --dependency="afterok:$previous" --kill-on-invalid-dep=yes --job-name=t3-v4-robust-score slurm/v4_cpu.sbatch
trap - EXIT
printf 'V4 jobs: %s\n' "${submitted[*]}"
printf 'Reports: %s\n' "$V4_REPORTS"
printf '%s\n' 'At most one GPU, 4 CPUs, 32 GiB; array concurrency=1. Reserved test and Kaggle submission are not run.'
printf '%s\n' 'Track: squeue -u "$USER". If a stage fails, inspect logs/t3-v4-*.out; do not submit duplicate concurrent chains.'
