#!/usr/bin/env bash
# Train-only detector data -> panel -> text -> layout -> serial CPU shards -> analysis.
set -euo pipefail
export PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data/raw}"
export SPLIT_DIR="${SPLIT_DIR:-$PROJECT_ROOT/splits}"
export V3_OUT="${V3_OUT:-$PROJECT_ROOT/outputs/matching_v3}"
export V3_CONFIG="${V3_CONFIG:-configs/matching_v3.yaml}"
export V3_REPORTS="${V3_REPORTS:-$PROJECT_ROOT/results/matching_v3}"
export V3_SHARDS="${V3_SHARDS:-7}"
export POLARS_FORCE_PKG=compat
[[ "$V3_SHARDS" =~ ^[1-9][0-9]*$ && "$V3_SHARDS" -le 32 ]] || { printf 'Use V3_SHARDS=1..32\n' >&2; exit 1; }
"$PYTHON_BIN" scripts/cache_v3_assets.py --check-only
"$PYTHON_BIN" scripts/v3_preflight.py
mkdir -p logs
options=(--partition="${PARTITION:-a5000}" --account="${ACCOUNT:-recod}" --chdir="$PROJECT_ROOT" --export=ALL)
submitted=()
cleanup() { status=$?; if [[ "$status" -ne 0 && "${#submitted[@]}" -gt 0 ]]; then scancel "${submitted[@]}" || true; fi; }
trap cleanup EXIT
submit() {
  local result
  result="$(sbatch --parsable "${options[@]}" "$@")"
  JOB="${result%%;*}"; [[ "$JOB" =~ ^[0-9]+$ ]]; submitted+=("$JOB")
}
export V3_STAGE=prepare
submit --job-name=t3-v3-prepare slurm/v3_cpu.sbatch; prep="$JOB"
export V3_STAGE=train-panel
submit --dependency="afterok:$prep" --kill-on-invalid-dep=yes --job-name=t3-v3-panel slurm/v3_gpu.sbatch; panel="$JOB"
export V3_STAGE=train-text
submit --dependency="afterok:$panel" --kill-on-invalid-dep=yes --job-name=t3-v3-text slurm/v3_gpu.sbatch; text="$JOB"
export V3_STAGE=layouts
submit --dependency="afterok:$text" --kill-on-invalid-dep=yes --job-name=t3-v3-layouts slurm/v3_gpu.sbatch; layouts="$JOB"
export V3_STAGE=match
submit --dependency="afterok:$layouts" --kill-on-invalid-dep=yes --job-name=t3-v3-match \
  --array="0-$((V3_SHARDS-1))%1" slurm/v3_cpu.sbatch; match="$JOB"
export V3_STAGE=analyze
submit --dependency="afterok:$match" --kill-on-invalid-dep=yes --job-name=t3-v3-analyze slurm/v3_cpu.sbatch; analysis="$JOB"
trap - EXIT
printf 'prepare=%s panel=%s text=%s layouts=%s matching_array=%s analyze=%s\n' "$prep" "$panel" "$text" "$layouts" "$match" "$analysis"
printf '%s\n' 'Serial chain: at most one GPU, 4 CPUs, 16 GiB. CPU array concurrency=1. No local test or Kaggle submission.'
printf 'Track: squeue -u "$USER"\nReports: %s\n' "$V3_REPORTS"
