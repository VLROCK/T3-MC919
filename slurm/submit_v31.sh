#!/usr/bin/env bash
# CPU-only: train-only engineering pilot -> serial matching shards -> analysis.
set -euo pipefail
export PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data/raw}"
export SPLIT_DIR="${SPLIT_DIR:-$PROJECT_ROOT/splits}"
export SOURCE_V3_OUT="${SOURCE_V3_OUT:-$PROJECT_ROOT/outputs/matching_v3}"
export V31_OUT="${V31_OUT:-$PROJECT_ROOT/outputs/matching_v31}"
export V31_CONFIG="${V31_CONFIG:-configs/matching_v31.yaml}"
export V31_REPORTS="${V31_REPORTS:-$PROJECT_ROOT/results/matching_v31}"
export V31_SHARDS="${V31_SHARDS:-7}"
[[ "$V31_SHARDS" =~ ^[1-9][0-9]*$ && "$V31_SHARDS" -le 32 ]] || { printf 'Use V31_SHARDS=1..32\n' >&2; exit 1; }
"$PYTHON_BIN" -m forgery.pipeline_v31 preflight --source-dir "$SOURCE_V3_OUT" --output-dir "$V31_OUT" \
  --data-root "$DATA_ROOT" --split-dir "$SPLIT_DIR" --config "$V31_CONFIG" --shards "$V31_SHARDS" --threads 2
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
export V31_STAGE=pilot
submit --job-name=t3-v31-pilot --time=01:00:00 slurm/v31_cpu.sbatch; pilot="$JOB"
export V31_STAGE=match
submit --dependency="afterok:$pilot" --kill-on-invalid-dep=yes --job-name=t3-v31-match \
  --array="0-$((V31_SHARDS-1))%1" slurm/v31_cpu.sbatch; matching="$JOB"
export V31_STAGE=analyze
submit --dependency="afterok:$matching" --kill-on-invalid-dep=yes --job-name=t3-v31-analyze slurm/v31_cpu.sbatch; analysis="$JOB"
trap - EXIT
printf 'pilot=%s matching_array=%s analyze=%s\n' "$pilot" "$matching" "$analysis"
printf '%s\n' 'CPU only, sequential jobs/array concurrency=1: at most 4 CPUs and 16 GiB. No GPU, retraining or test evaluation.'
printf 'Track: squeue -u "$USER"\nReports: %s\n' "$V31_REPORTS"
