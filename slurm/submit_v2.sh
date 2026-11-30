#!/usr/bin/env bash
# Existing checkpoints only. Sequential CPU -> one GPU -> CPU; no holdout run.
set -euo pipefail
export PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data/raw}"
export SPLIT_DIR="${SPLIT_DIR:-$PROJECT_ROOT/splits}"
export V2_OUT="${V2_OUT:-$PROJECT_ROOT/outputs/pipeline_v2}"
export V2_CONFIG="${V2_CONFIG:-configs/pipeline_v2_db.yaml}"
export CNN_CHECKPOINT="${CNN_CHECKPOINT:-$PROJECT_ROOT/outputs/cnn/best.pt}"
export VIT_CHECKPOINT="${VIT_CHECKPOINT:-$PROJECT_ROOT/outputs/vit/best.pt}"
export DINO_CHECKPOINT="${DINO_CHECKPOINT:-$PROJECT_ROOT/outputs/pipeline_v1/dino/best.pt}"
prefetch=()
if [[ "${SKIP_TEXT_PREFETCH:-0}" == 1 ]]; then prefetch+=(--check-only); fi
"$PYTHON_BIN" scripts/cache_text_detector.py --config "$V2_CONFIG" "${prefetch[@]}"
"$PYTHON_BIN" scripts/v2_preflight.py
mkdir -p logs
options=(--partition="${PARTITION:-l40s}" --account="${ACCOUNT:-recod}" --chdir="$PROJECT_ROOT" --export=ALL)
submitted=()
cleanup() {
  status=$?
  if [[ "$status" -ne 0 && "${#submitted[@]}" -gt 0 ]]; then scancel "${submitted[@]}" || true; fi
}
trap cleanup EXIT
cpu="$(sbatch --parsable "${options[@]}" --time="${V2_CPU_TIME:-04:00:00}" slurm/v2_classical.sbatch)"
cpu="${cpu%%;*}"; [[ "$cpu" =~ ^[0-9]+$ ]]; submitted+=("$cpu")
gpu="$(sbatch --parsable "${options[@]}" --dependency="afterok:$cpu" --kill-on-invalid-dep=yes slurm/v2_neural.sbatch)"
gpu="${gpu%%;*}"; [[ "$gpu" =~ ^[0-9]+$ ]]; submitted+=("$gpu")
analysis="$(sbatch --parsable "${options[@]}" --dependency="afterok:$gpu" --kill-on-invalid-dep=yes \
  --time="${V2_ANALYSIS_TIME:-04:00:00}" slurm/v2_analyze.sbatch)"
analysis="${analysis%%;*}"; [[ "$analysis" =~ ^[0-9]+$ ]]; submitted+=("$analysis")
trap - EXIT
printf 'classical=%s neural=%s analyze=%s\n' "$cpu" "$gpu" "$analysis"
printf 'Track: squeue -j %s,%s,%s\n' "$cpu" "$gpu" "$analysis"
printf '%s\n' 'Sequential jobs, 4 CPUs/16 GiB each; one GPU only in neural inference, no retraining or holdout evaluation.'
