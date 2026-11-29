#!/usr/bin/env bash
# Sequential CPU -> one GPU -> CPU. Never evaluates the final holdout.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_ROOT
cd "$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
export PYTHON_BIN
export DINO_CONFIG="${DINO_CONFIG:-configs/dino.yaml}"
export HYBRID_CONFIG="${HYBRID_CONFIG:-configs/hybrid.yaml}"
export PIPELINE_OUT="${PIPELINE_OUT:-$PROJECT_ROOT/outputs/pipeline_v1}"
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data/raw}"
export SPLIT_DIR="${SPLIT_DIR:-$PROJECT_ROOT/splits}"
mkdir -p logs
preflight=(--data-root "$DATA_ROOT" --split-dir "$SPLIT_DIR" --dino-config "$DINO_CONFIG"
  --hybrid-config "$HYBRID_CONFIG" --output-dir "$PIPELINE_OUT")
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then preflight+=(--resume "$RESUME_CHECKPOINT"); fi
"$PYTHON_BIN" scripts/pipeline_preflight.py "${preflight[@]}"
# Downloads/builds generic pretrained models on CPU, before requesting a GPU.
if [[ "${SKIP_PREFETCH:-0}" == 1 ]]; then
  "$PYTHON_BIN" scripts/cache_weights.py --configs "$DINO_CONFIG" --check-only
  "$PYTHON_BIN" scripts/cache_matching_weights.py --config "$HYBRID_CONFIG" --check-only
else
  "$PYTHON_BIN" scripts/cache_weights.py --configs "$DINO_CONFIG"
  "$PYTHON_BIN" scripts/cache_matching_weights.py --config "$HYBRID_CONFIG"
fi
if [[ -f "$PIPELINE_OUT/calibration/calibrated.json" ]]; then
  printf '%s\n' 'This experiment is already calibrated. Preserve it and set a new PIPELINE_OUT.' >&2
  exit 1
fi
options=(--partition="${PARTITION:-l40s}" --account="${ACCOUNT:-recod}" --chdir="$PROJECT_ROOT" --export=ALL)
submitted=()
cleanup_failed_submission() {
  code=$?
  if [[ "$code" -ne 0 && "${#submitted[@]}" -gt 0 ]]; then
    printf 'Submission interrupted; cancelling only newly submitted jobs: %s\n' "${submitted[*]}" >&2
    scancel "${submitted[@]}" || true
  fi
}
trap cleanup_failed_submission EXIT
prepare="$(sbatch --parsable "${options[@]}" slurm/pipeline_prepare.sbatch)"
prepare="${prepare%%;*}"
[[ "$prepare" =~ ^[0-9]+$ ]]
submitted+=("$prepare")
train="$(sbatch --parsable "${options[@]}" --dependency="afterok:$prepare" --kill-on-invalid-dep=yes \
  --time="${PIPELINE_TRAIN_TIME:-06:00:00}" slurm/pipeline_train.sbatch)"
train="${train%%;*}"
[[ "$train" =~ ^[0-9]+$ ]]
submitted+=("$train")
analysis="$(sbatch --parsable "${options[@]}" --dependency="afterok:$train" --kill-on-invalid-dep=yes slurm/pipeline_analyze.sbatch)"
analysis="${analysis%%;*}"
[[ "$analysis" =~ ^[0-9]+$ ]]
submitted+=("$analysis")
trap - EXIT
printf 'prepare=%s dino=%s analysis=%s\n' "$prepare" "$train" "$analysis"
printf 'Track: squeue -j %s,%s,%s\n' "$prepare" "$train" "$analysis"
printf '%s\n' 'At most one job in this chain: 4 CPUs, 16 GiB RAM, one GPU only during training/domain inference.'
printf '%s\n' 'No final test evaluation or automatic resubmission. Inspect validation/domain results before freezing.'
