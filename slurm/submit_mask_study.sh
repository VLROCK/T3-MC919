#!/usr/bin/env bash
# Serial diagnostics -> CPU analysis -> ONE CNN training -> inference -> CPU.
set -euo pipefail
export PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
export DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data/raw}"
export SPLIT_DIR="${SPLIT_DIR:-$PROJECT_ROOT/splits}"
export V2_OUT="${V2_OUT:-$PROJECT_ROOT/outputs/pipeline_v2_db}"
export V2_CONFIG="${V2_CONFIG:-configs/pipeline_v2_db.yaml}"
export MASK_OUT="${MASK_OUT:-$PROJECT_ROOT/outputs/mask_study_v1}"
export MASK_REPORTS="${MASK_REPORTS:-$PROJECT_ROOT/results/mask_study_v1}"
export TRAIN_CONFIG="${TRAIN_CONFIG:-configs/cnn_panel_training.yaml}"
export TRAIN_OUT="${TRAIN_OUT:-$PROJECT_ROOT/outputs/cnn_panel_aug_v1}"
export LEJEPA_CHECKPOINT="${LEJEPA_CHECKPOINT:-$PROJECT_ROOT/outputs/lejepa_v1_retry1/best.pt}"
export PARITY_PACKAGE="${PARITY_PACKAGE:-$PROJECT_ROOT/outputs/kaggle/hybrid_v1.zip}"
export PARITY_INPUT="${PARITY_INPUT:-$PROJECT_ROOT/outputs/parity_v1}"
export PARITY_OUTPUT="${PARITY_OUTPUT:-$PROJECT_ROOT/outputs/parity_cluster_mask_v1.csv}"
if [[ -z "${RUN_PARITY:-}" ]]; then
  if [[ -e "$PARITY_PACKAGE" ]]; then export RUN_PARITY=1; else export RUN_PARITY=0; fi
fi
if [[ "$RUN_PARITY" == 0 ]]; then
  printf '%s\n' 'PARITY PENDING: exact original package unavailable or RUN_PARITY=0. Mask investigation proceeds independently.'
elif [[ ! -e "$PARITY_PACKAGE" ]]; then
  printf 'Exact parity package missing: %s\n' "$PARITY_PACKAGE" >&2; exit 1
fi
for file in "$V2_OUT/calibration/selected.json" "$V2_OUT/evidence/val/classical/metadata.json" \
            "$PROJECT_ROOT/outputs/cnn/best.pt" "$PROJECT_ROOT/outputs/vit/best.pt" "$PROJECT_ROOT/outputs/pipeline_v1/dino/best.pt"; do
  [[ -f "$file" ]] || { printf 'Required file missing: %s\n' "$file" >&2; exit 1; }
done
if [[ "${RUN_MASK_TRAINING:-1}" == 1 ]]; then
  if [[ -f "$TRAIN_OUT/best.pt" || -f "$TRAIN_OUT/last.pt" ]]; then
    printf 'Preserve completed training at %s. Choose another TRAIN_OUT or use RUN_MASK_TRAINING=0.\n' "$TRAIN_OUT" >&2; exit 1
  fi
  "$PYTHON_BIN" scripts/cache_weights.py --configs "$TRAIN_CONFIG"
fi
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
export MASK_STAGE=initial
submit slurm/mask_cache.sbatch; gpu="$JOB"
submit --dependency="afterok:$gpu" --kill-on-invalid-dep=yes slurm/mask_analyze.sbatch; analysis="$JOB"
printf 'cache=%s analysis=%s\n' "$gpu" "$analysis"
if [[ "${RUN_MASK_TRAINING:-1}" == 1 ]]; then
  submit --dependency="afterok:$analysis" --kill-on-invalid-dep=yes --time=04:00:00 slurm/train_v2_optional.sbatch; train="$JOB"
  export MASK_STAGE=retrained
  submit --dependency="afterok:$train" --kill-on-invalid-dep=yes slurm/mask_cache.sbatch; eval_gpu="$JOB"
  submit --dependency="afterok:$eval_gpu" --kill-on-invalid-dep=yes slurm/mask_analyze.sbatch; final="$JOB"
  printf 'train=%s new_cnn_cache=%s new_cnn_analysis=%s\n' "$train" "$eval_gpu" "$final"
fi
trap - EXIT
printf '%s\n' 'All jobs serial; at most one GPU, 4 CPUs, 16 GiB. No local test or Kaggle submission.'
printf 'Reports for Git: %s\n' "$MASK_REPORTS"
