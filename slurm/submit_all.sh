#!/usr/bin/env bash
# Submit a dependency chain; never more than one of these jobs runs at a time.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_ROOT
cd "$PROJECT_ROOT"
mkdir -p logs
partition="${PARTITION:-l40s}"
account="${ACCOUNT:-recod}"
options=(--partition="$partition" --account="$account" --chdir="$PROJECT_ROOT" --export=ALL)
prepare_id="$(sbatch --parsable "${options[@]}" slurm/prepare.sbatch)"
prepare_id="${prepare_id%%;*}"
classical_id="$(sbatch --parsable "${options[@]}" --dependency="afterok:$prepare_id" --kill-on-invalid-dep=yes slurm/classical.sbatch)"
classical_id="${classical_id%%;*}"
neural_id="$(sbatch --parsable "${options[@]}" --time="${TRAIN_TIME:-06:00:00}" --dependency="afterok:$classical_id" --kill-on-invalid-dep=yes slurm/train.sbatch)"
neural_id="${neural_id%%;*}"
calibrate_id="$(sbatch --parsable "${options[@]}" --dependency="afterok:$neural_id" --kill-on-invalid-dep=yes slurm/calibrate.sbatch)"
calibrate_id="${calibrate_id%%;*}"
printf 'prepare=%s classical=%s neural_array=%s calibrate=%s\n' "$prepare_id" "$classical_id" "$neural_id" "$calibrate_id"
printf 'Track: squeue -j %s,%s,%s,%s\n' "$prepare_id" "$classical_id" "$neural_id" "$calibrate_id"
printf '%s\n' 'Resources: at most one GPU, 4 CPUs and 16 GiB RAM; train array concurrency=1. Test is never evaluated by this script.'
printf '%s\n' 'Calibration waits for the full neural array and reserves no GPU.'
