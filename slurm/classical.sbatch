#!/usr/bin/env bash
#SBATCH --job-name=t3-classical
#SBATCH --account=recod
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
# Four validation baselines run sequentially, without reserving a GPU.
for method in authentic orb sift dct; do
  options=()
  if [[ "$method" != authentic ]]; then options+=(--config "configs/$method.yaml"); fi
  "$PYTHON_BIN" -m forgery baseline --data-root "$DATA_ROOT" --manifest "$SPLIT_DIR/val.csv" \
    --method "$method" "${options[@]}" --output-dir "$OUTPUT_ROOT/$method/val"
done
