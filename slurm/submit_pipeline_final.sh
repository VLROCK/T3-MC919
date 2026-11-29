#!/usr/bin/env bash
# Explicit, once-only final evaluation. Separate from all development jobs.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_ROOT
cd "$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
export PYTHON_BIN
: "${PIPELINE_BUNDLE:?Set PIPELINE_BUNDLE after reviewing and freezing validation results.}"
: "${PIPELINE_FINAL_OUT:?Set a new PIPELINE_FINAL_OUT directory.}"
if [[ -e "$PIPELINE_FINAL_OUT" ]]; then
  printf '%s\n' 'Final output already exists; preserve it.' >&2
  exit 1
fi
mode="$("$PYTHON_BIN" -c 'import sys; from pathlib import Path; from forgery.pipeline_cli import verified_bundle; b=verified_bundle(Path(sys.argv[1])); marker=Path(b["test_csv"]).parent/".holdout-used.json"; assert not marker.exists(), "Holdout already consumed"; print(b["selection"]["config"]["mode"])' "$PIPELINE_BUNDLE")"
job=slurm/pipeline_final.sbatch
if [[ "$mode" == classical ]]; then job=slurm/pipeline_final_cpu.sbatch; fi
if [[ "$mode" != classical && "$mode" != neural && "$mode" != hybrid ]]; then exit 2; fi
mkdir -p logs
sbatch --partition="${PARTITION:-l40s}" --account="${ACCOUNT:-recod}" --chdir="$PROJECT_ROOT" --export=ALL "$job"
