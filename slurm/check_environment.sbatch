#!/usr/bin/env bash
#SBATCH --job-name=t3-env
#SBATCH --account=recod
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
hostname
"$PYTHON_BIN" - <<'PY'
import sys
import torch
import yaml
from pathlib import Path
from forgery.neural import build_model
print('Executable:', sys.executable)
print('Runtime:', sys.base_prefix)
print('Torch:', torch.__version__)
torch.set_num_threads(1)
for name in ('cnn', 'vit'):
    config = yaml.safe_load(Path(f'configs/{name}.yaml').read_text())
    config['model']['input_size'] = 64
    model = build_model(config, pretrained=True).eval()
    with torch.inference_mode():
        output = model(torch.zeros(1, 3, 64, 64))
    assert output.shape == (1, 1, 64, 64) and torch.isfinite(output).all()
    print(name, 'public weights, imports and CPU forward OK', flush=True)
    del model, output
print('ENVIRONMENT_OK')
PY
