"""Notebook bootstrap. Install bundled CPU wheels in a child, preserve CUDA/Torch."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def unique(paths, description):
    paths = list(paths)
    if len(paths) != 1:
        raise ValueError(f'Expected exactly one {description}; found {paths}. Check attached Inputs.')
    return paths[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--input-root', type=Path, default=Path('/kaggle/input'))
    parser.add_argument('--workdir', type=Path, default=Path('/kaggle/working'))
    parser.add_argument('--mode', choices=('submission', 'parity'), required=True)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    root = args.package.resolve()
    sys.path.insert(0, str(root))
    from predict_kaggle_v31 import verify_package
    bundle = verify_package(root)
    if not bundle['portable_wheels_included']:
        raise ValueError('Re-export with offline wheels on the cluster; do not use --skip-wheel-download.')
    current_python = f'{sys.version_info.major}.{sys.version_info.minor}'
    if current_python != bundle['target_python']:
        raise RuntimeError(f'Package Python {bundle["target_python"]}, notebook Python {current_python}; re-export for the new runtime.')
    wheels = sorted((root / 'wheels').glob('*.whl'))
    if not wheels or any(name.startswith(('torch-', 'torchvision-', 'nvidia_')) for name in (p.name for p in wheels)):
        raise ValueError('Expected CPU-only dependency wheels; preserve Kaggle Torch/CUDA.')
    environment = {**os.environ, 'POLARS_FORCE_PKG': 'compat', 'YOLO_AUTOINSTALL': 'False',
                   'YOLO_OFFLINE': 'True', 'PIP_DISABLE_PIP_VERSION_CHECK': '1',
                   'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4',
                   'PYTHONPATH': str(root / 'src')}
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--force-reinstall',
                    *map(str, wheels)], check=True, env=environment)
    # Separate process: compiled modules must not have been imported before pip replaced them.
    verification = 'import importlib.metadata as m,json; expected=json.loads(' + repr(json.dumps(bundle['runtime_requirements'])) + '); ' \
                   'assert all(m.version(n)==v for n,v in expected.items()), "Offline dependency versions differ"; ' \
                   'import cv2,torch,sklearn,numba; assert torch.cuda.is_available(), "Enable GPU T4 in Settings"; ' \
                   'print("GPU:",torch.cuda.get_device_name(0),"| OpenCV:",cv2.__version__,"| sklearn:",sklearn.__version__)'
    subprocess.run([sys.executable, '-c', verification], check=True, env=environment)
    args.workdir.mkdir(parents=True, exist_ok=True)
    if args.mode == 'submission':
        competition = unique((p for p in args.input_root.rglob('test_images')
                              if p.is_dir() and (p.parent / 'sample_submission.csv').is_file()), 'competition test_images folder').parent
        images, sample = competition / 'test_images', competition / 'sample_submission.csv'
        output = args.workdir / 'submission.csv'
        parity = None
    else:
        metadata = unique((p for p in args.input_root.rglob('parity.json')
                           if json.loads(p.read_text()).get('kind') == 'fixed_validation_parity'), 'V3.1 parity dataset')
        parity = metadata.parent
        meta = json.loads(metadata.read_text())
        if meta['reference_sha256'] != bundle['validation_predictions_sha256']:
            raise ValueError('This parity dataset belongs to another experiment.')
        if file_hash(parity / 'compare_parity.py') != meta['comparator_sha256']:
            raise ValueError('Changed parity comparator.')
        images, sample = parity / 'images', parity / 'sample_submission.csv'
        output = args.workdir / 'parity_v31_kaggle.csv'
    print('Package: V3.1 selective | validation S:', bundle['selection']['validation_S'], flush=True)
    remaining = 13800 - (time.perf_counter() - started)
    if remaining <= 0:
        raise TimeoutError('Offline setup exhausted the notebook budget.')
    subprocess.run([sys.executable, str(root / 'predict_kaggle_v31.py'), '--package', str(root),
                    '--images', str(images), '--sample-submission', str(sample), '--output', str(output),
                    '--device', 'cuda', '--threads', '4', '--max-seconds', str(remaining)], check=True, env=environment)
    if parity is not None:
        comparator = parity / 'compare_parity.py'
        reference = json.loads((parity / 'cluster_reference.json').read_text())
        if file_hash(parity / 'cluster.csv') != reference['cluster_sha256']:
            raise ValueError('Changed packaged cluster predictions.')
        for name, extra in [('saved_vs_kaggle', []), ('cluster_vs_kaggle', ['--reference', str(parity / 'cluster.csv')])]:
            report = args.workdir / ('parity_v31_' + name + '.json')
            subprocess.run([sys.executable, str(comparator), 'compare', '--input', str(parity),
                            '--actual', str(output), '--report', str(report), *extra], check=True, env=environment)
        reports = [json.loads((args.workdir / ('parity_v31_' + name + '.json')).read_text())
                   for name in ('saved_vs_kaggle', 'cluster_vs_kaggle')]
        if not all(report['all_exact'] for report in reports):
            raise RuntimeError('Parity differs: download the JSON reports and inspect them before submitting.')
        print('Parity OK: all instances exactly match the packaged cluster predictions.', flush=True)


if __name__ == '__main__':
    main()
