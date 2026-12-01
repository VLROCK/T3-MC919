"""Export the sealed V3.1 selection and own detectors; no dataset/label export."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def checked_selection(experiment, source_dir):
    from forgery.cli import file_hash
    from forgery.pipeline_v31 import implementation, verify_parent_sources
    from forgery.v3_artifacts import read_json
    from forgery.detectors_v3 import verify_trained
    experiment, source_dir = Path(experiment), Path(source_dir)
    seal = read_json(experiment / 'reports/complete.json')
    selected_path = experiment / 'reports/selected.json'
    chosen = read_json(selected_path)
    if (not seal.get('complete') or seal.get('holdout_evaluated')
            or seal['selected_sha256'] != file_hash(selected_path)
            or seal['summary_sha256'] != file_hash(experiment / 'reports/summary.json')):
        raise ValueError('Incomplete or changed V3.1 selection/summary.')
    actual = implementation()
    expected = chosen['sources']
    if seal['sources'] != expected or set(actual) != set(expected):
        raise ValueError('V3.1 source inventories disagree.')
    verify_parent_sources({key[3:]: value for key, value in expected.items() if key.startswith('v3/')})
    if any(actual[key] != expected[key] for key in expected if not key.startswith('v3/')):
        raise ValueError('V3.1 implementation changed since evaluation.')
    if chosen.get('holdout_evaluated') or chosen['schema'] != 31 or chosen['variant'] != 'selective':
        raise ValueError('Export the frozen validation-selected V3.1 selective policy only.')
    if chosen['effective_matching']['neighbors'] != 5:
        raise ValueError('Wrong matching policy.')
    if file_hash(source_dir / 'reports/selected.json') != chosen['source_selection_sha256']:
        raise ValueError('Wrong parent V3 experiment.')
    parent = read_json(source_dir / 'reports/selected.json')
    if parent['config'] != chosen['source_config'] or parent['models'] != chosen['source_models']:
        raise ValueError('V3 detector configuration/checkpoints changed.')
    files = {}
    for task in ('panel', 'text'):
        directory = source_dir / 'detectors' / task
        checkpoint, trained = verify_trained(directory, task)
        if (trained['signature']['config'] != chosen['source_config']
                or trained['source_train_sha256'] != chosen['source_models']['train_manifest']
                or file_hash(checkpoint) != chosen['source_models'][task]):
            raise ValueError(f'Wrong trained {task} detector.')
        files[f'model/{task}/run/weights/best.pt'] = checkpoint
        files[f'model/{task}/training.json'] = directory / 'training.json'
    environment = read_json(experiment / 'reports/summary.json')['environment']
    return chosen, files, environment


def runtime_requirements():
    """Freeze the installed CPU dependency closure, excluding the Kaggle CUDA stack."""
    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    roots = ['ultralytics', 'ultralytics-thop', 'numpy', 'scipy', 'scikit-learn', 'pandas',
             'numba', 'Pillow', 'PyYAML', 'matplotlib', 'psutil', 'polars', 'polars-runtime-compat',
             'opencv-python-headless']
    excluded = {'torch', 'torchvision', 'polars-runtime-32', 'polars-runtime-64'}
    pending, versions = list(roots), {}
    markers = {**default_environment(), 'extra': ''}
    while pending:
        name = canonicalize_name(pending.pop())
        if name in versions or name in excluded:
            continue
        if name == 'opencv-python':
            name = 'opencv-python-headless'
        if name in versions:
            continue
        dist = metadata.distribution(name)
        versions[name] = dist.version
        for raw in dist.requires or []:
            requirement = Requirement(raw)
            if requirement.marker is None or requirement.marker.evaluate(markers):
                pending.append(requirement.name)
    return dict(sorted(versions.items()))


def export(experiment, source_dir, output, download_wheels=True, python_version='3.13'):
    from forgery.cli import file_hash
    from forgery.v3_artifacts import environment
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Preserve existing archive: {output}')
    chosen, files, recorded_environment = checked_selection(experiment, source_dir)
    current = environment()
    for name in ('numpy', 'scipy', 'scikit-learn', 'cv2', 'ultralytics'):
        if current[name] != recorded_environment[name]:
            raise ValueError(f'Export from the evaluated cluster environment: {name} changed.')
    if download_wheels and (platform.system() != 'Linux' or platform.machine() not in ('x86_64', 'AMD64')
                            or f'{sys.version_info.major}.{sys.version_info.minor}' != python_version):
        raise ValueError(f'Run the portable export on the Linux x86_64 cluster with Python {python_version}.')
    files.update({f'src/forgery/{path.name}': path for path in (ROOT / 'src/forgery').glob('*.py')})
    for name in ('recodai_f1.py', 'provenance.json'):
        files[f'vendor/metric/{name}'] = ROOT / 'vendor/metric' / name
    for name in ('predict_kaggle_v31.py', 'run_notebook_v31.py'):
        files[name] = ROOT / 'kaggle' / name
    for name in ('kaggle_submission_v31.ipynb', 'kaggle_parity_v31.ipynb'):
        files[name] = ROOT / 'notebooks' / name
    requirements = runtime_requirements() if download_wheels else {}
    with tempfile.TemporaryDirectory(prefix='v31-export-') as temporary:
        if download_wheels:
            command = [sys.executable, '-m', 'pip', 'download', '--no-deps', '--only-binary=:all:',
                       '--python-version', python_version, '--implementation', 'cp',
                       '--abi', 'cp' + python_version.replace('.', ''), '--abi', 'abi3', '--abi', 'none']
            for tag in ('manylinux_2_28_x86_64', 'manylinux_2_27_x86_64', 'manylinux_2_24_x86_64',
                        'manylinux_2_17_x86_64', 'manylinux2014_x86_64', 'manylinux2010_x86_64'):
                command += ['--platform', tag]
            command += ['--dest', temporary, *[f'{name}=={version}' for name, version in requirements.items()]]
            subprocess.run(command, check=True)
            wheels = sorted(Path(temporary).glob('*.whl'))
            if len(wheels) != len(requirements):
                raise ValueError('Missing/duplicate portable CPU wheels.')
            files.update({f'wheels/{path.name}': path for path in wheels})
        bundle = {'kind': 'kaggle_matching_v31', 'schema_version': 31, 'selection': chosen,
                  'selection_sha256': file_hash(Path(experiment) / 'reports/selected.json'),
                  'validation_predictions_sha256': file_hash(Path(experiment) / 'reports/val_selective_predictions.csv'),
                  'export_environment': current, 'target_python': python_version,
                  'runtime_requirements': requirements, 'portable_wheels_included': download_wheels,
                  'sha256': {name: file_hash(path) for name, path in files.items()}}
        output.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for name, path in sorted(files.items()):
                archive.write(path, name)
            archive.writestr('bundle.json', json.dumps(bundle, indent=2) + '\n')
    print(f'Exported {output} ({output.stat().st_size / 1024**2:.1f} MiB); V3.1 selective, S={chosen["validation_S"]:.6f}')
    print('Contains own panel/text weights, frozen sources and offline CPU wheels. No images/masks/credentials.')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, default=Path('outputs/matching_v31'))
    parser.add_argument('--source-dir', type=Path, default=Path('outputs/matching_v3'))
    parser.add_argument('--output', type=Path, default=Path('outputs/kaggle/hybrid_v31.zip'))
    parser.add_argument('--python-version', default='3.13')
    parser.add_argument('--skip-wheel-download', action='store_true', help='Packaging tests only; not an offline Kaggle upload.')
    args = parser.parse_args()
    export(args.experiment, args.source_dir, args.output, not args.skip_wheel_download, args.python_version)
