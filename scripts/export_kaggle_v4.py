"""Export sealed V4 selection and model/runtime assets; no data, labels or caches."""
import argparse
import importlib.metadata as metadata
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from forgery.cli import file_hash
from forgery.v3_artifacts import read_json, environment
from forgery.v4_common import sources, runtime_assets, write, runtime_environment
from forgery.v4_learning import verify_model


def export(output, experiment, parent_v3, parent_v31, assets, wheels=True):
    experiment, parent_v3, parent_v31, assets, output = map(Path, (experiment, parent_v3, parent_v31, assets, output))
    complete, selected = read_json(experiment / 'reports/complete.json'), read_json(experiment / 'reports/selected.json')
    if not complete['complete'] or complete['selected_sha256'] != file_hash(experiment / 'reports/selected.json'):
        raise ValueError('Incomplete or changed V4 selection.')
    if selected['sources'] != sources(): raise ValueError('V4 source changed after evaluation.')
    parent = read_json(parent_v31 / 'reports/selected.json')
    if file_hash(parent_v31 / 'reports/selected.json') != selected['parent_selection_sha256']: raise ValueError('Parent selection changed.')
    runtime_assets(assets)
    from forgery.detectors_v3 import verify_trained
    with tempfile.TemporaryDirectory(prefix='t3-v4-export-') as temporary:
        root = Path(temporary)
        def copy(source, relative):
            target = root / relative; target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
        for model, expected in selected['models'].items():
            checkpoint = verify_model(experiment / 'models' / model)
            if file_hash(checkpoint) != expected: raise ValueError(f'V4 checkpoint changed: {model}')
            copy(checkpoint, f'models/{model}/best.pt')
            copy(checkpoint.parent / 'complete.json', f'models/{model}/complete.json')
        for task in ('panel', 'text'):
            checkpoint, _ = verify_trained(parent_v3 / 'detectors' / task, task)
            if file_hash(checkpoint) != parent['source_models'][task]: raise ValueError('Parent checkpoint changed.')
            copy(checkpoint, f'parent_v3/detectors/{task}/run/weights/best.pt')
            copy(checkpoint.parents[2] / 'training.json', f'parent_v3/detectors/{task}/training.json')
        for path in assets.iterdir():
            if path.is_file() and path.suffix != '.part': copy(path, 'assets/' + path.name)
        for path in (ROOT / 'src/forgery').glob('*.py'): copy(path, 'src/forgery/' + path.name)
        for name in ('recodai_f1.py', 'provenance.json'): copy(ROOT / 'vendor/metric' / name, 'vendor/metric/' + name)
        copy(ROOT / 'kaggle/predict_kaggle_v4.py', 'predict_kaggle_v4.py')
        write(root / 'selection.json', selected); write(root / 'selection_v31.json', parent)
        if wheels:
            # Reuse the already audited V3.1 dependency closure; add matching-only dependencies.
            from export_kaggle_v31 import runtime_requirements
            requirements = runtime_requirements()
            for package in ('kornia', 'kornia-rs'): requirements[package] = metadata.version(package)
            wheel_dir = root / 'wheels'; wheel_dir.mkdir()
            subprocess.run([sys.executable, '-m', 'pip', 'download', '--only-binary=:all:', '--no-deps',
                '--dest', str(wheel_dir), *[f'{name}=={version}' for name, version in requirements.items()]], check=True)
            subprocess.run([sys.executable, '-m', 'pip', 'wheel', '--no-deps', '--wheel-dir', str(wheel_dir),
                'lightglue @ git+https://github.com/cvg/LightGlue.git@5a650c444718caffc2669dc0094cde908f42dd73'], check=True)
        entries = {p.relative_to(root).as_posix(): file_hash(p) for p in sorted(root.rglob('*')) if p.is_file()}
        write(root / 'bundle.json', {'schema': 4, 'kind': 'kaggle_v4', 'variant': selected['variant'],
            'sha256': entries, 'environment': runtime_environment(), 'selection_sha256': file_hash(root / 'selection.json'),
            'weights': selected['models'], 'labels_included': False, 'wheels_included': wheels})
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists(): raise FileExistsError('Preserve previous exports; choose a new ZIP name.')
        with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(root.rglob('*')):
                if path.is_file(): archive.write(path, path.relative_to(root).as_posix())
    print(f'Exported {output}; sha256={file_hash(output)}; no inference or evaluation performed.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', type=Path, default=Path('outputs/pipeline_v4'))
    p.add_argument('--parent-v3', type=Path, default=Path('outputs/matching_v3'))
    p.add_argument('--parent-v31', type=Path, default=Path('outputs/matching_v31'))
    p.add_argument('--assets', type=Path, default=Path('.cache/matching_v4'))
    p.add_argument('--output', type=Path, default=Path('outputs/kaggle/pipeline_v4.zip'))
    p.add_argument('--without-wheels', action='store_true', help='Only for an already configured compatible runtime.')
    a = p.parse_args(); export(a.output, a.experiment, a.parent_v3, a.parent_v31, a.assets, not a.without_wheels)


if __name__ == '__main__': main()
