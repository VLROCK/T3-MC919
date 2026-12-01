"""Deployment checks use synthetic fixtures, never competition benchmark claims."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
from PIL import Image
import pytest

from forgery.cli import file_hash, write_json
from forgery import matching_v3 as base, matching_v31 as matching
from forgery.pipeline_v31 import implementation
from forgery.v3_artifacts import sources, environment

ROOT = Path(__file__).resolve().parents[1]


def module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


exporter = module('v31_export_test', 'scripts/export_kaggle_v31.py')
runner = module('v31_runner_test', 'kaggle/predict_kaggle_v31.py')


def fixture(directory, actual_weights=False):
    config = {'seed': 42, 'detectors': {'image_size': 64, 'panel_confidence': .25, 'graph_confidence': .6,
              'text_confidence': .3, 'text_sizes': [64], 'text_padding': 1},
              'matching': {'max_features': 1800, 'local_trials': 4}}
    parent, experiment = directory / 'v3', directory / 'v31'
    models = {'train_manifest': 'a' * 64}
    for task in ('panel', 'text'):
        location = parent / 'detectors' / task
        checkpoint = location / 'run/weights/best.pt'
        checkpoint.parent.mkdir(parents=True)
        if actual_weights:
            from ultralytics import YOLO
            YOLO('yolov8n.yaml').save(checkpoint)
        else:
            checkpoint.write_bytes(('synthetic packaging fixture: ' + task).encode())
        models[task] = file_hash(checkpoint)
        write_json(location / 'training.json', {'complete': True, 'task': task,
                   'checkpoint_sha256': models[task], 'source_train_sha256': models['train_manifest'],
                   'signature': {'config': config, 'sources': sources()}})
    write_json(parent / 'reports/selected.json', {'config': config, 'models': models})
    chosen = {'schema': 31, 'variant': 'selective', 'validation_S': .5, 'source_config': config,
              'source_models': models, 'source_selection_sha256': file_hash(parent / 'reports/selected.json'),
              'sources': implementation(), 'effective_matching': matching.configuration({}, config),
              'holdout_evaluated': False}
    write_json(experiment / 'reports/selected.json', chosen)
    write_json(experiment / 'reports/summary.json', {'environment': environment()})
    (experiment / 'reports/val_selective_predictions.csv').write_text('image_id,annotation\nfixture,authentic\n')
    write_json(experiment / 'reports/complete.json', {'complete': True, 'holdout_evaluated': False,
               'selected_sha256': file_hash(experiment / 'reports/selected.json'),
               'summary_sha256': file_hash(experiment / 'reports/summary.json'), 'sources': implementation()})
    return experiment, parent


def test_export_contains_exact_models_and_no_training_data(tmp_path):
    experiment, parent = fixture(tmp_path)
    (parent / 'kaggle.json').write_text('{"secret":"NEVER_EXPORT"}')
    (experiment / 'mask.npy').write_bytes(b'NEVER_EXPORT')
    archive = exporter.export(experiment, parent, tmp_path / 'package.zip', False)
    with zipfile.ZipFile(archive) as zipped:
        assert 'model/panel/run/weights/best.pt' in zipped.namelist()
        assert 'model/text/run/weights/best.pt' in zipped.namelist()
        assert not any(name.startswith(('data/', 'splits/', 'reports/')) for name in zipped.namelist())
        assert not any('NEVER_EXPORT' in zipped.read(name).decode(errors='ignore') for name in zipped.namelist())
        zipped.extractall(tmp_path / 'portable')
    bundle = runner.verify_package(tmp_path / 'portable')
    assert bundle['selection']['effective_matching']['neighbors'] == 5
    assert bundle['validation_predictions_sha256'] == file_hash(experiment / 'reports/val_selective_predictions.csv')
    (tmp_path / 'portable/src/forgery/matching_v31.py').write_text('changed')
    with pytest.raises(ValueError, match='changed artifact'):
        runner.verify_package(tmp_path / 'portable')


def test_export_rejects_another_checkpoint_or_changed_seal(tmp_path):
    experiment, parent = fixture(tmp_path)
    checkpoint = parent / 'detectors/text/run/weights/best.pt'
    checkpoint.write_bytes(b'another model')
    with pytest.raises(ValueError, match='provenance'):
        exporter.export(experiment, parent, tmp_path / 'package.zip', False)
    assert not (tmp_path / 'package.zip').exists()
    write_json(experiment / 'reports/selected.json', {'schema': 3})
    with pytest.raises(ValueError, match='changed V3.1'):
        exporter.checked_selection(experiment, parent)


def test_runtime_inventory_includes_hidden_ids_and_preserves_zeros(tmp_path):
    images = tmp_path / 'test_images'
    images.mkdir()
    for name in ('0001.png', '0234.png'):
        (images / name).touch()
    sample = tmp_path / 'sample_submission.csv'
    sample.write_text('case_id,annotation\n0234,authentic\n0001,authentic\n')
    assert [path.stem for path in runner.image_inventory(images, sample)] == ['0234', '0001']
    (images / 'hidden.png').touch()
    with pytest.raises(ValueError, match='ALL runtime'):
        runner.image_inventory(images, sample)
    with sample.open('a') as stream:
        stream.write('hidden,authentic\n')
    assert len(runner.image_inventory(images, sample)) == 3


@pytest.mark.parametrize('mirror', [False, True])
def test_selected_only_inference_matches_full_experiment(mirror):
    # Verify the runtime optimization against the unchanged three-policy experiment.
    cfg = matching.configuration({'max_features': 1800, 'local_trials': 4})
    image = np.full((128, 256, 3), 100, np.uint8)
    tile = np.random.default_rng(42).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    image[25:89, 15:79] = tile
    image[25:89, 160:224] = tile[:, ::-1] if mirror else tile
    layout = {'panels': [], 'graphs': [], 'text': []}
    points, descriptors, _ = base.extract_features(image, cfg)
    branches, _ = matching.evidence(points, descriptors, image.shape[:2], layout, cfg)
    expected, _ = matching.masks(branches['selective'], image.shape[:2], layout, cfg, 'selective')
    actual, _ = runner.predict_masks(image, layout, cfg)
    assert len(actual) == len(expected)
    if not mirror:
        assert expected
    assert all(np.array_equal(a, b) for a, b in zip(expected, actual))


def test_new_notebooks_are_valid_and_do_not_hardcode_dataset_slug():
    nbformat = pytest.importorskip('nbformat')
    for name in ('kaggle_submission_v31.ipynb', 'kaggle_parity_v31.ipynb'):
        notebook = nbformat.read(ROOT / 'notebooks' / name, as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == 'code':
                compile(cell.source, name, 'exec')
                assert 'laika78' not in cell.source


def test_bootstrap_uses_fresh_processes_and_discovers_competition(tmp_path, monkeypatch):
    bootstrap = module('v31_bootstrap_test', 'kaggle/run_notebook_v31.py')
    experiment, parent = fixture(tmp_path)
    archive = exporter.export(experiment, parent, tmp_path / 'package.zip', False)
    package = tmp_path / 'portable'
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(package)
    wheel = package / 'wheels/fixture-1-py3-none-any.whl'
    wheel.parent.mkdir()
    wheel.write_bytes(b'bootstrap orchestration fixture; never installed')
    bundle = json.loads((package / 'bundle.json').read_text())
    bundle.update(portable_wheels_included=True, target_python=f'{sys.version_info.major}.{sys.version_info.minor}',
                  runtime_requirements={'fixture': '1'})
    bundle['sha256']['wheels/' + wheel.name] = file_hash(wheel)
    write_json(package / 'bundle.json', bundle)
    competition = tmp_path / 'inputs/competitions/arbitrary-slug'
    (competition / 'test_images').mkdir(parents=True)
    (competition / 'sample_submission.csv').write_text('case_id,annotation\n001,authentic\n')
    calls = []
    def child(command, **kwargs):
        calls.append(command)
        if '-c' in command:
            compile(command[command.index('-c') + 1], 'dependency-check', 'exec')
    monkeypatch.setitem(sys.modules, 'predict_kaggle_v31', runner)
    monkeypatch.setattr(bootstrap.subprocess, 'run', child)
    bootstrap.main(['--package', str(package), '--input-root', str(tmp_path / 'inputs'),
                    '--workdir', str(tmp_path / 'working'), '--mode', 'submission'])
    assert len(calls) == 3
    assert '--no-index' in calls[0] and '--no-deps' in calls[0]
    assert calls[2][calls[2].index('--images') + 1] == str(competition / 'test_images')
    assert 0 < float(calls[2][calls[2].index('--max-seconds') + 1]) <= 13800


@pytest.mark.neural
def test_real_yolo_inference_runs_offline_from_relocated_zip(tmp_path):
    torch = pytest.importorskip('torch')
    pytest.importorskip('ultralytics')
    torch.set_num_threads(1)
    os.environ['YOLO_OFFLINE'] = 'True'
    os.environ['YOLO_AUTOINSTALL'] = 'False'
    experiment, parent = fixture(tmp_path, actual_weights=True)
    archive = exporter.export(experiment, parent, tmp_path / 'package.zip', False)
    relocated = tmp_path / 'portable'
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(relocated)
    images = tmp_path / 'runtime_images'
    images.mkdir()
    Image.fromarray(np.full((80, 96, 3), 180, np.uint8)).save(images / '001.png')
    sample = tmp_path / 'sample.csv'
    sample.write_text('case_id,annotation\n001,authentic\n')
    output = tmp_path / 'submission.csv'
    result = subprocess.run([sys.executable, str(relocated / 'predict_kaggle_v31.py'),
                             '--images', str(images), '--sample-submission', str(sample), '--output', str(output),
                             '--device', 'cpu', '--threads', '1'], cwd=tmp_path,
                            capture_output=True, text=True, timeout=120,
                            env={**os.environ, 'YOLO_CONFIG_DIR': str(tmp_path / 'yolo'), 'POLARS_FORCE_PKG': 'compat'})
    assert result.returncode == 0, result.stdout + result.stderr
    assert '001,authentic' in output.read_text()
    provenance = json.loads(output.with_suffix('.provenance.json').read_text())
    assert provenance['n_images'] == 1 and provenance['selected_variant'] == 'selective'
    assert provenance['submission_sha256'] == file_hash(output)
    assert not provenance['evaluation_performed']
