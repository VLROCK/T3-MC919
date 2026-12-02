"""Synthetic validation fixtures for corruption geometry, cache and official scoring."""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from forgery.cli import file_hash, write_json
from forgery.extras_protocol import (select_subset, conditions, corrupt, paired_interval,
    predictions, summarize, cache_path, cached_prediction)
from forgery.v3_artifacts import read_json


def fixture(tmp_path):
    raw = tmp_path / 'raw'
    raw.mkdir()
    rows = []
    for index in range(2):
        for label in (0, 1):
            name = f'{label}_{index}'
            image = np.full((64, 96, 3), 90, np.uint8)
            mask = np.zeros(image.shape[:2], bool)
            if label:
                mask[10:25, 8:25] = True
                mask[35:50, 65:82] = True
                image[mask] = [250, 30, 20]
                np.save(raw / (name + '.npy'), mask)
            Image.fromarray(image).save(raw / (name + '.png'))
            rows.append({'image_id': name, 'case_id': str(index), 'group_id': f'g{index}', 'split': 'val',
                         'image_path': name + '.png', 'mask_path': name + '.npy' if label else '',
                         'label': label, 'height': 64, 'width': 96, 'sha256': file_hash(raw / (name + '.png')),
                         'mask_sha256': file_hash(raw / (name + '.npy')) if label else ''})
    return raw, pd.DataFrame(rows)


def config():
    return {'jpeg_qualities': [70], 'resize_scales': [.5], 'noise_sigmas': [10]}


def test_selection_is_stable_balanced_and_rejects_reserved_test(tmp_path):
    raw, frame = fixture(tmp_path)
    first = select_subset(frame, 2, 2026)
    second = select_subset(frame.iloc[::-1], 2, 2026)
    assert first.image_id.tolist() == second.image_id.tolist()
    assert first.label.value_counts().to_dict() == {0: 1, 1: 1}
    renamed_test = frame.copy()
    renamed_test['split'] = 'test'
    with pytest.raises(ValueError, match='canonical validation'):
        select_subset(renamed_test, 2)
    with pytest.raises(ValueError):
        select_subset(frame, 3)


def test_all_corruptions_preserve_original_geometry_and_input():
    image = np.random.default_rng(4).integers(0, 256, (51, 133, 3), dtype=np.uint8)
    original = image.copy()
    for condition in conditions(config()):
        altered = corrupt(image, condition, 'case', 2026)
        assert altered.dtype == np.uint8 and altered.shape == image.shape
        assert np.array_equal(image, original)
        assert np.array_equal(altered, corrupt(image, condition, 'case', 2026))
        if condition['family'] == 'clean':
            assert np.array_equal(altered, image) and not np.shares_memory(altered, image)
        else:
            assert not np.array_equal(altered, image)


def test_noise_uses_same_realization_for_paired_severities():
    image = np.full((80, 80, 3), 128, np.uint8)
    first = corrupt(image, {'family': 'noise', 'value': 5}, 'one', 42).astype(float) - 128
    second = corrupt(image, {'family': 'noise', 'value': 10}, 'one', 42).astype(float) - 128
    different = corrupt(image, {'family': 'noise', 'value': 10}, 'two', 42)
    assert np.corrcoef(first.ravel(), second.ravel())[0, 1] > .99
    assert not np.array_equal(second + 128, different)


def test_fixed_condition_budget_and_group_interval():
    assert len(conditions({'jpeg_qualities': [90, 70, 50], 'resize_scales': [.75, .5, .25], 'noise_sigmas': [5, 10, 20]})) == 10
    with pytest.raises(ValueError):
        conditions({'jpeg_qualities': [70, 70], 'resize_scales': [], 'noise_sigmas': []})
    frame = pd.DataFrame({'group_id': ['a', 'a', 'b', 'b']})
    interval = paired_interval(frame, np.full(4, -.2), draws=100)
    assert interval['bootstrap_groups'] == 2
    assert np.isclose(interval['delta_ci95_low'], -.2) and np.isclose(interval['delta_ci95_high'], -.2)


def test_resume_official_scores_and_plots(tmp_path):
    from forgery.extras_figures import plot_robustness
    raw, frame = fixture(tmp_path)
    output = tmp_path / 'extras'
    output.mkdir()
    variants = conditions(config())
    calls = []
    def predictor(rgb):
        calls.append(rgb.shape)
        mask = rgb[:, :, 0] > 200
        return ([mask] if mask.any() else []), {}
    predictions(frame, raw, predictor, output, variants, 2026, 'signature')
    assert len(calls) == len(frame) * len(variants)
    predictions(frame, raw, predictor, output, variants, 2026, 'signature')
    assert len(calls) == len(frame) * len(variants)
    summary, details = summarize(frame, raw, output, variants, 'signature', draws=100)
    clean = summary[summary.name == 'clean'].iloc[0]
    assert clean.S == 1 and clean.authentic_baseline_S == .5
    assert len(details) == 16 and np.allclose(details.groupby('condition').score.mean().loc[summary.name], summary.S)
    assert summary.TP.iloc[0] == summary.TN.iloc[0] == 2
    plot_robustness(summary, details, frame, raw, output, variants, 'signature', 2026)
    assert (output / 'robustness/robustness_delta.pdf').is_file()
    assert (output / 'robustness/robustness_examples.png').is_file()
    assert read_json(output / 'robustness/complete.json')['local_test_evaluated'] is False
    # Accidentally reusing a clean JSON under a JPEG cache must be rejected.
    image_id = frame.image_id.iloc[0]
    shutil.copyfile(cache_path(output, 'clean', image_id), cache_path(output, 'jpeg_q70', image_id))
    with pytest.raises(ValueError, match='identity'):
        predictions(frame, raw, predictor, output, variants, 2026, 'signature')


def test_cache_corruption_is_detected_and_budget_can_resume(tmp_path):
    raw, frame = fixture(tmp_path)
    out = tmp_path / 'extras'
    out.mkdir()
    def predictor(rgb):
        return [], {}
    with pytest.raises(TimeoutError):
        predictions(frame, raw, predictor, out, conditions(config()), 2026, 'signature', deadline=-1)
    predictions(frame, raw, predictor, out, conditions(config())[:1], 2026, 'signature')
    path = cache_path(out, 'clean', frame.image_id.iloc[0])
    record = read_json(path)
    record['payload']['n_instances'] = 99
    write_json(path, record)
    with pytest.raises(ValueError, match='Changed or stale'):
        cached_prediction(path, 'signature')


def test_collection_excludes_prediction_cache_and_weights(tmp_path):
    raw, frame = fixture(tmp_path)
    source, target = tmp_path / 'extras', tmp_path / 'collected'
    write_json(source / 'execution.json', {'complete': True, 'requested_mode': 'robustness'})
    write_json(source / 'prediction_cache/clean/secret.json', {'not': 'a small result'})
    (source / 'weights.pt').write_bytes(b'model should stay on cluster')
    write_json(source / 'robustness/complete.json', {'complete': True})
    path = Path(__file__).resolve().parents[1] / 'scripts/collect_extras.py'
    spec = importlib.util.spec_from_file_location('extras_collector_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(['--source', str(source), '--output', str(target)])
    assert not (target / 'weights.pt').exists() and not (target / 'prediction_cache').exists()
    assert read_json(target / 'collection.json')['complete']


def test_slurm_allocation_is_shared_and_bounded():
    root = Path(__file__).resolve().parents[1]
    script = (root / 'slurm/extras.sbatch').read_text()
    assert '--gres=gpu:1' in script and '--cpus-per-task=4' in script
    assert '--mem=16G' in script and '--time=01:30:00' in script
    assert '--exclusive' not in script and 'train_detector' not in script


@pytest.mark.neural
def test_complete_cli_with_relocated_yolo_bundle_and_synthetic_data(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    torch.set_num_threads(1)
    monkeypatch.setenv('YOLO_OFFLINE', 'True')
    monkeypatch.setenv('YOLO_AUTOINSTALL', 'False')
    monkeypatch.setenv('YOLO_CONFIG_DIR', str(tmp_path / 'yolo'))
    (tmp_path / 'yolo').mkdir()
    pytest.importorskip('ultralytics')
    from test_kaggle_v31 import fixture as deployment_fixture, exporter
    raw, frame = fixture(tmp_path)
    canonical = tmp_path / 'val.csv'
    frame.to_csv(canonical, index=False)
    experiment, parent = deployment_fixture(tmp_path / 'models', actual_weights=True)
    chosen = read_json(experiment / 'reports/selected.json')
    chosen['validation_manifest_sha256'] = file_hash(canonical)
    write_json(experiment / 'reports/selected.json', chosen)
    seal = read_json(experiment / 'reports/complete.json')
    seal['selected_sha256'] = file_hash(experiment / 'reports/selected.json')
    write_json(experiment / 'reports/complete.json', seal)
    bundle = exporter.export(experiment, parent, tmp_path / 'bundle.zip', False)
    config_path = tmp_path / 'extras.json'
    write_json(config_path, {**config(), 'samples': 2, 'maps': 2, 'seed': 2026,
                            'bootstrap_draws': 100, 'yolo_map_size': 320})
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / 'result'
    result = subprocess.run([sys.executable, str(root / 'scripts/run_extras.py'), '--mode', 'all',
                             '--package', str(bundle), '--manifest', str(canonical), '--data-root', str(raw),
                             '--config', str(config_path), '--output-dir', str(output), '--cnn-checkpoint', 'none',
                             '--device', 'cpu', '--threads', '1', '--max-seconds', '120'],
                            cwd=root, capture_output=True, text=True, timeout=180,
                            env={**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                                 'OPENBLAS_NUM_THREADS': '1', 'POLARS_FORCE_PKG': 'compat'})
    assert result.returncode == 0, result.stdout + result.stderr
    assert read_json(output / 'execution.json')['complete']
    assert read_json(output / 'maps/complete.json')['n_images'] == 2
    assert len(pd.read_csv(output / 'robustness/summary.csv')) == 4
    assert len(list((output / 'maps/figures').glob('*.png'))) == 2
