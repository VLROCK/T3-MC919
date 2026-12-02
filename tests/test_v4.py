from argparse import Namespace
import copy
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import pytest

from forgery.cli import file_hash
from forgery.v3_artifacts import read_json
from forgery.v4_common import config, protect_output, seal, VARIANTS
from forgery.v4_data import prepare, verify_data, corrupt_view, synthetic_blot
from forgery.v4_matching import (retrieve, verify_pair, aligned_agreement, refine_record,
                                region_candidates, baseline_records)
from forgery import matching_v3 as base, matching_v31 as v31

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg(): return copy.deepcopy(config(ROOT / 'configs/pipeline_v4.yaml'))


def test_retrieval_rejects_identity_and_overlapping_tiles_but_keeps_disjoint_same_panel(cfg):
    regions = [{'box': box, 'domain': 'microscopy', 'kind': 'tile', 'panel': 0} for box in
               [[0, 0, 100, 100], [2, 2, 102, 102], [140, 0, 240, 100]]]
    result = retrieve(regions, np.ones((3, 4)), cfg['retrieval'])
    assert {(a, b) for a, b, _ in result} == {(0, 2), (1, 2)}
    assert all(a != b for a, b, _ in result)
    regions[2]['domain'] = 'blot'
    assert retrieve(regions, np.ones((3, 4)), cfg['retrieval']) == []


def test_geometry_verifies_translation_reflection_and_rejects_identity_or_collinear(cfg):
    rng = np.random.default_rng(123); a = rng.uniform(20, 70, (30, 2)).astype(np.float32)
    p = cfg['pair_matching']
    record = verify_pair(a, a + [150, 10], (200, 300), p)
    assert record is not None
    np.testing.assert_allclose(record.source @ record.matrix[:, :2].T + record.matrix[:, 2], record.target, atol=.01)
    assert verify_pair(a, a.copy(), (200, 300), p) is None
    b = a.copy(); b[:, 0] = 250 - b[:, 0]
    assert verify_pair(a, b, (200, 300), p) is not None
    line = np.stack([np.arange(30), np.arange(30)], axis=1).astype(np.float32)
    assert verify_pair(line, line + [100, 0], (200, 300), p) is None


def test_dense_refinement_uses_correspondence_and_does_not_match_zero_padding(cfg):
    rng = np.random.default_rng(91); image = rng.integers(0, 256, (100, 240, 3), np.uint8)
    image[20:80, 140:200] = image[20:80, 20:80]
    mask = np.zeros(image.shape[:2], bool); mask[30:70, 150:190] = True
    matrix = np.array([[1., 0, 120], [0, 1, 0]])
    supported, detail = aligned_agreement(image, mask, matrix, cfg['refinement'])
    assert supported.sum() > .9 * mask.sum()
    invalid, _ = aligned_agreement(image, mask, np.array([[1., 0, 2000], [0, 1, 0]]), cfg['refinement'])
    assert not invalid.any()


def test_baseline_branch_matches_frozen_selected_geometry(cfg):
    rng = np.random.default_rng(88); image = np.full((150, 320, 3), 120, np.uint8)
    tile = rng.integers(0, 256, (70, 70, 3), np.uint8)
    image[30:100, 20:90] = tile; image[30:100, 210:280] = tile
    layout = {'panels': [], 'graphs': [], 'text': [], 'domain_proxies': []}
    gc = v31.configuration({'max_features': 1600, 'local_trials': 3})
    records, _ = baseline_records(image, layout, gc)
    p, d, _ = base.extract_features(image, gc)
    branches, _ = v31.evidence(p, d, image.shape[:2], layout, gc)
    actual, _ = base.masks_from_clusters(records, image.shape[:2], layout, gc)
    expected, _ = v31.masks(branches['selective'], image.shape[:2], layout, gc, 'selective')
    assert len(actual) > 0 and len(actual) == len(expected)
    assert all(np.array_equal(a, b) for a, b in zip(actual, expected))


def test_preparation_is_train_only_disjoint_resumable_and_tamper_checked(tmp_path, cfg):
    raw = tmp_path / 'raw'; raw.mkdir(); rows = []
    for i in range(12):
        path = raw / f'{i}.png'; image = np.random.default_rng(i).integers(0, 256, (96, 128, 3), np.uint8)
        Image.fromarray(image).save(path)
        rows.append(dict(image_id=str(i), case_id=str(i), group_id=f'g{i}', split='train', image_path=path.name,
                         mask_path='', mask_sha256='', label=0, width=128, height=96, sha256=file_hash(path), pixel_sha256='a' * 64))
    manifest = tmp_path / 'train.csv'; pd.DataFrame(rows).to_csv(manifest, index=False)
    cfg['data'].update(synthetic_blots=2, max_source_panels=1, crop_side=128)
    cfg['detectors'].update(panel_train_images=2, panel_val_images=2, lane_train_images=2, lane_val_images=2, image_size=256)
    out = tmp_path / 'prepared'; prepare(raw, manifest, cfg, out)
    corpus = verify_data(out)
    assert set(corpus.loc[corpus.partition == 'train', 'group_id']).isdisjoint(corpus.loc[corpus.partition == 'val', 'group_id'])
    assert (out / 'review.html').is_file()
    marker = file_hash(out / 'complete.json'); prepare(raw, manifest, cfg, out)
    assert file_hash(out / 'complete.json') == marker
    path = out / corpus.iloc[0].path; path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Changed prepared'): verify_data(out)
    frame = pd.read_csv(manifest); frame['split'] = 'test'; frame.to_csv(manifest, index=False)
    with pytest.raises(ValueError, match='canonical train'): prepare(raw, manifest, cfg, tmp_path / 'bad')


@pytest.mark.neural
def test_contrastive_objective_ignores_same_group_other_crop_and_backpropagates():
    import torch
    from forgery.v4_learning import contrastive_loss, build_embedder
    torch.set_num_threads(2)
    z = torch.randn(6, 16, requires_grad=True)
    ids = torch.tensor([0, 0, 1, 1, 2, 2]); groups = torch.tensor([5, 5, 5, 5, 9, 9])
    loss = contrastive_loss(z, ids, groups); assert torch.isfinite(loss)
    loss.backward(); assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0
    model = build_embedder(32); output = model(torch.randn(4, 3, 32, 32))
    assert output.shape == (4, 32)


def test_v4_cache_resume_shards_analysis_and_no_test_read(tmp_path, cfg, monkeypatch):
    from forgery import pipeline_v4 as pipeline
    raw = tmp_path / 'raw'; raw.mkdir(); splits = tmp_path / 'splits'; splits.mkdir()
    rows = []
    for i, label in enumerate([0, 1]):
        image = np.random.default_rng(i).integers(0, 256, (32, 64, 3), np.uint8)
        Image.fromarray(image).save(raw / f'{i}.png'); mask = np.zeros((32, 64), np.uint8); mask[8:24, 10:35] = 1
        np.save(raw / f'{i}.npy', mask)
        rows.append(dict(image_id=str(i), case_id=str(i), group_id=str(i), split='val', label=label, width=64, height=32,
            image_path=f'{i}.png', mask_path=f'{i}.npy' if label else '', sha256=file_hash(raw / f'{i}.png')))
    frame = pd.DataFrame(rows); manifest = splits / 'val.csv'; frame.to_csv(manifest, index=False)
    (splits / 'test.csv').write_text('reserved metadata only; never opened for images', encoding='utf-8')
    args = Namespace(output_dir=tmp_path / 'v4', parent_v31=tmp_path / 'parent', parent_v3=tmp_path / 'old',
                     config=ROOT / 'configs/pipeline_v4.yaml', split_dir=splits, data_root=raw, assets=tmp_path / 'assets',
                     device='cpu', shards=2, shard=0)
    args.assets.mkdir(); (args.assets / 'assets.json').write_text('{}')
    (args.parent_v31 / 'reports').mkdir(parents=True); (args.parent_v31 / 'reports/selected.json').write_text('{}')
    monkeypatch.setattr(pipeline, 'context', lambda a: (cfg, {}))
    monkeypatch.setattr(pipeline, 'models', lambda a: {'verified': 'fixture'})
    monkeypatch.setattr(pipeline, 'datasets', lambda a: [('val', raw, manifest, frame)])
    calls = []
    def engine(rgb):
        calls.append(rgb.copy()); masks = [np.zeros(rgb.shape[:2], bool)]; masks[0][8:24, 10:35] = True
        return {v: masks for v in VARIANTS}, {'n_pairs': 1}
    monkeypatch.setattr(pipeline, 'predictor', lambda *a: engine)
    for shard in range(2): args.shard = shard; pipeline.infer(args)
    assert len(calls) == 2
    pipeline.infer(args); assert len(calls) == 2
    pipeline.analyze(args)
    assert read_json(args.output_dir / 'reports/complete.json')['complete']
    assert not (splits / '.holdout-used.json').exists()
    path = next((args.output_dir / 'predictions/val').glob('[0-9a-f]' * 64 + '.json'))
    record = read_json(path); record['payload']['predictions']['v4_full'] = 'authentic'
    from forgery.v4_common import write
    write(path, record)
    with pytest.raises(ValueError): pipeline.gather(args, 'val', frame)


def test_preserves_parent_directories_and_refuses_changed_signature(tmp_path):
    for out in (tmp_path / 'old', tmp_path / 'old/new', tmp_path):
        with pytest.raises(ValueError): protect_output(out, [tmp_path / 'old'])
    seal(tmp_path / 'new', {'a': 1})
    with pytest.raises(ValueError, match='Changed inputs'): seal(tmp_path / 'new', {'a': 2})


def test_selected_variant_equals_its_full_ablation_and_skips_unused_retrieval(cfg, monkeypatch):
    from forgery import v4_inference as module
    from forgery.v4_inference import Predictor
    rng = np.random.default_rng(89); image = rng.integers(0, 256, (96, 220, 3), np.uint8)
    image[20:70, 140:190] = image[20:70, 20:70]
    points = np.array([[25, 25], [65, 25], [65, 65], [25, 65]], np.float32)
    record = base.Cluster(points, points + [120, 0], np.array([[1., 0, 120], [0, 1, 0]]))
    layout = {'panels': [], 'graphs': [], 'text': [], 'domain_proxies': [], 'typed_panels': [], 'lanes': []}
    engine = Predictor.__new__(Predictor); engine.cfg = cfg; engine.geometry = base.configuration()
    engine.layout = lambda rgb: (layout, layout)
    monkeypatch.setattr(module, 'baseline_records', lambda *a: ([record], {}))
    monkeypatch.setattr(module, 'region_candidates', lambda *a: [])
    engine.embed = lambda *a: np.empty((0, cfg['embedding']['dimension']), np.float32)
    all_branches, _ = engine(image)
    for variant in VARIANTS:
        masks, _ = engine(image, variant)
        assert len(masks) == len(all_branches[variant])
        assert all(np.array_equal(a, b) for a, b in zip(masks, all_branches[variant]))
    engine.embed = lambda *a: pytest.fail('Selected control/refinement-only inference must skip embedding models.')
    engine(image, 'v31_control'); engine(image, 'v4_no_retrieval')


def test_kaggle_package_verification_rejects_tampering_and_escaping_paths(tmp_path):
    import importlib.util
    import hashlib
    from forgery.v4_common import write
    spec = importlib.util.spec_from_file_location('v4_package_test', ROOT / 'kaggle/predict_kaggle_v4.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    data = tmp_path / 'weight.pt'; data.write_bytes(b'engineering fixture')
    bundle = {'kind': 'kaggle_v4', 'sha256': {'weight.pt': hashlib.sha256(data.read_bytes()).hexdigest()}}
    write(tmp_path / 'bundle.json', bundle); module.verify_package(tmp_path)
    data.write_bytes(b'changed')
    with pytest.raises(ValueError, match='artifact'): module.verify_package(tmp_path)
    bundle['sha256'] = {'../outside': 'a' * 64}; write(tmp_path / 'bundle.json', bundle)
    with pytest.raises(ValueError, match='artifact'): module.verify_package(tmp_path)


def test_export_includes_models_and_runtime_but_no_training_data(tmp_path):
    import importlib.util
    import zipfile
    from forgery.v4_common import write, sources
    from forgery.v3_artifacts import sources as old_sources
    spec = importlib.util.spec_from_file_location('v4_export_test', ROOT / 'scripts/export_kaggle_v4.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    experiment, parent, v31dir, assets = [tmp_path / name for name in ('new', 'old', 'v31', 'assets')]
    hashes = {}
    for name in ('panel', 'lane', 'embedding_visual', 'embedding_blot'):
        directory = experiment / 'models' / name; directory.mkdir(parents=True)
        checkpoint = directory / 'best.pt'; checkpoint.write_bytes(b'fixture ' + name.encode())
        hashes[name] = file_hash(checkpoint)
        write(directory / 'complete.json', {'complete': True, 'checkpoint_sha256': hashes[name]})
    old_hashes = {}
    for task in ('panel', 'text'):
        directory = parent / 'detectors' / task; checkpoint = directory / 'run/weights/best.pt'
        checkpoint.parent.mkdir(parents=True); checkpoint.write_bytes(b'old fixture ' + task.encode())
        old_hashes[task] = file_hash(checkpoint)
        write(directory / 'training.json', {'complete': True, 'task': task, 'checkpoint_sha256': old_hashes[task],
                                            'signature': {'sources': old_sources()}})
    write(v31dir / 'reports/selected.json', {'source_models': old_hashes})
    selected = {'variant': 'v4_full', 'sources': sources(), 'models': hashes,
                'parent_selection_sha256': file_hash(v31dir / 'reports/selected.json')}
    write(experiment / 'reports/selected.json', selected)
    write(experiment / 'reports/complete.json', {'complete': True, 'selected_sha256': file_hash(experiment / 'reports/selected.json')})
    write(assets / 'assets.json', {})
    path = tmp_path / 'package.zip'; module.export(path, experiment, parent, v31dir, assets, wheels=False)
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        assert 'models/embedding_blot/best.pt' in names and 'predict_kaggle_v4.py' in names
        assert 'parent_v3/detectors/text/training.json' in names
        assert not any(name.startswith(('data/', 'splits/', 'predictions/')) for name in names)
