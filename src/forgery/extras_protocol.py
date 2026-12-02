"""Fixed validation-only robustness protocol; original-resolution GT is unchanged."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image

from .cli import file_hash, write_json
from .data import load_rgb, resolve_path
from .metrics import OfficialEvaluator, encode_masks, validate_annotation
from .v3_artifacts import digest, read_json


def select_subset(frame, samples=64, seed=2026):
    if set(frame.split) != {'val'}:
        raise ValueError('Extras accept the canonical validation partition only; never test/train/diagnostic.')
    if samples < 2 or samples > 128 or samples % 2:
        raise ValueError('Use an even sample count in 2..128.')
    ordered = frame.copy()
    ordered['_order'] = ordered.image_id.map(lambda name: hashlib.sha256(f'extras:{seed}:{name}'.encode()).hexdigest())
    groups = []
    for label in (0, 1):
        available = ordered[ordered.label == label].sort_values(['_order', 'image_id'])
        if len(available) < samples // 2:
            raise ValueError('Insufficient validation examples in a class.')
        groups.append(available.head(samples // 2))
    return pd.concat(groups, ignore_index=True).drop(columns='_order')


def conditions(config):
    result = [{'name': 'clean', 'family': 'clean', 'value': 0}]
    for value in config['jpeg_qualities']:
        if type(value) is not int or not 1 <= value <= 100:
            raise ValueError('JPEG quality must be an integer in 1..100.')
        result.append({'name': f'jpeg_q{value}', 'family': 'jpeg', 'value': value})
    for value in config['resize_scales']:
        if not 0 < float(value) < 1:
            raise ValueError('Resize scales must be strictly between 0 and 1.')
        result.append({'name': 'resize_' + f'{float(value):g}'.replace('.', 'p'), 'family': 'resize', 'value': float(value)})
    for value in config['noise_sigmas']:
        if not 0 < float(value) <= 64:
            raise ValueError('Noise sigma must be in (0,64] on the 0..255 RGB scale.')
        result.append({'name': 'noise_s' + f'{float(value):g}'.replace('.', 'p'), 'family': 'noise', 'value': float(value)})
    if len(result) > 10 or len({item['name'] for item in result}) != len(result):
        raise ValueError('Use at most ten distinct conditions, including clean.')
    return result


def corrupt(image, condition, image_id, seed):
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Expected uint8 RGB.')
    family, value = condition['family'], condition['value']
    if family == 'clean':
        return image.copy()
    if family == 'jpeg':
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format='JPEG', quality=int(value), subsampling=2,
                                    optimize=False, progressive=False)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return np.array(decoded.convert('RGB'))
    if family == 'resize':
        height, width = image.shape[:2]
        small = Image.fromarray(image).resize((max(1, round(width * value)), max(1, round(height * value))),
                                              Image.Resampling.LANCZOS)
        # Down/up isolates information loss while keeping GT geometry and tiny instances intact.
        return np.array(small.resize((width, height), Image.Resampling.BICUBIC))
    if family == 'noise':
        raw = hashlib.sha256(f'extras:{seed}:noise:{image_id}'.encode()).digest()
        rng = np.random.default_rng(int.from_bytes(raw[:8], 'little'))
        # Same standard-normal realization across severities of each image.
        noisy = image.astype(np.float32) + rng.standard_normal(image.shape, dtype=np.float32) * value
        return np.rint(np.clip(noisy, 0, 255)).astype(np.uint8)
    raise ValueError('Unknown corruption family.')


def paired_interval(frame, delta, draws=2000, seed=2026):
    groups = pd.Categorical(frame.group_id).codes
    count = int(groups.max()) + 1
    totals = np.bincount(groups, weights=delta)
    sizes = np.bincount(groups)
    multiplicities = np.random.default_rng(seed).multinomial(count, np.full(count, 1 / count), size=draws)
    means = multiplicities @ totals / (multiplicities @ sizes)
    lo, hi = np.quantile(means, [.025, .975])
    return {'delta_S': float(np.mean(delta)), 'delta_ci95_low': float(lo), 'delta_ci95_high': float(hi),
            'bootstrap_groups': count, 'bootstrap_draws': draws}


def cache_path(output, condition, image_id):
    return Path(output) / 'prediction_cache' / condition / (digest(str(image_id)) + '.json')


def cached_prediction(path, signature_id):
    value = read_json(path)
    if value.get('payload_sha256') != digest(value['payload']) or value['payload'].get('signature') != signature_id:
        raise ValueError(f'Changed or stale extra prediction: {path}')
    return value['payload']


def predictions(frame, data_root, predictor, output, variants, seed, signature_id, deadline=float('inf')):
    """Only RGB reaches the predictor; labels and GT are reserved for scoring."""
    for row in frame.itertuples(index=False):
        image = None
        for condition in variants:
            if time.monotonic() >= deadline:
                raise TimeoutError('Extras time budget reached; rerun the same job to resume its prediction cache.')
            path = cache_path(output, condition['name'], row.image_id)
            if path.exists():
                record = cached_prediction(path, signature_id)
                if (record['image_id'] != row.image_id or record['original_sha256'] != row.sha256
                        or record['condition'] != condition):
                    raise ValueError('Extra cache/image identity changed.')
                continue
            if image is None:
                image = load_rgb(resolve_path(data_root, row.image_path))
            changed = corrupt(image, condition, row.image_id, seed)
            started = time.perf_counter()
            masks, layout = predictor(changed)
            annotation = encode_masks(masks, image.shape[:2])
            payload = {'signature': signature_id, 'image_id': row.image_id, 'original_sha256': row.sha256,
                       'condition': condition, 'rgb_sha256': hashlib.sha256(changed.tobytes()).hexdigest(),
                       'annotation': annotation, 'n_instances': len(masks), 'layout': layout,
                       'seconds': time.perf_counter() - started}
            write_json(path, {'payload': payload, 'payload_sha256': digest(payload)})
        print(f'Extras predictions: {row.image_id} ({len(variants)} conditions cached)', flush=True)


def union(annotation, shape):
    masks = validate_annotation(annotation, shape)
    return np.logical_or.reduce(masks) if masks else np.zeros(shape, bool)


def summarize(frame, data_root, output, variants, signature_id, draws=2000, seed=2026, deadline=float('inf')):
    evaluator = OfficialEvaluator(frame, Path(data_root))
    reports = Path(output) / 'robustness'
    reports.mkdir(exist_ok=True)
    rows, all_per_image, reference = [], [], None
    for condition in variants:
        if time.monotonic() >= deadline:
            raise TimeoutError('Budget reached during scoring. Cached predictions are preserved for resume.')
        records = [cached_prediction(cache_path(output, condition['name'], image_id), signature_id) for image_id in frame.image_id]
        if any(record['condition'] != condition or record['image_id'] != image_id
               for record, image_id in zip(records, frame.image_id)):
            raise ValueError('Extra prediction is stored under the wrong condition/image.')
        annotations = {record['image_id']: record['annotation'] for record in records}
        metrics = evaluator.score(annotations)
        per = pd.DataFrame(metrics.pop('per_image')).merge(frame[['image_id', 'group_id']], on='image_id', validate='one_to_one')
        per = per.set_index('image_id').loc[frame.image_id].reset_index()
        if reference is None:
            reference = per.copy()
        delta = per.score.to_numpy() - reference.score.to_numpy()
        clean_records = [cached_prediction(cache_path(output, 'clean', image_id), signature_id) for image_id in frame.image_id]
        ious, nonempty = [], []
        for row, record, clean in zip(frame.itertuples(index=False), records, clean_records):
            first = union(clean['annotation'], (row.height, row.width))
            second = union(record['annotation'], (row.height, row.width))
            area = int((first | second).sum())
            ious.append(float((first & second).sum() / area) if area else 1.)
            nonempty.append(bool(area))
        per['condition'] = condition['name']
        per['n_pred'] = [record['n_instances'] for record in records]
        per['seconds'] = [record['seconds'] for record in records]
        per['union_iou_with_clean'] = ious
        per['nonempty_clean_or_corrupt'] = nonempty
        per['same_detection_as_clean'] = per.predicted_label.to_numpy() == reference.predicted_label.to_numpy()
        per['delta_score'] = delta
        all_per_image.append(per)
        matrix = metrics.pop('confusion_matrix')
        metrics.pop('confusion_matrix_labels')
        rows.append({**condition, **metrics, **paired_interval(frame, delta, draws, seed),
                     'TN': matrix[0][0], 'FP': matrix[0][1], 'FN': matrix[1][0], 'TP': matrix[1][1],
                     'detection_changes': int((~per.same_detection_as_clean).sum()),
                     'mean_union_iou_with_clean_nonempty': float(np.mean(np.array(ious)[nonempty])) if any(nonempty) else None,
                     'mean_seconds': float(per.seconds.mean()), 'p95_seconds': float(per.seconds.quantile(.95))})
    summary = pd.DataFrame(rows)
    details = pd.concat(all_per_image, ignore_index=True)
    summary.to_csv(reports / 'summary.csv', index=False)
    details.to_csv(reports / 'per_image.csv', index=False)
    write_json(reports / 'complete.json', {'complete': True, 'signature': signature_id, 'n_images': len(frame),
               'n_conditions': len(variants), 'GT_geometry': 'original, unchanged for every condition',
               'summary_sha256': file_hash(reports / 'summary.csv'),
               'per_image_sha256': file_hash(reports / 'per_image.csv'),
               'bootstrap_note': 'paired case-group bootstrap, descriptive validation intervals; no tuning',
               'timing_scope': 'pipeline + official RLE; excludes image I/O, corruption creation and GT scoring',
               'local_test_evaluated': False, 'training_performed': False})
    return summary, details
