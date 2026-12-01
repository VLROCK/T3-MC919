"""Frozen V3.1 inference: runtime IDs, own layout models, no labels or training."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_package(root):
    root = Path(root).resolve()
    bundle = json.loads((root / 'bundle.json').read_text(encoding='utf-8'))
    if bundle.get('kind') != 'kaggle_matching_v31' or bundle.get('schema_version') != 31:
        raise ValueError('Use the V3.1 package, not a V1/V2/V3 archive.')
    for name, expected in bundle['sha256'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha256(path) != expected:
            raise ValueError(f'Missing or changed artifact: {name}')
    chosen = bundle['selection']
    if chosen['schema'] != 31 or chosen['variant'] != 'selective' or chosen['effective_matching']['neighbors'] != 5:
        raise ValueError('Expected the frozen validation-selected V3.1 selective policy.')
    for task in ('panel', 'text'):
        relative = f'model/{task}/run/weights/best.pt'
        if bundle['sha256'].get(relative) != chosen['source_models'][task]:
            raise ValueError(f'Wrong validation-selected {task} checkpoint.')
    if not bundle['sha256'] or 'src/forgery/matching_v31.py' not in bundle['sha256']:
        raise ValueError('Incomplete V3.1 source inventory.')
    return bundle


def image_inventory(folder, sample_submission):
    suffixes = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp'}
    paths = sorted(p for p in Path(folder).rglob('*') if p.is_file() and p.suffix.lower() in suffixes)
    lookup = {p.stem: p for p in paths}
    if not paths or len(lookup) != len(paths):
        raise ValueError('Runtime images must have nonempty, unique filename stems.')
    with Path(sample_submission).open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['case_id', 'annotation']:
            raise ValueError('Unexpected sample submission columns.')
        ids = [row['case_id'] for row in reader]
    if len(ids) != len(set(ids)) or set(ids) != set(lookup):
        raise ValueError('Sample IDs do not match ALL runtime images; no partial submission is allowed.')
    return [lookup[case_id] for case_id in ids]


def predict_masks(image, layout, cfg):
    """Run exactly the selected branch; other fixed experimental policies are unused."""
    import numpy as np
    from forgery import matching_v3 as base, matching_v31 as matching
    points, descriptors, extraction = base.extract_features(image, cfg)
    allowed = base.valid_mask(layout, image.shape[:2])
    h, w = image.shape[:2]
    x = np.clip(np.rint(points[:, 0]).astype(int), 0, w - 1)
    y = np.clip(np.rint(points[:, 1]).astype(int), 0, h - 1)
    keep = allowed[y, x]
    points, descriptors = points[keep], np.ascontiguousarray(descriptors[keep])
    ids, distances = matching.neighbor_search(descriptors, cfg)
    pairs, candidate_stats = matching.candidates(ids, distances, points, image.shape[:2], cfg)
    records, fits = matching.robust_clusters(points, pairs['selective'], image.shape[:2], layout, cfg, 'selective')
    masks, post = matching.masks(records, image.shape[:2], layout, cfg, 'selective')
    return masks, {'extraction': extraction, 'candidates': candidate_stats['selective'], 'fits': fits, 'postprocess': post}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--images', type=Path)
    parser.add_argument('--sample-submission', type=Path)
    parser.add_argument('--output', type=Path, default=Path('/kaggle/working/submission.csv'))
    parser.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='cuda')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--max-seconds', type=float, default=13800)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args(argv)
    root = args.package.resolve()
    bundle = verify_package(root)
    if args.verify_only:
        print('V3.1 selective package/checkpoint hashes verified. No inference performed.')
        return
    if not args.images or not args.sample_submission or args.threads < 1 or args.max_seconds <= 0:
        parser.error('Images, sample submission and positive threads/time are required.')
    paths = image_inventory(args.images, args.sample_submission)
    for suffix in ('.csv', '.provenance.json', '.diagnostics.json'):
        if args.output.with_suffix(suffix).exists():
            raise FileExistsError(f'Preserve existing output: {args.output.with_suffix(suffix)}')
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = str(args.threads)
    os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', YOLO_AUTOINSTALL='False',
                      YOLO_OFFLINE='True', POLARS_FORCE_PKG='compat')
    os.environ.setdefault('YOLO_CONFIG_DIR', str(args.output.parent / '.ultralytics_v31'))
    os.environ.setdefault('MPLCONFIGDIR', str(args.output.parent / '.matplotlib_v31'))
    sys.path.insert(0, str(root / 'src'))
    import cv2
    import torch
    from forgery.data import load_rgb
    from forgery.detectors_v3 import LayoutPredictor
    from forgery.matching_v31 import configuration
    from forgery.metrics import encode_masks
    from forgery.cli import write_json
    from forgery.v3_artifacts import environment
    cv2.setNumThreads(args.threads)
    torch.set_num_threads(args.threads)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Enable a Kaggle GPU accelerator or explicitly choose --device cpu.')
    device = '0' if args.device != 'cpu' and torch.cuda.is_available() else 'cpu'
    selected = bundle['selection']
    cfg = configuration(selected['effective_matching'])
    if cfg != selected['effective_matching']:
        raise ValueError('Effective frozen matching configuration changed.')
    started = time.perf_counter()
    predictor = LayoutPredictor(root / 'model/panel', root / 'model/text', selected['source_config'], device)
    if predictor.provenance != selected['source_models']:
        raise ValueError('Layout checkpoint provenance differs from V3.1 selection.')
    rows, diagnostics = [], []
    for i, path in enumerate(paths, 1):
        if time.perf_counter() - started > args.max_seconds:
            raise TimeoutError('Inference budget exceeded; no partial submission is emitted.')
        begin = time.perf_counter()
        image = load_rgb(path)
        layout = predictor(image)
        masks, detail = predict_masks(image, layout, cfg)
        annotation = encode_masks(masks, image.shape[:2])
        if time.perf_counter() - started > args.max_seconds:
            raise TimeoutError('Inference budget exceeded; no partial submission is emitted.')
        rows.append({'case_id': path.stem, 'annotation': annotation})
        diagnostics.append({'case_id': path.stem, 'height': image.shape[0], 'width': image.shape[1],
                            'n_instances': len(masks), 'layout': layout, 'matching': detail,
                            'seconds': time.perf_counter() - begin})
        if i <= 3 or i % 25 == 0 or i == len(paths):
            print(f'V3.1 selective: {i}/{len(paths)} | {time.perf_counter()-started:.1f}s', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['case_id', 'annotation'])
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.output.with_suffix('.diagnostics.json'), diagnostics)
    write_json(args.output.with_suffix('.provenance.json'), {
        'kind': 'matching_v31_inference', 'selected_variant': 'selective', 'n_images': len(rows),
        'label_free_inference': True, 'evaluation_performed': False, 'id_order': 'sample_submission',
        'bundle_sha256': sha256(root / 'bundle.json'), 'source_selection_sha256': bundle['selection_sha256'],
        'model_sha256': selected['source_models'], 'sample_submission_sha256': sha256(args.sample_submission),
        'submission_sha256': sha256(args.output), 'seconds': time.perf_counter() - started,
        'environment': environment(), 'gpu': torch.cuda.get_device_name(0) if device == '0' else None,
        'n_predicted_forged': sum(row['annotation'] != 'authentic' for row in rows)})
    print(f'Saved {args.output}; Kaggle computes hidden scores. All {len(paths)} runtime images processed.')


if __name__ == '__main__':
    main()
