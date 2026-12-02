"""Offline, label-free V4 prediction. Install bundled wheels before running."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('POLARS_FORCE_PKG', 'compat')


def verify_package(package):
    root = Path(package).resolve()
    bundle = json.loads((root / 'bundle.json').read_text(encoding='utf-8'))
    if bundle.get('kind') != 'kaggle_v4': raise ValueError('Wrong package kind.')
    for relative, expected in bundle['sha256'].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Changed/unsafe V4 package artifact: {relative}')
    return bundle


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--sample-submission', type=Path)
    p.add_argument('--output', type=Path, default=Path('/kaggle/working/submission.csv'))
    p.add_argument('--device', default='cuda'); p.add_argument('--threads', type=int, default=4)
    a = p.parse_args(argv); root = a.package.resolve(); bundle = verify_package(root)
    sys.path.insert(0, str(root / 'src'))
    import cv2
    import pandas as pd
    import torch
    cv2.setNumThreads(a.threads); torch.set_num_threads(a.threads)
    from forgery.data import load_rgb
    from forgery.metrics import encode_masks
    from forgery.v3_artifacts import read_json, environment
    from forgery.v4_common import write, runtime_environment
    from forgery.v4_inference import Predictor
    for name in ('numpy', 'scipy', 'scikit-learn', 'cv2', 'ultralytics', 'kornia', 'kornia-rs', 'lightglue'):
        if runtime_environment()[name] != bundle['environment'][name]: raise ValueError(f'Install the bundled runtime: {name} differs.')
    selected, parent = read_json(root / 'selection.json'), read_json(root / 'selection_v31.json')
    engine = Predictor(selected['config'], root / 'parent_v3', parent, root / 'models', root / 'assets', a.device)
    files = sorted(p for p in a.images.rglob('*') if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.tif', '.tiff'))
    mapping = {}
    for path in files:
        if path.stem in mapping: raise ValueError(f'Duplicate inference ID: {path.stem}')
        mapping[path.stem] = path
    if a.sample_submission:
        sample = pd.read_csv(a.sample_submission, dtype={'case_id': str})
        ids = sample.case_id.tolist()
        if len(ids) != len(set(ids)) or set(ids) != set(mapping): raise ValueError('Submission/image IDs do not match.')
    else: ids = sorted(mapping)
    if not ids: raise ValueError('No inference images.')
    rows = []; started = time.perf_counter()
    for index, key in enumerate(ids):
        image = load_rgb(mapping[key]); masks, _ = engine(image, selected['variant'])
        rows.append({'case_id': key, 'annotation': encode_masks(masks, image.shape[:2])})
        if (index + 1) % 10 == 0 or index + 1 == len(ids): print(f'V4 inference {index + 1}/{len(ids)}', flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(a.output, index=False)
    write(a.output.with_suffix('.provenance.json'), {'kind': 'V4 label-free inference', 'n_images': len(ids),
        'variant': selected['variant'], 'selection_sha256': bundle['selection_sha256'], 'weights': bundle['weights'],
        'seconds': time.perf_counter() - started, 'environment': runtime_environment(), 'evaluation_performed': False,
        'submission_sha256': hashlib.sha256(a.output.read_bytes()).hexdigest()})
    print(f'Saved {a.output}. Kaggle computes hidden-test scores separately.')


if __name__ == '__main__': main()
