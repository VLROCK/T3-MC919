"""Isolated V4 provenance, atomic writes and train/development scope guards."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np

from .cli import file_hash, read_config
from .data import load_manifest
from .v3_artifacts import digest, environment, read_json

ROOT = Path(__file__).resolve().parents[2]
DOMAINS = ('microscopy', 'blot', 'macroscopy', 'graph', 'unknown')
VARIANTS = ('v31_control', 'v4_no_retrieval', 'v4_no_lanes', 'v4_no_refine', 'v4_full')


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.part', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write(raw)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def sources():
    from .pipeline_v31 import implementation
    files = sorted(Path(__file__).parent.glob('*v4*.py'))
    return {**{'parent/' + k: v for k, v in implementation().items()},
            **{p.name: file_hash(p) for p in files}}


def checked_frame(manifest, scope):
    frame = load_manifest(manifest)
    if set(frame.split) != {scope}:
        raise ValueError(f'Expected canonical {scope}, found {set(frame.split)}: {manifest}')
    return frame


def config(path):
    cfg = read_config(path)
    if cfg.get('version') != 4: raise ValueError('Use the independent V4 configuration.')
    for key in ('batch', 'epochs', 'steps_per_epoch', 'size', 'dimension'):
        if cfg['embedding'][key] < 1: raise ValueError(f'Invalid embedding {key}.')
    if cfg['embedding']['batch'] < 2: raise ValueError('Contrastive training needs >=2 sources.')
    if cfg['refinement']['window'] < 3 or cfg['refinement']['window'] % 2 != 1:
        raise ValueError('Refinement window must be odd and >=3.')
    return cfg


def seal(directory, signature):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'signature.json'
    value = {'signature': signature, 'digest': digest(signature)}
    if path.exists() and read_json(path) != value:
        raise ValueError(f'Changed inputs/configuration/sources: use a new V4 output directory: {directory}')
    if not path.exists(): write(path, value)
    return value['digest']


def save_torch(path, value):
    import torch
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.part')
    torch.save(value, temporary); os.replace(temporary, path)


def seed_all(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def runtime_assets(directory):
    directory = Path(directory); meta = read_json(directory / 'assets.json')
    for name, record in meta.items():
        if file_hash(directory / name) != record['sha256']:
            raise ValueError(f'Changed/missing V4 asset: {name}. Run setup_v4.sh on the headnode.')
    return meta


def parent_context(parent_v3, parent_v31, split_dir):
    from .pipeline_v31 import verify_parent_sources
    chosen = read_json(Path(parent_v31) / 'reports/selected.json')
    complete = read_json(Path(parent_v31) / 'reports/complete.json')
    if not complete.get('complete') or file_hash(Path(parent_v31) / 'reports/selected.json') != complete['selected_sha256']:
        raise ValueError('V3.1 selection is incomplete or changed.')
    actual = sources()
    if any(actual.get('parent/' + k) != v for k, v in chosen['sources'].items()):
        # Historical provenance JSON can have transport-only CRLF differences.
        verify_parent_sources({k[3:]: v for k, v in chosen['sources'].items() if k.startswith('v3/')})
        if any(actual.get('parent/' + k) != v for k, v in chosen['sources'].items() if not k.startswith('v3/')):
            raise ValueError('Frozen V3.1 sources changed.')
    if chosen['variant'] != 'selective': raise ValueError('Parent must be submitted V3.1 selective.')
    for part, key in [('val', 'validation_manifest_sha256')]:
        if file_hash(Path(split_dir) / f'{part}.csv') != chosen[key]: raise ValueError('Canonical split changed.')
    if file_hash(Path(split_dir) / 'train.csv') != chosen['source_models']['train_manifest']:
        raise ValueError('Canonical training split changed.')
    from .detectors_v3 import verify_trained
    for task in ('panel', 'text'):
        path, _ = verify_trained(Path(parent_v3) / 'detectors' / task, task)
        if file_hash(path) != chosen['source_models'][task]: raise ValueError('Parent detector changed.')
    return chosen


def protect_output(output, preserved):
    output = Path(output).resolve()
    for old in preserved:
        old = Path(old).resolve()
        if output == old or output.is_relative_to(old) or old.is_relative_to(output):
            raise ValueError('V4 must live outside preserved V3/V3.1 artifacts.')


def run_signature(cfg, **kwargs):
    return {'schema': 4, 'config': cfg, 'sources': sources(), 'environment': runtime_environment(), **kwargs}


def runtime_environment():
    value = environment()
    for name in ('kornia', 'kornia-rs', 'lightglue'):
        try: value[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: value[name] = None
    try:
        url = importlib.metadata.distribution('lightglue').read_text('direct_url.json')
        value['lightglue_commit'] = json.loads(url or '{}').get('vcs_info', {}).get('commit_id')
    except importlib.metadata.PackageNotFoundError: value['lightglue_commit'] = None
    return value
