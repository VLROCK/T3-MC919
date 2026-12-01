"""Cheap headnode checks; never allocate GPU, train or read test images/masks."""
from pathlib import Path
import importlib
import importlib.metadata
import os
import sys
import warnings
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from forgery.cli import read_config,file_hash
from forgery.data import load_manifest,audit_splits
from forgery.detectors_v3 import offline_settings
from forgery.matching_v3 import configuration


def check_polars_runtime():
    """Check metadata before loading native code on the older login CPU."""
    instruction='Run bash scripts/setup_matching_v3.sh to install polars[rtcompat]==1.44.2.'
    try:
        package=importlib.metadata.version('polars')
        runtime=importlib.metadata.version('polars-runtime-compat')
    except importlib.metadata.PackageNotFoundError:
        raise RuntimeError(f'Compatible Polars runtime is missing. {instruction}') from None
    if package!='1.44.2' or runtime!=package:
        raise RuntimeError(f'Polars package/runtime mismatch ({package}/{runtime}). {instruction}')
    # Match the runtime exported by submit_v3.sh for every dependent job.
    os.environ['POLARS_FORCE_PKG']='compat'
    try:
        with warnings.catch_warnings():
            # The loader warns BEFORE entering incompatible native code. Turn
            # that warning into an exception rather than risking SIGILL.
            warnings.filterwarnings('error',category=RuntimeWarning,module=r'polars\._cpu_check')
            pl=importlib.import_module('polars')
            total=pl.DataFrame({'value':[1,2,3]}).select(pl.col('value').sum()).item()
    except RuntimeWarning as error:
        raise RuntimeError(f'Polars runtime is incompatible with this CPU: {error}. {instruction}') from None
    if total!=6:raise RuntimeError('Polars compatibility smoke check failed.')
    print(f'Polars {package}: compatible runtime verified.')


def main():
    configuration(read_config(os.environ.get('V3_CONFIG','configs/matching_v3.yaml')))
    check_polars_runtime()
    offline_settings()
    split=Path(os.environ.get('SPLIT_DIR','splits'));frames={p:load_manifest(split/f'{p}.csv') for p in ('train','val','test')}
    for name,frame in frames.items():
        if set(frame.split)!={name}:raise ValueError(f'Wrong partition in {name}.csv')
    for a,b in [('train','val'),('train','test'),('val','test')]:
        if set(frames[a].group_id)&set(frames[b].group_id):raise ValueError('Split groups overlap.')
    import pandas as pd
    inventory=load_manifest(split/'manifest.csv');audit_splits(inventory)
    pd.testing.assert_frame_equal(pd.concat(frames.values()).sort_values('image_id').reset_index(drop=True),
        inventory.sort_values('image_id').reset_index(drop=True),check_dtype=False)
    data=Path(os.environ.get('DATA_ROOT','data/raw'))
    for name in ('train_images','train_masks','supplemental_images','supplemental_masks'):
        if not (data/name).is_dir():raise FileNotFoundError(f'Missing {data/name}')
    import torch,torchvision,psutil,requests,thop  # noqa: F401
    print('V3 preflight OK. Split metadata only; no GPU allocation or test evaluation.')


if __name__=='__main__':main()
