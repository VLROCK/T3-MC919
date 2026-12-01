"""Cheap headnode checks; never allocate GPU, train or read test images/masks."""
from pathlib import Path
import os
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from forgery.cli import read_config,file_hash
from forgery.data import load_manifest,audit_splits
from forgery.detectors_v3 import offline_settings
from forgery.matching_v3 import configuration


def main():
    configuration(read_config(os.environ.get('V3_CONFIG','configs/matching_v3.yaml')))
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
    import torch,torchvision,polars,psutil,requests,thop  # noqa: F401
    print('V3 preflight OK. Split metadata only; no GPU allocation or test evaluation.')


if __name__=='__main__':main()
