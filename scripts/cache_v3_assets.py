"""Explicit headnode download of generic COCO weights/font + pinned DBNet.

All hashes below were verified from upstream assets. No competition-trained
third-party weight is accepted. Jobs never call this downloader.
"""
import argparse
from pathlib import Path
import sys
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from forgery.cli import file_hash,write_json
from forgery.detectors_v3 import ASSET_ROOT

ASSETS={
    'yolov8s.pt':('https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt',22588772,'1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a'),
    'yolov8n.pt':('https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt',6549796,'f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36'),
    'Arial.ttf':('https://github.com/ultralytics/assets/releases/download/v0.0.0/Arial.ttf',773236,'525979822591a3447cfc49d943d6f7683508e25543407871c0ed8fed05fd2bd9')}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check-only',action='store_true');a=p.parse_args(argv)
    ASSET_ROOT.mkdir(parents=True,exist_ok=True);records={}
    for name,(url,size,sha) in ASSETS.items():
        path=ASSET_ROOT/name
        if not path.exists():
            if a.check_only:raise FileNotFoundError(f'Missing {path}; run bash scripts/setup_matching_v3.sh on headnode.')
            temporary=path.with_suffix(path.suffix+'.part')
            with urllib.request.urlopen(url,timeout=90) as source,temporary.open('wb') as target:
                while block:=source.read(1024*1024):target.write(block)
            if temporary.stat().st_size!=size or file_hash(temporary)!=sha:raise ValueError(f'Upstream asset checksum failed: {name}')
            temporary.replace(path)
        if path.stat().st_size!=size or file_hash(path)!=sha:raise ValueError(f'Cached generic asset changed: {path}')
        records[name]={'url':url,'bytes':size,'sha256':sha,'scope':'generic public asset, no Recod.ai training'}
    # Prevent automatic font download when ultralytics validates a data YAML.
    import shutil
    fontdir=ASSET_ROOT/'ultralytics/Ultralytics';fontdir.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(ASSET_ROOT/'Arial.ttf',fontdir/'Arial.ttf')
    write_json(ASSET_ROOT/'assets.json',records)
    from forgery.text_regions import prefetch_text_model,check_cached_text_model
    info=check_cached_text_model() if a.check_only else prefetch_text_model()
    print('Verified generic YOLO initialization, Arial and DBNet:',info['sha256'] if 'sha256' in info else 'OK')


if __name__=='__main__':main()
