"""Explicit headnode prefetch; inference and training never download assets."""
import argparse
from pathlib import Path
import shutil
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from forgery.cli import file_hash
from forgery.v3_artifacts import read_json
from forgery.v4_common import runtime_assets, write

URLS = {
    'resnet34.pt': 'https://download.pytorch.org/models/resnet34-b627a593.pth',
    'sift_lightglue.pth': 'https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/sift_lightglue.pth',
    'aliked_lightglue.pth': 'https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/aliked_lightglue.pth',
    'aliked-n16.pth': 'https://github.com/Shiaoming/ALIKED/raw/refs/heads/main/models/aliked-n16.pth',
}
KNOWN_HASHES = {
    'resnet34.pt': 'b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f',
    'sift_lightglue.pth': '5b52b8d9982d43532dc042606b346bb9594c9f5a4bd6f64362c63866287b4ac0',
    'aliked_lightglue.pth': 'd975e965b105311a6143194852297dff4f02aea5cc2e10cecfed966ca0e22503',
    'aliked-n16.pth': '5be8704840ed662d9d8c561bf7279c222092674e7eb05fd0feab94899e9d82f2',
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, default=Path('.cache/matching_v4'))
    p.add_argument('--check-only', action='store_true'); args = p.parse_args(argv)
    if args.check_only:
        runtime_assets(args.directory); print('V4 generic assets verified offline.'); return
    args.directory.mkdir(parents=True, exist_ok=True)
    manifest = args.directory / 'assets.json'
    previous = read_json(manifest) if manifest.exists() else {}
    result = {}
    for name, url in URLS.items():
        target = args.directory / name
        if not target.exists():
            temporary = target.with_suffix(target.suffix + '.part')
            request = urllib.request.Request(url, headers={'User-Agent': 'MC919-V4-asset-prefetch'})
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(request, timeout=45) as source, temporary.open('wb') as stream:
                        shutil.copyfileobj(source, stream, 1024 * 1024)
                    break
                except (OSError, urllib.error.URLError):
                    if attempt == 2: raise
                    time.sleep(2 ** attempt)
            if temporary.stat().st_size < 10000: raise ValueError(f'Unexpected upstream asset: {name}')
            temporary.replace(target)
        actual = file_hash(target)
        if name in KNOWN_HASHES and actual != KNOWN_HASHES[name]: raise ValueError(f'Upstream checksum mismatch: {name}')
        if name in previous and previous[name]['sha256'] != actual: raise ValueError(f'Cached asset changed: {name}')
        if name == 'resnet34.pt' and not actual.startswith('b627a593'): raise ValueError('Official ResNet-34 checksum prefix mismatch.')
        result[name] = {'url': url, 'sha256': actual, 'bytes': target.stat().st_size,
                        'scope': 'generic public pretraining; not competition-trained winner weights'}
        print(f'Cached {name}: {actual}', flush=True)
    source = Path('.cache/matching_v3/yolov8s.pt')
    if not source.is_file(): raise FileNotFoundError('Run setup_matching_v3.sh first for the verified COCO weights.')
    if file_hash(source) != '1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a': raise ValueError('COCO initialization changed.')
    target = args.directory / source.name; shutil.copyfile(source, target)
    result[source.name] = {'sha256': file_hash(target), 'bytes': target.stat().st_size, 'scope': 'generic COCO'}
    write(manifest, result)
    runtime_assets(args.directory)


if __name__ == '__main__': main()
