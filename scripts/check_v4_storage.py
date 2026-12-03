"""Small CPU-only JPEG batch probe on the same directory used by preparation."""
import argparse
from pathlib import Path
import socket
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from PIL import Image
from forgery.v4_io import jpeg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--files', type=int, default=200)
    args = p.parse_args(argv)
    if not 1 <= args.files <= 1000: raise ValueError('Use 1..1000 probe images.')
    directory = args.directory.resolve(); directory.mkdir(parents=True, exist_ok=True)
    run = uuid.uuid4().hex; rng = np.random.default_rng(2026); started = time.perf_counter()
    print(f'V4 storage probe: node={socket.gethostname()} directory={directory} images={args.files}', flush=True)
    for index in range(args.files):
        target = directory / f'.v4-probe-{run}-{index:04d}.jpg'
        try:
            image = Image.fromarray(rng.integers(0, 256, (768, 768, 3), dtype=np.uint8))
            jpeg(image, target, quality=97, context=f'storage probe {index + 1}/{args.files}')
            with Image.open(target) as check: check.load()
        finally:
            # Delete only this probe's explicitly named file, never user data.
            if target.parent != directory or not target.name.startswith(f'.v4-probe-{run}-'):
                raise ValueError('Unsafe probe cleanup target.')
            target.unlink(missing_ok=True)
        if (index + 1) % 25 == 0: print(f'JPEG probe: {index + 1}/{args.files}', flush=True)
    print(f'STORAGE_OK: {args.files} verified JPEGs in {time.perf_counter() - started:.1f}s; no GPU/training used.', flush=True)


if __name__ == '__main__': main()
