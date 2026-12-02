"""Collect small V4 evidence, excluding raw data, model weights and image caches."""
import argparse
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from forgery.cli import file_hash
from forgery.v3_artifacts import read_json
from forgery.v4_common import write


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('outputs/pipeline_v4'))
    p.add_argument('--output', type=Path, default=Path('results/pipeline_v4')); args = p.parse_args(argv)
    candidates = []
    for directory in ('reports', 'holdout', 'robustness/robustness'):
        for path in (args.source / directory).rglob('*'):
            if path.is_file() and path.suffix in ('.json', '.csv', '.png', '.pdf'):
                candidates.append((path, path.relative_to(args.source)))
    for relative in ['data/complete.json', 'data/signature.json', 'robustness/signature.json', 'robustness/subset.csv']:
        path = args.source / relative
        if path.exists(): candidates.append((path, Path(relative)))
    for model in ('panel', 'lane', 'embedding_visual', 'embedding_blot'):
        for relative in ('complete.json', 'signature.json', 'history.csv', 'initial_proxy.json', 'run/results.csv'):
            path = args.source / 'models' / model / relative
            if path.exists(): candidates.append((path, path.relative_to(args.source)))
    candidates.extend((p, Path('job_logs') / p.name) for p in Path('logs').glob('t3-v4-*.out'))
    inventory = []
    for path, relative in candidates:
        if path.stat().st_size > 50 * 1024 ** 2: raise ValueError(f'Report unexpectedly large; inspect rather than silently skipping: {path}')
        target = args.output / relative; target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, target)
        inventory.append({'path': relative.as_posix(), 'sha256': file_hash(target)})
    main_marker, robust_marker = args.source / 'reports/complete.json', args.source / 'robustness/robustness/complete.json'
    main_complete = main_marker.exists() and read_json(main_marker).get('complete', False)
    robust_complete = robust_marker.exists() and read_json(robust_marker).get('complete', False)
    write(args.output / 'collection.json', {'complete': bool(main_complete and robust_complete),
        'development_complete': bool(main_complete), 'robustness_complete': bool(robust_complete),
        'files': inventory, 'weights_included': False, 'raw_data_included': False,
        'prediction_cache_included': False, 'previous_versions_modified': False})
    print(f'V4 collected {len(inventory)} files: {args.output}; development={main_complete}, robustness={robust_complete}')


if __name__ == '__main__': main()
