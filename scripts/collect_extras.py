"""Collect small extra reports/plots; omit checkpoints, datasets and prediction cache."""
import argparse
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from forgery.cli import file_hash, write_json
from forgery.v3_artifacts import read_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('outputs/extras_v1'))
    parser.add_argument('--output', type=Path, default=Path('results/extras_v1'))
    args = parser.parse_args(argv)
    if not (args.source / 'execution.json').is_file():
        raise FileNotFoundError('No extra experiment execution found.')
    execution = read_json(args.source / 'execution.json')
    candidates = [(args.source / name, Path(name)) for name in ('metadata.json', 'execution.json', 'subset.csv')]
    for name in ('maps', 'robustness'):
        candidates += [(path, path.relative_to(args.source)) for path in (args.source / name).rglob('*')
                       if path.is_file() and path.suffix in {'.csv', '.json', '.png', '.pdf'}]
    candidates += [(path, Path('job_logs') / path.name) for path in (ROOT / 'logs').glob('t3-extras-*.out')]
    entries = []
    for source, relative in candidates:
        if not source.is_file() or source.stat().st_size > 20 * 1024 * 1024:
            continue
        destination = args.output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        entries.append({'path': relative.as_posix(), 'sha256': file_hash(destination)})
    write_json(args.output / 'collection.json', {'complete': bool(execution.get('complete')), 'files': entries,
               'requested_mode': execution['requested_mode'], 'weights_included': False, 'raw_data_included': False,
               'prediction_cache_included': False, 'training_performed': False, 'local_test_evaluated': False})
    print(f'Collected {len(entries)} extra reports in {args.output}; complete={execution.get("complete")}.')


if __name__ == '__main__':
    main()
