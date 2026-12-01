"""Run the exact exported V3.1 ZIP on a fixed validation subset, then bundle parity."""
import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('v31_parity_helpers', ROOT / 'scripts/kaggle_parity.py')
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)


def run(package, directory, output_dir, transfer, device='cuda'):
    helpers.verify_input(directory)
    output_dir.mkdir(parents=True, exist_ok=False)
    output = output_dir / 'cluster.csv'
    with tempfile.TemporaryDirectory(prefix='v31-parity-') as temporary:
        root = Path(temporary).resolve()
        with zipfile.ZipFile(package) as archive:
            for name in archive.namelist():
                if not (root / name).resolve().is_relative_to(root):
                    raise ValueError('Unsafe archive path.')
            archive.extractall(root)
        subprocess.run([sys.executable, str(root / 'predict_kaggle_v31.py'), '--package', str(root),
                        '--images', str((directory / 'images').resolve()),
                        '--sample-submission', str((directory / 'sample_submission.csv').resolve()),
                        '--output', str(output.resolve()), '--device', device, '--threads', '4'], check=True)
    report = helpers.compare(directory, output, output_dir / 'saved_vs_cluster.json')
    helpers.bundle_cluster(directory, output, transfer)
    print(f'Transfer BOTH archives: {package} and {transfer}')
    print('Saved predictions vs cluster all_exact:', report['all_exact'])
    if not report['all_exact']:
        print('Inspect saved_vs_cluster.json before submission. The parity ZIP preserves both references.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, default=Path('outputs/kaggle/hybrid_v31.zip'))
    parser.add_argument('--input', type=Path, default=Path('outputs/kaggle/v31_parity_input'))
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/kaggle/v31_check'))
    parser.add_argument('--transfer', type=Path, default=Path('outputs/kaggle/parity_v31_cluster.zip'))
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    run(args.package, args.input, args.output_dir, args.transfer, args.device)
