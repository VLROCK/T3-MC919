"""Activation maps + paired corruption robustness of the submitted V3.1 pipeline."""
from __future__ import annotations

import argparse
from pathlib import Path
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('all', 'maps', 'robustness'), default='all')
    parser.add_argument('--package', type=Path, default=Path('outputs/kaggle/hybrid_v31.zip'))
    parser.add_argument('--manifest', type=Path, default=Path('splits/val.csv'))
    parser.add_argument('--data-root', type=Path, default=Path('data/raw'))
    parser.add_argument('--config', type=Path, default=Path('configs/extras_v1.yaml'))
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/extras_v1'))
    parser.add_argument('--cnn-checkpoint', default='auto', help='auto: outputs/cnn/best.pt if available; none: skip optional CNN map.')
    parser.add_argument('--samples', type=int)
    parser.add_argument('--maps', type=int)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--max-seconds', type=float, default=4800)
    parser.add_argument('--preflight-only', action='store_true')
    return parser.parse_args(argv)


def prepare(args):
    from forgery.cli import file_hash, read_config
    from forgery.data import load_manifest, verify_manifest_files
    from forgery.extras_protocol import conditions, select_subset
    from forgery.extras_runtime import check_bundle
    config = read_config(args.config)
    if args.samples is not None:
        config['samples'] = args.samples
    if args.maps is not None:
        config['maps'] = args.maps
    if args.threads < 1 or args.threads > 4 or args.max_seconds <= 0:
        raise ValueError('Use 1..4 CPU threads and a positive wall budget.')
    if config['maps'] < 2 or config['maps'] > 16 or config['maps'] % 2:
        raise ValueError('Use an even map count in 2..16.')
    if not 100 <= config['bootstrap_draws'] <= 10000:
        raise ValueError('Bootstrap draw budget must be in 100..10000.')
    if not 320 <= config['yolo_map_size'] <= 1280 or config['yolo_map_size'] % 32:
        raise ValueError('YOLO visualization size must be a multiple of 32 in 320..1280.')
    variants = conditions(config)
    frame = select_subset(load_manifest(args.manifest), config['samples'], config['seed'])
    bundle = check_bundle(args.package)
    if file_hash(args.manifest) != bundle['selection']['validation_manifest_sha256']:
        raise ValueError('Use the canonical validation manifest of the submitted experiment.')
    verify_manifest_files(frame, args.data_root)
    cnn = None
    if args.cnn_checkpoint == 'auto':
        candidate = ROOT / 'outputs/cnn/best.pt'
        cnn = candidate if candidate.is_file() else None
    elif args.cnn_checkpoint.lower() != 'none':
        cnn = Path(args.cnn_checkpoint)
        if not cnn.is_file():
            raise FileNotFoundError(f'CNN checkpoint missing: {cnn}')
    return config, variants, frame, bundle, cnn


def main(argv=None):
    args = arguments(argv)
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = str(args.threads)
    os.environ.update(POLARS_FORCE_PKG='compat', YOLO_OFFLINE='True', YOLO_AUTOINSTALL='False',
                      HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', MPLBACKEND='Agg')
    config, variants, frame, bundle, cnn = prepare(args)
    n_maps = min(config['maps'], len(frame))
    print(f'Fixed validation subset: {len(frame)} images, {len(variants)} conditions = {len(frame)*len(variants)} robustness predictions.')
    print(f'Maps: {n_maps}; optional CNN Grad-CAM: {cnn or "disabled/not found"}. No training or test evaluation.')
    if args.preflight_only:
        print('Preflight OK. No model loaded or GPU allocated by this command.')
        return
    import cv2
    import torch
    from forgery.cli import file_hash, write_json
    from forgery.v3_artifacts import digest, environment, guard_directory, read_json
    from forgery.extras_runtime import open_predictor
    from forgery.extras_protocol import predictions, summarize, select_subset
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run the provided SLURM job or explicitly use --device cpu.')
    cv2.setNumThreads(args.threads)
    torch.set_num_threads(args.threads)
    device = '0' if args.device == 'cuda' else 'cpu'
    files = [Path(__file__), ROOT / 'src/forgery/explainability_extras.py',
             ROOT / 'src/forgery/extras_protocol.py', ROOT / 'src/forgery/extras_runtime.py', ROOT / 'src/forgery/extras_figures.py']
    signature = {'schema': 1, 'config': config, 'manifest_sha256': file_hash(args.manifest),
                 'subset_ids': frame.image_id.tolist(), 'package_sha256': file_hash(args.package),
                 'source_selection_sha256': bundle['selection_sha256'], 'models': bundle['selection']['source_models'],
                 'cnn_checkpoint_sha256': file_hash(cnn) if cnn else None, 'environment': environment(),
                 'device': torch.cuda.get_device_name(0) if args.device == 'cuda' else 'cpu', 'threads': args.threads,
                 'implementation': {str(path.relative_to(ROOT)): file_hash(path) for path in files},
                 'protocol': 'fixed balanced validation subset, fixed severities, native H/W preserved, no tuning'}
    output = guard_directory(args.output_dir, signature)
    for name, variable in [('ultralytics', 'YOLO_CONFIG_DIR'), ('matplotlib', 'MPLCONFIGDIR')]:
        directory = output / 'runtime' / name
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(directory.resolve())
    from forgery.extras_figures import activation_maps, plot_robustness
    sid = digest(signature)
    subset_file = output / 'subset.csv'
    if subset_file.exists():
        import pandas as pd
        if pd.read_csv(subset_file).image_id.tolist() != frame.image_id.tolist():
            raise ValueError('Persisted extra subset changed.')
    else:
        frame.to_csv(subset_file, index=False)
    write_json(output / 'execution.json', {'complete': False, 'requested_mode': args.mode, 'signature': sid})
    started = time.monotonic()
    deadline = started + args.max_seconds
    requested = ['maps', 'robustness'] if args.mode == 'all' else [args.mode]
    try:
        with open_predictor(args.package, device) as predictor:
            if 'maps' in requested:
                selected = select_subset(frame, n_maps, config['seed'] + 1)
                predictions(selected, args.data_root, predictor, output, variants[:1], config['seed'], sid, deadline)
                marker = output / 'maps/complete.json'
                if marker.is_file():
                    completed = read_json(marker)
                    if (not completed.get('complete') or completed.get('signature') != sid
                            or file_hash(output / 'maps/index.csv') != completed['index_sha256']
                            or any(file_hash(output / 'maps' / entry['path']) != entry['sha256']
                                   for entry in completed['entries'])):
                        raise ValueError('Completed activation maps changed; restore them or choose a new output directory.')
                    print('Verified completed activation maps; reusing them.')
                else:
                    activation_maps(selected, args.data_root, predictor, output, sid, cnn,
                                    config['yolo_map_size'], deadline)
                if args.device == 'cuda':
                    torch.cuda.empty_cache()
            if 'robustness' in requested:
                predictions(frame, args.data_root, predictor, output, variants, config['seed'], sid, deadline)
                summary, details = summarize(frame, args.data_root, output, variants, sid,
                                             config['bootstrap_draws'], config['seed'], deadline)
                plot_robustness(summary, details, frame, args.data_root, output, variants, sid, config['seed'])
                print(summary[['name', 'S', 'delta_S', 'recall', 'authentic_false_positive_rate']].to_string(index=False))
        write_json(output / 'execution.json', {'complete': True, 'requested_mode': args.mode, 'signature': sid,
                   'seconds': time.monotonic() - started, 'stages': requested, 'training_performed': False,
                   'local_test_evaluated': False, 'note': 'Exploratory validation extras; not independent test/leaderboard scores.'})
        write_json(output / 'metadata.json', {'signature': signature, 'complete': True})
        print(f'Extras complete: {output}. Collect with scripts/collect_extras.py.')
    except TimeoutError:
        write_json(output / 'execution.json', {'complete': False, 'requested_mode': args.mode,
                   'signature': sid, 'status': 'budget_reached_resume_same_command',
                   'seconds': time.monotonic() - started})
        raise


if __name__ == '__main__':
    main()
