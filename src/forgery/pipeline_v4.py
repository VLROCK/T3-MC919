"""Independent V4 stages; canonical test is opt-in and consumed at most once."""
from __future__ import annotations
import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd

from .cli import file_hash
from .data import load_rgb, load_instance_masks, resolve_path, verify_manifest_files
from .metrics import OfficialEvaluator, encode_masks, validate_annotation
from .v3_artifacts import digest, read_json
from .v4_common import (VARIANTS, checked_frame, config, parent_context, protect_output,
                        run_signature, runtime_assets, seal, write)


def context(args):
    cfg = config(args.config)
    protect_output(args.output_dir, [args.parent_v3, args.parent_v31])
    selection = parent_context(args.parent_v3, args.parent_v31, args.split_dir)
    return cfg, selection


def models(args):
    from .v4_learning import verify_model
    cfg = config(args.config); actual = run_signature(cfg)
    result = {}
    for name in ('panel', 'lane', 'embedding_visual', 'embedding_blot'):
        directory = args.output_dir / 'models' / name
        trained = read_json(directory / 'signature.json')['signature']
        if any(trained.get(key) != actual[key] for key in ('config', 'sources', 'environment')):
            raise ValueError(f'V4 model configuration/source/runtime changed: {name}')
        if trained['data_sha256'] != file_hash(args.output_dir / 'data/complete.json'):
            raise ValueError('V4 training data provenance changed.')
        result[name] = file_hash(verify_model(directory))
    return result


def predictor(args, cfg, chosen):
    from .v4_inference import Predictor
    return Predictor(cfg, args.parent_v3, chosen, args.output_dir / 'models', args.assets, args.device)


def datasets(args):
    from .pipeline_v3 import datasets as parent_datasets, development_frame
    return [(name, root, manifest, development_frame(manifest, root))
            for name, root, manifest in parent_datasets(args.data_root, args.split_dir, args.parent_v3)
            if manifest.exists()]


def checked_prediction(path, sid):
    value = read_json(path)
    if value.get('sha256') != digest(value['payload']) or value['payload'].get('signature') != sid:
        raise ValueError(f'Changed/stale V4 prediction: {path}')
    return value['payload']


def preflight(args):
    cfg, chosen = context(args); assets = runtime_assets(args.assets)
    train, val = checked_frame(args.split_dir / 'train.csv', 'train'), checked_frame(args.split_dir / 'val.csv', 'val')
    if set(train.group_id) & set(val.group_id): raise ValueError('Canonical train/validation groups overlap.')
    if not (args.data_root / 'train_images').is_dir(): raise FileNotFoundError(f'Set DATA_ROOT to the extracted dataset: {args.data_root}')
    print(f'V4 preflight OK: train={len(train)}, val={len(val)}, parent={chosen["variant"]}; assets={len(assets)}')
    print('Training uses authentic train and procedural data. Development never opens test.csv.')


def infer(args):
    cfg, chosen = context(args); signature = run_signature(cfg, models=models(args),
        assets=file_hash(args.assets / 'assets.json'), parent_selection=file_hash(args.parent_v31 / 'reports/selected.json'))
    engine = predictor(args, cfg, chosen); started = time.perf_counter()
    for name, root, manifest, frame in datasets(args):
        out = args.output_dir / 'predictions' / name
        sid = seal(out, {**signature, 'manifest': file_hash(manifest)})
        if args.shards > 1:
            frame = frame[frame.image_id.map(lambda key: int(digest(str(key)), 16) % args.shards == args.shard)]
        entries = {}
        for index, row in enumerate(frame.itertuples(index=False)):
            path = out / (digest(row.image_id) + '.json')
            if path.exists():
                record = checked_prediction(path, sid)
                if record['image_id'] != row.image_id or record['image_sha256'] != row.sha256: raise ValueError('Stale prediction identity.')
            else:
                image = load_rgb(resolve_path(root, row.image_path))
                if image.shape[:2] != (row.height, row.width) or file_hash(resolve_path(root, row.image_path)) != row.sha256:
                    raise ValueError('Native image/hash changed.')
                tick = time.perf_counter(); branches, info = engine(image)
                payload = {'signature': sid, 'image_id': row.image_id, 'image_sha256': row.sha256,
                           'predictions': {v: encode_masks(branches[v], image.shape[:2]) for v in VARIANTS},
                           'seconds': time.perf_counter() - tick, 'diagnostics': info}
                write(path, {'payload': payload, 'sha256': digest(payload)})
            entries[path.name] = file_hash(path)
            print(f'V4 {name}: {index + 1}/{len(frame)} | {row.image_id}', flush=True)
            if time.perf_counter() - started > cfg['runtime']['inference_budget_hours'] * 3600:
                raise TimeoutError('V4 inference budget reached. Rerun the same chain; sealed image caches resume.')
        write(out / f'complete_{args.shard:03d}.json', {'complete': True, 'signature': sid, 'shards': args.shards,
                                                     'shard': args.shard, 'entries': entries})


def gather(args, name, frame, manifest=None):
    out = args.output_dir / 'predictions' / name
    metadata = read_json(out / 'signature.json'); sid = metadata['digest']; seen = set()
    expected = run_signature(config(args.config), models=models(args), assets=file_hash(args.assets / 'assets.json'),
                             parent_selection=file_hash(args.parent_v31 / 'reports/selected.json'))
    if any(metadata['signature'].get(k) != v for k, v in expected.items()) or digest(metadata['signature']) != sid:
        raise ValueError('Changed configuration/source/models in V4 prediction cache.')
    if manifest and metadata['signature']['manifest'] != file_hash(manifest): raise ValueError('Changed development manifest.')
    for shard in range(args.shards):
        marker = read_json(out / f'complete_{shard:03d}.json')
        if not marker['complete'] or marker['signature'] != sid or marker['shards'] != args.shards: raise ValueError('Incomplete V4 prediction shard.')
        for relative, expected in marker['entries'].items():
            if relative in seen or file_hash(out / relative) != expected: raise ValueError('Changed/duplicate prediction shard entry.')
            seen.add(relative)
    if seen != {digest(str(x)) + '.json' for x in frame.image_id}: raise ValueError('Missing/extra V4 predictions.')
    records = {row.image_id: checked_prediction(out / (digest(row.image_id) + '.json'), sid) for row in frame.itertuples(index=False)}
    if any(record['image_id'] != key for key, record in records.items()): raise ValueError('V4 cache stored under wrong ID.')
    return records


def gallery(frame, root, predictions, out, limit=8):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    for row in frame.head(limit).itertuples(index=False):
        image = load_rgb(resolve_path(root, row.image_path)); shape = image.shape[:2]
        gt = load_instance_masks(resolve_path(root, row.mask_path), *shape) if row.label else []
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, title, masks in zip(axes, ['GT', 'V3.1 controle', 'V4 selecionada'],
                [gt, validate_annotation(predictions['v31_control'][row.image_id], shape), validate_annotation(predictions['selected'][row.image_id], shape)]):
            ax.imshow(image)
            for mask in masks:
                if mask.any() and not mask.all(): ax.contour(mask, levels=[.5], linewidths=.9)
            ax.set_title(title); ax.axis('off')
        fig.suptitle(f'{row.image_id} | classe={row.label}'); fig.tight_layout()
        fig.savefig(out / (digest(row.image_id)[:16] + '.png'), dpi=150); plt.close(fig)


def analyze(args):
    from .extras_protocol import paired_interval
    from .pipeline_v3 import localization_rows
    cfg, chosen = context(args); out = args.output_dir / 'reports'
    sid = seal(out, run_signature(cfg, models=models(args), parent_selection=file_hash(args.parent_v31 / 'reports/selected.json')))
    summaries, comparisons, diagnostics, strata, per_all = [], [], [], [], {}
    collected = []
    selected = None
    for name, root, manifest, frame in datasets(args):
        records = gather(args, name, frame, manifest); evaluator = OfficialEvaluator(frame, root)
        predictions = {v: {key: rec['predictions'][v] for key, rec in records.items()} for v in VARIANTS}
        all_per = {}
        for variant in VARIANTS:
            metrics = evaluator.score(predictions[variant]); per = pd.DataFrame(metrics.pop('per_image'))
            per = per.merge(pd.DataFrame(localization_rows(frame, root, predictions[variant], evaluator)), on='image_id', validate='one_to_one')
            per = per.set_index('image_id').loc[frame.image_id].reset_index(); all_per[variant] = per
            per.to_csv(out / f'{name}_{variant}_per_image.csv', index=False)
            pd.DataFrame({'image_id': frame.image_id, 'annotation': [predictions[variant][x] for x in frame.image_id]}).to_csv(
                out / f'{name}_{variant}_predictions.csv', index=False)
            for axis, values in [('area', pd.cut(per.gt_area_fraction, [0, .001, .01, .1, 1.], include_lowest=True)),
                                 ('instances', np.where(per.n_gt > 1, 'multiple', 'one'))]:
                for group in pd.unique(values):
                    part = per[(values == group) & (per.label == 1)]
                    if len(part): strata.append({'dataset': name, 'variant': variant, 'axis': axis, 'stratum': str(group),
                        'n': len(part), 'recall': float(part.predicted_label.mean()), 'oF1_all_forged': float(part.score.mean()),
                        'union_dice': float(part.union_dice.mean())})
            summaries.append({'dataset': name, 'variant': variant, **metrics})
        for variant in VARIANTS[1:]:
            delta = all_per[variant].score.to_numpy() - all_per['v31_control'].score.to_numpy()
            comparisons.append({'dataset': name, 'variant': variant, 'reference': 'v31_control',
                                **paired_interval(frame, delta, cfg['runtime']['bootstrap_draws'], cfg['seed'])})
        if name == 'val':
            scores = [r for r in summaries if r['dataset'] == 'val']
            winner = max(scores, key=lambda r: (r['S'], -VARIANTS.index(r['variant'])))
            selected = {'schema': 4, 'variant': winner['variant'], 'validation_S': winner['S'], 'config': cfg,
                'sources': run_signature(cfg)['sources'], 'models': models(args),
                'parent_selection_sha256': file_hash(args.parent_v31 / 'reports/selected.json'),
                'validation_manifest_sha256': file_hash(manifest), 'selection': 'official validation S among five fixed variants',
                'test_manifest_sha256': file_hash(args.split_dir / 'test.csv'),
                'local_test_evaluated': False, 'warning': 'reused validation; descriptive bootstrap is not selection-adjusted'}
            write(out / 'selected.json', selected)
            reference_path = args.parent_v31 / 'reports/val_selective_predictions.csv'
            if reference_path.exists():
                reference = pd.read_csv(reference_path, keep_default_na=False).set_index('image_id')
                if set(reference.index) != set(frame.image_id): raise ValueError('Parent reference IDs differ.')
                equal = sum(reference.loc[key, 'annotation'] == value for key, value in predictions['v31_control'].items())
                write(out / 'v31_control_parity.json', {'n_images': len(frame), 'exact_RLE_rows': equal,
                    'reference_sha256': file_hash(reference_path), 'note': 'Report discrepancies before interpreting gains.'})
        for key, rec in records.items():
            diagnostics.append({'dataset': name, 'image_id': key, 'seconds': rec['seconds'],
                                **{k: v for k, v in rec['diagnostics'].items() if isinstance(v, (int, float, bool))}})
        collected.append((name, root, frame, predictions, all_per))
    if selected is None: raise ValueError('Canonical validation is required for selection.')
    for name, root, frame, predictions, all_per in collected:
        difference = all_per[selected['variant']].score.to_numpy() - all_per['v31_control'].score.to_numpy()
        # Selected improvements and regressions, followed by missed-forgery cases.
        indices = list(np.argsort(difference)[:4]) + list(np.argsort(-difference)[:4])
        selected_rows = frame.iloc[list(dict.fromkeys(indices))]
        gallery(selected_rows, root, {**predictions, 'selected': predictions[selected['variant']]}, out / 'gallery' / name)
    flat = [{k: v for k, v in row.items() if not isinstance(v, (list, dict))} for row in summaries]
    pd.DataFrame(flat).to_csv(out / 'summary.csv', index=False)
    pd.DataFrame(strata).to_csv(out / 'failure_strata.csv', index=False)
    pd.DataFrame(comparisons).to_csv(out / 'paired_comparisons.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(out / 'runtime.csv', index=False)
    write(out / 'summary.json', {'complete': True, 'experiments': summaries, 'selected': selected,
        'paired_comparisons': comparisons, 'local_test_evaluated': False,
        'semantic_training_labels': 'weak/procedural unless optional review was supplied'})
    write(out / 'complete.json', {'complete': True, 'signature': sid, 'selected_sha256': file_hash(out / 'selected.json'),
                                  'summary_sha256': file_hash(out / 'summary.json'), 'local_test_evaluated': False})
    print(pd.DataFrame(flat)[['dataset', 'variant', 'S', 'recall', 'authentic_false_positive_rate']].to_string(index=False))


def selected_context(args):
    cfg, parent = context(args); out = args.output_dir / 'reports'
    complete, selected = read_json(out / 'complete.json'), read_json(out / 'selected.json')
    if not complete['complete'] or complete['selected_sha256'] != file_hash(out / 'selected.json'):
        raise ValueError('Selection incomplete or modified.')
    if selected['config'] != cfg or selected['models'] != models(args) or selected['sources'] != run_signature(cfg)['sources']:
        raise ValueError('Configuration, weights or source code changed since selection.')
    return cfg, parent, selected


def robustness(args, score=False):
    from .extras_protocol import select_subset, conditions, predictions, summarize
    cfg, parent, selected = selected_context(args)
    frame = select_subset(checked_frame(args.split_dir / 'val.csv', 'val'), cfg['runtime']['robustness_samples'], cfg['seed'])
    rc = {'jpeg_qualities': [90, 70, 50], 'resize_scales': [.75, .5, .25], 'noise_sigmas': [5, 10, 20]}
    variants = conditions(rc); out = args.output_dir / 'robustness'
    sid = seal(out, run_signature(cfg, selected=file_hash(args.output_dir / 'reports/selected.json'),
        subset=frame.image_id.tolist(), conditions=rc)); frame.to_csv(out / 'subset.csv', index=False)
    if not score:
        engine = predictor(args, cfg, parent)
        predictions(frame, args.data_root, lambda rgb: engine(rgb, selected['variant']), out,
                    variants, cfg['seed'], sid, time.monotonic() + cfg['runtime']['inference_budget_hours'] * 3600)
        write(out / 'predictions_complete.json', {'complete': True, 'signature': sid})
        return
    if read_json(out / 'predictions_complete.json') != {'complete': True, 'signature': sid}: raise ValueError('Robustness inference incomplete.')
    summary, per = summarize(frame, args.data_root, out, variants, sid, cfg['runtime']['bootstrap_draws'], cfg['seed'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, family in zip(axes, ['jpeg', 'resize', 'noise']):
        rows = summary[(summary.family == family) | (summary.family == 'clean')]
        ax.errorbar(range(4), rows.delta_S, yerr=np.vstack([rows.delta_S - rows.delta_ci95_low, rows.delta_ci95_high - rows.delta_S]), marker='o', capsize=3)
        ax.set_xticks(range(4), ['Orig.'] + rows.iloc[1:].value.astype(str).tolist()); ax.axhline(0, ls='--', color='gray'); ax.set_title(family)
    axes[0].set_ylabel('ΔS'); fig.suptitle(f'V4 {selected["variant"]} · {len(frame)} imagens de validação'); fig.tight_layout()
    fig.savefig(out / 'robustness/curves.png', dpi=180); plt.close(fig)
    old_path = Path('results/extras_v1/robustness/per_image.csv')
    if old_path.exists():
        old = pd.read_csv(old_path); matched = []
        from .extras_protocol import paired_interval
        for condition in summary.name:
            a, b = [df[df.condition == condition].set_index('image_id') for df in (per, old)]
            common = sorted(set(a.index) & set(b.index))
            if common:
                delta = a.loc[common, 'score'].to_numpy() - b.loc[common, 'score'].to_numpy()
                part = frame.set_index('image_id').loc[common].reset_index()
                matched.append({'condition': condition, 'n_images': len(common), 'S_v4': float(a.loc[common, 'score'].mean()),
                    'S_v31': float(b.loc[common, 'score'].mean()), **paired_interval(part, delta, cfg['runtime']['bootstrap_draws'], cfg['seed'])})
        pd.DataFrame(matched).to_csv(out / 'robustness/comparison_v31_same_images.csv', index=False)


def holdout(args):
    from .holdout import claim_holdout
    cfg, parent, selected = selected_context(args)
    manifest = args.split_dir / 'test.csv'; frame = checked_frame(manifest, 'test')
    if file_hash(manifest) != selected['test_manifest_sha256']: raise ValueError('Reserved test manifest changed since selection.')
    marker = claim_holdout(manifest, args.output_dir / 'reports/selected.json')
    engine = predictor(args, cfg, parent); annotations = {}
    for row in frame.itertuples(index=False):
        image = load_rgb(resolve_path(args.data_root, row.image_path)); masks, _ = engine(image, selected['variant'])
        annotations[row.image_id] = encode_masks(masks, image.shape[:2])
    metrics = OfficialEvaluator(frame, args.data_root).score(annotations)
    write(args.output_dir / 'holdout/metrics.json', metrics)
    ledger = read_json(marker); ledger['status'] = 'complete'; write(marker, ledger)
    print(f'One-shot holdout S={metrics["S"]:.6f}. Do not tune or repeat this partition.')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('preflight', 'prepare', 'train-panel', 'train-lane', 'train-visual', 'train-blot',
                                    'infer', 'analyze', 'robust-infer', 'robust-analyze', 'holdout'))
    p.add_argument('--data-root', type=Path, default=Path('data/raw'))
    p.add_argument('--split-dir', type=Path, default=Path('splits'))
    p.add_argument('--parent-v3', type=Path, default=Path('outputs/matching_v3'))
    p.add_argument('--parent-v31', type=Path, default=Path('outputs/matching_v31'))
    p.add_argument('--output-dir', type=Path, default=Path('outputs/pipeline_v4'))
    p.add_argument('--config', type=Path, default=Path('configs/pipeline_v4.yaml'))
    p.add_argument('--assets', type=Path, default=Path('.cache/matching_v4'))
    p.add_argument('--annotations', type=Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--shards', type=int, default=1); p.add_argument('--shard', type=int, default=0)
    args = p.parse_args(argv)
    if args.threads < 1 or args.shards < 1 or not 0 <= args.shard < args.shards: raise ValueError('Invalid threads/shards.')
    cv2.setNumThreads(args.threads)
    if args.stage.startswith('train') or args.stage in ('infer', 'robust-infer', 'holdout'):
        import torch
        cfg_threads = config(args.config)
        workers = cfg_threads['embedding']['workers'] if args.stage in ('train-visual', 'train-blot') else 0
        torch.set_num_threads(max(1, args.threads - workers))
        if args.device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable on the allocated node.')
    if args.stage == 'preflight': preflight(args)
    elif args.stage == 'prepare':
        from .v4_data import prepare
        cfg, _ = context(args); prepare(args.data_root, args.split_dir / 'train.csv', cfg, args.output_dir / 'data', args.annotations)
    elif args.stage.startswith('train'):
        from .v4_learning import train_detector, train_embedding
        cfg, _ = context(args); task = args.stage.removeprefix('train-')
        if task in ('panel', 'lane'):
            train_detector(task, cfg, args.output_dir / 'data', args.output_dir / 'models' / task, args.assets, '0' if args.device == 'cuda' else args.device)
        else: train_embedding(task, cfg, args.output_dir / 'data', args.output_dir / 'models' / ('embedding_' + task), args.assets, args.device)
    elif args.stage == 'infer': infer(args)
    elif args.stage == 'analyze': analyze(args)
    elif args.stage.startswith('robust'): robustness(args, args.stage == 'robust-analyze')
    else: holdout(args)


if __name__ == '__main__': main()
