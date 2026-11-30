"""Fixed mask ablations. No hidden/local test access and no diagnostic selection.

V2 evidence and implementation files remain unchanged. Full-image inference is
the sole new neural view for existing checkpoints. Each image is decoded once
per analysis, and each factor is changed against the same geometric records.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cli import file_hash, read_config, write_json
from .data import load_instance_masks, load_rgb, resolve_path, verify_manifest_files
from .evidence import json_hash, read_evidence, save_evidence
from .hybrid_v2 import V2Predictor, fuse_v2, _text_mask
from .metrics import OfficialEvaluator, encode_masks
from .v2_evidence import guarded_frame, load_v2_cache, read_v2_entry


def variants(base):
    """Ten predeclared comparisons per backbone, with no threshold search."""
    for view in ('full', 'panel'):
        for action in ('neural_text', 'neural_no_text', 'hybrid_hard', 'hybrid_hard_t05', 'hybrid_advisory'):
            cfg = copy.deepcopy(base)
            cfg['mode'] = 'neural' if action.startswith('neural') else 'hybrid'
            f = cfg.setdefault('fusion', {})
            f.update(threshold=.5 if action == 'hybrid_hard_t05' else .8,
                     min_area_fraction=.001, fallback_grouping='panel',
                     fallback_policy='disabled', exclude_text=action != 'neural_no_text',
                     require_neural_support=action != 'hybrid_advisory')
            yield f'{view}_{action}', view, cfg


def source_signature():
    here = Path(__file__).parent
    return {p.name: file_hash(p) for p in (Path(__file__), here/'hybrid_v2.py',
                                         here/'neural.py', here/'metrics.py')}


def sets(args):
    for name in args.sets:
        root = args.data_root
        manifest = args.split_dir/'val.csv' if name == 'val' else args.v2/'controls'/name/'diagnostic.csv'
        if name == 'negative_control':
            root = args.v2/'controls'/name
        frame = guarded_frame(manifest, root, allow_diagnostic=name != 'val')
        if name == 'val' and set(frame.split.astype(str)) != {'val'}:
            raise ValueError('The val study accepts validation rows only.')
        yield name, root, manifest, frame


def models(args):
    defaults = {'cnn': Path('outputs/cnn/best.pt'), 'vit': Path('outputs/vit/best.pt'),
                'dino': Path('outputs/pipeline_v1/dino/best.pt')}
    custom = dict(item.split('=', 1) for item in args.checkpoint)
    for name in args.models:
        if name not in defaults and name not in custom:
            raise ValueError(f'Checkpoint required for {name}.')
        if not name.replace('_', '').isalnum():
            raise ValueError('Model names must be simple directory-safe labels.')
        checkpoint = Path(custom.get(name, defaults.get(name)))
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        yield name, checkpoint


def signature(manifest, checkpoint, classical, config):
    import cv2
    return {'manifest_sha256': file_hash(manifest), 'checkpoint_sha256': file_hash(checkpoint),
            'classical_metadata_sha256': file_hash(classical/'metadata.json'),
            'config': config, 'source_hashes': source_signature(), 'schema_version': 1,
            'packages': {**{name: importlib.metadata.version(name) for name in
                           ('torch', 'timm', 'numpy')}, 'opencv': cv2.__version__}}


def verify_study_cache(directory, expected, ids, complete=True):
    meta = read_config(directory/'metadata.json')
    if meta['signature'] != expected or (complete and not meta.get('complete')):
        raise ValueError('Mask-study cache provenance mismatch; preserve it and choose a new study output.')
    index = meta['index']
    if json_hash(index) != meta['index_sha256']:
        raise ValueError('Mask-study index changed.')
    if set(index) != set(ids) and complete:
        raise ValueError('Incomplete mask-study image coverage.')
    for paths in index.values():
        for view in ('full', 'panel'):
            item = paths[view]
            path = (directory/item['path']).resolve()
            if not path.is_relative_to(directory.resolve()) or file_hash(path) != item['sha256']:
                raise ValueError('Mask-study probability cache changed.')
    return index


def seal_cache(directory, expected, index, complete):
    # Commit index and metadata together. If killed while writing a probability,
    # resume from the preceding atomic state and recompute only that orphan.
    temporary = directory/'metadata.json.pending'
    write_json(temporary, {'signature': expected, 'complete': complete,
                           'index': index, 'index_sha256': json_hash(index)})
    temporary.replace(directory/'metadata.json')


def cache(args):
    config = read_config(args.config)
    inventories = list(sets(args))
    # Fail before loading a GPU model when input caches are unavailable.
    layouts = {}
    for name, root, manifest, frame in inventories:
        verify_manifest_files(frame, root)
        _, lookup, _ = load_v2_cache(args.v2/'evidence'/name/'classical', manifest,
                                     config, 'classical', data_root=root, allow_diagnostic=name != 'val')
        layouts[name] = lookup
    for model, checkpoint in models(args):
        predictor = None
        for name, root, manifest, frame in inventories:
            dest = args.output/'probabilities'/name/model
            expected = signature(manifest, checkpoint, args.v2/'evidence'/name/'classical', config)
            meta_path = dest/'metadata.json'
            index = {}
            if meta_path.exists():
                index = verify_study_cache(dest, expected, frame.image_id, complete=False)
                if read_config(meta_path).get('complete'):
                    verify_study_cache(dest, expected, frame.image_id)
                    print(f'Verified completed mask cache: {name}/{model}', flush=True)
                    continue
            elif dest.exists() and any(dest.iterdir()):
                raise FileExistsError(dest)
            dest.mkdir(parents=True, exist_ok=True)
            if not meta_path.exists():
                seal_cache(dest, expected, {}, False)
            prior = args.v2/'evidence'/name/model
            old_panel = None
            if prior.exists():
                _, old_panel, _ = load_v2_cache(prior, manifest, config, 'neural', checkpoint,
                                               root, allow_diagnostic=name != 'val')
            if predictor is None:
                predictor = V2Predictor({**config, 'mode': 'neural'}, checkpoint, args.device)
            for i, row in enumerate(frame.itertuples(index=False), 1):
                if str(row.image_id) in index:
                    continue
                image = load_rgb(resolve_path(root, row.image_path))
                shape = image.shape[:2]
                _, _, context = read_v2_entry(layouts[name][str(row.image_id)], shape)
                full = predictor.neural.predict_proba(image)
                panel = (read_v2_entry(old_panel[str(row.image_id)], shape)[1] if old_panel else
                         predictor.evidence(image, matching_diagnostics=context)[1])
                entry = {}
                key = hashlib.sha256(str(row.image_id).encode()).hexdigest()
                for view, probability in [('full', full), ('panel', panel)]:
                    path = dest/f'{key}_{view}.npz'
                    save_evidence(path, [], probability, shape)
                    entry[view] = {'path': path.name, 'sha256': file_hash(path)}
                index[str(row.image_id)] = entry
                # Restart from the last sealed image; never trust an orphan NPZ.
                seal_cache(dest, expected, index, False)
                if i % 40 == 0 or i == len(frame):
                    print(f'Mask cache {name}/{model}: {i}/{len(frame)}', flush=True)
            seal_cache(dest, expected, index, True)
        del predictor
        if args.device == 'cuda':
            import torch
            torch.cuda.empty_cache()


def mask_measures(masks, gt):
    target = np.logical_or.reduce(gt) if gt else None
    if target is None:
        return {'union_dice': None, 'pixel_recall': None, 'zero_overlap': None,
                'n_gt': 0, 'n_pred': len(masks), 'excess_penalty': None}
    pred = np.logical_or.reduce(masks) if masks else np.zeros_like(target)
    overlap = int(np.count_nonzero(pred & target))
    return {'union_dice': 2*overlap/max(1, int(pred.sum())+int(target.sum())),
            'pixel_recall': overlap/max(1, int(target.sum())),
            'zero_overlap': bool(masks) and overlap == 0, 'n_gt': len(gt), 'n_pred': len(masks),
            'excess_penalty': len(gt)/max(len(gt), len(masks))}


def summarize(rows):
    df = pd.DataFrame(rows)
    result = []
    for variant, d in df.groupby('variant', sort=False):
        positives = d[d.label == 1]
        negatives = d[d.label == 0]
        tp = int(((d.label == 1) & (d.predicted_label == 1)).sum())
        fp = int(((d.label == 0) & (d.predicted_label == 1)).sum())
        detected = positives[positives.predicted_label == 1]
        result.append({'variant': variant, 'n_images': len(d), 'S': d.score.mean(),
                       'TP': tp, 'FP': fp, 'FN': len(positives)-tp, 'TN': len(negatives)-fp,
                       'recall': tp/len(positives) if len(positives) else None,
                       'FPR': fp/len(negatives) if len(negatives) else None,
                       'oF1_all_forged': positives.score.mean() if len(positives) else None,
                       'union_dice_all_forged': positives.union_dice.mean() if len(positives) else None,
                       'detected_zero_overlap': int(detected.zero_overlap.sum())})
    return result


def analyze(args):
    config = read_config(args.config)
    summary = []
    for name, root, manifest, frame in sets(args):
        _, classical, _ = load_v2_cache(args.v2/'evidence'/name/'classical', manifest,
            config, 'classical', data_root=root, allow_diagnostic=name != 'val')
        evaluator = OfficialEvaluator(frame, root)
        for model, checkpoint in models(args):
            dest = args.output/'analysis'/name/model
            cache_dir = args.output/'probabilities'/name/model
            expected = signature(manifest, checkpoint, args.v2/'evidence'/name/'classical', config)
            index = verify_study_cache(cache_dir, expected, frame.image_id)
            seal = {'signature': expected, 'probabilities_metadata_sha256': file_hash(cache_dir/'metadata.json')}
            if (dest/'complete.json').exists():
                previous = read_config(dest/'complete.json')
                if (previous['signature'] != seal or previous['summary_sha256'] != file_hash(dest/'summary.csv')
                        or previous['per_image_sha256'] != file_hash(dest/'per_image.csv')):
                    raise ValueError('Completed analysis changed.')
                summary.extend(pd.read_csv(dest/'summary.csv').to_dict('records'))
                continue
            dest.mkdir(parents=True, exist_ok=True)
            variants_fixed = list(variants(config))
            all_rows = []
            for i, row in enumerate(frame.itertuples(index=False)):
                shape = int(row.height), int(row.width)
                records, _, context = read_v2_entry(classical[str(row.image_id)], shape)
                gt = (load_instance_masks(resolve_path(root, row.mask_path), *shape) if row.label else [])
                target = np.logical_or.reduce(gt) if gt else np.zeros(shape, bool)
                excluded = _text_mask(context, shape)
                gt_excluded = float(excluded[target].mean()) if target.any() else None
                maps = {view: read_evidence(cache_dir/index[str(row.image_id)][view]['path'], shape)[1]
                        for view in ('full', 'panel')}
                # A figure-only probability map still uses the SAME panel grouping
                # here, isolating network view from output postprocessing.
                for label, view, cfg in variants_fixed:
                    masks, diag = fuse_v2(records, maps[view], cfg, context)
                    ann = encode_masks(masks, shape, evaluator.official)
                    solution = evaluator.solution.iloc[i]
                    score = (float(ann == solution.annotation) if ann == 'authentic' or not row.label else
                             evaluator.official.evaluate_single_image(solution.annotation, ann, solution['shape']))
                    all_rows.append({'variant': label, 'image_id': str(row.image_id), 'group_id': row.group_id,
                                     'label': int(row.label), 'predicted_label': int(bool(masks)), 'score': score,
                                     'gt_pixels_excluded_as_text_fraction': gt_excluded,
                                     'neural_vetoes': diag.get('rejected', {}).get('neural_support', 0),
                                     **mask_measures(masks, gt)})
                    # Fixed first two forged cases per set/model: no cherry-picked gallery.
                    if row.label and sum(int(x) for x in frame.label.iloc[:i]) < 2 and label in (
                            'full_neural_text', 'panel_neural_text', 'panel_hybrid_advisory'):
                        gallery(root, row, masks, gt, dest/f'{i:04d}_{label}.png', score)
                if (i+1) % 40 == 0:
                    print(f'Mask analysis {name}/{model}: {i+1}/{len(frame)}', flush=True)
            table = summarize(all_rows)
            for item in table:
                item.update(dataset=name, model=model, selection_allowed=False,
                            note='Fixed exploratory ablation; not an independent test or exported candidate.')
            pd.DataFrame(all_rows).to_csv(dest/'per_image.csv', index=False)
            pd.DataFrame(table).to_csv(dest/'summary.csv', index=False)
            write_json(dest/'complete.json', {'signature': seal, 'summary_sha256': file_hash(dest/'summary.csv'),
                                              'per_image_sha256': file_hash(dest/'per_image.csv')})
            summary.extend(table)
    report = args.output/('comparison_'+'_'.join(args.models)+'.csv')
    pd.DataFrame(summary).to_csv(report, index=False)
    write_json(report.with_suffix('.json'), {'kind': 'fixed_mask_factor_study', 'source_hashes': source_signature(),
        'local_test_opened': False, 'checkpoint_or_threshold_selection_performed': False,
        'thresholds': {'default': .8, 'hard_gate_V1_anchor': .5},
        'area_fraction': .001, 'models': args.models, 'sets': args.sets,
        'caveats': ['Text ablation changes output exclusion only; SIFT text filtering stays fixed.',
                    'Advisory retains geometry and permits bounded local neural growth; no neural veto.',
                    'Full/panel compare neural input views with identical output grouping.',
                    'Diagnostic labels are analysis-only; no tuning or deployment selection is automated.']})
    print(report)


def gallery(root, row, masks, gt, path, score):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    image = load_rgb(resolve_path(root, row.image_path))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout='constrained')
    for ax, title, planes in zip(axes, ['Imagem', f'GT: {len(gt)} instâncias', f'Predição: {len(masks)}, oF1={score:.4f}'], [[], gt, masks]):
        ax.imshow(image)
        for plane in planes:
            color = np.zeros((*plane.shape, 4)); color[plane] = [0, .65, 1, .45]
            ax.imshow(color)
        ax.set_title(title); ax.axis('off')
    fig.savefig(path, dpi=120); plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['cache', 'analyze'])
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--split-dir', type=Path, default=Path('splits'))
    parser.add_argument('--v2', type=Path, default=Path('outputs/pipeline_v2_db'))
    parser.add_argument('--config', type=Path, default=Path('configs/pipeline_v2_db.yaml'))
    parser.add_argument('--output', type=Path, default=Path('outputs/mask_study_v1'))
    parser.add_argument('--models', nargs='+', default=['cnn', 'vit', 'dino'])
    parser.add_argument('--checkpoint', action='append', default=[], help='name=path')
    parser.add_argument('--sets', nargs='+', choices=['val', 'supplemental', 'negative_control'],
                        default=['val', 'supplemental', 'negative_control'])
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args(argv)
    import cv2
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    {'cache': cache, 'analyze': analyze}[args.command](args)


if __name__ == '__main__':
    main()
