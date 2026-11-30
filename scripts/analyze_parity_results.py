"""Audit returned Kaggle parity files without changing inference or training.

Reconstructs the fixed alias mapping and requires its CSV hash to equal the
reference in the submitted report. Optional scientific scoring opens only the
32 canonical validation masks, never the reserved test. The source parity
reports remain label-free and are copied byte-for-byte, without alteration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from forgery.cli import file_hash, write_json
from forgery.data import load_manifest, load_rgb, resolve_path, verify_manifest_files
from forgery.metrics import OfficialEvaluator, validate_annotation, load_official_metric


def fixed_mapping(frame, reference, n_images):
    if not 2 <= n_images <= 64 or n_images % 2:
        raise ValueError('Expected an even 2..64 fixed parity batch.')
    if set(frame.split.astype(str)) != {'val'}:
        raise ValueError('Only canonical validation rows are allowed.')
    if reference.image_id.duplicated().any() or set(reference.image_id) != set(frame.image_id):
        raise ValueError('Original predictions must cover exactly the canonical validation.')
    ranked = frame.copy()
    ranked['order'] = ranked.image_id.map(lambda x: hashlib.sha256(('parity42:'+str(x)).encode()).hexdigest())
    selected = pd.concat([ranked[ranked.label == label].sort_values('order').head(n_images//2)
                          for label in (0, 1)], ignore_index=True).drop(columns='order')
    if len(selected) != n_images:
        raise ValueError('Insufficient canonical validation samples.')
    selected['parity_id'] = [f'parity_{i:04d}' for i in range(n_images)]
    predictions = reference.set_index('image_id').annotation
    expected = pd.DataFrame({'case_id': selected.parity_id,
                             'annotation': [predictions[x] for x in selected.image_id]})
    return selected, expected


def validate_report(report, actual_hash, ids, count):
    rows = report['images']
    if (report['kind'] != 'deployment_parity_not_accuracy' or report['actual_sha256'] != actual_hash
            or report['n_images'] != count or len(rows) != count
            or len({x['case_id'] for x in rows}) != count or {x['case_id'] for x in rows} != ids):
        raise ValueError('Parity report identity, coverage or file hash mismatch.')
    if report['detection_disagreements'] != sum(not x['same_detection'] for x in rows):
        raise ValueError('Parity detection aggregate mismatch.')
    if report['exact_instances'] != sum(x['same_instances'] for x in rows):
        raise ValueError('Parity instance aggregate mismatch.')
    if not np.isclose(report['mean_union_IoU'], np.mean([x['union_IoU'] for x in rows])):
        raise ValueError('Parity IoU aggregate mismatch.')
    if any(not 0 <= x['union_IoU'] <= 1 for x in rows):
        raise ValueError('Parity IoU outside [0,1].')


def run(args):
    output = args.output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Preserve the existing audit; choose another output directory.')
    actual_path = args.inputs/'parity_kaggle.csv'
    provenance = json.loads((args.inputs/'parity_kaggle.provenance.json').read_text())
    original_report = json.loads((args.inputs/'parity_kaggle.json').read_text())
    cluster_report = json.loads((args.inputs/'parity_cluster_vs_kaggle.json').read_text())
    actual = pd.read_csv(actual_path, dtype=str, keep_default_na=False)
    if list(actual.columns) != ['case_id', 'annotation'] or actual.case_id.duplicated().any():
        raise ValueError('Invalid or duplicate actual prediction IDs.')
    frame = load_manifest(args.split_dir/'val.csv')
    reference = pd.read_csv(args.reference, dtype=str, keep_default_na=False)
    selected, expected = fixed_mapping(frame, reference, int(provenance['n_images']))
    expected_bytes = expected.to_csv(index=False, lineterminator='\n').encode()
    if hashlib.sha256(expected_bytes).hexdigest() != original_report['reference_sha256']:
        raise ValueError('Reconstructed alias mapping/reference differs from the Kaggle parity report.')
    ids, count = set(selected.parity_id), len(selected)
    if set(actual.case_id) != ids:
        raise ValueError('Actual CSV image coverage mismatch.')
    actual_hash = file_hash(actual_path)
    for report in (original_report, cluster_report):
        validate_report(report, actual_hash, ids, count)
        if report.get('actual_inference_provenance') != provenance:
            raise ValueError('Report inference provenance differs from the supplied sidecar.')
    if provenance['selected_ablation'] != 'hybrid_no_graph':
        raise ValueError('Expected the original V1 hybrid_no_graph submission.')
    metric = load_official_metric()
    records, decoded = [], {}
    first = expected.set_index('case_id').annotation
    second = actual.set_index('case_id').annotation
    report_rows = {x['case_id']: x for x in original_report['images']}
    for row in selected.itertuples(index=False):
        shape = int(row.height), int(row.width)
        a = validate_annotation(first[row.parity_id], shape, metric)
        b = validate_annotation(second[row.parity_id], shape, metric)
        x = np.logical_or.reduce(a) if a else np.zeros(shape, bool)
        y = np.logical_or.reduce(b) if b else np.zeros(shape, bool)
        union = int(np.count_nonzero(x | y))
        iou = np.count_nonzero(x & y)/union if union else 1.
        hashes = lambda planes: sorted(hashlib.sha256(m.tobytes()).hexdigest() for m in planes)
        exact = hashes(a) == hashes(b)
        reported = report_rows[row.parity_id]
        if (len(a) != reported['reference_instances'] or len(b) != reported['actual_instances']
                or exact != reported['same_instances'] or not np.isclose(iou, reported['union_IoU'])):
            raise ValueError('Independent mask reconstruction differs from the reported parity.')
        agreement = (metric.oF1_score(b, a) if a and b else float(not a and not b))
        records.append({'parity_id': row.parity_id, 'image_id': row.image_id,
            'label': int(row.label), 'reference_instances': len(a), 'actual_instances': len(b),
            'same_instances': exact, 'union_IoU': float(iou),
            'changed_union_pixels': int(np.count_nonzero(x ^ y)), 'union_pixels': union,
            'instance_agreement_oF1_not_accuracy': float(agreement)})
        decoded[row.parity_id] = (x, y)
    output.mkdir(parents=True)
    selected.to_csv(output/'alias_mapping.csv', index=False)
    (output/'expected.csv').write_bytes(expected_bytes)
    summary = {'kind': 'returned_parity_audit', 'n_images': count,
        'validation_reference_mapping_verified_by_sha256': True,
        'actual_csv_sha256': actual_hash, 'manifest_sha256': file_hash(args.split_dir/'val.csv'),
        'input_sha256': {p.name: file_hash(p) for p in args.inputs.iterdir()
                         if p.name in {'parity_kaggle.csv','parity_kaggle.json',
                                       'parity_kaggle.provenance.json','parity_cluster_vs_kaggle.json'}},
        'checkpoint_sha256': provenance['checkpoint_sha256'], 'bundle_sha256': provenance['bundle_sha256'],
        'original_vs_kaggle': compact(original_report), 'cluster_vs_kaggle': compact(cluster_report),
        'original_comparison_independently_recomputed': True,
        'cluster_comparison_independently_recomputed': False,
        'cluster_comparison_note': 'Raw cluster CSV not supplied; report aggregates and actual identities checked.',
        'total_changed_union_pixels_original_vs_kaggle': sum(x['changed_union_pixels'] for x in records),
        'mean_instance_agreement_oF1_not_accuracy': float(np.mean([x['instance_agreement_oF1_not_accuracy'] for x in records])),
        'seconds_for_32_images_reported': provenance['seconds'],
        'local_test_opened': False, 'training_performed': False, 'threshold_selection_performed': False,
        'source_sha256': file_hash(__file__), 'scientific_validation_scoring_performed': False,
        'interpretation': 'Small pixel-level differences on this fixed batch; no detection or instance-count change. Does not explain the observed large leaderboard gap on this evidence. Hidden-test behavior is not proven.'}
    if args.score_validation:
        if args.data_root is None:
            raise ValueError('--data-root is required for validation scoring.')
        verify_manifest_files(selected, args.data_root)
        evaluator = OfficialEvaluator(selected, args.data_root)
        to_ids = dict(zip(selected.parity_id, selected.image_id))
        original = {to_ids[k]: v for k, v in first.items()}
        kaggle = {to_ids[k]: v for k, v in second.items()}
        old_metrics, new_metrics = evaluator.score(original), evaluator.score(kaggle)
        old_scores = {x['image_id']:x['score'] for x in old_metrics.pop('per_image')}
        new_scores = {x['image_id']:x['score'] for x in new_metrics.pop('per_image')}
        for item in records:
            item.update(original_validation_score=old_scores[item['image_id']],
                        kaggle_validation_score=new_scores[item['image_id']],
                        validation_score_delta=new_scores[item['image_id']]-old_scores[item['image_id']])
        summary.update(scientific_validation_scoring_performed=True,
            validation_subset_metrics={'original':old_metrics, 'kaggle':new_metrics,
                                       'S_delta':new_metrics['S']-old_metrics['S']},
            validation_scoring_note='Post-hoc diagnostic on the fixed balanced 32 validation images; not the full validation, not Kaggle hidden accuracy, and not an independent test.')
    pd.DataFrame(records).to_csv(output/'per_image.csv', index=False)
    if args.data_root:
        worst = sorted(records, key=lambda x: (x['union_IoU'], x['parity_id']))[:2]
        for item in worst:
            row = selected[selected.parity_id == item['parity_id']].iloc[0]
            image = load_rgb(resolve_path(args.data_root, row.image_path))
            x, y = decoded[item['parity_id']]
            draw(image, x, y, output/(item['parity_id']+'_differences.png'), item)
    observation_path = ROOT/'outputs/diagnosis_kaggle_v1/kaggle_observation.json'
    if observation_path.exists():
        observed = json.loads(observation_path.read_text())
        summary['matches_previous_scored_submission_checkpoint'] = provenance['checkpoint_sha256'] == observed['checkpoint_sha256']
        summary['known_previous_leaderboard_scores'] = {'public':observed['public_score'], 'private':observed['private_score']}
    write_json(output/'summary.json', summary)
    print(json.dumps(summary, indent=2))
    return summary


def compact(report):
    rows = report['images']
    nonempty = [x for x in rows if x['reference_instances'] or x['actual_instances']]
    return {'n_images': len(rows), 'nonempty_images': len(nonempty),
        'detection_disagreements': report['detection_disagreements'],
        'instance_count_disagreements': sum(x['reference_instances'] != x['actual_instances'] for x in rows),
        'exact_instances': report['exact_instances'], 'mean_union_IoU': report['mean_union_IoU'],
        'mean_union_IoU_nonempty': float(np.mean([x['union_IoU'] for x in nonempty])) if nonempty else None,
        'min_union_IoU': min(x['union_IoU'] for x in rows)}


def draw(image, reference, actual, path, item):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), layout='constrained')
    for ax, title, mask in zip(axes, ['Imagem', 'Execução original', 'Kaggle', 'Diferenças ampliadas'],
                               [None, reference, actual, reference ^ actual]):
        ax.imshow(image)
        if mask is not None:
            if title.startswith('Diferenças'):
                import cv2
                mask = cv2.dilate(mask.astype(np.uint8), np.ones((5,5),np.uint8)).astype(bool)
            color = np.zeros((*image.shape[:2], 4)); color[mask] = [1,.1,.1,.8] if title.startswith('Diferenças') else [0,.65,1,.45]
            ax.imshow(color)
        ax.set_title(title); ax.axis('off')
    fig.suptitle(f"{item['image_id']} — IoU={item['union_IoU']:.5f}; {item['changed_union_pixels']} pixels distintos. Diferenças dilatadas só para visualização.", fontsize=9)
    fig.savefig(path, dpi=130); plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, default=Path('results/mask_study_v1/kaggle_parity'))
    p.add_argument('--output', type=Path, default=Path('results/mask_study_v1/parity_audit'))
    p.add_argument('--split-dir', type=Path, default=Path('splits'))
    p.add_argument('--reference', type=Path, default=Path('outputs/pipeline_v1/calibration/hybrid_no_graph/predictions.csv'))
    p.add_argument('--data-root', type=Path)
    p.add_argument('--score-validation', action='store_true')
    return run(p.parse_args(argv))


if __name__ == '__main__': main()
