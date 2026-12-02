"""Scientific plots for extra experiments; GT is display-only in activation maps."""
from __future__ import annotations

from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from .cli import file_hash, write_json
from .data import load_instance_masks, load_rgb, resolve_path
from .extras_protocol import cache_path, cached_prediction, corrupt, select_subset, union
from .explainability_extras import cnn_gradcam, yolo_eigencam


def save_figure(figure, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix('.png'), dpi=180, bbox_inches='tight')
    figure.savefig(path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(figure)


def mask_contours(ax, mask, color, linewidth=.8):
    if mask.any() and not mask.all():
        ax.contour(mask, levels=[.5], colors=[color], linewidths=linewidth)


def plot_robustness(summary, details, frame, data_root, output, variants, signature_id, seed):
    reports = Path(output) / 'robustness'
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, family, title in zip(axes, ('jpeg', 'resize', 'noise'), ('Compressão JPEG', 'Redução e recomposição', 'Ruído gaussiano')):
        rows = summary[(summary.family == 'clean') | (summary.family == family)]
        labels = ['Original'] + [str(value) for value in rows.value.iloc[1:]]
        low = np.maximum(0, rows.delta_S.to_numpy() - rows.delta_ci95_low.to_numpy())
        high = np.maximum(0, rows.delta_ci95_high.to_numpy() - rows.delta_S.to_numpy())
        ax.errorbar(range(len(rows)), rows.delta_S, yerr=np.array([low, high]), color='#286f77', marker='o', capsize=3)
        ax.axhline(0, color='gray', ls='--', lw=.8)
        ax.set(xticks=range(len(rows)), xticklabels=labels, title=title,
               xlabel={'jpeg': 'Qualidade Q', 'resize': 'Fração da resolução', 'noise': 'Sigma (RGB 0–255)'}[family])
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('ΔS em relação ao original')
    fig.suptitle(f'V3.1 fixa · {len(frame)} imagens de validação · intervalos pareados por caso (95%)', fontsize=11)
    fig.tight_layout()
    save_figure(fig, reports / 'robustness_delta')

    selected = select_subset(frame, 2, seed + 1)
    displayed = [variants[0]] + [next(item for item in reversed(variants) if item['family'] == family)
                                 for family in ('jpeg', 'resize', 'noise') if any(item['family'] == family for item in variants)]
    fig, axes = plt.subplots(2, len(displayed), figsize=(3.2 * len(displayed), 6), squeeze=False)
    scores = details.set_index(['condition', 'image_id']).score
    for i, row in enumerate(selected.itertuples(index=False)):
        image = load_rgb(resolve_path(data_root, row.image_path))
        gt = load_instance_masks(resolve_path(data_root, row.mask_path), row.height, row.width) if row.label else []
        gt_union = np.logical_or.reduce(gt) if gt else np.zeros((row.height, row.width), bool)
        for ax, condition in zip(axes[i], displayed):
            changed = corrupt(image, condition, row.image_id, seed)
            record = cached_prediction(cache_path(output, condition['name'], row.image_id), signature_id)
            predicted = union(record['annotation'], (row.height, row.width))
            ax.imshow(changed)
            mask_contours(ax, gt_union, '#00de9b')
            mask_contours(ax, predicted, '#ff3030')
            ax.set_title(f'{row.image_id}\n{condition["name"]} | s={scores.loc[condition["name"], row.image_id]:.3f}', fontsize=9)
            ax.axis('off')
    fig.suptitle('Mesmos casos em todas as condições · GT em verde / predição em vermelho', fontsize=11)
    fig.tight_layout()
    save_figure(fig, reports / 'robustness_examples')


def activation_maps(frame, data_root, predictor, output, signature_id, cnn_checkpoint=None, size=640, deadline=float('inf')):
    reports = Path(output) / 'maps'
    reports.mkdir(exist_ok=True)
    cnn = None
    if cnn_checkpoint:
        from .neural import NeuralPredictor
        cnn = NeuralPredictor(cnn_checkpoint, device='cuda' if predictor.device == '0' else 'cpu')
    rows, entries = [], []
    for index, row in enumerate(frame.itertuples(index=False)):
        if time.monotonic() >= deadline:
            raise TimeoutError('Budget reached during maps. Prediction cache is preserved; rerun to resume.')
        image = load_rgb(resolve_path(data_root, row.image_path))
        record = cached_prediction(cache_path(output, 'clean', row.image_id), signature_id)
        gt = load_instance_masks(resolve_path(data_root, row.mask_path), row.height, row.width) if row.label else []
        gt_union = np.logical_or.reduce(gt) if gt else np.zeros((row.height, row.width), bool)
        learned, information = [], {}
        for task, detector in [('painéis', predictor.layout.panel), ('texto', predictor.layout.text)]:
            heatmap, info = yolo_eigencam(detector, image, predictor.device, size)
            learned.append((f'Eigen-CAM: {task}', heatmap))
            information[task] = info
        if cnn:
            heatmap, probability, info = cnn_gradcam(cnn, image)
            learned.append(('Grad-CAM: CNN baseline', heatmap))
            information['cnn_baseline'] = info
        ncols = len(learned) + 2
        fig, axes = plt.subplots(1, ncols, figsize=(3 * ncols, 3.5))
        axes[0].imshow(image)
        mask_contours(axes[0], gt_union, '#00de9b')
        axes[0].set_title('Imagem e GT (verde)', fontsize=10)
        for ax, (title, heatmap) in zip(axes[1:], learned):
            ax.imshow(image)
            ax.imshow(heatmap, cmap='magma', alpha=.5, vmin=0, vmax=1)
            ax.set_title(title, fontsize=10)
        axes[-1].imshow(image)
        mask_contours(axes[-1], union(record['annotation'], (row.height, row.width)), '#ff3030')
        axes[-1].set_title('Máscara final V3.1 (vermelho)', fontsize=10)
        for ax in axes:
            ax.axis('off')
        fig.suptitle(f'{row.image_id} · classe: {"forjada" if row.label else "autêntica"}', fontsize=11)
        fig.tight_layout()
        stem = f'{index:02d}_{row.case_id}'
        save_figure(fig, reports / 'figures' / stem)
        write_json(reports / 'figures' / (stem + '.json'), {'image_id': row.image_id, 'signature': signature_id,
                   'maps': information, 'GT_used_for_target': False, 'training_performed': False,
                   'note': 'YOLO maps describe layout features, not forgery classes; scales are normalized per image.'})
        for suffix in ('.png', '.pdf', '.json'):
            path = reports / 'figures' / (stem + suffix)
            entries.append({'path': str(path.relative_to(reports)), 'sha256': file_hash(path)})
        rows.append({'image_id': row.image_id, 'label': row.label, 'figure': stem + '.png',
                     'n_final_instances': record['n_instances'], 'cnn_gradcam_included': bool(cnn_checkpoint)})
        print(f'Activation maps: {index + 1}/{len(frame)}', flush=True)
    pd.DataFrame(rows).to_csv(reports / 'index.csv', index=False)
    write_json(reports / 'complete.json', {'complete': True, 'signature': signature_id, 'n_images': len(rows),
               'entries': entries, 'index_sha256': file_hash(reports / 'index.csv'), 'training_performed': False,
               'interpretation': 'Post-hoc activation visualizations; no causal/attention or pixel-accuracy claim.'})
