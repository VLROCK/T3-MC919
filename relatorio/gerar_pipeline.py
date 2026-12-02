"""Gera figuras e tabelas do relatório final a partir de evidências já existentes.

Não treina, não executa inferência e não abre o teste local reservado.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT / 'src'))
from forgery.data import load_rgb, load_instance_masks
from forgery.metrics import validate_annotation

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})


def number(value, digits=4):
    return f'{value:.{digits}f}'.replace('.', ',')


def save(fig, name):
    fig.savefig(BASE / f'imagens/{name}.pdf', bbox_inches='tight')
    fig.savefig(BASE / f'imagens/{name}.png', bbox_inches='tight', dpi=220)
    plt.close(fig)


def table(name, header, rows, spec):
    text = '\\begin{tabular}{' + spec + '}\n\\toprule ' + ' & '.join(header)
    text += '\\\\\\midrule\n'
    text += '\n'.join(' & '.join(map(str, row)) + '\\\\' for row in rows)
    text += '\n\\bottomrule\n\\end{tabular}\n'
    (BASE / f'tabelas/{name}.tex').write_text(text, encoding='utf-8', newline='')


def main(data_root):
    summary = pd.read_csv(ROOT / 'results/matching_v31/reports/summary.csv')
    selected = summary[(summary.dataset == 'val') & (summary.variant == 'selective')].iloc[0]
    assert abs(selected.S - .7428221282880868) < 1e-12
    baseline = pd.read_csv(BASE / 'dados/metricas_consolidadas.csv')
    auxiliary = json.loads((BASE / 'dados/experimentos_auxiliares.json').read_text(encoding='utf-8'))
    intermediate = pd.read_csv(ROOT / 'results/mask_study_v1/review/representative_comparison.csv')
    advisory = intermediate[intermediate.method == 'ViT figura inteira sem veto'].iloc[0]
    v3 = pd.read_csv(ROOT / 'results/matching_v3/reports/summary.csv')
    names = {'authentic': 'Authentic', 'orb': 'ORB', 'sift': 'SIFT', 'dct': 'DCT', 'cnn': 'CNN', 'vit': 'ViT'}
    rows = []
    for row in baseline.itertuples(index=False):
        conditional = '--' if pd.isna(row.oF1_detected_forged) else number(row.oF1_detected_forged)
        rows.append([names[row.metodo], number(row.S), number(row.accuracy * 100, 1),
                     number(row.precision * 100, 1), number(row.recall * 100, 1), number(row.F1_image * 100, 1),
                     number(row.authentic_false_positive_rate * 100, 1), conditional])
    table('baselines_resumo', ['Método', '$S$', 'Acur.', 'Prec.', 'Rev.', 'F1', 'FP$_A$', 'oF1$_D$'], rows, 'lrrrrrrr')
    value = lambda frame, dataset, variant: float(frame[(frame.dataset == dataset) & (frame.variant == variant)].S.iloc[0])
    evolution = [('V1: RootSIFT + DINO', auxiliary['v1_validation']['S'], None),
                 ('V2: geometria nativa', auxiliary['v2_validation']['S'], auxiliary['v2_supplemental']['S']),
                 ('ViT + geometria sem veto', advisory.val_S, advisory.supplemental_S),
                 ('V3: SIFT + YOLO', value(v3, 'val', 'main'), value(v3, 'supplemental', 'main')),
                 ('V3.1: seletiva', selected.S, value(summary, 'supplemental', 'selective'))]
    table('evolucao', ['Versão', '$S$ validação', '$S$ supplemental'],
          [[name, number(score), '--' if supplemental is None else number(supplemental)]
           for name, score, supplemental in evolution], 'lrr')
    variants = {'k5_only': 'Somente 5 vizinhos', 'selective': 'Seletiva (final)',
                'local_support': 'Suporte mais permissivo', 'selective_no_merge': 'Seletiva sem fusão'}
    confusion = pd.read_csv(ROOT / 'results/matching_v31/review/confusion_matrices.csv')
    rows = []
    for row in summary[summary.dataset == 'val'].itertuples(index=False):
        counts = confusion[(confusion.dataset == 'val') & (confusion.variant == row.variant)].iloc[0]
        rows.append([variants[row.variant], number(row.S), number(row.recall * 100, 1), int(counts.FP),
                     int(row.total_pred_instances)])
    table('ablacoes_v31', ['Variante', '$S$', 'Rev. (\\%)', 'FP', 'Máscaras'], rows, 'lrrrr')
    final = json.loads((BASE / 'dados/submissao_final.json').read_text(encoding='utf-8'))
    table('kaggle', ['Método', '$S$ validação', 'Público', 'Privado'], [
        ['Authentic (ref.)', number(float(baseline.loc[baseline.metodo == 'authentic', 'S'].iloc[0])), '--', '0,304'],
        ['V1', number(auxiliary['v1_validation']['S']), number(.19079, 5), number(.13528, 5)],
        ['V3.1 final', number(selected.S), number(final['public_score'], 5), number(final['private_score'], 5)],
        ['1º lugar (ref.)', '--', '--', '0,551']], 'lrrr')
    names = {'CNN antiga por painel': 'CNN por painel (original)', 'CNN nova por painel': 'CNN com aumento de painéis',
             'ViT por painel': 'ViT por painel', 'DINO híbrido com veto': 'DINO híbrido com veto',
             'ViT figura inteira sem veto': 'ViT + geometria sem veto'}
    table('intermediarios', ['Experimento', '$S$ validação', '$S$ supplemental'],
          [[names[row.method], number(row.val_S), number(row.supplemental_S)]
           for row in intermediate.itertuples(index=False)], 'lrr')

    # Architecture diagram is a vector figure, independent from a specific sample.
    fig, ax = plt.subplots(figsize=(7.25, 1.4))
    ax.set(xlim=(0, 100), ylim=(0, 20))
    ax.axis('off')
    blocks = [('Regiões válidas', 'YOLOv8s: painéis\nYOLOv8n: texto'),
              ('SIFT', 'Baixo contraste\nCoordenadas nativas'),
              ('Pares candidatos', 'FLANN + G2NN\n5 vizinhos'),
              ('Geometria', 'RANSAC\nHDBSCAN'),
              ('Instâncias', 'Fusão + máscaras\nauthentic / RLE')]
    for i, (title, detail) in enumerate(blocks):
        x = 1 + i * 20
        ax.add_patch(FancyBboxPatch((x, 3), 18, 14, boxstyle='round,pad=0.1,rounding_size=0.8',
                                   facecolor='#eef3f4' if i < 4 else '#e6f0e9', edgecolor='#47636b', linewidth=.8))
        ax.text(x + 9, 13.5, title, ha='center', va='center', weight='bold', fontsize=8)
        ax.text(x + 9, 8, detail, ha='center', va='center', fontsize=7.5, linespacing=1.5)
        if i < 4:
            ax.annotate('', (x + 20, 10), (x + 18, 10), arrowprops={'arrowstyle': '->', 'color': '#47636b'})
    fig.tight_layout(pad=.1)
    save(fig, 'pipeline_atual')

    if data_root is not None:
        image_id = 'diagnostic:supplemental:13977'
        image = load_rgb(data_root / 'supplemental_images/13977.png')
        truth = load_instance_masks(data_root / 'supplemental_masks/13977.npy', *image.shape[:2])
        prediction = pd.read_csv(ROOT / 'results/matching_v31/reports/supplemental_selective_predictions.csv',
                                 keep_default_na=False).set_index('image_id').loc[image_id, 'annotation']
        masks = validate_annotation(prediction, image.shape[:2])
        false_positive = load_rgb(data_root / 'train_images/authentic/20097.png')
        annotation = pd.read_csv(ROOT / 'results/matching_v31/reports/val_selective_predictions.csv',
                                 keep_default_na=False).set_index('image_id').loc['train:authentic:20097', 'annotation']
        wrong_masks = validate_annotation(annotation, false_positive.shape[:2])
        fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.0))
        colors = np.array([[.0, .85, .6], [1., .6, .0], [.3, .65, 1.]])
        for ax, (rgb, regions, title) in zip(axes, [(image, truth, '13977: referência'),
                (image, masks, '13977: V3.1'), (false_positive, wrong_masks, '20097: falso positivo')]):
            ax.imshow(rgb)
            for i, mask in enumerate(regions):
                color = np.array([1., .1, .1]) if rgb is false_positive else colors[i % len(colors)]
                overlay = np.zeros((*mask.shape, 4))
                overlay[mask, :3] = color
                overlay[mask, 3] = .45
                ax.imshow(overlay)
                ax.contour(mask, levels=[.5], colors=[color], linewidths=.7)
            ax.set_title(title, fontsize=9)
            ax.axis('off')
        fig.tight_layout(pad=.3)
        save(fig, 'acertos_erros_v31')
    source_paths = [ROOT / 'results/matching_v31/reports/summary.csv',
                    ROOT / 'results/matching_v31/reports/selected.json',
                    ROOT / 'results/matching_v31/review/confusion_matrices.csv',
                    ROOT / 'results/mask_study_v1/parity_audit/summary.json',
                    ROOT / 'results/mask_study_v1/review/representative_comparison.csv',
                    ROOT / 'results/matching_v3/reports/summary.csv',
                    BASE / 'dados/metricas_consolidadas.csv', BASE / 'dados/submissao_final.json',
                    BASE / 'dados/experimentos_auxiliares.json']
    source_info = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
    (BASE / 'dados/fontes_pipeline.json').write_text(json.dumps({'sources': source_info, 'new_inference': False,
        'local_test_evaluated': False}, indent=2), encoding='utf-8', newline='')
    print('Generated six tables and pipeline figures from existing reports only.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path)
    main(parser.parse_args().data_root)
