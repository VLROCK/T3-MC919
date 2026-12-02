"""Audita os extras coletados e compõe figuras, sem inferência ou treinamento.

Uso: python relatorio/gerar_extras.py
Dependências de composição: numpy, pandas, matplotlib e PyMuPDF.
As entradas ficam em results/extras_v1; a validação canônica, em splits/val.csv.
"""
from pathlib import Path
import hashlib
import json

import fitz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
SOURCE = ROOT / 'results/extras_v1'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'pdf.fonttype': 42, 'axes.spines.top': False,
                     'axes.spines.right': False})
NAMES = ['Original', 'JPEG 90', 'JPEG 70', 'JPEG 50',
         '75% → orig.', '50% → orig.', '25% → orig.',
         'Ruído 5', 'Ruído 10', 'Ruído 20']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_hash(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == expected:
        return 'exact'
    # Git pode converter os logs de texto para CRLF no checkout Windows.
    if path.suffix in {'.out', '.csv', '.json', '.py'}:
        if hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest() == expected:
            return 'LF_normalized'
    raise ValueError(f'Hash divergente: {path}')


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def audit():
    collection = read(SOURCE / 'collection.json')
    execution = read(SOURCE / 'execution.json')
    metadata = read(SOURCE / 'metadata.json')
    maps = read(SOURCE / 'maps/complete.json')
    robust = read(SOURCE / 'robustness/complete.json')
    assert all(item['complete'] for item in [collection, execution, metadata, maps, robust])
    assert execution['stages'] == ['maps', 'robustness']
    assert not execution['training_performed'] and not execution['local_test_evaluated']
    signature = metadata['signature']
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True, separators=(',', ':'),
                                      allow_nan=False).encode()).hexdigest()
    assert all(item['signature'] == digest for item in [execution, maps, robust])
    checks = {v['path']: check_hash(SOURCE / v['path'], v['sha256']) for v in collection['files']}
    for v in maps['entries']:
        check_hash(SOURCE / 'maps' / v['path'], v['sha256'])
    check_hash(SOURCE / 'maps/index.csv', maps['index_sha256'])
    for name in ['summary', 'per_image']:
        check_hash(SOURCE / f'robustness/{name}.csv', robust[f'{name}_sha256'])
    for path, expected in signature['implementation'].items():
        check_hash(ROOT / path, expected)
    check_hash(ROOT / 'splits/val.csv', signature['manifest_sha256'])
    check_hash(ROOT / 'results/matching_v31/reports/selected.json', signature['source_selection_sha256'])
    final = read(BASE / 'dados/submissao_final.json')
    assert signature['source_selection_sha256'] == final['selection_sha256']
    assert signature['models'] == final['model_sha256']
    subset = pd.read_csv(SOURCE / 'subset.csv')
    manifest = pd.read_csv(ROOT / 'splits/val.csv')
    assert set(subset.split) == {'val'} and set(manifest.split) == {'val'}
    assert subset.image_id.tolist() == signature['subset_ids']
    n = signature['config']['samples']
    assert len(subset) == n and subset.label.value_counts().to_dict() == {0: n // 2, 1: n // 2}
    # Verifica pertencimento e seleção fixa por hash, sem selecionar por desempenho.
    ordered = manifest.assign(_order=manifest.image_id.map(
        lambda x: hashlib.sha256(f'extras:{signature["config"]["seed"]}:{x}'.encode()).hexdigest()))
    selected = pd.concat([ordered[ordered.label == label].sort_values(['_order', 'image_id']).head(n // 2)
                          for label in [0, 1]], ignore_index=True).drop(columns='_order')
    pd.testing.assert_frame_equal(subset, selected[subset.columns], check_dtype=False)
    summary = pd.read_csv(SOURCE / 'robustness/summary.csv')
    per = pd.read_csv(SOURCE / 'robustness/per_image.csv')
    assert len(summary) == robust['n_conditions'] == 10
    assert not per.duplicated(['image_id', 'condition']).any() and len(per) == n * 10
    clean = per[per.condition == 'clean'].set_index('image_id').loc[subset.image_id]
    assert set(per.condition) == set(summary.name)
    group_codes = pd.Categorical(subset.group_id).codes
    groups = subset.group_id.nunique()
    draws = signature['config']['bootstrap_draws']
    weights = np.random.default_rng(signature['config']['seed']).multinomial(
        groups, np.full(groups, 1 / groups), size=draws)
    group_sizes = np.bincount(group_codes)
    for row in summary.itertuples(index=False):
        detail = per[per.condition == row.name].set_index('image_id').loc[subset.image_id]
        assert len(detail) == n and detail.group_id.tolist() == subset.group_id.tolist()
        assert detail.label.tolist() == subset.label.tolist()
        assert detail.predicted_label.tolist() == (detail.n_pred > 0).astype(int).tolist()
        truth, pred = detail.label.to_numpy(), detail.predicted_label.to_numpy()
        tn, fp = int(((truth == 0) & (pred == 0)).sum()), int(((truth == 0) & (pred == 1)).sum())
        fn, tp = int(((truth == 1) & (pred == 0)).sum()), int(((truth == 1) & (pred == 1)).sum())
        assert (tn, fp, fn, tp) == (row.TN, row.FP, row.FN, row.TP)
        assert row.n_images == n and row.bootstrap_groups == groups and row.bootstrap_draws == draws
        close(row.S, detail.score.mean())
        close(row.accuracy, (tp + tn) / n)
        close(row.recall, tp / (tp + fn))
        close(row.precision, tp / (tp + fp))
        close(row.F1_image, 2 * tp / (2 * tp + fp + fn))
        close(row.authentic_false_positive_rate, fp / (fp + tn))
        close(row.authentic_baseline_S, (truth == 0).mean())
        close(row.oF1_all_forged, detail.loc[detail.label == 1, 'score'].mean())
        close(row.oF1_detected_forged, detail.loc[(detail.label == 1) & (detail.predicted_label == 1), 'score'].mean())
        delta = detail.score.to_numpy() - clean.score.to_numpy()
        close(detail.delta_score, delta)
        close(row.delta_S, delta.mean())
        bootstrap = weights @ np.bincount(group_codes, weights=delta) / (weights @ group_sizes)
        close([row.delta_ci95_low, row.delta_ci95_high], np.quantile(bootstrap, [.025, .975]))
        same = detail.predicted_label.to_numpy() == clean.predicted_label.to_numpy()
        assert row.detection_changes == (~same).sum()
        assert detail.same_detection_as_clean.tolist() == same.tolist()
        close(row.mean_union_iou_with_clean_nonempty,
              detail.loc[detail.nonempty_clean_or_corrupt, 'union_iou_with_clean'].mean())
    index = pd.read_csv(SOURCE / 'maps/index.csv')
    assert len(index) == maps['n_images'] == signature['config']['maps'] == 8
    assert set(index.image_id) <= set(subset.image_id) and index.cnn_gradcam_included.all()
    for row in index.itertuples(index=False):
        info = read(SOURCE / 'maps/figures' / Path(row.figure).with_suffix('.json'))
        assert info['signature'] == digest and not info['GT_used_for_target']
        assert row.n_final_instances == clean.loc[row.image_id, 'n_pred']
    snapshot = {'source': 'results/extras_v1', 'signature': digest,
                'collection_files_verified': len(checks), 'hash_verification': checks,
                'metadata_sha256': sha(SOURCE / 'metadata.json'),
                'collection_sha256': sha(SOURCE / 'collection.json'),
                'summary_sha256': sha(SOURCE / 'robustness/summary.csv'),
                'per_image_sha256': sha(SOURCE / 'robustness/per_image.csv'),
                'same_selected_models_as_final_submission': True,
                'canonical_validation_subset_verified': True,
                'per_image_aggregates_and_bootstrap_verified': True,
                'independent_mask_metric_replay': False,
                'note': 'Cache de máscaras não incluído na coleta; auditoria dos escores salvos, sem reinferência.',
                'n_images': n, 'n_groups': groups, 'n_conditions': 10, 'n_inferences': len(per),
                'seconds': execution['seconds'], 'device': signature['device'], 'threads': signature['threads'],
                'training_performed': False, 'local_test_evaluated': False,
                'curated_activation_cases': ['train:authentic:59651', 'train:authentic:24012',
                                             'train:forged:30503', 'train:forged:28878'],
                'results': summary.to_dict(orient='records')}
    (BASE / 'dados/extras_analise.json').write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + '\n',
                                                  encoding='utf-8', newline='')
    # Snapshots pequenos tornam os números do anexo acessíveis no pacote LaTeX.
    for name, frame in [('extras_resumo', summary), ('extras_por_imagem', per)]:
        frame.to_csv(BASE / f'dados/{name}.csv', index=False, lineterminator='\n')
    return subset, summary, per


def save(fig, name):
    fig.savefig(BASE / f'imagens/{name}.pdf', bbox_inches='tight', pad_inches=.04)
    fig.savefig(BASE / f'imagens/{name}.png', bbox_inches='tight', pad_inches=.04, dpi=240)
    plt.close(fig)


def panels(path):
    """Recorta painéis do PDF existente, preservando os contornos vetoriais GT/predição."""
    with fitz.open(path) as doc:
        page = doc[0]
        rectangles = sorted([fitz.Rect(item['bbox']) for item in page.get_image_info()],
                            key=lambda r: (round(r.y0 / 15), r.x0))
        result = []
        for rect in rectangles:
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=rect, alpha=False)
            result.append(np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n))
        return result


def activation_gallery():
    chosen = [('02_59651', '59651 · autêntica'), ('03_24012', '24012 · autêntica'),
              ('05_30503', '30503 · forjada'), ('07_28878', '28878 · forjada: não detectada')]
    headers = ['Imagem + GT', 'Eigen-CAM\npainéis (YOLO)', 'Eigen-CAM\ntexto (YOLO)',
               'Grad-CAM\nCNN baseline', 'Máscara final\nV3.1']
    fig, axes = plt.subplots(4, 5, figsize=(7.15, 6.55))
    fig.subplots_adjust(left=.01, right=.99, top=.94, bottom=.01, wspace=.04, hspace=.38)
    for i, (name, label) in enumerate(chosen):
        images = panels(SOURCE / f'maps/figures/{name}.pdf')
        assert len(images) == 5
        for j, ax in enumerate(axes[i]):
            ax.imshow(images[j]); ax.axis('off')
            if i == 0:
                ax.text(.5, 1.23, headers[j], transform=ax.transAxes, ha='center', va='bottom', fontsize=8)
        # Identifica a linha acima das imagens, sem sobrepor detalhes dos casos.
        pos = axes[i, 0].get_position()
        fig.text(.01, pos.y1 + .008, label, fontsize=8, fontweight='bold')
    save(fig, 'extras_ativacoes')


def robustness_curves(summary):
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.9), sharey=True)
    for ax, family, title, ticks, xlabel in zip(
            axes, ['jpeg', 'resize', 'noise'], ['Compressão JPEG', 'Redução e recomposição', 'Ruído gaussiano'],
            [['Orig.', '90', '70', '50'], ['Orig.', '75%', '50%', '25%'], ['Orig.', '5', '10', '20']],
            ['Qualidade Q', 'Fração por dimensão', 'σ (RGB 0–255)']):
        rows = pd.concat([summary.iloc[:1], summary[summary.family == family]])
        y = rows.delta_S.to_numpy()
        ax.errorbar(range(4), y, yerr=np.vstack([y - rows.delta_ci95_low, rows.delta_ci95_high - y]),
                    marker='o', markersize=4, linewidth=1.5, capsize=3, color='#216871')
        ax.axhline(0, color='.5', ls='--', lw=.7)
        ax.set_xticks(range(4), ticks); ax.set_ylim(-.45, .05)
        ax.set_title(title, fontsize=9, pad=9); ax.set_xlabel(xlabel, fontsize=8)
        ax.tick_params(labelsize=8); ax.grid(axis='y', alpha=.12)
    axes[0].set_ylabel('ΔS em relação à original')
    fig.tight_layout(w_pad=.8)
    save(fig, 'extras_robustez_curvas')
    number = lambda x, digits=4: f'{x:.{digits}f}'.replace('.', ',')
    rows = []
    for name, row in zip(NAMES, summary.itertuples(index=False)):
        name = name.replace('%', r'\%').replace('→ orig.', r'$\to$ original')
        rows.append(' & '.join([name, number(row.S), number(row.delta_S), f'{row.TP}/16',
                                str(row.FP), number(row.oF1_all_forged)]) + r'\\')
    tex = '\\begin{tabular}{lrrrrr}\n\\toprule\n'
    tex += r'Condição & $S$ & $\Delta S$ & Forjadas detectadas & FP & oF1$_F$\\' + '\n\\midrule\n'
    tex += '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n'
    (BASE / 'tabelas/extras_robustez.tex').write_text(tex, encoding='utf-8', newline='')


def qualitative_example(per):
    images = panels(SOURCE / 'robustness/robustness_examples.pdf')
    assert len(images) == 8
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.65))
    fig.subplots_adjust(left=0, right=1, top=.79, bottom=0, wspace=.04)
    names = ['Original', 'JPEG Q50', '25% → original', 'Ruído σ = 20']
    conditions = ['clean', 'jpeg_q50', 'resize_0p25', 'noise_s20']
    for ax, im, name, condition in zip(axes, images[4:], names, conditions):
        score = per[(per.image_id == 'train:forged:26286') & (per.condition == condition)].score.iloc[0]
        ax.imshow(im); ax.axis('off')
        ax.set_title(f'{name}\ns = {score:.3f}'.replace('.', ','), fontsize=8, pad=5)
    save(fig, 'extras_robustez_exemplo')


def per_image_heatmap(subset, summary, per):
    cases = subset.sort_values(['label', 'case_id']).image_id.tolist()
    matrix = per.pivot(index='image_id', columns='condition', values='score').loc[cases, summary.name]
    fig, ax = plt.subplots(figsize=(7.1, 5.3))
    plot = ax.imshow(matrix, vmin=0, vmax=1, cmap='viridis', aspect='auto', interpolation='nearest')
    labels = [('A ' if ':authentic:' in key else 'F ') + key.split(':')[-1] for key in cases]
    ax.set_yticks(range(32), labels, fontsize=7)
    ticks = ['Orig.', 'J90', 'J70', 'J50', 'R75', 'R50', 'R25', 'N5', 'N10', 'N20']
    ax.set_xticks(range(10), ticks, fontsize=8)
    ax.axhline(15.5, color='white', linewidth=2)
    ax.set_yticks(np.arange(-.5, 32, 1), minor=True)
    ax.set_xticks(np.arange(-.5, 10, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=.2, alpha=.35)
    ax.tick_params(which='minor', bottom=False, left=False)
    ax.set_xlabel('Mesmas imagens, mesmas condições; A: autêntica / F: forjada', fontsize=8)
    bar = fig.colorbar(plot, ax=ax, fraction=.035, pad=.025)
    bar.set_label('Escore por imagem', fontsize=8); bar.ax.tick_params(labelsize=8)
    fig.tight_layout(pad=.5)
    save(fig, 'extras_robustez_por_imagem')


if __name__ == '__main__':
    subset, summary, per = audit()
    activation_gallery()
    robustness_curves(summary)
    qualitative_example(per)
    per_image_heatmap(subset, summary, per)
    print('Extras auditados: 32 imagens, 31 grupos, 320 escores; figuras e tabela geradas.')
