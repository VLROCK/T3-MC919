"""Training-only exploratory analysis with exported statistics and overlays."""

from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from .data import load_instance_masks, load_manifest, load_rgb, resolve_path


def _resized_areas(masks: list[np.ndarray], height: int, width: int, size: int, upscale: bool) -> list[int]:
    scale = min(size / height, size / width)
    if not upscale:
        scale = min(scale, 1.0)
    target = (max(1, round(width * scale)), max(1, round(height * scale)))
    return [int(np.asarray(Image.fromarray(mask).resize(target, Image.Resampling.NEAREST)).sum()) for mask in masks]


def _statistics(data_root: Path, manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    images, instances = [], []
    structure = np.ones((3, 3), dtype=np.uint8)
    for row in manifest.itertuples(index=False):
        rgb = load_rgb(resolve_path(data_root, row.image_path))
        height, width = rgb.shape[:2]
        if (height, width) != (row.height, row.width):
            raise ValueError(f"Manifest dimensions changed for {row.image_id}; recreate the data inventory")
        masks = load_instance_masks(resolve_path(data_root, row.mask_path) if row.mask_path else None, height, width)
        if bool(masks) != bool(row.label):
            raise ValueError(f"Class/mask mismatch: {row.image_id}")
        neural = _resized_areas(masks, height, width, 512, True)
        orb = _resized_areas(masks, height, width, 1024, False)
        dct = _resized_areas(masks, height, width, 768, False)
        union = np.zeros((height, width), dtype=bool)
        gray = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.float32)
        component_counts = []
        for index, mask in enumerate(masks):
            union |= mask
            ys, xs = np.where(mask)
            components = int(ndimage.label(mask, structure=structure)[1])
            component_counts.append(components)
            instances.append({
                "image_id": row.image_id,
                "case_id": row.case_id,
                "instance_index": index,
                "area_pixels": int(mask.sum()),
                "area_fraction": float(mask.mean()),
                "components_8_connected": components,
                "x_min": int(xs.min()), "y_min": int(ys.min()),
                "x_max_exclusive": int(xs.max()) + 1, "y_max_exclusive": int(ys.max()) + 1,
                "area_pixels_at_512": neural[index],
                "area_pixels_at_1024_cap": orb[index],
                "area_pixels_at_768_cap": dct[index],
            })
        images.append({
            "image_id": row.image_id, "case_id": row.case_id, "group_id": row.group_id,
            "image_path": row.image_path, "mask_path": row.mask_path, "label": row.label,
            "width": width, "height": height, "aspect_ratio": width / height,
            "megapixels": width * height / 1e6,
            "gray_std": float(gray.std()),
            "n_instances": len(masks),
            "n_components_in_instances": sum(component_counts),
            "foreground_fraction": float(union.mean()),
            "smallest_instance_fraction": min((float(mask.mean()) for mask in masks), default=np.nan),
            "instances_disappeared_at_512": sum(area == 0 for area in neural),
            "instances_under_4px_at_512": sum(area < 4 for area in neural),
        })
    instance_columns = ["image_id", "case_id", "instance_index", "area_pixels", "area_fraction", "components_8_connected", "x_min", "y_min", "x_max_exclusive", "y_max_exclusive", "area_pixels_at_512", "area_pixels_at_1024_cap", "area_pixels_at_768_cap"]
    instance_frame = pd.DataFrame(instances, columns=instance_columns)
    for column in instance_columns:
        if column not in {"image_id", "case_id"}:
            instance_frame[column] = pd.to_numeric(instance_frame[column])
    return pd.DataFrame(images), instance_frame


def _histogram(values, path: Path, title: str, xlabel: str, log_x: bool = False) -> None:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    fig, axis = plt.subplots(figsize=(7, 4))
    if len(values):
        if len(np.unique(values)) == 1:
            value = values[0]
            half_width = max(abs(value) * 0.1, 0.005)
            lower = max(0.0, value - half_width) if value >= 0 else value - half_width
            axis.hist(values, bins=[lower, value + half_width], color="#2463a4", edgecolor="white")
        elif log_x and np.all(values > 0) and values.max() > values.min():
            bins = np.geomspace(values.min(), values.max(), 25)
            axis.hist(values, bins=bins, color="#2463a4", edgecolor="white")
            axis.set_xscale("log")
        else:
            axis.hist(values, bins=min(25, max(1, len(np.unique(values)))), color="#2463a4", edgecolor="white")
    else:
        axis.text(0.5, 0.5, "Sem observações", ha="center", va="center", transform=axis.transAxes)
    axis.set(title=title, xlabel=xlabel, ylabel="Contagem")
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _select_examples(statistics: pd.DataFrame, seed: int, n_examples: int) -> pd.DataFrame:
    if n_examples < 1:
        return statistics.head(0).assign(selection_reason="")
    rng = np.random.default_rng(seed)
    target = min(n_examples, len(statistics))
    selected = {}
    # Half of the gallery is a fixed random sample; the rest deliberately shows
    # difficult/varied sizes and instance counts, without inventing forgery types.
    random_count = min(target, max(1, target // 2))
    for index in rng.choice(statistics.index.to_numpy(), size=random_count, replace=False):
        selected[index] = "amostra aleatória com semente fixa"
    forged = statistics[statistics.label == 1]
    candidate_lists = [
        (forged.sort_values("smallest_instance_fraction"), "região pequena"),
        (forged.sort_values("n_instances", ascending=False), "múltiplas instâncias"),
        (statistics.sort_values("aspect_ratio", ascending=False), "razão de aspecto alta"),
        (statistics.sort_values("aspect_ratio"), "razão de aspecto baixa"),
        (statistics.sort_values("gray_std"), "baixo contraste global"),
        (statistics[statistics.label == 0].sort_values("megapixels", ascending=False), "autêntica para inspeção de padrões repetitivos"),
    ]
    pointers = [iter(frame.index) for frame, _ in candidate_lists]
    while len(selected) < target:
        progress = False
        for pointer, (_, reason) in zip(pointers, candidate_lists):
            index = next((index for index in pointer if index not in selected), None)
            if index is not None:
                selected[index] = reason
                progress = True
            if len(selected) == target:
                break
        if not progress:
            break
    result = statistics.loc[list(selected)].copy()
    result["selection_reason"] = list(selected.values())
    return result


def _overlay(rgb: np.ndarray, masks: list[np.ndarray]) -> np.ndarray:
    result = rgb.astype(float) / 255
    palette = plt.get_cmap("tab20")
    for index, mask in enumerate(masks):
        color = np.asarray(palette(index % 20)[:3])
        result[mask] = 0.55 * result[mask] + 0.45 * color
        boundary = mask & ~ndimage.binary_erosion(mask)
        result[boundary] = color
    return np.clip(result, 0, 1)


def _example(data_root: Path, row, path: Path) -> None:
    rgb = load_rgb(resolve_path(data_root, row.image_path))
    height, width = rgb.shape[:2]
    masks = load_instance_masks(resolve_path(data_root, row.mask_path) if row.mask_path else None, height, width)
    overlay = _overlay(rgb, masks)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(rgb)
    axes[0].set_title("Imagem original")
    axes[1].imshow(overlay)
    axes[1].set_title(f"Anotação: {len(masks)} instância(s)")
    if masks:
        smallest = min(masks, key=lambda mask: int(mask.sum()))
        # A duplicated instance can span distant disconnected pieces. Zoom one
        # connected piece rather than its potentially image-wide union bbox.
        component_labels, count = ndimage.label(smallest, structure=np.ones((3, 3)))
        component_sizes = np.bincount(component_labels.ravel())
        component_sizes[0] = 0
        detail = component_labels == int(np.argmax(component_sizes)) if count else smallest
        ys, xs = np.where(detail)
        margin = max(8, round(max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) * 0.15))
        y0, y1 = max(0, int(ys.min()) - margin), min(height, int(ys.max()) + margin + 1)
        x0, x1 = max(0, int(xs.min()) - margin), min(width, int(xs.max()) + margin + 1)
        axes[2].imshow(overlay[y0:y1, x0:x1])
        axes[2].set_title("Detalhe da menor instância")
    else:
        axes[2].imshow(rgb)
        axes[2].set_title("Autêntica: sem anotação de fraude")
    for axis in axes:
        axis.axis("off")
    fig.suptitle(f"{row.image_id} | {width} × {height} | {row.selection_reason}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def run_eda(
    data_root: Path | str,
    manifest_path: Path | str,
    output_dir: Path | str,
    seed: int = 42,
    n_examples: int = 24,
) -> dict:
    """Write a training-only EDA report and return JSON-serializable summary."""
    data_root, manifest_path, output_dir = Path(data_root), Path(manifest_path), Path(output_dir)
    manifest = load_manifest(manifest_path)
    if "split" not in manifest or set(manifest.split) != {"train"}:
        raise ValueError("EDA requires a training manifest whose split column contains only 'train'; validation/test inspection is intentionally refused")
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = output_dir / "images"
    image_dir.mkdir(exist_ok=True)
    statistics, instances = _statistics(data_root, manifest)
    statistics.to_csv(output_dir / "image_statistics.csv", index=False, lineterminator="\n")
    instances.to_csv(output_dir / "instance_statistics.csv", index=False, lineterminator="\n")
    selected = _select_examples(statistics, seed, n_examples)
    selected.to_csv(output_dir / "selected_examples.csv", index=False, lineterminator="\n")
    summary = {
        "partition": "train", "seed": int(seed), "images": len(manifest),
        "cases": int(manifest.case_id.nunique()), "groups": int(manifest.group_id.nunique()),
        "authentic": int((manifest.label == 0).sum()), "forged": int((manifest.label == 1).sum()),
        "instances": len(instances),
        "disconnected_instances": int((instances.components_8_connected > 1).sum()),
        "instances_disappeared_at_512": int((instances.area_pixels_at_512 == 0).sum()),
        "instances_under_4px_at_512": int((instances.area_pixels_at_512 < 4).sum()),
        "authentic_baseline_S_on_train": float((manifest.label == 0).mean()),
        "selected_examples": len(selected),
        "dimension_summary": statistics[["width", "height", "aspect_ratio", "megapixels"]].describe().replace({np.nan: None}).to_dict(),
        "instance_area_fraction_summary": {str(k): float(v) for k, v in instances.area_fraction.describe().items() if np.isfinite(v)},
        "notes": [
            "Statistics and examples use training data only.",
            "Eight-connected components are measured inside each annotated instance; they are not treated as ground-truth instances.",
            "Resize diagnostics use nearest-neighbour masks and preserve aspect ratio; the 512 canvas can upscale while classical caps do not.",
            "Rotation, mirroring, compound figures and legitimate repetitions require visual interpretation; selection tags do not certify a manipulation type.",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plots = [
        (statistics.width, "width.png", "Largura das imagens", "Pixels", True),
        (statistics.height, "height.png", "Altura das imagens", "Pixels", True),
        (statistics.aspect_ratio, "aspect_ratio.png", "Razão de aspecto", "Largura / altura", True),
        (statistics.loc[statistics.label == 1, "n_instances"], "instances.png", "Instâncias por imagem forjada", "Número de instâncias", False),
        (instances.area_fraction, "instance_area.png", "Área relativa das instâncias", "Fração da imagem", True),
        (statistics.loc[statistics.label == 1, "foreground_fraction"], "foreground_area.png", "Área total anotada por imagem", "Fração da imagem", True),
    ]
    for values, filename, title, xlabel, log_x in plots:
        _histogram(values, image_dir / filename, title, xlabel, log_x)
    gallery = []
    for index, row in enumerate(selected.itertuples(index=False), start=1):
        filename = f"example_{index:03d}.png"
        _example(data_root, row, image_dir / filename)
        gallery.append(f'<figure><img loading="lazy" src="images/{filename}" alt="{html.escape(row.image_id)}"><figcaption>{html.escape(row.image_id)} — {html.escape(row.selection_reason)}</figcaption></figure>')
    plot_html = "".join(f'<figure><img src="images/{filename}" alt="{html.escape(title)}"></figure>' for _, filename, title, _, _ in plots)
    report = f'''<!doctype html>
<html lang="pt-BR"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Análise exploratória — treino</title>
<style>body{{font:16px/1.55 system-ui,sans-serif;max-width:1200px;margin:32px auto;padding:0 20px;color:#172536;background:#f7f9fc}}h1,h2{{color:#173e68}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}}figure{{margin:16px 0;padding:12px;background:white;border:1px solid #d6dfeb;border-radius:8px}}img{{display:block;max-width:100%;height:auto}}figcaption{{font-size:14px;color:#4b5d70}}code{{background:#e9eef5;padding:2px 5px}}table{{border-collapse:collapse;background:white}}td,th{{padding:6px 12px;border:1px solid #d6dfeb}}</style>
<h1>Análise exploratória: somente treino</h1>
<p>As imagens abaixo pertencem à partição de treino. Validação e teste ficam reservados ao protocolo experimental. Semente da seleção: <code>{seed}</code>.</p>
<table><tr><th>Imagens</th><th>Autênticas</th><th>Forjadas</th><th>Casos</th><th>Instâncias</th></tr><tr><td>{summary['images']}</td><td>{summary['authentic']}</td><td>{summary['forged']}</td><td>{summary['cases']}</td><td>{summary['instances']}</td></tr></table>
<p>{summary['disconnected_instances']} instância(s) têm mais de um componente conectado. Ao redimensionar para um canvas de 512 pixels, {summary['instances_disappeared_at_512']} instância(s) desaparecem e {summary['instances_under_4px_at_512']} ficam com menos de quatro pixels. Isso mede perda de resolução da anotação, sem estimar o desempenho de um modelo.</p>
<p>Estatísticas completas: <a href="image_statistics.csv">por imagem</a>, <a href="instance_statistics.csv">por instância</a>, <a href="selected_examples.csv">seleção de exemplos</a> e <a href="summary.json">resumo JSON</a>.</p>
<h2>Distribuições</h2><div class="grid">{plot_html}</div>
<h2>Exemplos e sobreposições</h2><p>Metade da galeria é aleatória; a outra parte busca diversidade de tamanho, contraste e quantidade de instâncias. As cores identificam as máscaras fornecidas, inclusive seus pedaços desconectados.</p>
<p>Na inspeção, anotar figuras compostas, regiões pequenas, rotação/escala/espelhamento aparente, texturas repetitivas legítimas e estruturas pouco contrastadas. Esses tipos não são inferidos automaticamente pelas etiquetas da seleção.</p>
{''.join(gallery)}
</html>'''
    (output_dir / "index.html").write_text(report, encoding="utf-8")
    return summary
