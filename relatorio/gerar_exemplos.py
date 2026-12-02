"""Figuras de inspeção visual, exclusivamente com a partição de treino.

python relatorio/gerar_exemplos.py --data-root data/recodai-luc-scientific-image-forgery-detection
As cores representam anotações fornecidas, nunca predições dos baselines.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "relatorio"
PALETTE = np.array([[224, 70, 67], [38, 145, 207], [223, 174, 28], [172, 72, 199], [43, 178, 116]]) / 255
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.titlesize": 9, "pdf.fonttype": 42})


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/recodai-luc-scientific-image-forgery-detection")
    args = parser.parse_args()
    data = args.data_root.resolve()
    manifest = csv_rows(ROOT / "splits/train.csv")
    assert {r["split"] for r in manifest} == {"train"}
    by_id = {r["image_id"]: r for r in manifest}
    selected = csv_rows(ROOT / "outputs/eda/selected_examples.csv")
    # Reprodução da triagem complementar: 48 imagens sorteadas, semente 2026.
    random_rows = random.Random(2026).sample(manifest, 48)
    inspection = {r["image_id"]: dict(r, origem_selecao="selecao_previa_24") for r in selected}
    for r in random_rows:
        if r["image_id"] in inspection:
            inspection[r["image_id"]]["origem_selecao"] += ";amostra_48_semente_2026"
        else:
            inspection[r["image_id"]] = dict(r, origem_selecao="amostra_48_semente_2026")
    for image_id in inspection:
        assert image_id in by_id, f"Exemplo fora do treino: {image_id}"
    image_dir = BASE / "imagens"
    image_dir.mkdir(exist_ok=True)
    records = {}

    def load(image_id):
        r = by_id[image_id]
        path = data / r["image_path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == r["sha256"], f"Arquivo diverge do manifesto: {image_id}"
        rgb = np.asarray(Image.open(path).convert("RGB"))
        assert rgb.shape[:2] == (int(r["height"]), int(r["width"]))
        masks = []
        mask_digest = None
        if r["mask_path"]:
            mask_path = data / r["mask_path"]
            mask_digest = hashlib.sha256(mask_path.read_bytes()).hexdigest()
            assert mask_digest == r["mask_sha256"], f"Máscara diverge: {image_id}"
            # Mesmo leitor que gerou as estatísticas do experimento.
            from forgery.data import load_instance_masks
            masks = load_instance_masks(mask_path, *rgb.shape[:2])
        h, w = rgb.shape[:2]
        records[image_id] = {"image_path": r["image_path"], "mask_path": r["mask_path"],
                             "sha256": digest, "mask_sha256": mask_digest,
                             "width": w, "height": h, "split": r["split"],
                             "n_instances": len(masks), "instance_areas": [int(m.sum()) for m in masks],
                             "components_per_instance": [int(ndimage.label(m, np.ones((3, 3)))[1]) for m in masks],
                             "letterbox_512": [round(w * 512 / max(h, w)), round(h * 512 / max(h, w))]}
        return rgb, masks

    def show(ax, rgb):
        # Limita somente a resolução da figura exportada; as máscaras e áreas
        # são processadas na resolução original. Nunca deforma a proporção.
        height, width = rgb.shape[:2]
        if max(rgb.shape[:2]) > 1400:
            im = Image.fromarray(rgb)
            im.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
            rgb = np.asarray(im)
        ax.imshow(rgb, interpolation="nearest", extent=(0, width, height, 0))
        ax.axis("off")

    def overlay(rgb, masks):
        out = rgb.astype(float) / 255
        for i, mask in enumerate(masks):
            color = PALETTE[i % len(PALETTE)]
            out[mask] = .70 * out[mask] + .30 * color
            edge = mask & ~ndimage.binary_erosion(mask)
            out[edge] = color
        return (255 * np.clip(out, 0, 1)).astype(np.uint8)

    def save(fig, stem):
        for ext in ("pdf", "png"):
            fig.savefig(image_dir / f"{stem}.{ext}", dpi=240, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    examples = [
        ("train:authentic:6580", "(a) Estruturas microscópicas"),
        ("train:authentic:2050", "(b) Sinal fluorescente"),
        ("train:authentic:21331", "(c) Células coradas"),
        ("train:authentic:20753", "(d) Faixa de blot"),
        ("train:forged:43120", "(e) Gel / bandas verticais"),
        ("train:authentic:64589", "(f) Macroscopia botânica"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7, 4.0), layout="constrained")
    for ax, (image_id, title) in zip(axes.flat, examples):
        rgb, _ = load(image_id)
        show(ax, rgb)
        label = "autêntica" if ":authentic:" in image_id else "forjada"
        ax.set_title(f"{title}\n{image_id.split(':')[-1]} | {label}")
    save(fig, "diversidade_visual")

    fig, axes = plt.subplots(2, 4, figsize=(7, 3.85), layout="constrained",
                             gridspec_kw={"width_ratios": [1.1, 1.1, .85, .85]})
    for row_index, case in enumerate(("12150", "12557")):
        image_id = "train:forged:" + case
        rgb, masks = load(image_id)
        show(axes[row_index, 0], rgb)
        show(axes[row_index, 1], overlay(rgb, masks))
        axes[row_index, 0].set_title(f"{case} | imagem forjada")
        axes[row_index, 1].set_title(f"GT: {len(masks)} instâncias")
        inst = max(range(len(masks)), key=lambda i: int(masks[i].sum()))
        components, _ = ndimage.label(masks[inst], np.ones((3, 3)))
        areas = np.bincount(components.ravel()); areas[0] = 0
        labels = np.argsort(areas)[-2:][::-1]
        boxes = []
        for column, label in zip((2, 3), labels):
            ys, xs = np.where(components == label)
            margin = max(7, round(max(np.ptp(xs), np.ptp(ys)) * .12))
            x0, x1 = max(0, int(xs.min()) - margin), min(rgb.shape[1], int(xs.max()) + margin + 1)
            y0, y1 = max(0, int(ys.min()) - margin), min(rgb.shape[0], int(ys.max()) + margin + 1)
            show(axes[row_index, column], rgb[y0:y1, x0:x1])
            axes[row_index, column].set_title(f"C{column-1} | inst. {inst+1}")
            axes[row_index, 1].add_patch(Rectangle((x0, y0), x1-x0, y1-y0,
                                                  fill=False, edgecolor=PALETTE[inst], linewidth=.7))
            axes[row_index, 1].text(x0, y0, f"C{column-1}", fontsize=7.5,
                                    va="bottom", color="black",
                                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": .3})
            boxes.append({"component": int(label), "crop_xyxy": [x0, y0, x1, y1], "area": int(areas[label])})
        records[image_id]["detail_instance_index"] = inst
        records[image_id]["detail_crops"] = boxes
    save(fig, "duplicacoes_anotadas")

    fig, axes = plt.subplots(2, 1, figsize=(7, 1.25), layout="constrained")
    rgb, _ = load("train:authentic:26121")
    show(axes[0], rgb)
    axes[0].set_title("(a) 26121 | versão autêntica pareada", loc="left")
    rgb, masks = load("train:forged:26121")
    show(axes[1], overlay(rgb, masks))
    axes[1].set_title("(b) 26121 | versão forjada e GT: uma instância, dois componentes", loc="left")
    save(fig, "blot_pareado")

    # Diagnósticos citados no texto, sem atribuir uma interpretação causal à GT.
    for image_id in ("train:forged:43787", "train:forged:55949"):
        load(image_id)
    fields = ["image_id", "image_path", "label", "origem_selecao"]
    with (BASE / "dados/amostra_inspecao.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(inspection.values())
    provenance = {"partition": "train", "initial_selection": 24, "additional_random_sample": 48,
                  "additional_seed": 2026, "unique_inspected_images": len(inspection),
                  "selection_note": "Curadoria visual; não estima a prevalência de modalidades no conjunto.",
                  "display_note": "Originais sem realce de contraste; cores somente sobre as máscaras GT. Recortes ampliados em escalas distintas.",
                  "sources": records}
    (BASE / "dados/exemplos_visuais.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Geradas três figuras de imagens reais. Triagem: {len(inspection)} imagens únicas; todas no treino.")


if __name__ == "__main__":
    main()
