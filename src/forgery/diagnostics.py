"""Post-hoc, development-only analysis of saved model predictions.

All reported S/oF1 values are recalculated with the unchanged official metric.
Bootstrap intervals describe the selected validation predictions and are not
adjusted for checkpoint, threshold, or architecture selection.
"""
from __future__ import annotations

import hashlib
import html
import itertools
import json
import time
from collections.abc import Mapping
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from .data import load_instance_masks, load_manifest, load_rgb, resolve_path, verify_manifest_files
from .metrics import OfficialEvaluator, validate_annotation


def paired_group_bootstrap(scores_a, scores_b, groups, draws=2000, seed=42) -> dict:
    """Resample groups, retaining all their images and image-weighted S.

    Equal weighting of group means is *not* used: a sampled group contributes
    its image-score sum and its image count.  Batches bound bootstrap memory.
    """
    a, b = np.asarray(scores_a, dtype=float), np.asarray(scores_b, dtype=float)
    groups = np.asarray(groups).astype(str)
    if a.ndim != 1 or a.shape != b.shape or a.shape != groups.shape or not len(a):
        raise ValueError("Paired scores/groups must be nonempty aligned vectors.")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or int(draws) < 1:
        raise ValueError("Bootstrap needs finite scores and positive draws.")
    unique, indices = np.unique(groups, return_inverse=True)
    counts = np.bincount(indices)
    sums = np.bincount(indices, weights=a - b)
    rng, values = np.random.default_rng(seed), []
    for start in range(0, int(draws), 128):
        sampled = rng.integers(0, len(unique), size=(min(128, int(draws) - start), len(unique)))
        values.extend((sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)).tolist())
    return {"difference": float((a - b).mean()),
            "ci95_descriptive": np.quantile(values, [.025, .975]).tolist(),
            "groups": len(unique), "draws": int(draws), "seed": int(seed),
            "scope": "Paired group bootstrap; image-weighted S; not adjusted for model selection."}


def _json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _predictions(path, frame):
    submission = pd.read_csv(path, dtype=str, keep_default_na=False)
    key = "image_id" if "image_id" in submission else "case_id"
    if key not in submission or "annotation" not in submission:
        raise ValueError("Prediction CSV needs image_id/case_id and annotation.")
    if key == "case_id" and frame.case_id.duplicated().any():
        raise ValueError("Repeated cases require prediction image_id.")
    if submission[key].duplicated().any() or set(submission[key]) != set(frame[key].astype(str)):
        raise ValueError("Prediction IDs must uniquely and exactly match the selected manifest.")
    lookup = submission.set_index(key).annotation.to_dict()
    return {str(r.image_id): lookup[str(getattr(r, key))] for r in frame.itertuples(index=False)}


def _ground_truth_features(frame, root):
    records = []
    for row in frame.itertuples(index=False):
        h, w = int(row.height), int(row.width)
        masks = load_instance_masks(resolve_path(root, row.mask_path) if row.mask_path else None, h, w)
        if bool(masks) != bool(row.label):
            raise ValueError(f"Ground truth/class disagree: {row.image_id}")
        areas = [float(m.mean()) for m in masks]
        n = len(masks)
        smallest = min(areas) if areas else None
        useful_short = round(min(h, w) * 512 / max(h, w))
        records.append({"image_id": row.image_id, "case_id": row.case_id, "group_id": row.group_id,
                        "label": int(row.label), "n_instances": n,
                        "instance_group": "authentic" if not n else "single" if n == 1 else "multiple",
                        "smallest_instance_fraction": smallest,
                        "area_group": "authentic" if smallest is None else "under_0.1pct" if smallest < .001 else "0.1_to_1pct" if smallest < .01 else "at_least_1pct",
                        "aspect_group": "tall" if w / h < .5 else "wide" if w / h > 2 else "regular",
                        "useful_short_side_at_512": useful_short,
                        "thin_at_512": "under_32px" if useful_short < 32 else "at_least_32px",
                        "gt_components": sum(int(ndimage.label(m, np.ones((3, 3)))[1]) for m in masks)})
    return pd.DataFrame(records)


def _overlay(rgb, masks):
    out = rgb.copy()
    palette = np.asarray([[37, 147, 220], [225, 86, 56], [53, 176, 111], [190, 100, 207], [221, 173, 36]], dtype=float)
    for i, mask in enumerate(masks):
        color = palette[i % len(palette)]
        out[mask] = (.65 * out[mask] + .35 * color).astype(np.uint8)
        edge = mask & ~ndimage.binary_erosion(mask)
        out[edge] = color.astype(np.uint8)
    image = Image.fromarray(out)
    image.thumbnail((1400, 1400))
    return np.asarray(image)


def _gallery(frame, root, annotations, per_image, output, max_examples):
    """Round-robin methods and error types; keep the total gallery bounded."""
    output.mkdir(exist_ok=True)
    grouped = {}
    for method, scores in per_image.items():
        groups = {
            "false_positive": scores[(scores.label == 0) & (scores.predicted_label == 1)],
            "false_negative": scores[(scores.label == 1) & (scores.predicted_label == 0)],
            "localization_low": scores[(scores.label == 1) & (scores.predicted_label == 1)].sort_values("score"),
            "success": scores[(scores.label == 1) & (scores.predicted_label == 1)].sort_values("score", ascending=False),
        }
        grouped[method] = {category: iter(subset.itertuples(index=False)) for category, subset in groups.items()}
    # Rotate category priorities between methods, so a bounded gallery does not
    # use all its slots on the first ablation or show only false positives.
    categories = ["false_positive", "false_negative", "localization_low", "success"]
    candidates = []
    for offset in range(len(categories)):
        for i, method in enumerate(grouped):
            category = categories[(3 * i + offset) % len(categories)]
            candidates.append((method, category, grouped[method][category]))
    selected, seen = [], set()
    while len(selected) < max_examples:
        progress = False
        for method, category, rows in candidates:
            row = next((r for r in rows if (method, r.image_id) not in seen), None)
            if row is None:
                continue
            selected.append((method, category, row)); seen.add((method, row.image_id)); progress = True
            if len(selected) == max_examples:
                break
        if not progress:
            break
    lookup = frame.set_index("image_id")
    exports = []
    for index, (method, category, score) in enumerate(selected, 1):
        row = lookup.loc[score.image_id]
        rgb = load_rgb(resolve_path(root, row.image_path))
        gt = load_instance_masks(resolve_path(root, row.mask_path) if row.mask_path else None, *rgb.shape[:2])
        pred = validate_annotation(annotations[method][score.image_id], rgb.shape[:2])
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
        for ax, pixels, title in zip(axes, (_overlay(rgb, []), _overlay(rgb, gt), _overlay(rgb, pred)),
                                     ("Imagem", f"GT fornecida: {len(gt)} instância(s)", f"Predição {method}: {len(pred)} instância(s)")):
            ax.imshow(pixels); ax.axis("off"); ax.set_title(title, fontsize=9)
        fig.suptitle(f"{score.image_id} | {category} | escore oficial da imagem={score.score:.4f}", fontsize=10)
        filename = f"example_{index:03d}.png"
        fig.savefig(output / filename, dpi=150, bbox_inches="tight"); plt.close(fig)
        exports.append({"image_id": score.image_id, "method": method, "category": category,
                        "score": float(score.score), "path": "examples/" + filename})
    return exports


def run_diagnostics(data_root: Path | str, manifest_path: Path | str,
                    prediction_files: Mapping[str, Path | str], output_dir: Path | str,
                    bootstrap_draws: int = 2000, seed: int = 42, max_examples: int = 12,
                    allow_diagnostic: bool = False,
                    strata_csv: Path | str | None = None) -> dict:
    """Compare saved predictions on one train/val (or explicit domain) manifest.

    ``prediction_files`` maps human-readable method names to predictions.csv
    files containing RLE annotations.  Optional ``strata_csv`` contains unique
    image_id and manually verified modality/layout labels for these images;
    missing labels stay explicitly ``unlabelled`` rather than being guessed.
    Siblings ``metrics.json`` and
    ``profile.json`` supply measured inference metadata when present.  Scores
    are recomputed, never copied from possibly stale metric files.
    """
    started = time.perf_counter()
    root, output = Path(data_root), Path(output_dir)
    frame = load_manifest(manifest_path)
    partition = set(frame["split"].astype(str)) if "split" in frame else set()
    allowed = partition in ({"train"}, {"val"})
    if partition == {"diagnostic"} and allow_diagnostic:
        from .supplemental import validate_diagnostic_manifest
        validate_diagnostic_manifest(manifest_path, frame, root)
        allowed = True
    if not allowed:
        raise ValueError("Diagnostics accept only train/val, or an explicitly prepared supplemental diagnostic; test is reserved.")
    if not prediction_files or int(max_examples) < 0:
        raise ValueError("Provide prediction files and a nonnegative gallery limit.")
    verify_manifest_files(frame, root)
    evaluator = OfficialEvaluator(frame, root)
    features = _ground_truth_features(frame, root)
    results, per_image, annotations, timings = {}, {}, {}, {}
    sources = {"manifest_sha256": _hash(manifest_path), "predictions_sha256": {},
               "official_metric_sha256": _hash(evaluator.official.__file__)}
    extra_strata = []
    if strata_csv is not None:
        tags = pd.read_csv(strata_csv, dtype=str, keep_default_na=False)
        extra_strata = [c for c in ("modality", "layout") if c in tags]
        if ("image_id" not in tags or not extra_strata or tags.image_id.duplicated().any()
                or not set(tags.image_id).issubset(set(frame.image_id))):
            raise ValueError("Strata annotations need unique selected image_id and modality/layout columns; no outside IDs.")
        features = features.merge(tags[["image_id", *extra_strata]], on="image_id", how="left", validate="one_to_one")
        for column in extra_strata:
            features[column] = features[column].fillna("").str.strip().replace("", "unlabelled")
        sources["strata_csv_sha256"] = _hash(strata_csv)
    for method, prediction_path in prediction_files.items():
        if not str(method).strip():
            raise ValueError("Method names must be nonempty.")
        method = str(method)
        prediction_path = Path(prediction_path)
        predictions = _predictions(prediction_path, frame)
        result = evaluator.score(predictions)
        per_image[method] = pd.DataFrame(result.pop("per_image"))
        per_image[method]["method"] = method
        per_image[method] = per_image[method].merge(features.drop(columns="label"), on="image_id", validate="one_to_one")
        results[method], annotations[method] = result, predictions
        sources["predictions_sha256"][method] = _hash(prediction_path)
        timing = {"available": False, "note": "No measured inference timings were supplied; diagnostics runtime is separate."}
        metrics_path = prediction_path.parent / "metrics.json"
        if metrics_path.is_file():
            saved = json.loads(metrics_path.read_text(encoding="utf-8"))
            values = {k: saved[k] for k in ("inference_seconds_total", "inference_seconds_mean", "inference_seconds_median", "timing_note") if k in saved}
            if any(k.startswith("inference_seconds") for k in values):
                timing = {"available": True, **values, "source": str(metrics_path)}
        profile_path = prediction_path.parent / "profile.json"
        if profile_path.is_file():
            timing["profile"] = json.loads(profile_path.read_text(encoding="utf-8"))
        timings[method] = timing

    pairs = []
    for a, b in itertools.combinations(results, 2):
        left = per_image[a].set_index("image_id").loc[frame.image_id]
        right = per_image[b].set_index("image_id").loc[frame.image_id]
        pair = {"a": a, "b": b, "bootstrap": paired_group_bootstrap(left.score, right.score, frame.group_id,
                                                                               draws=bootstrap_draws, seed=seed)}
        for label, tag in ((1, "forged"), (0, "authentic")):
            selection = left.label.to_numpy() == label
            ap = left.predicted_label.to_numpy(dtype=bool)[selection]
            bp = right.predicted_label.to_numpy(dtype=bool)[selection]
            pair[tag] = {"n": int(selection.sum()), "both_detect": int((ap & bp).sum()),
                         "only_a_detects": int((ap & ~bp).sum()), "only_b_detects": int((~ap & bp).sum()),
                         "neither_detects": int((~ap & ~bp).sum())}
        common = (left.label == 1) & (left.predicted_label == 1) & (right.predicted_label == 1)
        pair["oF1_same_detected_forged"] = {"n": int(common.sum()), "scores": {
            a: float(left.loc[common, "score"].mean()) if common.any() else None,
            b: float(right.loc[common, "score"].mean()) if common.any() else None}}
        pairs.append(pair)

    all_scores = pd.concat(per_image.values(), ignore_index=True)
    strata = []
    for column in ("instance_group", "area_group", "aspect_group", "thin_at_512", *extra_strata):
        for (method, value), group in all_scores.groupby(["method", column], sort=True):
            y, yp = group.label.to_numpy(), group.predicted_label.to_numpy()
            tp = int(((y == 1) & (yp == 1)).sum()); fp = int(((y == 0) & (yp == 1)).sum())
            fn = int(((y == 1) & (yp == 0)).sum()); tn = int(((y == 0) & (yp == 0)).sum())
            divide = lambda x, n: float(x / n) if n else 0.0
            detected = (y == 1) & (yp == 1)
            strata.append({"method": method, "stratum": column, "value": value, "n_images": len(group),
                           "n_groups": int(group.group_id.nunique()), "S": float(group.score.mean()),
                           "n_authentic": int((y == 0).sum()), "n_forged": int((y == 1).sum()),
                           "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                           "accuracy": divide(tp + tn, len(group)), "precision": divide(tp, tp + fp),
                           "recall": divide(tp, tp + fn), "F1_image": divide(2 * tp, 2 * tp + fp + fn),
                           "authentic_false_positive_rate": divide(fp, fp + tn) if fp + tn else None,
                           "oF1_detected_forged": float(group.loc[detected, "score"].mean()) if detected.any() else None})
    groups = all_scores.groupby(["method", "group_id"], sort=True).agg(n_images=("score", "size"), case_mean_S=("score", "mean")).reset_index()
    for method in results:
        results[method]["case_macro_S"] = float(groups[groups.method == method].case_mean_S.mean())
    output.mkdir(parents=True, exist_ok=True)
    features.to_csv(output / "ground_truth_strata.csv", index=False)
    frame[["image_id", "case_id"]].assign(modality="", layout="").to_csv(output / "modality_annotations_template.csv", index=False)
    all_scores.to_csv(output / "per_image.csv", index=False)
    groups.to_csv(output / "per_case.csv", index=False)
    pd.DataFrame(strata).to_csv(output / "strata.csv", index=False)
    examples = _gallery(frame, root, annotations, per_image, output / "examples", int(max_examples))
    pd.DataFrame(examples, columns=["image_id", "method", "category", "score", "path"]).to_csv(output / "selected_examples.csv", index=False)
    fig, ax = plt.subplots(figsize=(max(5, len(results) * 1.1), 3.3), layout="constrained")
    bars = ax.bar(list(results), [r["S"] for r in results.values()], color="#376e84")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + .012, f"{bar.get_height():.4f}", ha="center", fontsize=8)
    ax.set(ylabel="S oficial", ylim=(0, 1.03), title=f"{next(iter(partition))}: {len(frame)} imagens (não é o teste final)")
    ax.tick_params(axis="x", rotation=20)
    fig.savefig(output / "comparison.png", dpi=180); plt.close(fig)
    summary = {"schema_version": 1, "partition": next(iter(partition)), "n_images": len(frame),
               "class_counts": {"authentic": int((frame.label == 0).sum()), "forged": int((frame.label == 1).sum())},
               "n_groups": int(frame.group_id.nunique()), "selection_allowed": partition != {"diagnostic"},
               "metrics": results, "paired_comparisons": pairs, "inference_metadata": timings,
               "examples": examples, "sources": sources, "diagnostics_seconds": time.perf_counter() - started,
               "notes": ["S is image-weighted; case_macro_S is a different, explicitly named statistic.",
                         "Bootstrap intervals are descriptive and not adjusted for model/checkpoint/threshold selection.",
                         "Complementarity counts describe detection decisions, not an evaluated mask ensemble.",
                         "Gallery localization_low/success are the lowest/highest scores among detected forged examples; consult their numeric scores.",
                         "Global class metrics retain the evaluator's zero-division convention; absent authentic samples do not estimate false-positive rate.",
                         "Strata are derived from GT for analysis only; they are never inputs to the predictor.",
                         "No original test images or masks are consumed by this command."]}
    _json(output / "summary.json", summary)
    cards = []
    for example in examples:
        cards.append(f'<figure><img loading="lazy" src="{html.escape(example["path"], quote=True)}" alt="GT e predição">'
                     f'<figcaption>{html.escape(example["method"])} | {html.escape(example["image_id"])} | '
                     f'{html.escape(example["category"])} | escore={example["score"]:.4f}</figcaption></figure>')
    table = pd.DataFrame({method: {k: value[k] for k in ("S", "accuracy", "precision", "recall", "F1_image", "authentic_false_positive_rate", "oF1_detected_forged")}
                          for method, value in results.items()}).T.to_html(float_format=lambda x: f"{x:.4f}", escape=True)
    report = f'''<!doctype html><html lang="pt-BR"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Diagnósticos de desenvolvimento</title><style>body{{font:16px/1.5 system-ui;max-width:1200px;margin:30px auto;padding:0 20px;color:#192b3b}}img{{max-width:100%;height:auto}}figure{{margin:20px 0}}td,th{{padding:5px 10px;border:1px solid #ccd5df}}table{{border-collapse:collapse}}figcaption{{color:#405367}}</style>
<h1>Diagnósticos: {html.escape(next(iter(partition)))}</h1><p>{len(frame)} imagens; {frame.group_id.nunique()} grupos. A partição de teste permanece reservada.</p>
<p>As cores na coluna GT representam a anotação fornecida; a última coluna mostra as predições do método indicado. As figuras foram escolhidas para análise de erros e não estimam prevalência.</p>
{table}<p>Escores entre 0 e 1. Resultados do diagnóstico suplementar não devem selecionar hiperparâmetros. Intervalos bootstrap são descritivos e não corrigem seleção de modelos.</p>
<p><a href="summary.json">Métricas, complementaridade e bootstrap</a> | <a href="strata.csv">Estratos</a> | <a href="per_case.csv">Por caso</a> | <a href="per_image.csv">Por imagem</a> | <a href="modality_annotations_template.csv">Modelo para anotar modalidade/layout</a></p>
<img src="comparison.png" alt="S oficial por método">{''.join(cards)}</html>'''
    (output / "index.html").write_text(report, encoding="utf-8")
    return summary
