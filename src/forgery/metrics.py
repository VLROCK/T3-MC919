"""Strict adapters around the unmodified official RecodAI evaluator."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd

DEFAULT_METRIC = Path(__file__).resolve().parents[2] / "vendor" / "metric" / "recodai_f1.py"


@lru_cache(maxsize=4)
def load_official_metric(path: str | None = None):
    target = Path(path or os.environ.get("RECODAI_METRIC_PATH", DEFAULT_METRIC)).resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Official metric missing: {target}. Run python scripts/fetch_official_metric.py")
    provenance = target.with_name("provenance.json")
    if not provenance.is_file():
        raise FileNotFoundError(f"Metric provenance is required: {provenance}")
    meta = json.loads(provenance.read_text(encoding="utf-8"))
    actual = hashlib.sha256(target.read_bytes()).hexdigest()
    if actual != meta["code_sha256"]:
        raise ValueError("Official metric hash differs from provenance; do not modify the official code.")
    spec = importlib.util.spec_from_file_location("_official_recodai_f1", target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def encode_masks(masks, shape=None, official=None) -> str:
    official = official or load_official_metric()
    validated = []
    for mask in masks:
        array = np.asarray(mask)
        if array.ndim != 2 or (shape is not None and array.shape != tuple(shape)):
            raise ValueError(f"Invalid prediction shape {array.shape}; expected {shape}")
        if not np.isfinite(array).all() or not np.isin(array, [0, 1]).all():
            raise ValueError("Predictions must be finite binary masks, not probabilities.")
        if array.any():
            validated.append(array.astype(np.uint8))
    return official.rle_encode(validated) if validated else "authentic"


def validate_annotation(annotation: str, shape, official=None) -> list[np.ndarray]:
    if not isinstance(annotation, str):
        raise ValueError("annotation must be a string")
    if annotation == "authentic":
        return []
    official = official or load_official_metric()
    masks = []
    for item in annotation.split(";"):
        pairs = json.loads(item)
        if not isinstance(pairs, list) or len(pairs) == 0 or len(pairs) % 2:
            raise ValueError("Each non-authentic RLE must have nonempty start/length pairs.")
        if any(type(x) is not int for x in pairs):
            raise ValueError("RLE values must be integers.")
        starts, lengths = np.array(pairs[::2], dtype=np.int64), np.array(pairs[1::2], dtype=np.int64)
        if (starts < 1).any() or (lengths < 1).any() or (starts + lengths - 1 > int(np.prod(shape))).any():
            raise ValueError("RLE runs fall outside the image or have invalid lengths.")
        masks.append(official.rle_decode(item, tuple(shape)))
    return masks


class OfficialEvaluator:
    """Cache ground-truth RLEs once, align IDs before calling the official API.

    Kaggle's implementation assigns predictions by row position. This adapter
    verifies and aligns image IDs explicitly; the evaluator itself is unchanged.
    """

    def __init__(self, manifest: pd.DataFrame, data_root: Path, metric_path=None):
        from .data import load_instance_masks, resolve_path
        self.official = load_official_metric(str(metric_path) if metric_path else None)
        self.manifest = manifest.reset_index(drop=True).copy()
        if self.manifest.empty or self.manifest.image_id.duplicated().any():
            raise ValueError("Evaluation requires a nonempty manifest with unique image_id.")
        records = []
        for row in self.manifest.itertuples(index=False):
            shape = (int(row.height), int(row.width))
            masks = []
            if int(row.label):
                masks = load_instance_masks(resolve_path(data_root, row.mask_path), *shape)
                if not masks:
                    raise ValueError(f"Forged image has no nonempty ground-truth masks: {row.image_id}")
            records.append({"image_id": str(row.image_id), "annotation": encode_masks(masks, shape, self.official), "shape": json.dumps(shape)})
        self.solution = pd.DataFrame(records)

    def score(self, predictions: dict, detailed=True) -> dict:
        expected = self.solution.image_id.tolist()
        if set(predictions) != set(expected):
            missing = set(expected) - set(predictions)
            extra = set(predictions) - set(expected)
            raise ValueError(f"Prediction IDs do not match manifest (missing={len(missing)}, extra={len(extra)}).")
        annotations = []
        for row in self.manifest.itertuples(index=False):
            value = predictions[str(row.image_id)]
            shape = (int(row.height), int(row.width))
            if isinstance(value, str):
                validate_annotation(value, shape, self.official)
                annotations.append(value)
            else:
                annotations.append(encode_masks(value, shape, self.official))
        submission = pd.DataFrame({"image_id": expected, "annotation": annotations})
        result = {"S": float(self.official.score(self.solution.copy(), submission.copy(), "image_id")), "n_images": len(expected)}
        if not detailed:
            return result
        y = self.manifest.label.to_numpy(dtype=int)
        yp = np.array([a != "authentic" for a in annotations], dtype=int)
        tp, fp = int(((y == 1) & (yp == 1)).sum()), int(((y == 0) & (yp == 1)).sum())
        tn, fn = int(((y == 0) & (yp == 0)).sum()), int(((y == 1) & (yp == 0)).sum())
        divide = lambda a, b: float(a / b) if b else 0.0
        per_image = []
        for row, prediction in zip(self.solution.itertuples(index=False), annotations):
            if row.annotation == "authentic" or prediction == "authentic":
                score = float(row.annotation == prediction)
            else:
                score = float(self.official.evaluate_single_image(row.annotation, prediction, row.shape))
            per_image.append(score)
        scores = np.array(per_image)
        detected = (y == 1) & (yp == 1)
        result.update({
            "accuracy": divide(tp + tn, len(y)), "precision": divide(tp, tp + fp),
            "recall": divide(tp, tp + fn), "F1_image": divide(2 * tp, 2 * tp + fp + fn),
            "confusion_matrix_labels": ["authentic", "forged"], "confusion_matrix": [[tn, fp], [fn, tp]],
            "authentic_false_positive_rate": divide(fp, fp + tn),
            "oF1_detected_forged": float(scores[detected].mean()) if detected.any() else None,
            "oF1_all_forged": float(scores[y == 1].mean()) if (y == 1).any() else None,
            "authentic_baseline_S": float((y == 0).mean()),
            "per_image": [{"image_id": image_id, "score": float(score), "label": int(label), "predicted_label": int(predicted)} for image_id, score, label, predicted in zip(expected, scores, y, yp)],
        })
        if not np.isclose(result["S"], scores.mean()):
            raise RuntimeError("Detailed scores disagree with the official aggregate.")
        return result


def score_predictions(manifest_df, predictions, data_root, official_metric_path=None):
    return OfficialEvaluator(manifest_df, Path(data_root), official_metric_path).score(predictions)
