"""Train-only V2 controls: matched panel domains, partial copies and annotations.

The coarse color/aspect buckets below are explicitly proxies, not biomedical
modality labels. A manual training-only image_id/modality CSV takes precedence.
Repeated text and scale bars are legitimate annotations and remain negative.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .augment import _check, compound_figure, copy_move_authentic


def modality_proxy(image):
    """A cheap, disclosed sampling bucket; never used as a prediction label."""
    image = np.asarray(image)
    step = max(1, max(image.shape[:2])//256)
    sample = image[::step, ::step]
    chroma = np.percentile(sample.max(axis=2)-sample.min(axis=2), 90)
    if chroma > 10:
        return "proxy:color"
    if max(image.shape[:2])/min(image.shape[:2]) >= 3:
        return "proxy:gray_strip"
    return "proxy:gray_texture"


def repeated_annotations(image, mask, rng):
    """Append a clean footer; labels/bars never overwrite or enlarge true GT."""
    image, mask = _check(image, mask)
    h, w = mask.shape
    if w < 64:
        return image.copy(), mask.copy()
    footer = max(28, round(min(h, w)*.07))
    out = np.full((h+footer, w, 3), 255, np.uint8)
    out[:h] = image
    target = np.zeros((h+footer, w), bool); target[:h] = mask
    repeats = 2 if w < 320 else 4
    width = w//repeats
    text = str(rng.choice(["Control", "10 um", "0 h"]))
    for i in range(repeats):
        x = i*width+3
        cv2.putText(out, text, (x, h+13), cv2.FONT_HERSHEY_SIMPLEX,
                    .35, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.line(out, (x, h+footer-6), (min((i+1)*width-3, x+max(12, width//3)), h+footer-6),
                 (0, 0, 0), 2)
    return out, target


def _manual_modality(dataset):
    if hasattr(dataset, "_v2_manual_modality"):
        return dataset._v2_manual_modality
    mapping = {}
    name = dataset.augmentation.get("modality_csv")
    if name:
        path = Path(name).expanduser()
        expected = getattr(dataset, "_v2_modality_sha256", None)
        if expected is not None and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Training modality CSV changed after dataset construction.")
        allowed = {str(row["image_id"]) for row in dataset.records}
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not {"image_id", "modality"}.issubset(reader.fieldnames or []):
                raise ValueError("Training modality CSV needs image_id,modality columns.")
            for row in reader:
                key, label = row["image_id"], row["modality"].strip()
                if key not in allowed or key in mapping or not label:
                    raise ValueError("Modality CSV must uniquely label only images in this training manifest.")
                mapping[key] = label
    dataset._v2_manual_modality = mapping
    return mapping


def _modality_key(dataset, index, image, manual):
    row = dataset.records[index]
    explicit = manual.get(str(row["image_id"]), row.get("modality", row.get("modality_group", "")))
    if explicit is not None and str(explicit).strip().lower() not in {"", "nan", "none"}:
        return "manual:"+str(explicit).strip()
    if not hasattr(dataset, "_v2_modality_cache"):
        dataset._v2_modality_cache = {}
    if index not in dataset._v2_modality_cache:
        dataset._v2_modality_cache[index] = modality_proxy(image)
    return dataset._v2_modality_cache[index]


def _survives(mask, size):
    if not mask.any():
        return True
    h, w = mask.shape
    scale = min(size/h, size/w)
    return bool(np.asarray(Image.fromarray(mask).resize(
        (max(1, round(w*scale)), max(1, round(h*scale))), Image.Resampling.NEAREST)).any())


def augment_v2_sample(dataset, index, image, union, rng):
    """Augment one frozen training record without introducing held-out donors."""
    image, union = _check(image, union)
    if (not getattr(dataset, "augment", True)
            or any(str(row.get("split", "")) != "train" or row.get("source") == "supplemental"
                   for row in dataset.records)):
        raise ValueError("V2 augmentation and all donors require explicit train-only records.")
    cfg = dataset.augmentation
    for key in ("synthetic_copy_move_probability", "compound_probability", "compound_hard_negative_probability",
                "same_modality_probability", "repeated_annotations_probability"):
        value = float(cfg.get(key, {"same_modality_probability": 1., "repeated_annotations_probability": .5}.get(key, 0.)))
        if not 0 <= value <= 1:
            raise ValueError(f"augmentation.{key} must be in [0,1].")
    if float(cfg.get("cross_panel_copy_probability", 0.)) != 0:
        raise ValueError("V2 uses partial within-panel copies; set cross_panel_copy_probability=0.")
    attempts = int(cfg.get("donor_attempts", 64))
    if not 1 <= attempts <= 256:
        raise ValueError("augmentation.donor_attempts must be between 1 and 256.")
    original_image, original_union = image.copy(), union.copy()
    compound = rng.random() < float(cfg.get("compound_probability", 0.))
    negative = bool(compound and not union.any() and
                    rng.random() < float(cfg.get("compound_hard_negative_probability", .5)))
    if not negative and not union.any() and rng.random() < float(cfg.get("synthetic_copy_move_probability", 0.)):
        copy_cfg = {"copy_area_fraction": [.0005, .01], "copy_area_log_uniform": True, **cfg}
        image, union = copy_move_authentic(image, union, rng, copy_cfg)
    if compound:
        manual = _manual_modality(dataset)
        wanted = int(rng.choice([2, 4]))
        samples = [(image, union)]
        identities = set(dataset._identity_keys(dataset.records[index]))
        key = _modality_key(dataset, index, original_image, manual)
        same_domain = rng.random() < float(cfg.get("same_modality_probability", 1.))
        pool = list(dataset.authentic_indices)
        for _ in range(attempts):
            if len(samples) >= wanted or not pool:
                break
            slot = int(rng.integers(len(pool)))
            donor = int(pool.pop(slot))
            row = dataset.records[donor]
            donor_keys = set(dataset._identity_keys(row))
            if donor_keys & identities:
                continue
            donor_image, donor_union = dataset._read_record(donor)
            if donor_union.any() or int(row["label"]) != 0:
                raise ValueError("V2 compound donors must be verified authentic training records.")
            if same_domain and _modality_key(dataset, donor, donor_image, manual) != key:
                continue
            samples.append((donor_image, donor_union)); identities |= donor_keys
        # No unrelated-domain fallback: a missing compatible donor keeps the base.
        image, union = compound_figure(samples, rng, dataset.size, copy_probability=0.)
    if rng.random() < float(cfg.get("repeated_annotations_probability", .5)):
        image, union = repeated_annotations(image, union, rng)
    if union.any() and not _survives(union, dataset.size):
        return original_image, original_union
    return np.ascontiguousarray(image), np.ascontiguousarray(union)
