"""Panel-aware V2 fusion, kept separate from the frozen V1 implementation.

Geometric records are fragments of correspondence evidence. They become an
instance only after verification and complete-link association of both endpoints.
Semantic foreground is local support/refinement; it does not establish copy
identity. Optional semantic-only fallback preserves that limitation explicitly.
"""
from __future__ import annotations

import copy
import math
from time import perf_counter

import cv2
import numpy as np

from .matching import MatchRecord
from .neural import probability_to_instances


FUSION_V2_DEFAULTS = {
    "threshold": .65, "fallback_threshold": .95,
    "min_area_fraction": .0001, "min_area_pixels": 16, "max_instances": 16,
    "min_quality": .25, "min_inliers": 8, "min_inlier_ratio": .5,
    "max_residual": 4., "require_verified": True,
    "max_bidirectional_error": 3., "max_photometric_error": .14,
    "max_text_overlap": .15, "min_photometric_fraction": .35,
    "require_neural_support": True, "min_neural_support": .10,
    "associate_fragments": True, "transform_error_pixels": 3.,
    "transform_error_fraction": .005,
    "fragment_gap_pixels": 12., "fragment_gap_fraction": .08,
    "growth_radius": 8, "fallback_policy": "disabled",
    "fallback_grouping": "components", "exclude_text": True,
}


def fusion_configuration_v2(config=None):
    value = dict(config or {})
    supplied = value.get("fusion", value)
    cfg = {**FUSION_V2_DEFAULTS, **supplied}
    if "instance_graph" in supplied and "associate_fragments" not in supplied:
        cfg["associate_fragments"] = bool(supplied["instance_graph"])
    for key in ("threshold", "fallback_threshold", "min_area_fraction", "min_quality",
                "min_inlier_ratio", "max_photometric_error", "max_text_overlap",
                "min_photometric_fraction", "min_neural_support", "transform_error_fraction",
                "fragment_gap_fraction"):
        if not np.isfinite(cfg[key]) or not 0 <= float(cfg[key]) <= 1:
            raise ValueError(f"fusion.{key} must be finite and in [0,1].")
    for key in ("min_area_pixels", "max_instances", "min_inliers"):
        if int(cfg[key]) < 1:
            raise ValueError(f"fusion.{key} must be positive.")
    if cfg["max_instances"] > 256:
        raise ValueError("fusion.max_instances cannot exceed 256.")
    for key in ("max_residual", "max_bidirectional_error", "transform_error_pixels",
                "fragment_gap_pixels", "growth_radius"):
        if not np.isfinite(cfg[key]) or float(cfg[key]) < 0:
            raise ValueError(f"fusion.{key} must be finite and nonnegative.")
    if cfg["fallback_policy"] not in {"disabled", "unmatched", "no_geometry"}:
        raise ValueError("fusion.fallback_policy must be disabled, unmatched or no_geometry.")
    if cfg["fallback_grouping"] not in {"components", "panel"}:
        raise ValueError("fusion.fallback_grouping must be components or panel.")
    return cfg


def _bbox(mask):
    yy, xx = np.where(mask)
    return None if not len(xx) else (int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1)


def _regions(context, shape):
    h, w = shape
    boxes = context.get("regions", [(0, 0, w, h)])
    result = []
    for box in boxes:
        if len(box) != 4 or not np.isfinite(box).all():
            raise ValueError("Native panel boxes must contain four finite coordinates.")
        x0, y0, x1, y1 = map(int, box)
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("Native panel box outside image geometry.")
        result.append((x0, y0, x1, y1))
    if not result or result[0] != (0, 0, w, h):
        raise ValueError("The first native region must be the complete image.")
    return result


def _area(box):
    return (box[2]-box[0])*(box[3]-box[1])


def _canonical(record):
    pair = tuple(map(int, record.region_pair))
    if len(pair) != 2:
        return None
    source, target = record.source_mask, record.target_mask
    matrix = np.vstack((record.matrix, [0., 0., 1.]))
    if abs(float(np.linalg.det(matrix))) <= 1e-12:
        return None
    source_box, target_box = _bbox(source), _bbox(target)
    if source_box is None or target_box is None:
        return None
    reverse = pair[0] > pair[1] or (pair[0] == pair[1] and source_box > target_box)
    if reverse:
        try:
            matrix = np.linalg.inv(matrix)
        except np.linalg.LinAlgError:
            return None
        pair = pair[::-1]
        source, target = target, source
        source_box, target_box = target_box, source_box
    if not np.isfinite(matrix).all():
        return None
    return pair, matrix, source, target, source_box, target_box


def _box_gap(a, b):
    return math.hypot(max(a[0]-b[2], b[0]-a[2], 0), max(a[1]-b[3], b[1]-a[3], 0))


def _compatible(a, b, regions, cfg):
    pair, ma, _, _, sa, ta = a
    other, mb, _, _, sb, tb = b
    if pair != other:
        return False
    source_box, target_box = regions[pair[0]], regions[pair[1]]
    x0, y0, x1, y1 = source_box
    probes = np.array([[x0, y0, 1], [x1, y0, 1], [x0, y1, 1],
                       [x1, y1, 1], [(x0+x1)/2, (y0+y1)/2, 1]], dtype=float)
    diagonal = math.hypot(x1-x0, y1-y0)
    error = float(np.sqrt(np.mean(np.sum((probes @ ma[:2].T-probes @ mb[:2].T)**2, axis=1))))
    if error > max(float(cfg["transform_error_pixels"]), diagonal*cfg["transform_error_fraction"]):
        return False
    source_gap = max(float(cfg["fragment_gap_pixels"]), diagonal*cfg["fragment_gap_fraction"])
    target_gap = max(float(cfg["fragment_gap_pixels"]),
                     math.hypot(target_box[2]-target_box[0], target_box[3]-target_box[1])*cfg["fragment_gap_fraction"])
    # A matching transform alone must not unite distant independent operations.
    return bool(_box_gap(sa, sb) <= source_gap and _box_gap(ta, tb) <= target_gap)


def associate_records_v2(records, regions, config=None):
    """Group indexes using pair identity, transferred geometry and both endpoints."""
    cfg = fusion_configuration_v2(config)
    canonical = [_canonical(record) for record in records]
    if any(value is None for value in canonical):
        raise ValueError("Singular correspondence transformation cannot be associated.")
    if any(min(item[0]) < 0 or max(item[0]) >= len(regions) for item in canonical):
        raise ValueError("Record references an unknown native region.")
    groups = [[i] for i in range(len(records))]
    if not cfg["associate_fragments"]:
        return groups
    changed = True
    while changed:
        changed = False
        for i in range(len(groups)):
            for j in range(i+1, len(groups)):
                if all(_compatible(canonical[a], canonical[b], regions, cfg)
                       for a in groups[i] for b in groups[j]):
                    groups[i].extend(groups.pop(j)); changed = True
                    break
            if changed:
                break
    return groups


def _verification_reason(record, check, cfg):
    if not record.source_mask.any() or not record.target_mask.any():
        return "empty_endpoint"
    if record.inlier_count < cfg["min_inliers"] or record.inlier_ratio < cfg["min_inlier_ratio"]:
        return "inlier_support"
    if record.quality < cfg["min_quality"] or record.residual > cfg["max_residual"]:
        return "quality_or_residual"
    if cfg["require_verified"] and (check is None or check.get("verified") is not True):
        return "unverified"
    if check is not None:
        for key, maximum in (("bidirectional_error", cfg["max_bidirectional_error"]),
                             ("photometric_error", cfg["max_photometric_error"]),
                             ("text_overlap", cfg["max_text_overlap"])):
            if key not in check:
                if cfg["require_verified"]:
                    return "missing_"+key
                continue
            value = check[key]
            if not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value) or value < 0 or value > maximum:
                return key
        value = check.get("photometric_fraction", 1.)
        if not np.isfinite(value) or value < cfg["min_photometric_fraction"]:
            return "photometric_fraction"
    return None


def _text_mask(context, shape):
    mask = np.zeros(shape, bool)
    h, w = shape
    for box in context.get("text_boxes", []):
        if len(box) != 4 or not np.isfinite(box).all():
            raise ValueError("Text boxes require four finite coordinates.")
        x0, y0, x1, y1 = map(int, box)
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("Text box outside original image.")
        mask[y0:y1, x0:x1] = True
    return mask


def _panel_indexes(regions):
    indexes = list(range(1, len(regions))) or [0]
    # Small overlapping panels own their pixels before larger containers.
    return sorted(indexes, key=lambda i: (_area(regions[i]), regions[i], i))


def _semantic_masks(probability, occupied, regions, cfg, threshold, maximum):
    """Bounded per-panel fallback; independent panels never become one instance."""
    masks, covered = [], np.asarray(occupied, bool).copy()
    for panel in _panel_indexes(regions):
        x0, y0, x1, y1 = regions[panel]
        crop = probability[y0:y1, x0:x1].copy()
        allowed = ~covered[y0:y1, x0:x1]
        # threshold=0 must not resurrect occupied/out-of-panel pixels.
        crop = np.where(allowed & (crop >= threshold), crop, -1.).astype(np.float32)
        foreground = (crop >= threshold).astype(np.float32)
        local = probability_to_instances(foreground, {
            "threshold": .5, "min_area_fraction": cfg["min_area_fraction"],
            "min_area_pixels": cfg["min_area_pixels"],
            "grouping": "all" if cfg["fallback_grouping"] == "panel" else "components",
            "max_instances": max(1, maximum-len(masks)),
        })
        for mask in local:
            canvas = np.zeros(probability.shape, bool)
            canvas[y0:y1, x0:x1] = mask
            masks.append(canvas)
            if len(masks) >= maximum:
                return masks
        covered[y0:y1, x0:x1] = True
    return masks


def fuse_v2(records, probability=None, config=None, matching_diagnostics=None):
    """Fuse original-coordinate evidence; no ground truth or selection is used."""
    value, context = dict(config or {}), dict(matching_diagnostics or {})
    cfg = fusion_configuration_v2(value)
    mode = value.get("mode", "hybrid")
    if mode not in {"classical", "neural", "hybrid"}:
        raise ValueError("V2 mode must be classical, neural or hybrid.")
    records = list(records)
    if len(records) > 256:
        raise ValueError("V2 fusion accepts at most 256 bounded records.")
    if any(not isinstance(r, MatchRecord) for r in records):
        raise ValueError("V2 records must be MatchRecord instances.")
    shape = records[0].source_mask.shape if records else None
    if any(r.source_mask.shape != shape for r in records):
        raise ValueError("V2 records must share original image geometry.")
    if probability is not None:
        probability = np.asarray(probability, np.float32)
        if probability.ndim != 2 or not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
            raise ValueError("V2 probabilities must be finite H x W values in [0,1].")
        if shape is not None and probability.shape != shape:
            raise ValueError("V2 geometric/neural image shapes differ.")
        shape = probability.shape
    elif mode != "classical":
        raise ValueError("Neural/hybrid V2 requires neural probabilities.")
    if shape is None:
        return [], {"mode": mode, "n_instances": 0, "n_input_records": len(records)}
    regions = _regions(context, shape)
    excluded = _text_mask(context, shape) if cfg["exclude_text"] else np.zeros(shape, bool)
    foreground = ((probability >= cfg["threshold"]) & ~excluded) if probability is not None else None
    diagnostic = {"mode": mode, "n_input_records": len(records), "rejected": {},
                  "n_neural_fallback_instances": 0, "fallback_identity_limitation": False,
                  "area_reference": "native_panel", "n_ambiguous_refinement_pixels": 0}
    if mode == "neural":
        clean = probability.copy(); clean[excluded] = 0.
        masks = _semantic_masks(clean, excluded, regions, cfg, cfg["threshold"], cfg["max_instances"])
        diagnostic.update(n_instances=len(masks), n_neural_fallback_instances=len(masks), fallback_identity_limitation=True)
        return masks, diagnostic
    checks = context.get("record_verification")
    if checks is not None and len(checks) != len(records):
        raise ValueError("Verification metadata must align exactly with geometric records.")
    retained, references, indexes = [], [], []
    for i, record in enumerate(records):
        check = checks[i] if checks is not None else None
        if check is not None and not isinstance(check, dict):
            raise ValueError("Per-record verification must be a JSON object.")
        reason = _verification_reason(record, check, cfg)
        if reason is None and (not np.any(record.source_mask & ~excluded) or not np.any(record.target_mask & ~excluded)):
            reason = "excluded_endpoint"
        pair = tuple(map(int, record.region_pair))
        if reason is None and (len(pair) != 2 or min(pair) < 0 or max(pair) >= len(regions)):
            reason = "unknown_panel"
        if reason is None and _canonical(record) is None:
            reason = "singular_transform"
        if reason is None and mode == "hybrid" and cfg["require_neural_support"]:
            support = min(float(foreground[record.source_mask].mean()), float(foreground[record.target_mask].mean()))
            if support < cfg["min_neural_support"]:
                reason = "neural_support"
        if reason is not None:
            diagnostic["rejected"][reason] = diagnostic["rejected"].get(reason, 0)+1
            continue
        reference = min(_area(regions[pair[0]]), _area(regions[pair[1]]))
        if check is not None and "reference_area" in check:
            supplied = float(check["reference_area"])
            if not np.isfinite(supplied) or supplied <= 0 or not np.isclose(supplied, reference):
                raise ValueError("Invalid native panel reference area.")
        retained.append(record); references.append(reference); indexes.append(i)
    groups = associate_records_v2(retained, regions, cfg)
    masks, minimums = [], []
    for group in groups:
        mask = np.zeros(shape, bool)
        for i in group:
            mask |= retained[i].source_mask | retained[i].target_mask
        mask &= ~excluded
        masks.append(mask)
        minimums.append(max(cfg["min_area_pixels"], math.ceil(min(references[i] for i in group)*cfg["min_area_fraction"])))
    diagnostic["n_records_retained"] = len(retained)
    diagnostic["record_groups"] = [[indexes[i] for i in group] for group in groups]
    diagnostic["n_geometric_groups_before_area_filter"] = len(groups)
    if foreground is not None and masks and cfg["growth_radius"]:
        radius = int(cfg["growth_radius"])
        owner = np.zeros(shape, np.int16)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
        for i, mask in enumerate(masks):
            box = _bbox(mask)
            if box is None:
                continue
            x0, y0, x1, y1 = box
            x0, y0 = max(0, x0-radius), max(0, y0-radius)
            x1, y1 = min(shape[1], x1+radius), min(shape[0], y1+radius)
            anchor = cv2.dilate(mask[y0:y1, x0:x1].astype(np.uint8), kernel).astype(bool)
            local = owner[y0:y1, x0:x1]
            conflict = anchor & (local != 0) & (local != i+1)
            local[anchor & (local == 0)] = i+1
            local[conflict] = -1
        diagnostic["n_ambiguous_refinement_pixels"] = int(np.count_nonzero((owner == -1) & foreground))
        for i, mask in enumerate(masks):
            mask |= foreground & (owner == i+1)
    kept, occupied = [], excluded.copy()
    for mask, minimum in zip(masks, minimums):
        if int(mask.sum()) < minimum or any(np.array_equal(mask, previous) for previous in kept):
            continue
        if len(kept) >= cfg["max_instances"]:
            break
        kept.append(np.ascontiguousarray(mask)); occupied |= mask
    diagnostic["n_geometric_instances"] = len(kept)
    allow_fallback = (mode == "hybrid" and
                      (cfg["fallback_policy"] == "unmatched" or (cfg["fallback_policy"] == "no_geometry" and not kept)))
    if allow_fallback and len(kept) < cfg["max_instances"]:
        fallback = _semantic_masks(probability, occupied, regions, cfg,
                                   max(cfg["threshold"], cfg["fallback_threshold"]), cfg["max_instances"]-len(kept))
        kept.extend(fallback)
        diagnostic["n_neural_fallback_instances"] = len(fallback)
        diagnostic["fallback_identity_limitation"] = bool(fallback)
    diagnostic["n_instances"] = len(kept)
    return kept, diagnostic


class V2Predictor:
    """Bounded native-panel segmentation for an existing CNN/ViT/DINO checkpoint."""

    def __init__(self, config, checkpoint=None, device="auto"):
        self.config = copy.deepcopy(config)
        self.mode = self.config.get("mode", "hybrid")
        if self.mode not in {"classical", "neural", "hybrid"}:
            raise ValueError("V2 mode must be classical, neural or hybrid.")
        fusion_configuration_v2(self.config)
        self.neural = None
        views = self.config.get("neural_views", {})
        self.max_panels = int(views.get("max_panels", 16))
        self.panel_inference = bool(views.get("panel_inference", True))
        if not 1 <= self.max_panels <= 64:
            raise ValueError("neural_views.max_panels must be between 1 and 64.")
        if self.mode != "classical":
            if checkpoint is None:
                raise ValueError("Neural/hybrid V2 requires a checkpoint.")
            from .neural import NeuralPredictor
            self.neural = NeuralPredictor(checkpoint, device=device)

    def evidence(self, image, matching_diagnostics=None):
        from .matching_v2 import detect_matches_v2, panel_context
        image = np.asarray(image)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("V2 expects original uint8 RGB images.")
        started = perf_counter()
        if matching_diagnostics is not None:
            if self.mode != "neural":
                raise ValueError("Precomputed layout is only valid for the separate neural cache branch.")
            records = []
            diagnostic = copy.deepcopy(matching_diagnostics)
            diagnostic["record_verification"] = []
            diagnostic["reused_classical_layout"] = True
        elif self.mode == "neural":
            records = []
            diagnostic = {**panel_context(image, self.config), "record_verification": []}
        else:
            records, diagnostic = detect_matches_v2(image, self.config)
        diagnostic = copy.deepcopy(diagnostic)
        regions = _regions(diagnostic, image.shape[:2])
        diagnostic["regions"] = [list(box) for box in regions]
        probability = None
        if self.neural is not None:
            indexes = _panel_indexes(regions) if self.panel_inference else [0]
            # Retain broad spatial coverage before resolving overlaps smallest-first.
            indexes = sorted(indexes, key=lambda i: (-_area(regions[i]), regions[i], i))[:self.max_panels]
            indexes.sort(key=lambda i: (_area(regions[i]), regions[i], i))
            probability = np.zeros(image.shape[:2], np.float32)
            covered = np.zeros(image.shape[:2], bool)
            for i in indexes:
                x0, y0, x1, y1 = regions[i]
                local = np.asarray(self.neural.predict_proba(image[y0:y1, x0:x1]), np.float32)
                if local.shape != (y1-y0, x1-x0) or not np.isfinite(local).all() or ((local < 0) | (local > 1)).any():
                    raise ValueError("Neural crop prediction lost native panel geometry.")
                allowed = ~covered[y0:y1, x0:x1]
                output = probability[y0:y1, x0:x1]
                output[allowed] = local[allowed]
                covered[y0:y1, x0:x1] = True
            diagnostic["neural_views"] = {"region_indexes": indexes, "n_views": len(indexes),
                                          "covered_pixels": int(covered.sum()), "global_max_fusion": False,
                                          "panel_inference": self.panel_inference}
        diagnostic["evidence_seconds"] = float(perf_counter()-started)
        return records, probability, diagnostic

    def predict_with_diagnostics(self, image):
        records, probability, diagnostic = self.evidence(image)
        masks, fusion = fuse_v2(records, probability, self.config, diagnostic)
        return masks, {**diagnostic, "fusion": fusion}

    def predict(self, image):
        return self.predict_with_diagnostics(image)[0]
