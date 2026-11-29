"""Selective fusion of geometric correspondence pairs and neural foreground.

The graph nodes are *verified correspondence groups*, not connected pixel
components. A source and destination remain in the same instance. Neural-only
fallback cannot infer copy identities and explicitly retains a configurable
global/component policy, to be selected on validation.
"""
from __future__ import annotations

import copy
from time import perf_counter

import cv2
import numpy as np
from scipy import ndimage

from .matching import MatchRecord, detect_matches
from .neural import probability_to_instances

FUSION_DEFAULTS = {
    "threshold": .65, "fallback_threshold": .85, "min_area_fraction": .0001,
    "min_area_pixels": 16, "fallback_grouping": "all", "fallback_policy": "unmatched",
    "geometry_min_quality": .15, "strong_geometry_quality": .45,
    "min_neural_support": .10, "growth_radius": 12,
    "merge_iomin": .35, "max_instances": 32, "instance_graph": True,
    "graph_allow_shared_endpoint": False, "graph_transform_tolerance": .15,
    "assignment_margin": .15,
}


def fusion_configuration(config=None):
    value = dict(config or {})
    cfg = {**FUSION_DEFAULTS, **value.get("fusion", value)}
    if "instance_graph" in value:
        cfg["instance_graph"] = value["instance_graph"]
    for key in ("threshold", "fallback_threshold", "min_area_fraction", "geometry_min_quality",
                "strong_geometry_quality", "min_neural_support", "merge_iomin", "assignment_margin"):
        if not 0 <= float(cfg[key]) <= 1:
            raise ValueError(f"fusion.{key} must be in [0,1].")
    if cfg["fallback_grouping"] not in {"all", "components"}:
        raise ValueError("fusion.fallback_grouping must be all or components.")
    if cfg["fallback_policy"] not in {"unmatched", "no_geometry", "disabled"}:
        raise ValueError("fusion.fallback_policy must be unmatched, no_geometry or disabled.")
    if int(cfg["max_instances"]) < 1 or int(cfg["growth_radius"]) < 0 or int(cfg["min_area_pixels"]) < 1:
        raise ValueError("Invalid fusion limits.")
    return cfg


def _iomin(a, b):
    minimum = min(int(a.sum()), int(b.sum()))
    return float(np.count_nonzero(a & b)/minimum) if minimum else 0.


def _compact_mask(mask):
    yy, xx = np.where(mask)
    if not len(xx):
        return (0, 0, 0, 0), np.empty((0, 0), bool), 0
    box = (int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1)
    return box, mask[box[1]:box[3], box[0]:box[2]], len(xx)


def _compact_iomin(a, b):
    ab, am, aa = a
    bb, bm, ba = b
    x0, y0, x1, y1 = max(ab[0], bb[0]), max(ab[1], bb[1]), min(ab[2], bb[2]), min(ab[3], bb[3])
    if min(aa, ba) == 0 or x0 >= x1 or y0 >= y1:
        return 0.
    intersection = np.count_nonzero(am[y0-ab[1]:y1-ab[1], x0-ab[0]:x1-ab[0]] &
                                    bm[y0-bb[1]:y1-bb[1], x0-bb[0]:x1-bb[0]])
    return float(intersection/min(aa, ba))


def _compatible(a, b, cfg, compact_a=None, compact_b=None):
    # Two shared endpoints identify repeated detections of the same pair. Merely
    # touching one endpoint is insufficient by default: otherwise a chain of
    # ambiguous matches can collapse several ground-truth instances.
    compact_a = compact_a or (_compact_mask(a.source_mask), _compact_mask(a.target_mask))
    compact_b = compact_b or (_compact_mask(b.source_mask), _compact_mask(b.target_mask))
    overlaps = [[_compact_iomin(x, y) for y in compact_b] for x in compact_a]
    same = min(overlaps[0][0], overlaps[1][1])
    swapped = min(overlaps[0][1], overlaps[1][0])
    if max(same, swapped) >= float(cfg["merge_iomin"]):
        return True
    if not cfg["graph_allow_shared_endpoint"]:
        return False
    shared = max(x for row in overlaps for x in row)
    # Optional multi-copy grouping requires strong evidence at the shared root,
    # and comparable local shape deformation. Translations may differ.
    linear_a, linear_b = a.matrix[:, :2], b.matrix[:, :2]
    deformation = np.linalg.norm(linear_a-linear_b)/max(np.linalg.norm(linear_a), 1e-8)
    return bool(shared >= max(.7, float(cfg["merge_iomin"]))
                and min(a.quality, b.quality) >= float(cfg["strong_geometry_quality"])
                and deformation <= float(cfg["graph_transform_tolerance"]))


def associate_records(records, config=None):
    """Return groups of record indexes with conservative complete-link merging.

    Complete-link compatibility prevents a weak transitive bridge from merging
    otherwise unrelated groups. Turning the graph off retains independent pairs.
    """
    cfg = fusion_configuration(config)
    groups = [[i] for i in range(len(records))]
    if not cfg["instance_graph"]:
        return groups
    compact = [(_compact_mask(r.source_mask), _compact_mask(r.target_mask)) for r in records]
    changed = True
    while changed:
        changed = False
        for i in range(len(groups)):
            for j in range(i+1, len(groups)):
                if all(_compatible(records[a], records[b], cfg, compact[a], compact[b]) for a in groups[i] for b in groups[j]):
                    groups[i].extend(groups.pop(j))
                    changed = True
                    break
            if changed:
                break
    return groups


def _finalize(masks, shape, cfg):
    minimum = max(int(cfg["min_area_pixels"]), int(np.ceil(np.prod(shape)*float(cfg["min_area_fraction"]))))
    kept = [np.ascontiguousarray(m, dtype=bool) for m in masks if int(np.count_nonzero(m)) >= minimum]
    # Exact duplicate masks are not separate predicted instances.
    unique = []
    for mask in sorted(kept, key=lambda m: (-int(m.sum()), int(np.flatnonzero(m)[0]))):
        if not any(np.array_equal(mask, previous) for previous in unique):
            unique.append(mask)
        if len(unique) >= int(cfg["max_instances"]):
            break
    return unique


def fuse_with_diagnostics(records, probability=None, config=None):
    """Pure CPU postprocessing, allowing offline validation calibration."""
    value = config or {}
    cfg = fusion_configuration(value)
    mode = value.get("mode", "hybrid")
    if mode not in {"classical", "neural", "hybrid"}:
        raise ValueError("Pipeline mode must be classical, neural or hybrid.")
    records = list(records)
    shape = records[0].source_mask.shape if records else None
    for record in records:
        if not isinstance(record, MatchRecord):
            raise ValueError("Geometric evidence must contain MatchRecord instances.")
        if record.source_mask.shape != shape:
            raise ValueError("All match records must share one original image geometry.")
    if probability is not None:
        probability = np.asarray(probability, dtype=np.float32)
        if probability.ndim != 2 or not np.isfinite(probability).all() or (probability < 0).any() or (probability > 1).any():
            raise ValueError("Neural probabilities must be a finite H x W array in [0,1].")
        if shape is not None and probability.shape != shape:
            raise ValueError("Neural and geometric evidence have different image shapes.")
        shape = probability.shape
    if mode == "neural":
        if probability is None:
            raise ValueError("Neural mode requires probabilities.")
        masks = probability_to_instances(probability, {"threshold": cfg["threshold"],
            "grouping": cfg["fallback_grouping"], "min_area_fraction": cfg["min_area_fraction"],
            "min_area_pixels": cfg["min_area_pixels"], "max_instances": cfg["max_instances"]})
        return masks, {"mode": mode, "n_instances": len(masks), "fallback_identity_limitation": True}
    if mode == "hybrid" and probability is None:
        raise ValueError("Hybrid mode requires neural probabilities; choose classical explicitly to omit the model.")
    if shape is None:
        return [], {"mode": mode, "n_instances": 0, "n_records_retained": 0}
    retained = []
    foreground = probability >= cfg["threshold"] if probability is not None else None
    for record in records:
        if record.quality < float(cfg["geometry_min_quality"]):
            continue
        mask = record.source_mask | record.target_mask
        support = float(np.mean(foreground[mask])) if foreground is not None and mask.any() else 0.
        if mode == "classical" or record.quality >= cfg["strong_geometry_quality"] or support >= cfg["min_neural_support"]:
            retained.append(record)
    groups = associate_records(retained, cfg)
    masks = [np.logical_or.reduce([retained[i].source_mask | retained[i].target_mask for i in group]) for group in groups]
    diagnostic = {"mode": mode, "n_records_retained": len(retained), "n_geometric_groups": len(groups),
                  "instance_graph": bool(cfg["instance_graph"]), "n_ambiguous_neural_components": 0,
                  "n_neural_fallback_instances": 0}
    if mode == "classical":
        masks = _finalize(masks, shape, cfg)
        diagnostic["n_instances"] = len(masks)
        return masks, diagnostic
    labels, count = ndimage.label(foreground, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    # Dilation is bounded in original image pixels, and is only a local mask
    # refinement. A remote neural component is not attached without evidence.
    radius = int(cfg["growth_radius"])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    anchors = [cv2.dilate(m.astype(np.uint8), kernel).astype(bool) if radius else m.copy() for m in masks]
    claimed = np.zeros(count+1, dtype=bool)
    if masks:
        overlaps = np.stack([np.bincount(labels[a].ravel(), minlength=count+1) for a in anchors])
        for label in np.flatnonzero(overlaps[:, 1:].max(axis=0) > 0) + 1:
            scores = overlaps[:, label] / max(1, sizes[label])
            ranking = np.argsort(-scores, kind="stable")
            best = int(ranking[0])
            claimed[label] = True
            if len(scores) > 1 and scores[ranking[1]] > 0 and scores[best]-scores[ranking[1]] < float(cfg["assignment_margin"]):
                diagnostic["n_ambiguous_neural_components"] += 1
                continue
            # Each neural component belongs to at most one group. Restrict its
            # added pixels to a neighborhood of that group's geometric anchors.
            masks[best] |= (labels == label) & anchors[best]
    allow_fallback = cfg["fallback_policy"] == "unmatched" or (cfg["fallback_policy"] == "no_geometry" and not masks)
    if allow_fallback:
        # Explicit binary support prevents a threshold of zero from resurrecting
        # excluded/claimed pixels whose probability had merely been set to zero.
        leftover = ((probability >= cfg["fallback_threshold"]) & foreground & ~claimed[labels]).astype(np.float32)
        fallback = probability_to_instances(leftover, {"threshold": .5,
            "grouping": cfg["fallback_grouping"], "min_area_fraction": cfg["min_area_fraction"],
            "min_area_pixels": cfg["min_area_pixels"], "max_instances": cfg["max_instances"]})
        masks.extend(fallback)
        diagnostic["n_neural_fallback_instances"] = len(fallback)
        diagnostic["fallback_identity_limitation"] = bool(fallback)
    masks = _finalize(masks, shape, cfg)
    diagnostic["n_instances"] = len(masks)
    return masks, diagnostic


def fuse_instances(records, probability=None, config=None):
    """Return masks; accepts the complete pipeline configuration."""
    return fuse_with_diagnostics(records, probability, config)[0]


class HybridPredictor:
    def __init__(self, config, checkpoint=None, device="auto"):
        self.config = copy.deepcopy(config)
        self.mode = self.config.get("mode", "hybrid")
        fusion_configuration(self.config)
        if self.mode not in {"classical", "neural", "hybrid"}:
            raise ValueError("Pipeline mode must be classical, neural or hybrid.")
        self.neural = None
        if self.mode != "classical":
            if checkpoint is None:
                raise ValueError("Neural/hybrid pipeline requires a checkpoint.")
            from .neural import NeuralPredictor
            self.neural = NeuralPredictor(checkpoint, device=device)

    def evidence(self, image):
        started = perf_counter()
        records, matching = ([], {}) if self.mode == "neural" else detect_matches(image, self.config)
        probability = self.neural.predict_proba(image) if self.neural is not None else None
        return records, probability, {"matching": matching, "evidence_seconds": perf_counter()-started}

    def predict_with_diagnostics(self, image):
        records, probability, diagnostic = self.evidence(image)
        masks, fusion = fuse_with_diagnostics(records, probability, self.config)
        return masks, {**diagnostic, "fusion": fusion}

    def predict(self, image):
        return self.predict_with_diagnostics(image)[0]
