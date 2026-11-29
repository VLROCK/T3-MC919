"""Bounded RootSIFT region correspondences for the proposed pipeline.

Unlike the fixed classical baselines, this module retains the two endpoints and
the estimated transform of each correspondence group. Panel proposals are a
separator heuristic, not a trained panel detector. The complete image always
remains available. Optional LightGlue uses public generic SIFT weights and may
only download them through the explicit prefetch function.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import hashlib
import math
import os
from time import perf_counter

import cv2
import numpy as np
from sklearn.cluster import DBSCAN

DEFAULTS = {
    "backend": "rootsift", "rootsift": True, "max_side": 1024,
    "nfeatures": 6000, "max_total_features": 8000, "contrast_threshold": .005,
    "edge_threshold": 10, "sigma": 1.6, "clahe": False,
    "clahe_clip": 2., "mirror": False, "text_exclusion": False,
    "panel_proposals": True, "max_panels": 8, "panel_min_side": 24,
    "panel_min_area_fraction": .015, "separator_min_width": 4,
    "panel_upscale": 2., "panel_target_short_side": 192,
    "include_self_matching": True, "ratio": .8, "neighbors": 5,
    "max_neighbors_per_point": 3, "matcher_batch_size": 64,
    "max_matches": 12000, "min_separation_px": 16.,
    "min_separation_fraction": .01, "cluster_eps_fraction": .04,
    "min_inliers": 8, "min_inliers_sparse": 6,
    "sparse_aspect_ratio": 3., "min_inlier_ratio": .45,
    "ransac_threshold": 3., "ransac_max_iters": 2000,
    "ransac_confidence": .99, "min_scale": .3, "max_scale": 3.,
    "max_anisotropy": 2., "allow_reflection": True, "max_models": 24,
    "max_records": 16, "dilation_radius": 4, "min_area_pixels": 16,
    "refine_masks": True, "photometric_tolerance": .14,
    "photometric_min_fraction": .35, "seed": 42,
    "lightglue_nfeatures": 2048, "lightglue_device": "auto",
    "lightglue_max_pairs": 8, "lightglue_weights": None,
}


@dataclass
class MatchRecord:
    source_mask: np.ndarray
    target_mask: np.ndarray
    matrix: np.ndarray
    inlier_count: int = 0
    inlier_ratio: float = 1.
    quality: float = 1.
    residual: float = 0.
    source_points: np.ndarray = field(default_factory=lambda: np.empty((0, 2), np.float32))
    target_points: np.ndarray = field(default_factory=lambda: np.empty((0, 2), np.float32))
    region_pair: tuple[int, int] = (0, 0)
    backend: str = "rootsift"

    def __post_init__(self):
        for mask in (self.source_mask, self.target_mask):
            if not np.isfinite(mask).all() or not np.isin(mask, [0, 1]).all():
                raise ValueError("Match masks must be finite binary arrays.")
        self.source_mask = np.asarray(self.source_mask, dtype=bool)
        self.target_mask = np.asarray(self.target_mask, dtype=bool)
        self.matrix = np.asarray(self.matrix, dtype=np.float64)
        self.source_points = np.asarray(self.source_points, dtype=np.float32).reshape(-1, 2)
        self.target_points = np.asarray(self.target_points, dtype=np.float32).reshape(-1, 2)
        if self.source_mask.ndim != 2 or self.source_mask.shape != self.target_mask.shape:
            raise ValueError("Match endpoints must be masks with the same two-dimensional shape.")
        if self.matrix.shape != (2, 3) or not np.isfinite(self.matrix).all():
            raise ValueError("Match matrix must be a finite 2 x 3 affine transform.")
        if not np.isfinite([self.quality, self.residual, self.inlier_ratio]).all():
            raise ValueError("Match confidence and residual must be finite.")
        if not 0 <= self.quality <= 1 or not 0 <= self.inlier_ratio <= 1:
            raise ValueError("Match confidences must be in [0,1].")
        if self.source_points.shape != self.target_points.shape:
            raise ValueError("Point correspondence arrays must have the same shape.")
        if not np.isfinite(self.source_points).all() or not np.isfinite(self.target_points).all():
            raise ValueError("Correspondence coordinates must be finite.")

    def to_dict(self):
        """Serializable diagnostics; pixel masks are deliberately excluded."""
        return {"matrix": self.matrix.tolist(), "inlier_count": int(self.inlier_count),
                "inlier_ratio": float(self.inlier_ratio), "quality": float(self.quality),
                "residual": float(self.residual), "region_pair": list(self.region_pair),
                "backend": self.backend, "source_area": int(self.source_mask.sum()),
                "target_area": int(self.target_mask.sum())}


def configuration(config=None):
    value = dict(config or {})
    cfg = {**DEFAULTS, **value.get("matching", value)}
    for key in ("max_side", "nfeatures", "max_total_features", "max_matches",
                "max_records", "max_models", "matcher_batch_size", "max_panels"):
        if int(cfg[key]) < 1:
            raise ValueError(f"matching.{key} must be positive.")
    if cfg["backend"] not in {"rootsift", "lightglue"}:
        raise ValueError("matching.backend must be rootsift or lightglue.")
    if not 0 < float(cfg["ratio"]) < 1 or int(cfg["neighbors"]) < 2:
        raise ValueError("Matching requires ratio in (0,1) and at least two neighbors.")
    if int(cfg["min_inliers_sparse"]) < 4 or int(cfg["min_inliers"]) < 4:
        raise ValueError("At least four inliers are required.")
    if not 0 < float(cfg["ransac_confidence"]) < 1:
        raise ValueError("RANSAC confidence must be in (0,1).")
    if float(cfg["min_scale"]) <= 0 or float(cfg["max_scale"]) < float(cfg["min_scale"]):
        raise ValueError("Invalid allowed scale interval.")
    for key in ("photometric_tolerance", "photometric_min_fraction", "min_inlier_ratio"):
        if not 0 <= float(cfg[key]) <= 1:
            raise ValueError(f"matching.{key} must be in [0,1].")
    return cfg


def rootsift(descriptors):
    value = np.asarray(descriptors, np.float32)
    return np.ascontiguousarray(np.sqrt(value / np.maximum(value.sum(axis=1, keepdims=True), 1e-12)))


def _runs(flags):
    padded = np.r_[False, flags, False].astype(np.int8)
    edges = np.diff(padded)
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def propose_regions(gray, config=None):
    """Return bounded xyxy crops; index zero is always the complete image."""
    cfg = configuration(config)
    h, w = gray.shape
    output = [(0, 0, w, h)]
    if not cfg["panel_proposals"]:
        return output
    cuts = []
    for axis, size in ((0, w), (1, h)):
        # Long nearly constant white or black separators. This intentionally
        # avoids interpreting every low-texture microscopy region as a panel.
        means, stds = gray.mean(axis=axis), gray.std(axis=axis)
        flags = (stds <= 3.) & ((means >= 245.) | (means <= 10.))
        bands = [(a, b) for a, b in _runs(flags) if b-a >= int(cfg["separator_min_width"]) and a > 0 and b < size]
        intervals, start = [], 0
        for a, b in bands:
            if a-start >= int(cfg["panel_min_side"]):
                intervals.append((start, a))
            start = b
        if size-start >= int(cfg["panel_min_side"]):
            intervals.append((start, size))
        cuts.append(intervals or [(0, size)])
    candidates = [(x0, y0, x1, y1) for y0, y1 in cuts[1] for x0, x1 in cuts[0]]
    for box in sorted(candidates, key=lambda b: (-(b[2]-b[0])*(b[3]-b[1]), b)):
        x0, y0, x1, y1 = box
        if box != output[0] and (x1-x0)*(y1-y0) >= gray.size * float(cfg["panel_min_area_fraction"]):
            output.append(box)
        if len(output) > int(cfg["max_panels"]):
            break
    return output


def text_feature_mask(gray):
    """Conservative optional glyph-line heuristic, only for feature exclusion.

    It is not an OCR system and may confuse scientific structures with glyphs.
    It is off by default and never erases pixels from returned instance masks.
    """
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    count, labels, stats, centers = cv2.connectedComponentsWithStats(binary, connectivity=8)
    candidates = [i for i in range(1, count) if 2 <= stats[i, 2] <= 24
                  and 5 <= stats[i, 3] <= 28 and 6 <= stats[i, 4] <= 350]
    candidates = sorted(candidates, key=lambda i: (-int(stats[i, 4]), i))[:512]
    output = np.zeros(gray.shape, np.uint8)
    # Only groups of three or more similarly sized, horizontally arranged glyphs.
    for i in candidates:
        h = stats[i, 3]
        nearby = [j for j in candidates if abs(centers[i, 1]-centers[j, 1]) < .35*h
                  and .6 < stats[j, 3]/h < 1.6 and abs(centers[i, 0]-centers[j, 0]) < 5*h]
        if len(nearby) >= 3:
            x, y, w, h = stats[i, :4]
            output[max(0, y-1):y+h+1, max(0, x-1):x+w+1] = 255
    return output.astype(bool)


def _features(gray, cfg, exclusion=None):
    if min(gray.shape) < 8:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32), np.empty(0), np.empty(0)
    views = [(gray, False)]
    if cfg["mirror"]:
        views.append((cv2.flip(gray, 1), True))
    points, descriptions, scales, angles = [], [], [], []
    limit = min(int(cfg["nfeatures"]), int(cfg["max_total_features"]) // len(views))
    detector = cv2.SIFT_create(nfeatures=max(4, limit), contrastThreshold=float(cfg["contrast_threshold"]),
                               edgeThreshold=float(cfg["edge_threshold"]), sigma=float(cfg["sigma"]))
    for image, mirrored in views:
        feature_mask = None
        if exclusion is not None:
            allowed = (~exclusion).astype(np.uint8) * 255
            feature_mask = cv2.flip(allowed, 1) if mirrored else allowed
        keys, desc = detector.detectAndCompute(image, feature_mask)
        if desc is None:
            continue
        order = sorted(range(len(keys)), key=lambda i: (-keys[i].response, keys[i].pt))[:limit]
        xy = np.array([keys[i].pt for i in order], np.float32)
        if mirrored:
            xy[:, 0] = gray.shape[1] - 1 - xy[:, 0]
        points.extend(xy)
        descriptions.extend(desc[order])
        scales.extend(keys[i].size/2 for i in order)
        angles.extend(keys[i].angle*math.pi/180 for i in order)
    if not descriptions:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32), np.empty(0), np.empty(0)
    desc = np.asarray(descriptions, np.float32)
    if cfg["rootsift"]:
        desc = rootsift(desc)
    return np.asarray(points, np.float32), desc, np.asarray(scales, np.float32), np.asarray(angles, np.float32)


def _region_features(gray, regions, cfg, exclusion):
    """Reserve features for small panels as well as the complete image.

    A separator proposal changes the sampling budget, not the label decision.
    Every coordinate is projected back before spatial exclusion or geometry.
    """
    if len(regions) == 1:
        points, descriptors, _, _ = _features(gray, cfg, exclusion)
        return points, descriptors, [len(points)]
    maximum = int(cfg["max_total_features"])
    full_budget = min(int(cfg["nfeatures"]), max(4, maximum//2))
    each_budget = max(4, (maximum-full_budget)//(len(regions)-1))
    points, descriptors, counts = [], [], []
    for region_id, (x0, y0, x1, y1) in enumerate(regions):
        crop = gray[y0:y1, x0:x1]
        excluded = exclusion[y0:y1, x0:x1] if exclusion is not None else None
        scale = 1. if region_id == 0 else min(float(cfg["panel_upscale"]),
            max(1., float(cfg["panel_target_short_side"])/min(crop.shape)))
        if scale > 1:
            crop = cv2.resize(crop, (round(crop.shape[1]*scale), round(crop.shape[0]*scale)), interpolation=cv2.INTER_CUBIC)
            if excluded is not None:
                excluded = cv2.resize(excluded.astype(np.uint8), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        budget = full_budget if region_id == 0 else each_budget
        xy, desc, _, _ = _features(crop, {**cfg, "nfeatures": budget, "max_total_features": budget}, excluded)
        # Actual rounded resize factors avoid a fractional-pixel drift in strips.
        factors = np.array([crop.shape[1]/(x1-x0), crop.shape[0]/(y1-y0)], np.float32)
        points.extend(xy/factors + [x0, y0]); descriptors.extend(desc); counts.append(len(xy))
    if not points:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32), counts
    # Remove duplicate detections while retaining descriptor changes from a
    # mirrored view. Physical point-pair support is deduplicated before RANSAC.
    points, descriptors = np.asarray(points, np.float32), np.asarray(descriptors, np.float32)
    keys = np.column_stack((np.round(points*2), np.round(descriptors*1000))).astype(np.int32)
    _, unique = np.unique(keys, axis=0, return_index=True)
    indexes = np.sort(unique)[:maximum]
    return points[indexes], descriptors[indexes], counts


def _region_for_points(points, regions):
    x, y = np.median(points, axis=0)
    candidates = [(i, (b[2]-b[0])*(b[3]-b[1])) for i, b in enumerate(regions)
                  if b[0] <= x < b[2] and b[1] <= y < b[3]]
    return min(candidates, key=lambda item: (item[1], item[0]))[0] if candidates else 0


def spatial_matches(points, descriptors, config=None):
    """Generalized nearest-neighbor ratio after spatial exclusions; B x N memory."""
    cfg = configuration(config)
    n = len(points)
    if n < 3:
        return np.empty((0, 3), np.float64)
    separation = float(cfg.get("_min_separation", cfg["min_separation_px"]))
    found = {}
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    for start in range(0, n, int(cfg["matcher_batch_size"])):
        stop = min(n, start + int(cfg["matcher_batch_size"]))
        delta = points[start:stop, None, :] - points[None, :, :]
        allowed = (np.sum(delta*delta, axis=-1) >= separation**2).astype(np.uint8)
        groups = matcher.knnMatch(descriptors[start:stop], descriptors,
                                  k=min(int(cfg["neighbors"]), n), mask=allowed)
        for neighbors in groups:
            # Keep multiple equally good clones when a later distance supplies
            # a clear gap. Avoid making up a ratio when all distances are zero.
            for cut in range(min(len(neighbors)-1, int(cfg["max_neighbors_per_point"]))):
                if neighbors[cut+1].distance > 1e-12 and neighbors[cut].distance < float(cfg["ratio"])*neighbors[cut+1].distance:
                    for match in neighbors[:cut+1]:
                        a, b = sorted((start+match.queryIdx, match.trainIdx))
                        found[(a, b)] = min(found.get((a, b), math.inf), float(match.distance))
                    break
        if len(found) > 2*int(cfg["max_matches"]):
            found = dict(sorted(found.items(), key=lambda item: (item[1], item[0]))[:int(cfg["max_matches"])])
    pairs = sorted(found.items(), key=lambda item: (item[1], item[0]))[:int(cfg["max_matches"])]
    return np.asarray([(a, b, d) for (a, b), d in pairs], np.float64).reshape(-1, 3)


def check_lightglue_cache(config=None):
    cfg = configuration(config)
    try:
        import torch
        from lightglue import LightGlue
    except ImportError as exc:
        raise ImportError("Optional LightGlue requires the project's matching extra. RootSIFT does not need it.") from exc
    filename = f"sift_lightglue_{LightGlue.version.replace('.', '-')}.pth"
    path = Path(cfg["lightglue_weights"]).expanduser() if cfg["lightglue_weights"] else Path(torch.hub.get_dir()) / "checkpoints" / filename
    if not path.is_file():
        raise FileNotFoundError(f"Generic LightGlue weights are not cached: {path}. Run scripts/cache_matching_weights.py before submitting an offline job.")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": str(path.resolve()), "sha256": digest, "feature_family": "sift", "generic_pretraining": True}


def prefetch_lightglue(config=None):
    """Explicit network operation for the login node; never invoked by inference."""
    cfg = configuration(config)
    if cfg["lightglue_weights"]:
        return check_lightglue_cache(cfg)
    import torch
    from lightglue import LightGlue
    filename = f"sift_lightglue_{LightGlue.version.replace('.', '-')}.pth"
    torch.hub.load_state_dict_from_url(LightGlue.url.format(LightGlue.version, "sift_lightglue"),
                                       file_name=filename, map_location="cpu", weights_only=True)
    return check_lightglue_cache(cfg)


@lru_cache(maxsize=2)
def _lightglue_model(path, device):
    import torch
    from lightglue import LightGlue
    model = LightGlue(features=None, input_dim=128, add_scale_ori=True, weights=None, flash=False)
    state = torch.load(path, map_location="cpu", weights_only=True)
    for i in range(model.conf.n_layers):
        for old, new in ((f"self_attn.{i}", f"transformers.{i}.self_attn"),
                         (f"cross_attn.{i}", f"transformers.{i}.cross_attn")):
            state = {key.replace(old, new): value for key, value in state.items()}
    # Official v0.1 weights omit this deterministic, non-learned buffer. Fill
    # exactly that buffer from the constructor; all learned weights must still
    # satisfy a strict state-dict check (no permissive partial loading).
    if "confidence_thresholds" not in state:
        state["confidence_thresholds"] = model.confidence_thresholds.detach().clone()
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def _lightglue_correspondences(gray, regions, cfg):
    info = check_lightglue_cache(cfg)
    import torch
    device = cfg["lightglue_device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _lightglue_model(info["path"], device)
    boxes = list(regions[1:])
    # Generic deterministic crops make this optional adapter useful without a
    # learned panel detector. They never replace complete-image self matching.
    if len(boxes) < 2:
        h, w = gray.shape
        boxes = [(0, 0, w//2, h), (w//2, 0, w, h), (0, 0, w, h//2), (0, h//2, w, h)]
    features = []
    for box in boxes:
        x0, y0, x1, y1 = box
        points, desc, scales, angles = _features(gray[y0:y1, x0:x1],
            {**cfg, "mirror": False, "nfeatures": cfg["lightglue_nfeatures"], "rootsift": True})
        features.append((points, desc, scales, angles))
    sources, targets = [], []
    pairs = 0
    for i, box0 in enumerate(boxes):
        for j in range(i+1, len(boxes)):
            if pairs >= int(cfg["lightglue_max_pairs"]):
                break
            box1 = boxes[j]
            overlap = max(0, min(box0[2], box1[2])-max(box0[0], box1[0])) * max(0, min(box0[3], box1[3])-max(box0[1], box1[1]))
            area = min((box0[2]-box0[0])*(box0[3]-box0[1]), (box1[2]-box1[0])*(box1[3]-box1[1]))
            if area <= 0 or overlap/area > .25 or min(len(features[i][0]), len(features[j][0])) < 4:
                continue
            pairs += 1
            data = {}
            for name, index, box in (("image0", i, box0), ("image1", j, box1)):
                xy, desc, scales, angles = features[index]
                arrays = {"keypoints": xy, "descriptors": desc, "scales": scales, "oris": angles,
                          "image_size": np.array([box[2]-box[0], box[3]-box[1]], np.float32)}
                data[name] = {k: torch.from_numpy(np.asarray(v, np.float32)).unsqueeze(0).to(device) for k, v in arrays.items()}
            with torch.inference_mode():
                matched = model(data)["matches"][0].cpu().numpy()
            if len(matched):
                a = features[i][0][matched[:, 0]] + np.array(box0[:2])
                b = features[j][0][matched[:, 1]] + np.array(box1[:2])
                allowed = np.linalg.norm(a-b, axis=1) >= cfg["_min_separation"]
                sources.extend(a[allowed]); targets.extend(b[allowed])
    return np.asarray(sources, np.float32).reshape(-1, 2), np.asarray(targets, np.float32).reshape(-1, 2), info


def valid_affine(matrix, config=None):
    cfg = configuration(config)
    if matrix is None or np.asarray(matrix).shape != (2, 3) or not np.isfinite(matrix).all():
        return False
    determinant = float(np.linalg.det(matrix[:, :2]))
    singular = np.linalg.svd(matrix[:, :2], compute_uv=False)
    return bool(abs(determinant) > 1e-6 and (determinant > 0 or cfg["allow_reflection"])
                and singular.min() >= cfg["min_scale"] and singular.max() <= cfg["max_scale"]
                and singular.max()/singular.min() <= cfg["max_anisotropy"])


def _point_region(points, shape, radius):
    mask = np.zeros(shape, np.uint8)
    points = np.rint(points).astype(np.int32)
    hull = cv2.convexHull(points)
    if cv2.contourArea(hull) > 0:
        cv2.fillConvexPoly(mask, hull, 1)
    else:
        for x, y in points:
            cv2.circle(mask, (int(x), int(y)), max(1, radius), 1, -1)
    if radius:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1)))
    return mask.astype(bool)


def local_inlier_ratio(source, target, candidates, accepted, padding=3.):
    """Measure support in the proposed endpoint pair, not the entire figure.

    Several valid copy transforms may coexist in one dense endpoint cluster.
    Requiring one transform to explain a fixed fraction of *all* matches would
    reject each of them. Both endpoint windows constrain this local denominator.
    """
    a, b = source[accepted], target[accepted]
    inside = np.ones(len(candidates), dtype=bool)
    for points, support in ((source[candidates], a), (target[candidates], b)):
        inside &= np.all(points >= support.min(axis=0)-padding, axis=1)
        inside &= np.all(points <= support.max(axis=0)+padding, axis=1)
    return float(len(accepted)/max(len(accepted), int(inside.sum())))


def refine_pair(gray, source, target, matrix, config=None):
    """Check aligned photometry, allowing an affine brightness change.

    A low residual is supporting evidence only: flat backgrounds can match by
    chance, so this function is called only after geometric verification.
    """
    cfg = configuration(config)
    h, w = gray.shape
    warped = cv2.warpAffine(gray.astype(np.float32)/255, matrix, (w, h), flags=cv2.INTER_LINEAR)
    warped_mask = cv2.warpAffine(source.astype(np.uint8), matrix, (w, h), flags=cv2.INTER_NEAREST).astype(bool)
    domain = target & warped_mask
    if domain.sum() < int(cfg["min_area_pixels"]):
        return None
    x, y = warped[domain], gray[domain].astype(np.float32)/255
    variance = float(np.var(x))
    gain = np.clip(float(np.mean((x-x.mean())*(y-y.mean()))) / max(variance, 1e-6), .5, 2.) if variance > 1e-6 else 1.
    offset = float(np.clip(np.median(y-gain*x), -.25, .25))
    residual = np.abs(gray.astype(np.float32)/255 - (gain*warped+offset))
    compatible = residual <= float(cfg["photometric_tolerance"])
    fraction = float(np.mean(compatible[domain]))
    if fraction < float(cfg["photometric_min_fraction"]):
        return None
    error = float(np.mean(residual[domain]))
    if cfg["refine_masks"]:
        target = domain & compatible
        source = source & cv2.warpAffine(target.astype(np.uint8), cv2.invertAffineTransform(matrix),
                                         (w, h), flags=cv2.INTER_NEAREST).astype(bool)
    if min(int(source.sum()), int(target.sum())) < int(cfg["min_area_pixels"]):
        return None
    return source, target, error, fraction


def detect_matches(image, config=None):
    """Return (MatchRecord list, JSON diagnostics), without labels/reference image."""
    cfg = configuration(config)
    started = perf_counter()
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or min(image.shape[:2]) < 1:
        raise ValueError("Expected a nonempty RGB uint8 image.")
    cv2.setRNGSeed(int(cfg["seed"]))
    original_shape = image.shape[:2]
    scale = min(1., float(cfg["max_side"])/max(original_shape))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if scale < 1:
        gray = cv2.resize(gray, (max(1, round(gray.shape[1]*scale)), max(1, round(gray.shape[0]*scale))), interpolation=cv2.INTER_AREA)
    raw = gray.copy()
    if cfg["clahe"]:
        gray = cv2.createCLAHE(clipLimit=float(cfg["clahe_clip"]), tileGridSize=(8, 8)).apply(gray)
    regions = propose_regions(gray, cfg)
    exclusion = text_feature_mask(gray) if cfg["text_exclusion"] else None
    cfg["_min_separation"] = max(float(cfg["min_separation_px"]), float(cfg["min_separation_fraction"])*math.hypot(*gray.shape))
    points, descriptions, region_counts = _region_features(gray, regions, cfg, exclusion)
    diagnostic = {"backend": cfg["backend"], "working_shape": list(gray.shape), "n_keypoints": len(points),
                  "panel_proposal_method": "constant_separator_heuristic", "regions": [list(x) for x in regions],
                  "support_ratio_policy": "local_source_and_target_windows",
                  "region_keypoint_counts_before_deduplication": region_counts,
                  "text_feature_exclusion_pixels": int(exclusion.sum()) if exclusion is not None else 0}
    sources, targets = [], []
    if cfg["include_self_matching"]:
        pairs = spatial_matches(points, descriptions, cfg)
        if len(pairs):
            sources.extend(points[pairs[:, 0].astype(int)])
            targets.extend(points[pairs[:, 1].astype(int)])
    if cfg["backend"] == "lightglue":
        a, b, info = _lightglue_correspondences(gray, regions, cfg)
        sources.extend(a); targets.extend(b)
        diagnostic["lightglue_weights"] = info
    source = np.asarray(sources, np.float32).reshape(-1, 2)
    target = np.asarray(targets, np.float32).reshape(-1, 2)
    if len(source):
        a, b = np.round(source*2).astype(np.int32), np.round(target*2).astype(np.int32)
        swapped = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))
        a[swapped], b[swapped] = b[swapped].copy(), a[swapped].copy()
        _, indexes = np.unique(np.column_stack((a, b)), axis=0, return_index=True)
        indexes = np.sort(indexes)
        source, target = source[indexes], target[indexes]
    if len(source) > int(cfg["max_matches"]):
        retained = np.linspace(0, len(source)-1, int(cfg["max_matches"]), dtype=int)
        source, target = source[retained], target[retained]
    diagnostic["n_matches"] = len(source)
    minimum = int(cfg["min_inliers_sparse"] if max(gray.shape)/min(gray.shape) >= float(cfg["sparse_aspect_ratio"]) else cfg["min_inliers"])
    records = []
    if len(source) >= minimum:
        endpoints, reverse = np.unique(np.concatenate((source, target)), axis=0, return_inverse=True)
        labels = DBSCAN(eps=max(8., float(cfg["cluster_eps_fraction"])*math.hypot(*gray.shape)),
                        min_samples=3, n_jobs=1).fit_predict(endpoints)[reverse.ravel()]
        left, right = np.split(labels, 2)
        groups = {}
        for i, (a, b) in enumerate(zip(left, right)):
            if a < 0 or b < 0:
                continue
            if a > b or (a == b and tuple(source[i]) > tuple(target[i])):
                source[i], target[i] = target[i].copy(), source[i].copy()
                a, b = b, a
            groups.setdefault((int(a), int(b)), []).append(i)
        model_count = 0
        for group, indexes in sorted(groups.items(), key=lambda x: (-len(x[1]), x[0])):
            remaining = np.asarray(indexes)
            while len(remaining) >= minimum and model_count < int(cfg["max_models"]):
                matrix, inliers = cv2.estimateAffine2D(source[remaining], target[remaining], method=cv2.RANSAC,
                    ransacReprojThreshold=float(cfg["ransac_threshold"]), maxIters=int(cfg["ransac_max_iters"]),
                    confidence=float(cfg["ransac_confidence"]), refineIters=10)
                model_count += 1
                if inliers is None:
                    break
                inliers = inliers.ravel().astype(bool)
                if inliers.sum() < minimum:
                    break
                if not valid_affine(matrix, cfg):
                    # A dominant implausible transform must not hide a smaller
                    # valid transform elsewhere in the same endpoint cluster.
                    remaining = remaining[~inliers]
                    continue
                accepted = remaining[inliers]
                local_labels = DBSCAN(eps=max(8., float(cfg["cluster_eps_fraction"])*math.hypot(*gray.shape)),
                                      min_samples=3, n_jobs=1).fit_predict(source[accepted])
                for label in sorted(set(local_labels)-{-1}):
                    local = accepted[local_labels == label]
                    if len(local) < 3:
                        continue
                    ratio = local_inlier_ratio(source, target, remaining, local, float(cfg["ransac_threshold"]))
                    if ratio < float(cfg["min_inlier_ratio"]):
                        continue
                    a = _point_region(source[local], gray.shape, int(cfg["dilation_radius"]))
                    b = _point_region(target[local], gray.shape, int(cfg["dilation_radius"]))
                    refined = refine_pair(raw, a, b, matrix, cfg)
                    if refined is None:
                        continue
                    a, b, error, fraction = refined
                    sx, sy = gray.shape[1]/original_shape[1], gray.shape[0]/original_shape[0]
                    transform = np.eye(3); transform[:2] = matrix
                    resize = np.diag([sx, sy, 1.])
                    original_matrix = (np.linalg.inv(resize) @ transform @ resize)[:2]
                    size = (original_shape[1], original_shape[0])
                    a = cv2.resize(a.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
                    b = cv2.resize(b.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
                    quality = float(np.clip(ratio * min(1., len(local)/20) * fraction, 0, 1))
                    region_pair = (_region_for_points(source[local], regions), _region_for_points(target[local], regions))
                    records.append(MatchRecord(a, b, original_matrix, len(local), ratio, quality, error,
                        source[local]/[sx, sy], target[local]/[sx, sy], region_pair, cfg["backend"]))
                    if len(records) >= int(cfg["max_records"]):
                        break
                remaining = remaining[~inliers]
                if len(records) >= int(cfg["max_records"]):
                    break
            if len(records) >= int(cfg["max_records"]) or model_count >= int(cfg["max_models"]):
                break
        diagnostic["n_geometric_models_attempted"] = model_count
    records.sort(key=lambda x: (-x.quality, -x.inlier_count))
    diagnostic.update(n_records=len(records), seconds=perf_counter()-started,
                      records=[r.to_dict() for r in records])
    return records, diagnostic
