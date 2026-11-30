"""Native-panel RootSIFT with bounded, explicit geometric verification.

Panel proposals and text exclusion are classical heuristics, not learned panel
detection or OCR. Thumbnail layout coordinates are mapped to the ORIGINAL image
before extracting descriptors. Each resulting record contains both clone ends.
V1 remains unchanged and independently reproducible.
"""
from __future__ import annotations

import math
from time import perf_counter

import cv2
import numpy as np
from sklearn.cluster import DBSCAN

from .matching import (MatchRecord, _features, _point_region, _runs,
                       local_inlier_ratio, spatial_matches, text_feature_mask, valid_affine)


DEFAULTS = {
    "backend": "rootsift", "seed": 42, "proposal_max_side": 1024,
    "panel_max_side": 1024, "max_panels": 16, "min_panel_side": 32,
    "min_panel_area_fraction": .005, "separator_coverage": .985,
    "min_separator_width": 3, "panel_proposals": True,
    "max_total_features": 8000, "features_per_panel": 1200, "features_full_image": 4000,
    "contrast_threshold": .005, "ratio": .8, "mutual_matching": True,
    "include_self_matching": True, "max_pairs": 48, "max_inter_pairs": 32,
    "pair_topk": 4, "max_match_candidates": 2000, "matcher_batch_size": 64,
    "min_separation_px": 16., "min_separation_fraction": .02,
    "min_inliers": 10, "min_inliers_sparse": 8, "min_inlier_ratio": .6,
    "ransac_threshold": 3., "ransac_max_iters": 2000, "ransac_confidence": .995,
    "min_scale": .25, "max_scale": 4., "max_anisotropy": 1.5,
    "allow_reflection": False, "max_models_per_pair": 3, "max_records": 16,
    "cluster_eps_fraction": .06, "dilation_radius": 3,
    "cycle_error": 3., "photometric_tolerance": .12,
    "photometric_min_fraction": .70, "max_photometric_error": .07,
    "photometric_blur_sigma": .6, "min_photometric_correlation": .7,
    "min_texture_std": .025, "min_area_pixels": 16,
    "refine_max_side": 1024, "max_mask_pixels": 512_000_000,
    "text_exclusion": True, "text_max_fraction": .15, "text_boxes_max": 512,
    "text_detector": "heuristic", "ocr_confidence": 70., "ocr_timeout": 15.,
    "text_max_views": 16,
}


def configuration(config=None):
    raw = dict(config or {})
    raw = dict(raw.get("matching", raw))
    raw.update(raw.pop("v2", {}))
    cfg = {**DEFAULTS, **raw}
    if cfg["backend"] != "rootsift":
        raise ValueError("Native matching V2 currently supports RootSIFT only.")
    for key in ("proposal_max_side", "panel_max_side", "max_panels", "min_panel_side", "min_separator_width",
                "max_total_features", "features_per_panel", "features_full_image", "max_pairs",
                "pair_topk", "max_match_candidates", "matcher_batch_size", "max_records",
                "max_models_per_pair", "min_area_pixels", "refine_max_side", "max_mask_pixels"):
        if int(cfg[key]) < 1:
            raise ValueError(f"matching.{key} must be positive")
    if min(int(cfg["min_inliers"]), int(cfg["min_inliers_sparse"])) < 4:
        raise ValueError("At least four inliers are required")
    for key in ("separator_coverage", "min_panel_area_fraction", "min_inlier_ratio",
                "photometric_tolerance", "photometric_min_fraction", "max_photometric_error",
                "text_max_fraction", "min_photometric_correlation"):
        if not 0 <= float(cfg[key]) <= 1:
            raise ValueError(f"matching.{key} must be in [0,1]")
    if not 0 < float(cfg["ratio"]) < 1 or float(cfg["cycle_error"]) <= 0:
        raise ValueError("Invalid ratio or cycle tolerance")
    if cfg["text_detector"] not in {"heuristic", "tesseract", "opencv_db"}:
        raise ValueError("text_detector must be heuristic, tesseract or opencv_db")
    if not 1 <= int(cfg["text_max_views"]) <= 64:
        raise ValueError("text_max_views must be between 1 and 64")
    if int(cfg["max_inter_pairs"]) < 0 or float(cfg["photometric_blur_sigma"]) < 0:
        raise ValueError("Invalid inter-panel pair limit or photometric blur")
    if not 0 <= float(cfg["ocr_confidence"]) <= 100 or float(cfg["ocr_timeout"]) <= 0:
        raise ValueError("Invalid OCR confidence or timeout")
    return cfg


def _rgb(image):
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or min(image.shape[:2]) < 1:
        raise ValueError("Expected a nonempty RGB uint8 image")
    return image


def propose_regions_native(image_rgb, config=None):
    """Recursive whitespace proposals, index zero always the full native image.

    Layout runs on a thumbnail; no descriptor or mask is extracted from it.
    Whitespace cuts recurse so gutters need not span the entire figure.
    """
    cfg = configuration(config)
    image = _rgb(image_rgb)
    h, w = image.shape[:2]
    full = (0, 0, w, h)
    if not cfg["panel_proposals"]:
        return [full]
    scale = min(1., float(cfg["proposal_max_side"])/max(h, w))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    thumb = cv2.resize(gray, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA) if scale < 1 else gray
    th, tw = thumb.shape
    minimum = max(12, round(int(cfg["min_panel_side"])*min(tw/w, th/h)))
    leaves = [(0, 0, tw, th)]
    while len(leaves) < int(cfg["max_panels"]):
        choices = []
        for index, (x0, y0, x1, y1) in enumerate(leaves):
            crop = thumb[y0:y1, x0:x1]
            for axis, size in ((0, crop.shape[1]), (1, crop.shape[0])):
                white = np.mean(crop >= 245, axis=axis) >= float(cfg["separator_coverage"])
                black = np.mean(crop <= 10, axis=axis) >= float(cfg["separator_coverage"])
                for a, b in _runs(white | black):
                    if b-a < int(cfg["min_separator_width"]) or min(a, size-b) < minimum:
                        continue
                    first = (x0, y0, x0+a, y1) if axis == 0 else (x0, y0, x1, y0+a)
                    second = (x0+b, y0, x1, y1) if axis == 0 else (x0, y0+b, x1, y1)
                    # Reject empty margins and splits that create tiny strips.
                    fractions = []
                    for box in (first, second):
                        xx0, yy0, xx1, yy1 = box
                        content = thumb[yy0:yy1, xx0:xx1]
                        fractions.append(float(np.mean((content > 10) & (content < 245))))
                    if min(fractions) < .015:
                        continue
                    balance = min(a, size-b)/max(a, size-b)
                    choices.append(((b-a)*balance*math.sqrt(crop.size), index, first, second))
        if not choices:
            break
        _, index, first, second = max(choices, key=lambda x: (x[0], -x[1]))
        leaves[index:index+1] = [first, second]
    if len(leaves) == 1:
        return [full]
    boxes = []
    for x0, y0, x1, y1 in leaves:
        box = (max(0, round(x0*w/tw)), max(0, round(y0*h/th)),
               min(w, round(x1*w/tw)), min(h, round(y1*h/th)))
        if min(box[2]-box[0], box[3]-box[1]) >= int(cfg["min_panel_side"]) and (
                (box[2]-box[0])*(box[3]-box[1]) >= h*w*float(cfg["min_panel_area_fraction"])):
            boxes.append(box)
    return [full, *sorted(set(boxes), key=lambda b: (b[1], b[0]))] if len(boxes) >= 2 else [full]


def _ocr_mask(gray, cfg):
    """Optional installed Tesseract adapter; never downloads weights/software."""
    import csv
    import io
    import os
    from pathlib import Path
    import shutil
    import subprocess
    import tempfile
    executable = shutil.which("tesseract")
    if executable is None:
        raise RuntimeError("text_detector=tesseract requires an installed Tesseract binary and language data; choose heuristic explicitly otherwise.")
    with tempfile.TemporaryDirectory(prefix="forgery-ocr-") as folder:
        path = Path(folder) / "panel.png"
        if not cv2.imwrite(str(path), gray):
            raise RuntimeError("Could not write the OCR panel")
        output = subprocess.run([executable, str(path), "stdout", "--psm", "11", "tsv"],
            capture_output=True, text=True, check=True, timeout=float(cfg["ocr_timeout"]),
            env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    mask = np.zeros(gray.shape, bool)
    for row in csv.DictReader(io.StringIO(output.stdout), delimiter="\t"):
        if not row.get("text", "").strip() or float(row.get("conf", -1)) < float(cfg["ocr_confidence"]):
            continue
        x, y, w, h = (int(row[name]) for name in ("left", "top", "width", "height"))
        if w > 0 and h > 0:
            mask[max(0, y-1):min(gray.shape[0], y+h+1), max(0, x-1):min(gray.shape[1], x+w+1)] = True
    return mask


def text_exclusion_boxes(gray, config=None):
    """Glyph-line/scale-bar heuristic in the current panel coordinate system.

    A small structure resembling text is not automatically excluded: glyphs
    must form lines. This remains imperfect on scientific textures. No OCR
    model or text recognition is used by the default heuristic. An explicitly
    selected Tesseract adapter requires locally installed generic OCR resources.
    """
    cfg = configuration(config)
    if cfg["text_detector"] == "opencv_db":
        from .text_regions import detect_text_regions
        mask, _ = detect_text_regions(gray, cfg)
        # Generic text detector plus the explicit classical glyph/scale adapter.
        mask |= text_feature_mask(gray)
    else:
        mask = _ocr_mask(gray, cfg) if cfg["text_detector"] == "tesseract" else text_feature_mask(gray)
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])
        if (20 <= w <= .6*gray.shape[1] and 1 <= h <= 6 and w/max(h, 1) >= 10 and area >= .65*w*h):
            mask[max(0, y-1):y+h+1, max(0, x-1):x+w+1] = True
    if cfg["text_detector"] == "heuristic" and float(mask.mean()) > float(cfg["text_max_fraction"]):
        # Saturation often means biological texture was mistaken for glyphs.
        return np.zeros_like(mask), [], True
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    boxes = [tuple(map(int, (x, y, x+w, y+h))) for x, y, w, h, _ in stats[1:]]
    boxes = sorted(boxes, key=lambda b: (b[1], b[0]))[:int(cfg["text_boxes_max"])]
    return mask, boxes, False


def _panel_view(gray, box, cfg):
    x0, y0, x1, y1 = box
    crop = gray[y0:y1, x0:x1]  # Native crop FIRST: never reuse proposal thumbnail.
    scale = min(1., float(cfg["panel_max_side"])/max(crop.shape))
    view = cv2.resize(crop, (max(1, round(crop.shape[1]*scale)), max(1, round(crop.shape[0]*scale))), interpolation=cv2.INTER_AREA) if scale < 1 else crop.copy()
    sx, sy = view.shape[1]/crop.shape[1], view.shape[0]/crop.shape[0]
    return view, sx, sy


def _native_text_boxes(box, boxes, sx, sy):
    x0, y0, x1, y1 = box
    return [[max(x0, int(math.floor(a/sx))+x0), max(y0, int(math.floor(b/sy))+y0),
             min(x1, int(math.ceil(c/sx))+x0), min(y1, int(math.ceil(d/sy))+y0)] for a, b, c, d in boxes]


def _panel_text(gray, box, view, sx, sy, cfg):
    if not cfg["text_exclusion"]:
        return None, [], False
    if cfg["text_detector"] != "opencv_db":
        exclusion, boxes, saturated = text_exclusion_boxes(view, cfg)
        return exclusion, _native_text_boxes(box, boxes, sx, sy), saturated
    from .text_regions import detect_text_regions
    x0, y0, x1, y1 = box
    # DB gets the native crop directly, independently of SIFT's panel_max_side.
    native_mask, native_boxes = detect_text_regions(gray[y0:y1, x0:x1], cfg)
    heuristic, boxes, saturated = text_exclusion_boxes(view, {**cfg, "text_detector": "heuristic"})
    exclusion = heuristic | cv2.resize(native_mask.astype(np.uint8), (view.shape[1], view.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    mapped_boxes = [[a+x0, b+y0, c+x0, d+y0] for a, b, c, d in native_boxes]
    mapped_boxes.extend(_native_text_boxes(box, boxes, sx, sy))
    return exclusion, mapped_boxes, saturated


def panel_context(image_rgb, config=None, regions=None):
    """Native layout/text metadata without computing SIFT (for neural ablations)."""
    cfg = configuration(config)
    image = _rgb(image_rgb)
    regions = propose_regions_native(image, cfg) if regions is None else regions
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    active = list(range(1, len(regions))) if len(regions) > 1 else [0]
    if cfg["text_detector"] == "opencv_db" and len(active) > int(cfg["text_max_views"]):
        raise ValueError("Native panels exceed the explicit DBNet text_max_views budget")
    boxes, saturated = [], []
    if cfg["text_exclusion"]:
        for i in active:
            view, sx, sy = _panel_view(gray, regions[i], cfg)
            _, native_boxes, overfull = _panel_text(gray, regions[i], view, sx, sy, cfg)
            boxes.extend(native_boxes)
            if overfull:
                saturated.append(i)
    return {"regions": [list(b) for b in regions], "text_boxes": boxes,
            "text_heuristic_saturated": saturated, "active_regions": active}


def detect_text_boxes_native(image_rgb, regions=None, config=None):
    return panel_context(image_rgb, config, regions)["text_boxes"]


def _panel_features(gray, box, budget, cfg):
    x0, y0, x1, y1 = box
    view, sx, sy = _panel_view(gray, box, cfg)
    exclusion, native_boxes, saturated = _panel_text(gray, box, view, sx, sy, cfg)
    feature_view = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(view) if cfg.get("clahe", False) else view
    xy, descriptors, _, _ = _features(feature_view, {"nfeatures": budget, "max_total_features": budget,
        "contrast_threshold": cfg["contrast_threshold"], "rootsift": True, "mirror": False,
        "edge_threshold": cfg.get("edge_threshold", 10), "sigma": cfg.get("sigma", 1.6)}, exclusion)
    xy = xy/[sx, sy] + [x0, y0]
    hist = cv2.calcHist([view], [0], None, [32], [0, 256]).ravel().astype(float)
    hist /= max(float(np.linalg.norm(hist)), 1e-12)
    return {"points": xy.astype(np.float32), "descriptors": descriptors,
            "scale": min(sx, sy), "working_shape": list(view.shape), "histogram": hist,
            "text_boxes": native_boxes, "text_saturated": bool(saturated)}


def candidate_pairs(features, regions, config=None):
    """Bound pairs with deterministic intensity/aspect shortlist, not learned retrieval."""
    cfg = configuration(config)
    ids = sorted(features)
    pairs = [(i, i) for i in ids] if cfg["include_self_matching"] else []
    ranked = []
    for offset, i in enumerate(ids):
        for j in ids[offset+1:]:
            a, b = regions[i], regions[j]
            aspect_a, aspect_b = (a[2]-a[0])/(a[3]-a[1]), (b[2]-b[0])/(b[3]-b[1])
            if max(aspect_a/aspect_b, aspect_b/aspect_a) > 4:
                continue
            score = float(features[i]["histogram"] @ features[j]["histogram"]) - .1*abs(math.log(aspect_a/aspect_b))
            ranked.append((score, i, j))
    use = set()
    for i in ids:
        candidates = sorted((r for r in ranked if i in r[1:]), key=lambda r: (-r[0], r[1], r[2]))
        use.update((r[1], r[2]) for r in candidates[:int(cfg["pair_topk"])])
    inter = [(i, j) for _, i, j in sorted(ranked, key=lambda r: (-r[0], r[1], r[2])) if (i, j) in use]
    pairs.extend(inter[:int(cfg["max_inter_pairs"])])
    return pairs[:int(cfg["max_pairs"])]


def _cross_matches(a, b, cfg):
    if min(len(a["points"]), len(b["points"])) < 2:
        return np.empty((0, 3))
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    def directional(x, y):
        accepted = {}
        for start in range(0, len(x), int(cfg["matcher_batch_size"])):
            found = matcher.knnMatch(x[start:start+int(cfg["matcher_batch_size"])], y, k=2)
            for group in found:
                if len(group) == 2 and group[1].distance > 1e-12 and group[0].distance < cfg["ratio"]*group[1].distance:
                    accepted[start+group[0].queryIdx] = (group[0].trainIdx, group[0].distance)
        return accepted
    forward = directional(a["descriptors"], b["descriptors"])
    backward = directional(b["descriptors"], a["descriptors"]) if cfg["mutual_matching"] else {}
    rows = [(i, j, d) for i, (j, d) in forward.items() if not cfg["mutual_matching"] or backward.get(j, (-1,))[0] == i]
    return np.asarray(sorted(rows, key=lambda r: (r[2], r[0], r[1]))[:int(cfg["max_match_candidates"])], float).reshape(-1, 3)


def _orient_intra(source, target, epsilon):
    """Orient reciprocal self-matches by endpoint clusters before RANSAC.

    Descriptor response ordering is not a physical source/destination ordering.
    Cluster centers also handle a vertically translated copy with overlapping
    x coordinates, where lexicographically sorting each point pair is unstable.
    """
    source, target = source.copy(), target.copy()
    points, inverse = np.unique(np.concatenate((source, target)), axis=0, return_inverse=True)
    labels = DBSCAN(eps=epsilon, min_samples=3, n_jobs=1).fit_predict(points)
    a, b = np.split(labels[inverse.ravel()], 2)
    centers = {int(label): tuple(np.median(points[labels == label], axis=0)) for label in set(labels)-{-1}}
    swapped = []
    for index, (left, right) in enumerate(zip(a, b)):
        x = centers[int(left)] if left >= 0 else tuple(source[index])
        y = centers[int(right)] if right >= 0 else tuple(target[index])
        if x > y or (x == y and tuple(source[index]) > tuple(target[index])):
            swapped.append(index)
    source[swapped], target[swapped] = target[swapped].copy(), source[swapped].copy()
    return source, target


def _roi(points, shape, radius):
    h, w = shape
    x0, y0 = np.maximum(0, np.floor(points.min(axis=0)).astype(int)-radius-1)
    x1, y1 = np.minimum([w, h], np.ceil(points.max(axis=0)).astype(int)+radius+2)
    box = tuple(map(int, (x0, y0, x1, y1)))
    mask = _point_region(points-[x0, y0], (y1-y0, x1-x0), radius)
    return box, mask


def _homogeneous(matrix):
    result = np.eye(3)
    result[:2] = matrix
    return result


def _translation(x, y):
    result = np.eye(3); result[:2, 2] = (x, y)
    return result


def _one_way(gray_a, gray_b, mask_a, mask_b, transform, cfg):
    h, w = gray_b.shape
    sigma = float(cfg["photometric_blur_sigma"])
    if sigma > 0:
        # Mild low-pass tolerance to SIFT subpixel localization and affine
        # interpolation; correlation still rejects unrelated blurred textures.
        gray_a = cv2.GaussianBlur(gray_a, (0, 0), sigma)
        gray_b = cv2.GaussianBlur(gray_b, (0, 0), sigma)
    warped = cv2.warpAffine(gray_a, transform[:2], (w, h), flags=cv2.INTER_LINEAR)
    domain = mask_b & cv2.warpAffine(mask_a.astype(np.uint8), transform[:2], (w, h), flags=cv2.INTER_NEAREST).astype(bool)
    if int(domain.sum()) < int(cfg["min_area_pixels"]):
        return None
    x, y = warped[domain], gray_b[domain]
    if min(float(np.std(x)), float(np.std(y))) < float(cfg["min_texture_std"]):
        return None
    covariance = float(np.mean((x-x.mean())*(y-y.mean())))
    correlation = covariance/max(float(np.std(x)*np.std(y)), 1e-8)
    if correlation < float(cfg["min_photometric_correlation"]):
        return None
    gain = np.clip(covariance/max(float(np.var(x)), 1e-6), .5, 2.)
    offset = np.clip(float(np.median(y-gain*x)), -.25, .25)
    residual = np.abs(gray_b-(gain*warped+offset))
    fraction = float(np.mean(residual[domain] <= cfg["photometric_tolerance"]))
    error = float(np.mean(residual[domain]))
    if fraction < cfg["photometric_min_fraction"] or error > cfg["max_photometric_error"]:
        return None
    return domain & (residual <= cfg["photometric_tolerance"]), error, fraction, correlation


def verify_bidirectional(gray, source, target, matrix, scale, text_boxes, config=None):
    """Independent reverse fit, cycle consistency, and two local photometric checks.

    Work is cropped to endpoint supports, avoiding repeated figure-sized float
    warps. Large supports are verified at bounded local resolution, then masks
    are restored to original coordinates.
    """
    cfg = configuration(config)
    threshold = float(cfg["ransac_threshold"])/max(scale, 1e-6)
    reverse, rev_inliers = cv2.estimateAffine2D(target, source, method=cv2.RANSAC,
        ransacReprojThreshold=threshold, maxIters=int(cfg["ransac_max_iters"]),
        confidence=float(cfg["ransac_confidence"]), refineIters=10)
    if not valid_affine(matrix, cfg) or not valid_affine(reverse, cfg) or rev_inliers is None:
        return None
    projected = source @ matrix[:, :2].T + matrix[:, 2]
    cycled = projected @ reverse[:, :2].T + reverse[:, 2]
    cycle = float(np.median(np.linalg.norm(cycled-source, axis=1)))
    if cycle*scale > float(cfg["cycle_error"]) or float(np.mean(rev_inliers)) < cfg["min_inlier_ratio"]:
        return None
    radius = max(1, int(round(cfg["dilation_radius"]/max(scale, 1e-6))))
    box_a, mask_a = _roi(source, gray.shape, radius)
    box_b, mask_b = _roi(target, gray.shape, radius)
    masks, images, changes = [], [], []
    for box, mask in ((box_a, mask_a), (box_b, mask_b)):
        x0, y0, x1, y1 = box
        crop = gray[y0:y1, x0:x1]
        factor = min(1., float(cfg["refine_max_side"])/max(crop.shape))
        size = (max(1, round(crop.shape[1]*factor)), max(1, round(crop.shape[0]*factor)))
        image = cv2.resize(crop, size, interpolation=cv2.INTER_AREA).astype(np.float32)/255
        current = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
        change = np.diag([size[0]/crop.shape[1], size[1]/crop.shape[0], 1.]) @ _translation(-x0, -y0)
        images.append(image); masks.append(current); changes.append(change)
    local_forward = changes[1] @ _homogeneous(matrix) @ np.linalg.inv(changes[0])
    local_reverse = changes[0] @ _homogeneous(reverse) @ np.linalg.inv(changes[1])
    forward = _one_way(images[0], images[1], masks[0], masks[1], local_forward, cfg)
    backward = _one_way(images[1], images[0], masks[1], masks[0], local_reverse, cfg)
    if forward is None or backward is None:
        return None
    full_masks, overlaps = [], []
    for box, verified in ((box_a, backward[0]), (box_b, forward[0])):
        x0, y0, x1, y1 = box
        restored = cv2.resize(verified.astype(np.uint8), (x1-x0, y1-y0), interpolation=cv2.INTER_NEAREST).astype(bool)
        if int(restored.sum()) < int(cfg["min_area_pixels"]):
            return None
        exclusion = np.zeros(restored.shape, bool)
        for tx0, ty0, tx1, ty1 in text_boxes:
            ax, ay, bx, by = max(x0, tx0), max(y0, ty0), min(x1, tx1), min(y1, ty1)
            if ax < bx and ay < by:
                exclusion[ay-y0:by-y0, ax-x0:bx-x0] = True
        overlaps.append(float(np.mean(exclusion[restored])))
        full = np.zeros(gray.shape, bool); full[y0:y1, x0:x1] = restored & ~exclusion
        full_masks.append(full)
    if max(overlaps) > float(cfg.get("max_text_overlap", .25)) or min(int(m.sum()) for m in full_masks) < cfg["min_area_pixels"]:
        return None
    return full_masks, {"verified": True, "bidirectional_error": cycle,
                        "photometric_error": max(forward[1], backward[1]),
                        "photometric_fraction": min(forward[2], backward[2]),
                        "photometric_correlation": min(forward[3], backward[3]),
                        "text_overlap": max(overlaps)}


def detect_matches_v2(image_rgb, config=None):
    """Return original-resolution MatchRecords and bounded JSON-safe diagnostics."""
    cfg = configuration(config)
    image = _rgb(image_rgb)
    started = perf_counter()
    cv2.setRNGSeed(int(cfg["seed"]))
    regions = propose_regions_native(image, cfg)
    active = list(range(1, len(regions))) if len(regions) > 1 else [0]
    if cfg["text_detector"] == "opencv_db" and len(active) > int(cfg["text_max_views"]):
        raise ValueError("Native panels exceed the explicit DBNet text_max_views budget")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    features, boxes = {}, []
    ceiling = int(cfg["features_full_image"] if active == [0] else cfg["features_per_panel"])
    budget = min(ceiling, int(cfg["max_total_features"])//len(active))
    for i in active:
        features[i] = _panel_features(gray, regions[i], budget, cfg)
        boxes.extend(features[i]["text_boxes"])
    pairs = candidate_pairs(features, regions, cfg)
    records, checks = [], []
    capacity = min(int(cfg["max_records"]), int(cfg["max_mask_pixels"])//max(1, 2*gray.size))
    if capacity < 1:
        raise ValueError("Native image exceeds the retained mask budget; explicitly raise max_mask_pixels or use a tiled workflow.")
    diag = {"version": 2, "backend": "rootsift", "regions": [list(b) for b in regions],
            "panel_proposal_method": "recursive_whitespace_thumbnail_native_crops",
            "pair_retrieval_method": "intensity_histogram_aspect_topk_not_learned",
            "text_exclusion_method": ("disabled" if not cfg["text_exclusion"] else
                ("generic_opencv_dbnet_ICDAR15_plus_classical_heuristic" if cfg["text_detector"] == "opencv_db" else
                ("installed_tesseract_and_scale_bar" if cfg["text_detector"] == "tesseract"
                 else "glyph_line_and_scale_bar_heuristic_not_OCR"))),
            "text_boxes": boxes, "active_regions": active, "pairs": [list(p) for p in pairs],
            "feature_counts": {str(i): int(len(v["points"])) for i, v in features.items()},
            "working_shapes": {str(i): v["working_shape"] for i, v in features.items()},
            "text_heuristic_saturated": [i for i, v in features.items() if v["text_saturated"]],
            "n_keypoints": sum(len(v["points"]) for v in features.values()),
            "record_capacity": capacity, "n_records_verified_before_budget": 0,
            "mask_budget_scope": "retained records; verification uses at most one additional candidate",
            "n_matches": 0, "n_models": 0,
            "n_verification_rejected": 0, "n_regions": len(regions)}
    for i, j in pairs:
        if capacity < 1:
            break
        a, b = features[i], features[j]
        scale = min(a["scale"], b["scale"])
        if i == j:
            region = regions[i]
            cfg_self = {**cfg, "max_matches": cfg["max_match_candidates"], "neighbors": 5,
                "max_neighbors_per_point": 3, "_min_separation": max(float(cfg["min_separation_px"]),
                    float(cfg["min_separation_fraction"])*math.hypot(region[2]-region[0], region[3]-region[1]))}
            matched = spatial_matches(a["points"], a["descriptors"], cfg_self)
        else:
            matched = _cross_matches(a, b, cfg)
        diag["n_matches"] += len(matched)
        if not len(matched):
            continue
        source = a["points"][matched[:, 0].astype(int)]
        target = b["points"][matched[:, 1].astype(int)]
        panel_diagonal = math.hypot(regions[i][2]-regions[i][0], regions[i][3]-regions[i][1])
        if i == j:
            source, target = _orient_intra(source, target,
                max(8/max(scale, 1e-6), cfg["cluster_eps_fraction"]*panel_diagonal))
        remaining = np.arange(len(source))
        aspect = max((regions[i][2]-regions[i][0])/(regions[i][3]-regions[i][1]), (regions[i][3]-regions[i][1])/(regions[i][2]-regions[i][0]))
        minimum = int(cfg["min_inliers_sparse"] if aspect >= 3 else cfg["min_inliers"])
        for _ in range(int(cfg["max_models_per_pair"])):
            if len(remaining) < minimum:
                break
            diag["n_models"] += 1
            matrix, accepted_mask = cv2.estimateAffine2D(source[remaining], target[remaining], method=cv2.RANSAC,
                ransacReprojThreshold=float(cfg["ransac_threshold"])/max(scale, 1e-6),
                maxIters=int(cfg["ransac_max_iters"]), confidence=float(cfg["ransac_confidence"]), refineIters=10)
            if matrix is None or accepted_mask is None:
                break
            accepted_mask = accepted_mask.ravel().astype(bool)
            accepted = remaining[accepted_mask]
            if len(accepted) < minimum:
                break
            candidate_indexes = remaining.copy()
            remaining = remaining[~accepted_mask]
            if not valid_affine(matrix, cfg):
                continue
            labels = DBSCAN(eps=max(8/max(scale, 1e-6), cfg["cluster_eps_fraction"]*panel_diagonal), min_samples=3, n_jobs=1).fit_predict(source[accepted])
            for label in sorted(set(labels)-{-1}):
                local = accepted[labels == label]
                if len(local) < minimum:
                    continue
                ratio = local_inlier_ratio(source, target, candidate_indexes, local, cfg["ransac_threshold"]/max(scale, 1e-6))
                if ratio < cfg["min_inlier_ratio"]:
                    continue
                verified = verify_bidirectional(gray, source[local], target[local], matrix, scale, boxes, cfg)
                if verified is None:
                    diag["n_verification_rejected"] += 1
                    continue
                masks, check = verified
                check["reference_area"] = float(min((regions[k][2]-regions[k][0])*(regions[k][3]-regions[k][1]) for k in (i, j)))
                check["endpoints_region_pair"] = [int(i), int(j)]
                quality = float(np.clip(ratio*min(1., len(local)/20)*check["photometric_fraction"], 0, 1))
                records.append(MatchRecord(masks[0], masks[1], matrix, len(local), ratio, quality,
                    check["photometric_error"], source[local], target[local], (int(i), int(j)), "rootsift_v2"))
                checks.append(check)
                diag["n_records_verified_before_budget"] += 1
                if len(records) > capacity:
                    worst = min(range(len(records)), key=lambda k: (records[k].quality, records[k].inlier_count, -k))
                    records.pop(worst); checks.pop(worst)
    order = sorted(range(len(records)), key=lambda k: (-records[k].quality, -records[k].inlier_count))
    records, checks = [records[k] for k in order], [checks[k] for k in order]
    diag.update(n_records=len(records), record_verification=checks,
                records=[r.to_dict() for r in records], seconds=float(perf_counter()-started))
    return records, diag
