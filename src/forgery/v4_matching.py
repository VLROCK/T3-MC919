"""Label-free region retrieval, nonidentity geometry and aligned dense refinement."""
from __future__ import annotations
import math
import cv2
import numpy as np

from . import matching_v3 as base
from . import matching_v31 as legacy


def region_candidates(image, layout, cfg):
    h, w = image.shape[:2]; rc = cfg['retrieval']; result = []
    def add(box, domain, kind, panel):
        x0, y0, x1, y1 = base.checked_box(box, (h, w))
        if min(x1 - x0, y1 - y0) < rc['minimum_crop_side']: return
        key = (x0, y0, x1, y1, kind)
        if any(tuple(r['box']) + (r['kind'],) == key for r in result): return
        result.append({'box': [x0, y0, x1, y1], 'domain': domain, 'kind': kind, 'panel': panel})
    panels = layout.get('typed_panels') or [{'box': b, 'domain': 'unknown'} for b in layout.get('panels', [])]
    if not panels: panels = [{'box': [0, 0, w, h], 'domain': 'unknown'}]
    for i, panel in enumerate(panels):
        box, domain = panel['box'], panel['domain']; add(box, domain, 'panel', i)
    # Lanes receive a separate budget; they cannot be crowded out by generic tiles.
    for lane in layout.get('lanes', []): add(lane['box'], 'blot', 'lane', lane['panel'])
    for i, panel in enumerate(panels):
        x0, y0, x1, y1 = panel['box']; domain = panel['domain']
        if domain == 'blot': continue
        width, height = x1 - x0, y1 - y0
        for nr, nc in ((3, 3),):
            cw = min(width, math.ceil(width / nc * (1 + rc['tile_overlap'])))
            ch = min(height, math.ceil(height / nr * (1 + rc['tile_overlap'])))
            for yy in np.linspace(y0, y1 - ch, nr).astype(int):
                for xx in np.linspace(x0, x1 - cw, nc).astype(int):
                    if sum(r['kind'] == 'tile' and r['panel'] == i for r in result) >= rc['max_tiles_per_panel']: break
                    add([int(xx), int(yy), int(xx + cw), int(yy + ch)], domain, 'tile', i)
    result = result[:rc['max_regions']]
    return result


def retrieve(regions, vectors, cfg):
    if len(regions) != len(vectors): raise ValueError('Region/embedding count mismatch.')
    if not len(regions): return []
    vectors = np.asarray(vectors, np.float32)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    similarity = vectors @ vectors.T; found = {}
    for i, region in enumerate(regions):
        candidates = []
        for j, other in enumerate(regions):
            if i == j or (region['domain'] == 'blot') != (other['domain'] == 'blot'): continue
            if (region['kind'] == 'lane') != (other['kind'] == 'lane'): continue
            # Overlapping tiles may share pixels: exclude those pairs, not just exact boxes.
            if base.iomin(np.array(region['box']), np.array(other['box'])) > .10: continue
            threshold = cfg['lane_similarity'] if region['kind'] == 'lane' else cfg['minimum_similarity']
            if similarity[i, j] >= threshold: candidates.append((float(similarity[i, j]), j))
        for score, j in sorted(candidates, key=lambda x: (-x[0], x[1]))[:cfg['topk']]:
            a, b = sorted((i, j)); found[(a, b)] = max(score, found.get((a, b), -1))
    # Allocate half to panel/tile and half to lanes when both are available.
    ranked = sorted([(a, b, s) for (a, b), s in found.items()], key=lambda x: (-x[2], x[:2]))
    lanes = [p for p in ranked if regions[p[0]]['kind'] == 'lane']
    other = [p for p in ranked if regions[p[0]]['kind'] != 'lane']
    selected = []
    while (lanes or other) and len(selected) < cfg['max_pairs']:
        for queue in (other, lanes):
            if queue and len(selected) < cfg['max_pairs']: selected.append(queue.pop(0))
    return selected


def baseline_records(image, layout, cfg):
    points, descriptors, extraction = base.extract_features(image, cfg)
    allowed = base.valid_mask(layout, image.shape[:2]); h, w = image.shape[:2]
    x = np.clip(np.rint(points[:, 0]).astype(int), 0, w - 1)
    y = np.clip(np.rint(points[:, 1]).astype(int), 0, h - 1)
    keep = allowed[y, x]; points, descriptors = points[keep], np.ascontiguousarray(descriptors[keep])
    ids, distance = legacy.neighbor_search(descriptors, cfg)
    pairs, candidates = legacy.candidates(ids, distance, points, image.shape[:2], cfg)
    records, fits = legacy.robust_clusters(points, pairs['selective'], image.shape[:2], layout, cfg, 'selective')
    return records, {'extraction': extraction, 'candidates': candidates['selective'], 'fits': fits}


def verify_pair(source, target, shape, config, domain='visual', phase='pair_visual'):
    """Reject identity leakage, spatially duplicate keypoints and unsupported fits."""
    source, target = np.asarray(source, np.float32), np.asarray(target, np.float32)
    required = config['min_inliers_blot'] if domain == 'blot' else config['min_inliers_visual']
    if len(source) < required: return None
    unique = np.unique(np.round(np.concatenate([source, target], axis=1) * 2).astype(np.int32), axis=0, return_index=True)[1]
    source, target = source[unique], target[unique]
    cfg = base.configuration({'ransac_threshold': config['ransac_threshold'], 'allow_reflection': True})
    matrix, keep = base.estimate(source, target, cfg)
    if matrix is None or keep.sum() < required or keep.mean() < config['min_inlier_ratio']: return None
    a, b = source[keep], target[keep]
    separation = max(8., max(shape) * .005)
    if np.median(np.linalg.norm(a - b, axis=1)) < separation: return None
    # A line of points cannot support a 2-D copied area, even with a high count.
    if min(cv2.contourArea(cv2.convexHull(p)) for p in (a, b)) < 4: return None
    return base.canonical(base.Cluster(a, b, matrix, phase))


def local_correlation(first, second, window=9):
    first, second = first.astype(np.float32), second.astype(np.float32)
    mean = lambda x: cv2.boxFilter(x, -1, (window, window), normalize=True, borderType=cv2.BORDER_REFLECT)
    a, b = mean(first), mean(second)
    va, vb = np.maximum(mean(first * first) - a * a, 0), np.maximum(mean(second * second) - b * b, 0)
    correlation = (mean(first * second) - a * b) / np.maximum(np.sqrt(va * vb), 1e-6)
    return np.clip(correlation, -1, 1), np.sqrt(np.minimum(va, vb))


def aligned_agreement(image, target_mask, matrix, cfg, blot=False):
    """Evaluate inverse-map samples inside the target ROI; never compare padded zeros."""
    h, w = target_mask.shape; ys, xs = np.where(target_mask)
    if not len(xs): return np.zeros_like(target_mask), {'retained': 0., 'reason': 'empty'}
    pad = cfg['window']; x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
    if (x1 - x0) * (y1 - y0) > cfg['max_roi_pixels']:
        return target_mask.copy(), {'retained': 1., 'reason': 'roi_budget_coarse_fallback'}
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32); inverse = cv2.invertAffineTransform(matrix)
    mapx = inverse[0, 0] * xx + inverse[0, 1] * yy + inverse[0, 2]
    mapy = inverse[1, 0] * xx + inverse[1, 1] * yy + inverse[1, 2]
    valid = (mapx >= 0) & (mapx < w - 1) & (mapy >= 0) & (mapy < h - 1)
    warped = cv2.remap(gray, mapx.astype(np.float32), mapy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    target = gray[y0:y1, x0:x1]
    correlation, texture = local_correlation(warped, target, cfg['window'])
    if blot and cfg['allow_blot_inversion']: correlation = np.abs(correlation)
    agree = (correlation >= cfg['correlation']) & (texture >= cfg['minimum_std']) & valid
    mask = target_mask[y0:y1, x0:x1] & agree
    count, components = cv2.connectedComponents(mask.astype(np.uint8))
    if count > 1:
        sizes = np.bincount(components.ravel()); good = sizes >= max(4, cfg['min_area_pixels'] // 2); good[0] = False
        mask = good[components]
    result = np.zeros_like(target_mask); result[y0:y1, x0:x1] = mask
    retained = float(result.sum() / max(1, target_mask.sum()))
    return result, {'retained': retained, 'mean_correlation_valid': float(correlation[valid].mean()) if valid.any() else 0.}


def refine_record(image, record, geometry_cfg, cfg):
    first, second = base.endpoint_masks(record, image.shape[:2], geometry_cfg)
    original = first | second
    # Expand only the search support, then retain dense agreement within it.
    radius = cfg['growth_pixels']; kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    a = cv2.dilate(first.astype(np.uint8), kernel).astype(bool)
    b = cv2.dilate(second.astype(np.uint8), kernel).astype(bool)
    blot = 'blot' in record.phase or record.phase == 'lane_dense'
    rb, info_b = aligned_agreement(image, b, record.matrix, cfg, blot)
    ra, info_a = aligned_agreement(image, a, cv2.invertAffineTransform(record.matrix), cfg, blot)
    refined = ra | rb
    if refined.sum() < cfg['minimum_retained_fraction'] * original.sum():
        if record.phase == 'lane_dense': return np.zeros_like(original), {'fallback': False, 'rejected_dense_lane': True}
        # A weak local appearance response never unconditionally vetoes geometry.
        return original, {'fallback': True, 'source': info_a, 'target': info_b}
    return refined, {'fallback': False, 'source': info_a, 'target': info_b}


def dense_lane_hypothesis(image, first, second, similarity, cfg):
    """Additional photometric branch for texture-poor lanes; no fictitious RANSAC inliers."""
    if similarity < cfg['pair_matching']['lane_dense_similarity']: return None
    a, b = np.asarray(first['box']), np.asarray(second['box'])
    if base.iomin(a, b) > .05: return None
    scale = (b[2:] - b[:2]) / (a[2:] - a[:2])
    if not .25 <= scale.min() <= scale.max() <= 4 or scale.max() / scale.min() > 1.1: return None
    matrix = np.array([[scale[0], 0, b[0] - scale[0] * a[0]], [0, scale[1], b[1] - scale[1] * a[1]]], np.float64)
    points = lambda box: np.array([[box[0], box[1]], [box[2] - 1, box[1]],
                                   [box[2] - 1, box[3] - 1], [box[0], box[3] - 1]], np.float32)
    h, w = image.shape[:2]; mask = np.zeros((h, w), bool); mask[b[1]:b[3], b[0]:b[2]] = True
    rcfg = {**cfg['refinement'], 'correlation': cfg['pair_matching']['lane_dense_correlation']}
    supported, info = aligned_agreement(image, mask, matrix, rcfg, blot=True)
    if info.get('reason') or supported.sum() < 64 or info['retained'] < .20: return None
    return base.Cluster(points(a), points(b), matrix, 'lane_dense')


def instance_masks(image, records, old_layout, layout, geometry_cfg, refinement_cfg, refine=True, cache=None):
    shape = image.shape[:2]; masks = []; details = []
    groups = base.consolidate(records, shape, geometry_cfg)
    old_allowed, allowed = base.valid_mask(old_layout, shape), base.valid_mask(layout, shape)
    for group in groups:
        mask = np.zeros(shape, bool)
        for record in group:
            key = (id(record), refine)
            if cache is not None and key in cache: candidate, info = cache[key]
            else:
                if refine: candidate, info = refine_record(image, record, geometry_cfg, refinement_cfg)
                else:
                    a, b = base.endpoint_masks(record, shape, geometry_cfg); candidate, info = a | b, {}
                if cache is not None: cache[key] = candidate, info
            mask |= candidate & (old_allowed if record.phase in ('local', 'global') else allowed)
            details.append({'phase': record.phase, **info})
        if mask.sum() >= refinement_cfg['min_area_pixels']: masks.append(mask)
        if len(masks) >= geometry_cfg['max_instances']: break
    return masks, {'groups': len(groups), 'instances': len(masks), 'refinement': details}
