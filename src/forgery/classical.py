"""Classical within-image copy-move baselines.

These are deliberately simple, bounded adaptations of keypoint and dense-block
matching pipelines, not reproductions of the cited papers. No reference image or
ground-truth mask is used at inference time. Coordinates in diagnostics refer to
the resized working image; returned masks always have the original image shape.
"""

from __future__ import annotations

from collections import defaultdict
import math
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from scipy.fft import dctn
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN


SPARSE_DEFAULTS: dict[str, Any] = {
    "max_side": 1024,
    "nfeatures": 5000,
    "min_separation_px": 16.0,
    "min_separation_fraction": 0.01,
    "matcher_batch_size": 128,
    "max_matches": 20000,
    "cluster_eps_fraction": 0.04,
    "cluster_min_samples": 3,
    "transform": "affine",
    "ransac_threshold": 3.0,
    "ransac_max_iters": 2000,
    "ransac_confidence": 0.99,
    "min_inliers": 8,
    "min_inlier_ratio": 0.5,
    "max_models": 32,
    "max_regions": 64,
    "dilation_radius": 3,
    "merge_iomin": 0.5,
    "min_area_px": 16,
    "min_area_fraction": 0.0,
    "instance_grouping": "pair",
    "seed": 42,
}
ORB_DEFAULTS = {
    **SPARSE_DEFAULTS,
    "scale_factor": 1.2,
    "nlevels": 8,
    "patch_size": 31,
    "edge_threshold": 31,
    "fast_threshold": 10,
    "wta_k": 2,
    "ratio": 0.8,
    "max_descriptor_distance": 64.0,
}
SIFT_DEFAULTS = {
    **SPARSE_DEFAULTS,
    "n_octave_layers": 3,
    "contrast_threshold": 0.02,
    "edge_threshold": 10,
    "sigma": 1.6,
    "ratio": 0.75,
    "max_descriptor_distance": None,
}
DCT_DEFAULTS = {
    "max_side": 768,
    "block_size": 16,
    "stride": 4,
    "n_coefficients": 15,
    "min_block_std": 2.0,
    "min_cosine_similarity": 0.98,
    "candidate_neighbors": 64,
    "neighbors_per_block": 5,
    "max_blocks": 60000,
    "query_batch_size": 512,
    "min_separation_px": 32.0,
    "offset_bin_size": 4.0,
    "min_support": 20,
    "max_offsets": 32,
    "max_matches": 200000,
    "max_regions": 64,
    "dilation_radius": 0,
    "merge_iomin": 0.5,
    "min_area_px": 16,
    "min_area_fraction": 0.0,
    "instance_grouping": "pair",
    "seed": 42,
}


def _configuration(method: str, config: dict | None) -> dict:
    defaults = {"orb": ORB_DEFAULTS, "sift": SIFT_DEFAULTS, "dct": DCT_DEFAULTS}
    if method not in defaults:
        raise ValueError(f"Unknown classical method {method!r}; expected orb, sift or dct.")
    result = dict(defaults[method])
    config = dict(config or {})
    # Accept either the method YAML itself, or a larger experiment configuration.
    if isinstance(config.get("classical"), dict):
        config = {**config, **config["classical"]}
    if isinstance(config.get(method), dict):
        config = {**config, **config[method]}
    # Postprocessing is shared with neural configurations, but sparse geometry
    # remains specific to the matching baseline.
    if isinstance(config.get("postprocess"), dict):
        config = {**config, **config["postprocess"]}
    result.update({key: value for key, value in config.items() if key in result})
    if result["instance_grouping"] not in {"pair", "all", "components"}:
        raise ValueError("instance_grouping must be pair, all or components.")
    for key in ("max_side", "max_regions", "max_matches"):
        if int(result[key]) < 1:
            raise ValueError(f"{key} must be positive.")
    if not 0 <= float(result["merge_iomin"]) <= 1:
        raise ValueError("merge_iomin must be in [0,1].")
    if method in {"orb", "sift"}:
        if int(result["nfeatures"]) < 2 or int(result["matcher_batch_size"]) < 1:
            raise ValueError("nfeatures >= 2 and matcher_batch_size >= 1 are required.")
        if not 0 < float(result["ratio"]) <= 1:
            raise ValueError("ratio must be in (0,1].")
        if result["transform"] not in {"affine", "homography"}:
            raise ValueError("transform must be affine or homography.")
        if int(result["min_inliers"]) < 4:
            raise ValueError("min_inliers must be at least 4.")
        if int(result["max_models"]) < 1 or float(result["cluster_eps_fraction"]) <= 0:
            raise ValueError("max_models and cluster_eps_fraction must be positive.")
        if not 0 < float(result["ransac_confidence"]) < 1:
            raise ValueError("ransac_confidence must be in (0,1).")
        if method == "orb" and int(result["wta_k"]) != 2:
            raise ValueError("This ORB baseline uses WTA_K=2 with NORM_HAMMING.")
    else:
        block = int(result["block_size"])
        if block < 2 or not 1 <= int(result["n_coefficients"]) < block * block:
            raise ValueError("DCT requires block_size >= 2 and 1 <= n_coefficients < block_size**2.")
        for key in ("stride", "candidate_neighbors", "neighbors_per_block", "max_blocks", "query_batch_size", "min_support", "max_offsets"):
            if int(result[key]) < 1:
                raise ValueError(f"{key} must be positive.")
        if not -1 < float(result["min_cosine_similarity"]) <= 1:
            raise ValueError("min_cosine_similarity must be in (-1,1].")
        if float(result["offset_bin_size"]) <= 0:
            raise ValueError("offset_bin_size must be positive.")
    return result


def _working_image(image: np.ndarray, max_side: int) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an RGB uint8 image with shape (height,width,3).")
    if not image.shape[0] or not image.shape[1]:
        raise ValueError("Images must have nonzero width and height.")
    gray = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY)
    factor = min(1.0, max_side / max(gray.shape))
    if factor < 1:
        gray = cv2.resize(gray, (max(1, round(gray.shape[1] * factor)), max(1, round(gray.shape[0] * factor))), interpolation=cv2.INTER_AREA)
    return gray


def _self_matches(points: np.ndarray, descriptors: np.ndarray, norm: int, cfg: dict) -> np.ndarray:
    """Match using two best *spatially admissible* neighbors, with bounded masks.

    Calling knnMatch first and then filtering self/nearby matches biases the ratio
    test and can remove the true remote copy. Here BFMatcher receives the spatial
    admissibility mask before its nearest-neighbor search. Only B x N masks exist.
    """
    count = len(points)
    if count < 3:
        return np.empty((0, 3), np.float64)
    matcher = cv2.BFMatcher(norm, crossCheck=False)
    separation_sq = float(cfg["_min_separation"]) ** 2
    batch = int(cfg["matcher_batch_size"])
    found: dict[tuple[int, int], float] = {}
    for start in range(0, count, batch):
        stop = min(count, start + batch)
        deltas = points[start:stop, None, :] - points[None, :, :]
        allowed = np.ascontiguousarray((np.sum(deltas * deltas, axis=2) >= separation_sq).astype(np.uint8))
        allowed[np.arange(stop - start), np.arange(start, stop)] = 0
        del deltas
        matches = matcher.knnMatch(descriptors[start:stop], descriptors, k=2, mask=allowed)
        for candidates in matches:
            if len(candidates) != 2:
                continue
            first, second = candidates
            # A zero second distance means multiple equally exact clones. The
            # conventional ratio test cannot disambiguate these: retain none.
            # This known failure mode is reported rather than hidden with GT.
            if second.distance <= 0 or first.distance >= float(cfg["ratio"]) * second.distance:
                continue
            limit = cfg["max_descriptor_distance"]
            if limit is not None and first.distance > float(limit):
                continue
            left, right = sorted((start + first.queryIdx, first.trainIdx))
            if left != right:
                found[(left, right)] = min(found.get((left, right), math.inf), float(first.distance))
    ordered = sorted(found.items(), key=lambda item: (item[1], item[0]))[: int(cfg["max_matches"])]
    return np.asarray([(a, b, distance) for (a, b), distance in ordered], dtype=np.float64).reshape(-1, 3)


def _point_mask(points: np.ndarray, shape: tuple[int, int], radius: int) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    if len(points) < 3:
        return mask.astype(bool)
    polygon = cv2.convexHull(np.rint(points).astype(np.int32))
    if cv2.contourArea(polygon) <= 0:
        return mask.astype(bool)
    cv2.fillConvexPoly(mask, polygon, 1)
    if radius > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        mask = cv2.dilate(mask, kernel)
    return mask.astype(bool)


def _estimate_transform(source: np.ndarray, target: np.ndarray, cfg: dict) -> tuple[np.ndarray | None, np.ndarray | None]:
    if cfg["transform"] == "homography":
        matrix, inliers = cv2.findHomography(
            source, target, cv2.RANSAC, float(cfg["ransac_threshold"]),
            maxIters=int(cfg["ransac_max_iters"]), confidence=float(cfg["ransac_confidence"]),
        )
    else:
        matrix, inliers = cv2.estimateAffine2D(
            source, target, method=cv2.RANSAC,
            ransacReprojThreshold=float(cfg["ransac_threshold"]),
            maxIters=int(cfg["ransac_max_iters"]), confidence=float(cfg["ransac_confidence"]), refineIters=10,
        )
    if matrix is None or not np.isfinite(matrix).all() or inliers is None:
        return None, None
    linear = matrix[:2, :2]
    if abs(float(np.linalg.det(linear))) < 1e-6:
        return None, None
    return matrix, inliers.ravel().astype(bool)


def _sparse_regions(gray: np.ndarray, method: str, cfg: dict, diagnostic: dict) -> list[np.ndarray]:
    if min(gray.shape) < 8:
        diagnostic["n_keypoints"] = 0
        return []
    if method == "orb":
        detector = cv2.ORB_create(
            nfeatures=int(cfg["nfeatures"]), scaleFactor=float(cfg["scale_factor"]),
            nlevels=int(cfg["nlevels"]), edgeThreshold=int(cfg["edge_threshold"]),
            patchSize=int(cfg["patch_size"]), fastThreshold=int(cfg["fast_threshold"]),
            WTA_K=2, scoreType=cv2.ORB_HARRIS_SCORE,
        )
        norm = cv2.NORM_HAMMING
    else:
        detector = cv2.SIFT_create(
            nfeatures=int(cfg["nfeatures"]), nOctaveLayers=int(cfg["n_octave_layers"]),
            contrastThreshold=float(cfg["contrast_threshold"]), edgeThreshold=float(cfg["edge_threshold"]), sigma=float(cfg["sigma"]),
        )
        norm = cv2.NORM_L2
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    diagnostic["n_keypoints"] = len(keypoints)
    if descriptors is None or len(keypoints) < int(cfg["min_inliers"]) * 2:
        return []
    points = np.asarray([point.pt for point in keypoints], np.float32)
    diagonal = math.hypot(*gray.shape)
    cfg["_min_separation"] = max(float(cfg["min_separation_px"]), float(cfg["min_separation_fraction"]) * diagonal)
    matches = _self_matches(points, descriptors, norm, cfg)
    diagnostic["n_matches"] = len(matches)
    if len(matches) < int(cfg["min_inliers"]):
        return []
    source = points[matches[:, 0].astype(int)]
    target = points[matches[:, 1].astype(int)]
    # Endpoint clusters identify local region pairs; keep same-cluster pairs too,
    # because large or adjacent copied regions may lie in one density cluster.
    endpoints, inverse = np.unique(np.concatenate((source, target)), axis=0, return_inverse=True)
    endpoint_labels = DBSCAN(
        eps=float(cfg["cluster_eps_fraction"]) * diagonal,
        min_samples=int(cfg["cluster_min_samples"]), n_jobs=1,
    ).fit_predict(endpoints)[inverse.ravel()]
    left_labels, right_labels = np.split(endpoint_labels, 2)
    grouped: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, (a, b) in enumerate(zip(left_labels, right_labels)):
        if a < 0 or b < 0:
            continue
        # Direction is arbitrary, but must be consistent within an affine fit.
        swap = a > b or (a == b and tuple(source[index]) > tuple(target[index]))
        if swap:
            source[index], target[index] = target[index].copy(), source[index].copy()
            a, b = b, a
        grouped[(int(a), int(b))].append(index)
    regions: list[np.ndarray] = []
    diagnostic["n_endpoint_groups"] = len(grouped)
    diagnostic["n_geometric_models"] = 0
    ordered_groups = sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0]))
    for _, indices in ordered_groups:
        remaining = np.asarray(indices, dtype=int)
        while len(remaining) >= int(cfg["min_inliers"]) and diagnostic["n_geometric_models"] < int(cfg["max_models"]):
            _, inliers = _estimate_transform(source[remaining], target[remaining], cfg)
            if inliers is None or inliers.sum() < int(cfg["min_inliers"]) or inliers.mean() < float(cfg["min_inlier_ratio"]):
                break
            accepted = remaining[inliers]
            diagnostic["n_geometric_models"] += 1
            # Split spatially distant subsets even if they share a transform, so
            # a single convex hull cannot bridge unrelated parts of the figure.
            local_labels = DBSCAN(
                eps=float(cfg["cluster_eps_fraction"]) * diagonal,
                min_samples=3, n_jobs=1,
            ).fit_predict(source[accepted])
            for label in sorted(set(local_labels) - {-1}):
                local = accepted[local_labels == label]
                if len(local) < 3:
                    continue
                a_mask = _point_mask(source[local], gray.shape, int(cfg["dilation_radius"]))
                b_mask = _point_mask(target[local], gray.shape, int(cfg["dilation_radius"]))
                if a_mask.any() and b_mask.any():
                    regions.append(a_mask | b_mask)
                if len(regions) >= int(cfg["max_regions"]):
                    break
            remaining = remaining[~inliers]
            if len(regions) >= int(cfg["max_regions"]):
                break
        if len(regions) >= int(cfg["max_regions"]) or diagnostic["n_geometric_models"] >= int(cfg["max_models"]):
            break
    return regions


def _zigzag_ac(block: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    indices = [(y, x) for y in range(block) for x in range(block) if x or y]
    indices.sort(key=lambda p: (sum(p), p[0] if sum(p) % 2 else -p[0]))
    return tuple(np.asarray(values, dtype=int) for values in zip(*indices[:count]))


def _dense_descriptors(gray: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    block, stride = int(cfg["block_size"]), int(cfg["stride"])
    if min(gray.shape) < block:
        return np.empty((0, 2), np.float32), np.empty((0, int(cfg["n_coefficients"])), np.float32)
    yy, xx = np.meshgrid(np.arange(0, gray.shape[0] - block + 1, stride), np.arange(0, gray.shape[1] - block + 1, stride), indexing="ij")
    positions = np.stack((xx.ravel(), yy.ravel()), axis=1)
    if len(positions) > int(cfg["max_blocks"]):
        # A spatially distributed deterministic subset bounds memory and work.
        positions = positions[np.linspace(0, len(positions) - 1, int(cfg["max_blocks"]), dtype=int)]
    rows, columns = _zigzag_ac(block, int(cfg["n_coefficients"]))
    positions_out, descriptors_out = [], []
    offsets = np.arange(block)
    for start in range(0, len(positions), 1024):
        coords = positions[start:start + 1024]
        patches = gray[coords[:, 1, None, None] + offsets[None, :, None], coords[:, 0, None, None] + offsets[None, None, :]].astype(np.float32)
        keep = patches.std(axis=(1, 2)) >= float(cfg["min_block_std"])
        if not keep.any():
            continue
        transformed = dctn(patches[keep], type=2, axes=(-2, -1), norm="ortho")
        descriptors = transformed[:, rows, columns]
        norms = np.linalg.norm(descriptors, axis=1)
        nonzero = norms > 1e-8
        positions_out.append(coords[keep][nonzero])
        descriptors_out.append(descriptors[nonzero] / norms[nonzero, None])
    if not positions_out:
        return np.empty((0, 2), np.float32), np.empty((0, len(rows)), np.float32)
    return np.concatenate(positions_out).astype(np.float32), np.ascontiguousarray(np.concatenate(descriptors_out), np.float32)


def _dense_matches(positions: np.ndarray, descriptors: np.ndarray, cfg: dict) -> np.ndarray:
    if len(positions) < 2:
        return np.empty((0, 3), np.float64)
    tree = cKDTree(descriptors)
    neighbors = min(int(cfg["candidate_neighbors"]), len(positions))
    radius = math.sqrt(max(0.0, 2 - 2 * float(cfg["min_cosine_similarity"]))) + 1e-6
    batch = int(cfg["query_batch_size"])
    separation = max(float(cfg["min_separation_px"]), float(cfg["block_size"]) * 1.5)
    pairs: dict[tuple[int, int], float] = {}
    for start in range(0, len(positions), batch):
        stop = min(len(positions), start + batch)
        distances, indices = tree.query(descriptors[start:stop], k=neighbors, distance_upper_bound=radius, workers=1)
        if neighbors == 1:
            distances, indices = distances[:, None], indices[:, None]
        for offset in range(stop - start):
            valid = indices[offset] < len(positions)
            candidate_indices = indices[offset][valid]
            candidate_distances = distances[offset][valid]
            remote = np.linalg.norm(positions[candidate_indices] - positions[start + offset], axis=1) >= separation
            accepted_indices = candidate_indices[remote][:int(cfg["neighbors_per_block"])]
            accepted_distances = candidate_distances[remote][:int(cfg["neighbors_per_block"])]
            for partner, distance in zip(accepted_indices, accepted_distances):
                a, b = sorted((start + offset, int(partner)))
                pairs[(a, b)] = min(pairs.get((a, b), math.inf), float(distance))
        # Cap accumulated dictionary as well as the final array.
        if len(pairs) > int(cfg["max_matches"]):
            pairs = dict(sorted(pairs.items(), key=lambda item: (item[1], item[0]))[:int(cfg["max_matches"])])
    ordered = sorted(pairs.items(), key=lambda item: (item[1], item[0]))[:int(cfg["max_matches"])]
    return np.asarray([(a, b, distance) for (a, b), distance in ordered], dtype=np.float64).reshape(-1, 3)


def _block_mask(positions: np.ndarray, shape: tuple[int, int], block: int) -> np.ndarray:
    # Difference arrays make rasterization O(number of blocks + image pixels).
    difference = np.zeros((shape[0] + 1, shape[1] + 1), np.int32)
    positions = positions.astype(int)
    xs, ys = positions[:, 0], positions[:, 1]
    np.add.at(difference, (ys, xs), 1)
    np.add.at(difference, (ys + block, xs), -1)
    np.add.at(difference, (ys, xs + block), -1)
    np.add.at(difference, (ys + block, xs + block), 1)
    return difference.cumsum(axis=0).cumsum(axis=1)[:-1, :-1] > 0


def _dct_regions(gray: np.ndarray, cfg: dict, diagnostic: dict) -> list[np.ndarray]:
    positions, descriptors = _dense_descriptors(gray, cfg)
    diagnostic["n_blocks"] = len(positions)
    matches = _dense_matches(positions, descriptors, cfg)
    diagnostic["n_matches"] = len(matches)
    if len(matches) < int(cfg["min_support"]):
        return []
    source = positions[matches[:, 0].astype(int)]
    target = positions[matches[:, 1].astype(int)]
    delta = target - source
    # Canonical sign (horizontal, then vertical) pools the symmetric directions.
    swap = (delta[:, 0] < 0) | ((delta[:, 0] == 0) & (delta[:, 1] < 0))
    source[swap], target[swap] = target[swap].copy(), source[swap].copy()
    offset_bins = np.rint((target - source) / float(cfg["offset_bin_size"])).astype(np.int32)
    unique, assignment, counts = np.unique(offset_bins, axis=0, return_inverse=True, return_counts=True)
    assignment = assignment.ravel()  # NumPy 2.0 can return an (N,1) inverse.
    order = sorted(range(len(unique)), key=lambda i: (-int(counts[i]), tuple(unique[i])))
    regions = []
    diagnostic["n_offset_groups"] = int(np.sum(counts >= int(cfg["min_support"])))
    for group in order[:int(cfg["max_offsets"])]:
        indices = np.flatnonzero(assignment == group)
        if len(indices) < int(cfg["min_support"]):
            continue
        labels = DBSCAN(eps=max(int(cfg["block_size"]) * 2, int(cfg["stride"]) * 2), min_samples=3, n_jobs=1).fit_predict(source[indices])
        for label in sorted(set(labels) - {-1}):
            local = indices[labels == label]
            if len(local) < int(cfg["min_support"]):
                continue
            region = _block_mask(source[local], gray.shape, int(cfg["block_size"])) | _block_mask(target[local], gray.shape, int(cfg["block_size"]))
            radius = int(cfg["dilation_radius"])
            if radius > 0:
                region = cv2.dilate(region.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))).astype(bool)
            regions.append(region)
            if len(regions) >= int(cfg["max_regions"]):
                return regions
    return regions


def _merge_regions(regions: list[np.ndarray], threshold: float) -> list[np.ndarray]:
    # Iterative merging is transitive: two masks merged later may now connect an
    # earlier pair. The count is capped before this operation.
    output = [region.copy() for region in regions if region.any()]
    changed = True
    while changed:
        changed = False
        for i in range(len(output)):
            for j in range(i + 1, len(output)):
                intersection = np.count_nonzero(output[i] & output[j])
                if intersection and intersection / min(np.count_nonzero(output[i]), np.count_nonzero(output[j])) >= threshold:
                    output[i] |= output[j]
                    output.pop(j)
                    changed = True
                    break
            if changed:
                break
    return output


def _finalize(regions: list[np.ndarray], shape: tuple[int, int], cfg: dict) -> list[np.ndarray]:
    if not regions:
        return []
    regions = _merge_regions(regions[:int(cfg["max_regions"])], float(cfg["merge_iomin"]))
    grouping = cfg["instance_grouping"]
    if grouping == "all":
        regions = [np.logical_or.reduce(regions)]
    elif grouping == "components":
        union = np.logical_or.reduce(regions)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(union.astype(np.uint8), connectivity=8)
        # Rank and cap labels before materializing per-component masks. A noisy
        # image can contain thousands of components even though outputs are
        # capped, so constructing every mask first would waste gigabytes.
        candidates = sorted(range(1, count), key=lambda label: (-int(stats[label, cv2.CC_STAT_AREA]), label))
        regions = [labels == label for label in candidates[:int(cfg["max_regions"])]]
    original = []
    minimum = max(int(cfg["min_area_px"]), math.ceil(float(cfg["min_area_fraction"]) * shape[0] * shape[1]))
    for region in regions:
        if region.shape != shape:
            region = cv2.resize(region.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        if int(region.sum()) >= max(1, minimum):
            original.append(np.ascontiguousarray(region, dtype=bool))
    original.sort(key=lambda mask: (-int(mask.sum()), int(np.flatnonzero(mask)[0])))
    return original[:int(cfg["max_regions"])]


def predict_classical_with_diagnostics(image: np.ndarray, method: str, config: dict | None = None) -> tuple[list[np.ndarray], dict]:
    """Return predicted instances and serializable matching/timing diagnostics.

    ``pair`` keeps each correspondence group's source and destination in one mask;
    ``components`` emits connected components; ``all`` unions every prediction.
    Choose that policy using the training annotation convention and validation,
    never by inspecting test labels. Empty output means authentic.
    """
    started = perf_counter()
    method = method.lower()
    cfg = _configuration(method, config)
    cv2.setRNGSeed(int(cfg["seed"]))
    gray = _working_image(image, int(cfg["max_side"]))
    diagnostic: dict[str, Any] = {"method": method, "working_height": gray.shape[0], "working_width": gray.shape[1]}
    regions = _dct_regions(gray, cfg, diagnostic) if method == "dct" else _sparse_regions(gray, method, cfg, diagnostic)
    masks = _finalize(regions, image.shape[:2], cfg)
    diagnostic.update({"n_predicted_instances": len(masks), "foreground_pixels": int(np.logical_or.reduce(masks).sum()) if masks else 0, "seconds": perf_counter() - started})
    return masks, diagnostic


def predict_classical(image: np.ndarray, method: str, config: dict | None = None) -> list[np.ndarray]:
    """Predict copy-move masks for an RGB uint8 image, without loading labels."""
    return predict_classical_with_diagnostics(image, method, config)[0]
