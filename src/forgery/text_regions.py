"""Offline DBNet text detection, using a pinned public OpenCV Zoo model.

This detects text regions, not words and not image forgery. Preprocessing follows
OpenCV Zoo models/text_detection_db/db.py at the recorded revision. That upstream
model directory was subsequently removed; this is an explicit archived-model
adapter, not a claim of current upstream maintenance.

Reference: Liao et al., AAAI 2020, https://arxiv.org/abs/1911.08947.
OpenCV Zoo implementation/model directory license: Apache-2.0.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path

import cv2
import numpy as np

MODEL_REVISION = "b32d27c8f138ffd625efc52e2d82f8b7d54dabc7"
MODEL_NAME = "text_detection_DB_IC15_resnet18_2021sep.onnx"
MODEL_SHA256 = "62fce3a058ac519952062fbd2cf45bae661130ce753d2a0fc918f4776ba3a02a"
MODEL_BYTES = 48_770_395
MODEL_URL = (f"https://media.githubusercontent.com/media/opencv/opencv_zoo/{MODEL_REVISION}"
             f"/models/text_detection_db/{MODEL_NAME}")
LICENSE_URL = (f"https://raw.githubusercontent.com/opencv/opencv_zoo/{MODEL_REVISION}"
               "/models/text_detection_db/LICENSE")
SOURCE_URL = (f"https://github.com/opencv/opencv_zoo/blob/{MODEL_REVISION}"
              "/models/text_detection_db/db.py")
DEFAULT_MODEL_PATH = Path(".cache/opencv_db") / MODEL_NAME
LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"


def configuration(config=None):
    raw = dict(config or {})
    raw = dict(raw.get("matching", raw))
    raw.update(raw.pop("v2", {}))
    cfg = {"text_model_path": str(DEFAULT_MODEL_PATH), "text_model_sha256": MODEL_SHA256,
           "text_model_input": 736, "text_binary_threshold": .3,
           "text_polygon_threshold": .5, "text_max_candidates": 200,
           "text_unclip_ratio": 2., "text_box_padding": 2, **raw}
    if cfg["text_model_sha256"] != MODEL_SHA256:
        raise ValueError("opencv_db requires the pinned generic ICDAR15 DBNet SHA256; another detector must be an explicit implementation.")
    size = int(cfg["text_model_input"])
    if size < 32 or size % 32 or int(cfg["text_max_candidates"]) < 1 or int(cfg["text_box_padding"]) < 0:
        raise ValueError("Invalid DBNet input/candidate/padding limits")
    for key in ("text_binary_threshold", "text_polygon_threshold"):
        if not 0 < float(cfg[key]) < 1:
            raise ValueError(f"{key} must be in (0,1)")
    if float(cfg["text_unclip_ratio"]) <= 0:
        raise ValueError("DBNet unclip ratio must be positive")
    return cfg


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_cached_text_model(config=None):
    """Verify the exact local weights. This function never accesses a network."""
    cfg = configuration(config)
    path = Path(cfg["text_model_path"]).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"DBNet text weights are missing: {path}. Run scripts/cache_text_detector.py on an internet-enabled node before offline inference.")
    if path.stat().st_size != MODEL_BYTES or _sha256(path) != MODEL_SHA256:
        raise ValueError("Cached DBNet model differs from the pinned size/SHA256; preserve the invalid file and choose a new text_model_path.")
    return {"path": str(path), "sha256": MODEL_SHA256, "size_bytes": MODEL_BYTES,
            "url": MODEL_URL, "source_url": SOURCE_URL, "revision": MODEL_REVISION,
            "model": MODEL_NAME, "pretraining": "generic scene text detection, ICDAR2015",
            "forgery_training": False, "license": "Apache-2.0", "license_url": LICENSE_URL,
            "license_sha256": LICENSE_SHA256,
            "archived_upstream_model": True}


def prefetch_text_model(config=None):
    """Explicit network prefetch, with bounded bytes and atomic verified output."""
    import os
    import urllib.request
    cfg = configuration(config)
    path = Path(cfg["text_model_path"]).expanduser().resolve()
    if path.exists():
        return check_cached_text_model(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    if temporary.exists():
        raise FileExistsError(f"Preserve the existing partial download: {temporary}")
    try:
        digest, count = hashlib.sha256(), 0
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response, temporary.open("xb") as stream:
            while block := response.read(1024*1024):
                count += len(block)
                if count > MODEL_BYTES:
                    raise ValueError("DBNet download exceeds the pinned model size")
                digest.update(block); stream.write(block)
        if count != MODEL_BYTES or digest.hexdigest() != MODEL_SHA256:
            raise ValueError("Downloaded DBNet bytes differ from the pinned model")
        # Adjacent files share a filesystem. An exclusive hard link publishes
        # complete verified bytes atomically without replacing an existing file.
        os.link(temporary, path)
        temporary.unlink()
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    # License is stored beside the weights for portable redistribution.
    license_path = path.with_name("DBNET_LICENSE.txt")
    if not license_path.exists():
        with urllib.request.urlopen(LICENSE_URL, timeout=30) as response:
            body = response.read(30_000)
        if hashlib.sha256(body).hexdigest() != LICENSE_SHA256:
            raise ValueError("Unexpected DBNet license response")
        with license_path.open("xb") as stream:
            stream.write(body)
    return check_cached_text_model(cfg)


@lru_cache(maxsize=2)
def _detector(path, size_bytes, modified_ns, input_size, binary, polygon, candidates, unclip):
    check_cached_text_model({"text_model_path": path})
    network = cv2.dnn.readNet(path)
    model = cv2.dnn_TextDetectionModel_DB(network)
    model.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    model.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    model.setBinaryThreshold(binary)
    model.setPolygonThreshold(polygon)
    model.setMaxCandidates(candidates)
    model.setUnclipRatio(unclip)
    # Official OpenCV Zoo DB defaults; image supplied below is BGR.
    model.setInputParams(1./255., (input_size, input_size),
                         (122.67891434, 116.66876762, 104.00698793), False, False)
    return model


def detect_text_regions(image, config=None):
    """Return (binary mask, axis-aligned boxes) in the supplied native crop.

    The caller supplies one native panel (or full image only as a fallback).
    Resizing to the network input reproduces the official square-input demo;
    detected quadrilaterals are reprojected before conservative rectangular
    exclusion. This adapter does not perform text recognition.
    """
    cfg = configuration(config)
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim not in (2, 3) or min(image.shape[:2]) < 1:
        raise ValueError("Text detection expects a nonempty uint8 gray/RGB crop")
    if image.ndim == 3 and image.shape[2] != 3:
        raise ValueError("Text detection expects three RGB channels")
    path = Path(cfg["text_model_path"]).expanduser().resolve()
    if not path.is_file():
        # Fail with the actionable, network-free cache diagnostic.
        check_cached_text_model(cfg)
    stat = path.stat()
    size = int(cfg["text_model_input"])
    model = _detector(str(path), stat.st_size, stat.st_mtime_ns, size,
                      float(cfg["text_binary_threshold"]), float(cfg["text_polygon_threshold"]),
                      int(cfg["text_max_candidates"]), float(cfg["text_unclip_ratio"]))
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR if image.ndim == 2 else cv2.COLOR_RGB2BGR)
    view = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    polygons, scores = model.detect(view)
    h, w = image.shape[:2]
    mask, boxes = np.zeros((h, w), bool), []
    padding = int(cfg["text_box_padding"])
    rows = sorted(zip(polygons, np.asarray(scores).ravel()), key=lambda x: -float(x[1]))[:int(cfg["text_max_candidates"])]
    for polygon_points, score in rows:
        points = np.asarray(polygon_points, float).reshape(-1, 2)
        if len(points) < 3 or not np.isfinite(points).all() or not np.isfinite(score):
            raise ValueError("DBNet produced invalid text coordinates/confidence")
        points *= [w/size, h/size]
        lo = np.floor(points.min(axis=0)).astype(int) - padding
        hi = np.ceil(points.max(axis=0)).astype(int) + padding + 1
        x0, y0 = max(0, int(lo[0])), max(0, int(lo[1]))
        x1, y1 = min(w, int(hi[0])), min(h, int(hi[1]))
        if x0 < x1 and y0 < y1:
            mask[y0:y1, x0:x1] = True
            boxes.append([x0, y0, x1, y1])
    return mask, boxes
