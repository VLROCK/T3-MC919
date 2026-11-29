"""Train-only synthetic copy-move and compound figures.

Functions operate on a semantic union mask: source and destination are both
positive, with no arbitrary source/target direction. The caller must supply
donors exclusively from its frozen training manifest. No external images or
competition-trained weights are involved.
"""
from __future__ import annotations

from io import BytesIO
import math
from typing import Any

import numpy as np
from PIL import Image, ImageFilter


def _check(image: np.ndarray, mask: np.ndarray):
    image, mask = np.asarray(image), np.asarray(mask, dtype=bool)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or mask.shape != image.shape[:2]:
        raise ValueError("Augmentation expects uint8 HxWx3 RGB and a matching 2D mask.")
    return image, mask


def copy_move_authentic(image: np.ndarray, mask: np.ndarray, rng: np.random.Generator,
                        cfg: dict[str, Any] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Copy a non-overlapping rectangle; annotate source AND transformed copy.

    Authentic-only augmentation avoids overwriting an existing forged region
    while accidentally preserving invalid original annotations.
    """
    image, mask = _check(image, mask)
    if mask.any():
        raise ValueError("Synthetic copy-move is restricted to authentic training images.")
    cfg = cfg or {}
    height, width = mask.shape
    if min(height, width) < 12:
        return image.copy(), mask.copy()
    lower, upper = cfg.get("copy_area_fraction", [.02, .12])
    if not 0 < float(lower) <= float(upper) < .4:
        raise ValueError("copy_area_fraction must satisfy 0 < low <= high < 0.4.")
    if cfg.get("copy_area_log_uniform", False):
        fraction = float(np.exp(rng.uniform(np.log(lower), np.log(upper))))
    else:
        fraction = float(rng.uniform(lower, upper))
    aspect = float(np.exp(rng.uniform(np.log(.5), np.log(2.0))))
    ph = min(max(3, round(math.sqrt(height * width * fraction / aspect))), max(3, height // 3))
    pw = min(max(3, round(ph * aspect)), max(3, width // 3))
    sy = int(rng.integers(0, height - ph + 1)); sx = int(rng.integers(0, width - pw + 1))
    patch = image[sy:sy + ph, sx:sx + pw].copy()
    if rng.random() < .5:
        patch = np.flip(patch, axis=1)
    if rng.random() < .25:
        rotations = int(rng.integers(1, 4))
        if rotations % 2 and (ph > width or pw > height):
            # A quarter turn swaps height/width. Thin blots and tall crops may
            # not fit the swapped rectangle; a half turn keeps all source
            # pixels and aspect without distorting or cutting the patch.
            rotations = 2
        patch = np.rot90(patch, rotations)
    th, tw = patch.shape[:2]
    destination = None
    for _ in range(64):
        dy = int(rng.integers(0, height - th + 1)); dx = int(rng.integers(0, width - tw + 1))
        # A one-pixel gap makes the two annotated boxes distinct even in a
        # very small image; component count itself is never a target label.
        if dx + tw < sx or sx + pw < dx or dy + th < sy or sy + ph < dy:
            destination = dy, dx
            break
    if destination is None:
        return image.copy(), mask.copy()
    dy, dx = destination
    if rng.random() < float(cfg.get("copy_photometric_probability", .5)):
        patch = np.clip(patch.astype(np.float32) * rng.uniform(.95, 1.05)
                        + rng.uniform(-3, 3), 0, 255).astype(np.uint8)
    if np.array_equal(image[dy:dy + th, dx:dx + tw], patch):
        return image.copy(), mask.copy()
    out, target = image.copy(), mask.copy()
    out[dy:dy + th, dx:dx + tw] = patch
    target[sy:sy + ph, sx:sx + pw] = True
    target[dy:dy + th, dx:dx + tw] = True
    return np.ascontiguousarray(out), target


def compound_figure(samples: list[tuple[np.ndarray, np.ndarray]], rng: np.random.Generator,
                    size: int = 768, copy_probability: float = 0) -> tuple[np.ndarray, np.ndarray]:
    """Place whole panels with aspect-preserving resize and known GT union.

    No panel is cropped: both pieces of a copy-move instance stay available.
    A composition of distinct authentic panels remains an authentic negative.
    """
    if not 1 <= len(samples) <= 4 or size < 32:
        raise ValueError("Compound figures need one to four panels and size >= 32.")
    checked = [_check(image, mask) for image, mask in samples]
    if len(samples) == 1:
        return checked[0][0].copy(), checked[0][1].copy()
    if not 0 <= float(copy_probability) <= 1:
        raise ValueError("Inter-panel copy probability must be in [0, 1].")
    if copy_probability and not any(mask.any() for _, mask in checked) and rng.random() < copy_probability:
        source, destination = rng.choice(len(checked), size=2, replace=False)
        source_image = checked[int(source)][0]
        copied = source_image.copy()
        if rng.random() < .5:
            copied = np.flip(copied, axis=1)
        if rng.random() < .25:
            copied = np.rot90(copied, 2)
        # Whole-panel reuse is labeled at both locations. No existing forged
        # sample is overwritten; this path starts with authentic panels only.
        checked[int(source)] = (source_image, np.ones(source_image.shape[:2], dtype=bool))
        checked[int(destination)] = (np.ascontiguousarray(copied), np.ones(copied.shape[:2], dtype=bool))
    if len(samples) <= 2:
        rows, cols = ((1, 2) if rng.random() < .5 else (2, 1))
    else:
        rows, cols = 2, 2
    gutter = max(2, round(size * .012))
    cell_h = (size - (rows + 1) * gutter) // rows
    cell_w = (size - (cols + 1) * gutter) // cols
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    target = np.zeros((size, size), dtype=bool)
    order = rng.permutation(len(checked))
    for slot, sample_index in enumerate(order):
        image, mask = checked[int(sample_index)]
        h, w = mask.shape
        scale = min(cell_w / w, cell_h / h)
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        panel = np.asarray(Image.fromarray(image).resize((nw, nh), Image.Resampling.BILINEAR))
        panel_mask = np.asarray(Image.fromarray(mask).resize((nw, nh), Image.Resampling.NEAREST))
        if mask.any() and not panel_mask.any():
            # Do not create a seemingly authentic composite by losing the only
            # positive pixels of a forged donor. Keep the unmodified base panel.
            return checked[0][0].copy(), checked[0][1].copy()
        y = gutter + (slot // cols) * (cell_h + gutter) + (cell_h - nh) // 2
        x = gutter + (slot % cols) * (cell_w + gutter) + (cell_w - nw) // 2
        canvas[y:y + nh, x:x + nw] = panel
        target[y:y + nh, x:x + nw] |= panel_mask
    return canvas, target


def image_degradation(image: np.ndarray, rng: np.random.Generator,
                      cfg: dict[str, Any]) -> np.ndarray:
    """Mild image-wide blur/compression; segmentation coordinates stay fixed."""
    out = Image.fromarray(image)
    p_blur = float(cfg.get("gaussian_blur_probability", 0))
    p_jpeg = float(cfg.get("jpeg_probability", 0))
    if not (0 <= p_blur <= 1 and 0 <= p_jpeg <= 1):
        raise ValueError("Degradation probabilities must be in [0, 1].")
    if p_blur and rng.random() < p_blur:
        out = out.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(.3, .9))))
    if p_jpeg and rng.random() < p_jpeg:
        quality = cfg.get("jpeg_quality", [80, 100])
        if not 1 <= int(quality[0]) <= int(quality[1]) <= 100:
            raise ValueError("jpeg_quality must be an interval in [1, 100].")
        buffer = BytesIO()
        out.save(buffer, format="JPEG", quality=int(rng.integers(int(quality[0]), int(quality[1]) + 1)))
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return np.asarray(decoded.convert("RGB")).copy()
    return np.asarray(out).copy()
