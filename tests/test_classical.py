"""Behavioral regressions for within-image matching and mask geometry."""

import cv2
import numpy as np
import pytest

from forgery.classical import (
    ORB_DEFAULTS,
    _finalize,
    _self_matches,
    _working_image,
    predict_classical,
    predict_classical_with_diagnostics,
)


@pytest.fixture(scope="module", autouse=True)
def single_opencv_thread():
    previous = cv2.getNumThreads()
    cv2.setNumThreads(1)
    yield
    cv2.setNumThreads(previous)


@pytest.fixture(scope="module")
def simple_clone():
    rng = np.random.default_rng(123)
    image = np.repeat(rng.integers(0, 256, (320, 320, 1), dtype=np.uint8), 3, axis=2)
    image[176:304, 176:304] = image[16:144, 16:144]
    truth = np.zeros(image.shape[:2], bool)
    truth[16:144, 16:144] = True
    truth[176:304, 176:304] = True
    return image, truth


def test_spatial_exclusion_precedes_nearest_neighbor_ratio():
    # The identical descriptor at x=1 would defeat a post-hoc ratio test. The
    # best admissible remote descriptor is at x=100 and must still be found.
    points = np.array([[0, 0], [1, 0], [100, 0], [200, 0]], np.float32)
    descriptors = np.array([[0] * 32, [0] * 32, [1] * 32, [255] * 32], np.uint8)
    config = {**ORB_DEFAULTS, "_min_separation": 16, "matcher_batch_size": 2}
    matches = _self_matches(points, descriptors, cv2.NORM_HAMMING, config)
    pairs = {tuple(row[:2].astype(int)) for row in matches}
    assert (0, 2) in pairs
    assert (0, 1) not in pairs
    assert all(a != b for a, b in pairs)


@pytest.mark.parametrize("method", ["orb", "sift", "dct"])
def test_simple_duplicate_is_localized_and_uniform_image_is_authentic(method, simple_clone):
    image, truth = simple_clone
    masks, diagnostics = predict_classical_with_diagnostics(image, method)
    assert masks, f"{method} missed a large exact duplicate in a textured image"
    assert len(masks) <= 64
    assert all(mask.dtype == bool and mask.shape == truth.shape for mask in masks)
    union = np.logical_or.reduce(masks)
    dice = 2 * np.count_nonzero(union & truth) / (union.sum() + truth.sum())
    # The sparse methods use hulls, so require useful localization, not an exact
    # boundary or a score copied from one OpenCV version.
    assert dice > 0.25
    assert diagnostics["n_predicted_instances"] == len(masks)
    assert diagnostics["foreground_pixels"] == int(union.sum())
    assert diagnostics["seconds"] >= 0
    assert predict_classical(np.full((96, 96, 3), 128, np.uint8), method) == []
    assert predict_classical(np.zeros((1, 1, 3), np.uint8), method) == []


def test_dct_is_deterministic(simple_clone):
    image, _ = simple_clone
    first = predict_classical(image, "dct")
    second = predict_classical(image, "dct")
    assert len(first) == len(second)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))


@pytest.mark.parametrize("policy,expected", [("pair", 1), ("all", 1), ("components", 2)])
def test_instance_policy_preserves_disconnected_pieces_and_original_geometry(policy, expected):
    mask = np.zeros((8, 10), bool)
    mask[:2, :2] = True
    mask[6:, 8:] = True
    config = {**ORB_DEFAULTS, "min_area_px": 1, "instance_grouping": policy}
    masks = _finalize([mask], (16, 20), config)
    assert len(masks) == expected
    assert all(item.shape == (16, 20) and item.dtype == bool for item in masks)
    expected_union = np.repeat(np.repeat(mask, 2, axis=0), 2, axis=1)
    np.testing.assert_array_equal(np.logical_or.reduce(masks), expected_union)


def test_resize_preserves_aspect_and_region_cap_is_enforced():
    working = _working_image(np.zeros((160, 200, 3), np.uint8), 100)
    assert working.shape == (80, 100)
    regions = []
    for x in (0, 4, 8, 12):
        mask = np.zeros((8, 16), bool)
        mask[:2, x:x + 2] = True
        regions.append(mask)
    masks = _finalize(regions, (8, 16), {**ORB_DEFAULTS, "max_regions": 2, "min_area_px": 1})
    assert len(masks) == 2


def test_component_cap_keeps_largest_regions_and_area_uses_original_pixels():
    noisy = np.zeros((24, 24), bool)
    noisy[::2, ::2] = True
    noisy[16:20, 16:20] = True
    noisy[16:19, 1:4] = True
    config = {**ORB_DEFAULTS, "instance_grouping": "components", "max_regions": 2, "min_area_px": 1}
    masks = _finalize([noisy], noisy.shape, config)
    assert len(masks) == 2
    assert masks[0].sum() >= masks[1].sum() > 1
    # Four working pixels become sixteen original pixels after 2x upscaling.
    small = np.zeros((8, 8), bool)
    small[:2, :2] = True
    assert len(_finalize([small], (16, 16), {**config, "min_area_px": 16})) == 1
    assert _finalize([small], (16, 16), {**config, "min_area_px": 17}) == []


@pytest.mark.parametrize("method,config", [
    ("orb", {"ratio": 0}),
    ("sift", {"transform": "invalid"}),
    ("dct", {"min_cosine_similarity": 1.1}),
    ("dct", {"n_coefficients": 256}),
    ("orb", {"instance_grouping": "invalid"}),
])
def test_invalid_configuration_fails_before_matching(method, config):
    with pytest.raises(ValueError):
        predict_classical(np.zeros((16, 16, 3), np.uint8), method, config)


def test_rejects_non_rgb_input_and_unknown_method():
    with pytest.raises(ValueError, match="RGB uint8"):
        predict_classical(np.zeros((16, 16, 3), np.float32), "orb")
    with pytest.raises(ValueError, match="Unknown classical method"):
        predict_classical(np.zeros((16, 16, 3), np.uint8), "unknown")
