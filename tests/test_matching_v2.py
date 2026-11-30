"""Native geometry, verification and resource contracts of the V2 matcher."""
import json

import cv2
import numpy as np
import pytest

import forgery.matching_v2 as module
from forgery.matching_v2 import (candidate_pairs, detect_matches_v2,
                                 propose_regions_native, text_exclusion_boxes,
                                 verify_bidirectional)


@pytest.fixture(autouse=True)
def one_thread():
    previous = cv2.getNumThreads()
    cv2.setNumThreads(1)
    yield
    cv2.setNumThreads(previous)


def image_with_clone(size=320):
    rng = np.random.default_rng(12)
    image = rng.integers(20, 235, (320, 320), dtype=np.uint8)
    image[180:292, 180:292] = image[20:132, 20:132]
    rgb = np.repeat(image[..., None], 3, 2)
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_NEAREST)


def four_panels():
    rng = np.random.default_rng(4)
    image = np.full((1300, 1900, 3), 255, np.uint8)
    for y in (20, 670):
        for x in (20, 970):
            image[y:y+610, x:x+910] = rng.integers(20, 235, (610, 910, 3), dtype=np.uint8)
    return image


def test_thumbnail_layout_projects_to_native_coordinates():
    image = four_panels()
    boxes = propose_regions_native(image, {"proposal_max_side": 256})
    assert boxes[0] == (0, 0, 1900, 1300)
    assert len(boxes) == 5
    for x, y in ((400, 300), (1400, 300), (400, 1000), (1400, 1000)):
        assert sum(x0 <= x < x1 and y0 <= y < y1 for x0, y0, x1, y1 in boxes[1:]) == 1
    assert propose_regions_native(image, {"panel_proposals": False}) == [boxes[0]]


def test_descriptors_use_original_panel_crops_not_proposal_thumbnail(monkeypatch):
    seen = []
    def features(gray, cfg, exclusion):
        seen.append(gray.shape)
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32), np.empty(0), np.empty(0)
    monkeypatch.setattr(module, "_features", features)
    records, diag = detect_matches_v2(four_panels(), {"proposal_max_side": 256, "panel_max_side": 800,
                                                     "text_exclusion": False})
    assert len(seen) == 4 and min(max(shape) for shape in seen) > 700
    assert not records
    assert max(diag["regions"][1][2:]) > 256
    json.dumps(diag, allow_nan=False)


def test_detected_translation_uses_native_masks_and_affine():
    image = image_with_clone(640)
    records, diag = detect_matches_v2(image, {"panel_proposals": False,
        "panel_max_side": 320, "max_total_features": 1200, "features_per_panel": 1200,
        "text_exclusion": False, "max_mask_pixels": 2*640*640})
    assert len(records) == 1
    record = records[0]
    assert record.source_mask.shape == image.shape[:2] and record.target_mask.shape == image.shape[:2]
    projected = record.source_points @ record.matrix[:, :2].T + record.matrix[:, 2]
    assert np.median(np.linalg.norm(projected-record.target_points, axis=1)) < 2
    assert np.linalg.norm(np.abs(record.matrix[:, 2])-[320, 320]) < 3
    assert diag["record_verification"][0]["verified"] is True
    assert diag["record_capacity"] == 1 and diag["n_keypoints"] <= 1200
    json.dumps(diag, allow_nan=False)


def photometric_fixture():
    gray = np.random.default_rng(14).integers(15, 190, (96, 176), dtype=np.uint8)
    gray[16:72, 104:160] = gray[16:72, 16:72] + 25
    points = np.array([(x, y) for y in (20, 35, 50, 65) for x in (20, 35, 50, 65)], np.float32)
    matrix = np.array([[1., 0., 88.], [0., 1., 0.]])
    return gray, points, points+[88, 0], matrix


def test_bidirectional_photometry_accepts_brightness_shift_but_not_unrelated_pixels():
    gray, source, target, matrix = photometric_fixture()
    result = verify_bidirectional(gray, source, target, matrix, 1., [])
    assert result is not None and result[1]["bidirectional_error"] < .01
    assert result[1]["photometric_error"] < .01
    gray[16:72, 104:160] = np.random.default_rng(9).integers(15, 190, (56, 56), dtype=np.uint8)
    assert verify_bidirectional(gray, source, target, matrix, 1., []) is None


def test_independent_reverse_fit_must_close_cycle(monkeypatch):
    gray, source, target, matrix = photometric_fixture()
    wrong_reverse = np.array([[1., 0., -68.], [0., 1., 0.]])
    monkeypatch.setattr(module.cv2, "estimateAffine2D", lambda *a, **k: (wrong_reverse, np.ones((len(source), 1), np.uint8)))
    assert verify_bidirectional(gray, source, target, matrix, 1., []) is None


def test_flat_background_is_not_verified_clone():
    gray, source, target, matrix = photometric_fixture()
    gray[:] = 128
    assert verify_bidirectional(gray, source, target, matrix, 1., []) is None


def test_small_native_endpoint_is_verified_without_global_downsampling():
    gray = np.random.default_rng(35).integers(20, 235, (1500, 1900), dtype=np.uint8)
    gray[1120:1152, 1520:1552] = gray[20:52, 20:52]
    source = np.array([(x, y) for y in (24, 30, 36, 44) for x in (24, 30, 36, 44)], np.float32)
    target = source + [1500, 1100]
    matrix = np.array([[1., 0., 1500.], [0., 1., 1100.]])
    result = verify_bidirectional(gray, source, target, matrix, 1., [])
    assert result is not None
    assert all(mask.shape == gray.shape for mask in result[0])
    assert all(100 < int(mask.sum()) < 2000 for mask in result[0])


def test_text_lines_and_scale_bars_are_excluded_without_claiming_ocr():
    gray = np.full((120, 360), 255, np.uint8)
    cv2.putText(gray, "ABC DEF 123", (10, 42), cv2.FONT_HERSHEY_SIMPLEX, .8, 0, 1)
    cv2.rectangle(gray, (220, 90), (290, 93), 0, -1)
    mask, boxes, saturated = text_exclusion_boxes(gray)
    assert mask[91, 250]
    assert mask[:60].sum() > 50 and boxes and not saturated
    image = np.repeat(gray[..., None], 3, 2)
    records, diag = detect_matches_v2(image, {"panel_proposals": False})
    assert not records and diag["text_boxes"]
    assert "not_OCR" in diag["text_exclusion_method"]


def test_external_ocr_is_explicit_and_never_silently_falls_back(monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="installed Tesseract"):
        text_exclusion_boxes(np.full((64, 128), 255, np.uint8), {"text_detector": "tesseract"})


def test_neural_context_uses_same_text_boxes_without_computing_descriptors(monkeypatch):
    image = np.full((120, 360, 3), 255, np.uint8)
    cv2.putText(image, "ABC DEF 123", (10, 42), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 1)
    config = {"panel_proposals": False}
    _, diag = detect_matches_v2(image, config)
    monkeypatch.setattr(module, "_features", lambda *args: (_ for _ in ()).throw(AssertionError("SIFT must not run")))
    context = module.panel_context(image, config)
    assert context["text_boxes"] == diag["text_boxes"]
    assert context["regions"] == diag["regions"]


def test_verification_rejects_text_support_even_with_perfect_geometry():
    gray, source, target, matrix = photometric_fixture()
    assert verify_bidirectional(gray, source, target, matrix, 1., [(10, 10, 165, 80)]) is None


def test_candidate_pair_budget_is_bounded_and_intra_panel_matching_retained():
    regions = [(0, 0, 1000, 1000)] + [(0, 0, 200, 200)]*8
    features = {i: {"histogram": np.ones(32)/np.sqrt(32)} for i in range(1, 9)}
    pairs = candidate_pairs(features, regions, {"max_pairs": 12, "max_inter_pairs": 4})
    assert len(pairs) == 12 and pairs[:8] == [(i, i) for i in range(1, 9)]
    assert len(set(pairs)) == len(pairs)


def test_cross_panel_clone_is_found_and_record_pair_indexes_layout():
    rng = np.random.default_rng(32)
    image = np.full((320, 660, 3), 255, np.uint8)
    a = rng.integers(20, 235, (300, 300, 3), dtype=np.uint8)
    image[10:310, 10:310] = a
    image[10:310, 350:650] = a
    records, diag = detect_matches_v2(image, {"text_exclusion": False,
        "max_total_features": 1600, "features_per_panel": 800})
    assert len(diag["regions"]) == 3 and records
    assert any(record.region_pair == (1, 2) for record in records)
    assert sum(diag["feature_counts"].values()) <= 1600


def test_vertical_self_matches_are_oriented_as_one_transform():
    source = np.array([(x, y) for y in (20, 30, 40) for x in (20, 30, 40)], np.float32)
    target = source + [0, 150]
    a, b = source.copy(), target.copy()
    a[::2], b[::2] = b[::2].copy(), a[::2].copy()
    oriented_a, oriented_b = module._orient_intra(a, b, 30.)
    assert np.allclose(oriented_b-oriented_a, [0, 150])


def test_rotation_copy_retains_valid_original_transform():
    rng = np.random.default_rng(12)
    gray = rng.integers(20, 235, (320, 320), dtype=np.uint8)
    gray[180:292, 180:292] = np.rot90(gray[20:132, 20:132])
    records, _ = detect_matches_v2(np.repeat(gray[..., None], 3, 2),
        {"panel_proposals": False, "text_exclusion": False,
         "max_total_features": 1600, "features_per_panel": 1600})
    assert records
    record = records[0]
    projected = record.source_points @ record.matrix[:, :2].T + record.matrix[:, 2]
    assert np.median(np.linalg.norm(projected-record.target_points, axis=1)) < 2


def test_giant_mask_budget_fails_explicitly_instead_of_emitting_authentic():
    with pytest.raises(ValueError, match="mask budget"):
        detect_matches_v2(image_with_clone(), {"max_mask_pixels": 1000})


def test_invalid_backend_rejected_instead_of_changing_matcher():
    with pytest.raises(ValueError, match="RootSIFT only"):
        detect_matches_v2(image_with_clone(), {"backend": "lightglue"})
