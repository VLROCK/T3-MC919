"""Behavioral tests for the new correspondence branch, independent of test GT."""
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from forgery.matching import (DEFAULTS, MatchRecord, check_lightglue_cache,
    detect_matches, propose_regions, refine_pair, rootsift, spatial_matches, valid_affine)


@pytest.fixture(autouse=True)
def one_thread():
    previous = cv2.getNumThreads()
    cv2.setNumThreads(1)
    yield
    cv2.setNumThreads(previous)


def clone_image(kind="translation"):
    rng = np.random.default_rng(123)
    gray = rng.integers(0, 256, (320, 320), dtype=np.uint8)
    patch = gray[16:144, 16:144].copy()
    if kind == "rotation":
        patch = np.rot90(patch)
    elif kind == "mirror":
        patch = patch[:, ::-1]
    gray[176:304, 176:304] = patch
    return np.repeat(gray[..., None], 3, 2)


@pytest.mark.parametrize("kind", ["translation", "rotation", "mirror"])
def test_localizes_translated_rotated_and_mirrored_content(kind):
    records, diag = detect_matches(clone_image(kind), {"mirror": kind == "mirror"})
    assert records, (kind, diag)
    union = np.logical_or.reduce([r.source_mask | r.target_mask for r in records])
    truth = np.zeros((320, 320), bool)
    truth[16:144, 16:144] = truth[176:304, 176:304] = True
    dice = 2*(union & truth).sum()/(union.sum()+truth.sum())
    assert dice > .3
    assert diag["n_matches"] <= DEFAULTS["max_matches"]
    assert all(r.inlier_count >= 3 and r.source_mask.dtype == bool for r in records)


def test_uniform_tiny_images_are_authentic_and_invalid_inputs_fail():
    for shape in ((1, 1), (96, 96)):
        assert detect_matches(np.full((*shape, 3), 128, np.uint8))[0] == []
    with pytest.raises(ValueError, match="RGB uint8"):
        detect_matches(np.zeros((8, 8, 3), np.float32))
    with pytest.raises(ValueError):
        detect_matches(np.zeros((8, 8, 3), np.uint8), {"ratio": 1.5})


def test_generalized_ratio_keeps_multiple_equally_exact_remote_copies():
    points = np.array([[0, 0], [100, 0], [200, 0], [300, 0], [1, 0]], np.float32)
    desc = np.array([[0, 0], [0, 0], [0, 0], [9, 9], [0, 0]], np.float32)
    matches = spatial_matches(points, desc, {"neighbors": 5, "max_neighbors_per_point": 3})
    pairs = {tuple(row[:2].astype(int)) for row in matches}
    assert {(0, 1), (0, 2), (1, 2)} <= pairs
    assert (0, 4) not in pairs


def test_rootsift_normalization_and_geometry_constraints():
    descriptors = rootsift(np.array([[1, 3, 0], [0, 0, 0]], np.float32))
    np.testing.assert_allclose(np.sum(descriptors[0]**2), 1.)
    assert np.isfinite(descriptors).all()
    assert valid_affine(np.array([[1., 0., 10.], [0., 1., 20.]]))
    assert valid_affine(np.array([[-1., 0., 10.], [0., 1., 20.]]))
    assert not valid_affine(np.array([[9., 0., 10.], [0., 1., 20.]]))
    assert not valid_affine(np.zeros((2, 3)))


def test_separator_proposals_retain_complete_image_and_cap_regions():
    rng = np.random.default_rng(11)
    gray = rng.integers(30, 220, (256, 256), dtype=np.uint8)
    gray[124:132] = 255
    gray[:, 124:132] = 255
    boxes = propose_regions(gray, {"max_panels": 3})
    assert boxes[0] == (0, 0, 256, 256)
    assert len(boxes) == 4
    assert all(0 <= x0 < x1 <= 256 and 0 <= y0 < y1 <= 256 for x0, y0, x1, y1 in boxes)
    assert propose_regions(gray, {"panel_proposals": False}) == [(0, 0, 256, 256)]


def test_panels_change_feature_sampling_with_bounded_original_coordinates():
    rng = np.random.default_rng(19)
    gray = rng.integers(30, 225, (320, 320), dtype=np.uint8)
    gray[154:166] = 255
    gray[:, 154:166] = 255
    image = np.repeat(gray[..., None], 3, 2)
    records, diag = detect_matches(image, {"max_total_features": 300, "nfeatures": 300})
    assert len(diag["regions"]) > 1
    assert any(n > 0 for n in diag["region_keypoint_counts_before_deduplication"][1:])
    assert diag["n_keypoints"] <= 300
    assert all(r.source_mask.shape == gray.shape for r in records)


def test_pair_refinement_allows_brightness_change_and_checks_consistency():
    rng = np.random.default_rng(14)
    gray = rng.integers(15, 190, (96, 176), dtype=np.uint8)
    gray[16:72, 104:160] = gray[16:72, 16:72] + 25
    a = np.zeros(gray.shape, bool); a[16:72, 16:72] = True
    b = np.zeros(gray.shape, bool); b[16:72, 104:160] = True
    result = refine_pair(gray, a, b, np.array([[1., 0., 88.], [0., 1., 0.]]))
    assert result is not None
    assert result[0].sum() == a.sum() and result[1].sum() == b.sum()
    assert result[2] < .01 and result[3] > .99


def test_original_coordinates_and_memory_caps_are_preserved():
    image = cv2.resize(clone_image(), (640, 640), interpolation=cv2.INTER_NEAREST)
    records, diag = detect_matches(image, {"max_side": 320, "max_records": 1, "nfeatures": 1000})
    assert len(records) == 1
    record = records[0]
    assert record.source_mask.shape == (640, 640)
    error = record.source_points @ record.matrix[:, :2].T + record.matrix[:, 2] - record.target_points
    assert np.median(np.linalg.norm(error, axis=1)) < 3
    assert diag["n_keypoints"] <= 1000


def test_multiple_transforms_survive_low_global_inlier_fraction(monkeypatch):
    import forgery.matching as module
    rng = np.random.default_rng(45)
    gray = rng.integers(0, 256, (512, 512), dtype=np.uint8)
    gray[300:380, 200:280] = gray[20:100, 20:100]
    gray[300:380, 40:120] = gray[20:100, 300:380]
    xy = np.array([(x, y) for y in (30, 45, 60, 75) for x in (30, 42, 54, 66, 78)], np.float32)
    source = np.concatenate((xy, xy+[280, 0], rng.uniform(10, 500, (40, 2)).astype(np.float32)))
    target = np.concatenate((xy+[180, 280], xy+[20, 280], rng.uniform(10, 500, (40, 2)).astype(np.float32)))
    n = len(source)
    points = np.concatenate((source, target))
    monkeypatch.setattr(module, "_region_features", lambda *args: (points, np.zeros((2*n, 128), np.float32), [2*n]))
    monkeypatch.setattr(module, "spatial_matches", lambda *args: np.column_stack((np.arange(n), np.arange(n)+n, np.zeros(n))))
    # A deliberately broad endpoint cluster contains two equally valid models
    # plus unrelated matches; neither model has a global inlier ratio of .45.
    records, _ = detect_matches(np.repeat(gray[..., None], 3, 2),
        {"cluster_eps_fraction": 1., "min_inlier_ratio": .45, "max_models": 8})
    assert len(records) == 2
    assert all(r.inlier_ratio > .8 for r in records)
    translations = sorted(tuple(np.round(r.matrix[:, 2]).astype(int)) for r in records)
    assert translations == [(180, 280), (260, -280)]


def test_lightglue_runtime_requires_local_weights_without_download(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    fake = SimpleNamespace(LightGlue=SimpleNamespace(version="v0.1_arxiv"))
    monkeypatch.setitem(sys.modules, "lightglue", fake)
    with pytest.raises(FileNotFoundError, match="not cached"):
        check_lightglue_cache({"lightglue_weights": str(tmp_path / "missing.pth")})


def test_official_lightglue_missing_derived_buffer_still_loads_learned_weights_strictly(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from forgery.matching import _lightglue_model

    class TinyLightGlue(torch.nn.Module):
        def __init__(self, features=None, **kwargs):
            super().__init__()
            assert features is None and kwargs["weights"] is None
            self.conf = SimpleNamespace(n_layers=1)
            self.linear = torch.nn.Linear(2, 2)
            self.register_buffer("confidence_thresholds", torch.tensor([.9]))

    monkeypatch.setitem(sys.modules, "lightglue", SimpleNamespace(LightGlue=TinyLightGlue))
    original = TinyLightGlue(weights=None)
    state = original.state_dict()
    state.pop("confidence_thresholds")
    path = tmp_path / "official_format.pth"
    torch.save(state, path)
    loaded = _lightglue_model(str(path), "cpu")
    torch.testing.assert_close(loaded.linear.weight, original.linear.weight)
    torch.testing.assert_close(loaded.confidence_thresholds, original.confidence_thresholds)
    state.pop("linear.bias")
    broken = tmp_path / "missing_learned_weight.pth"
    torch.save(state, broken)
    with pytest.raises(RuntimeError, match="linear.bias"):
        _lightglue_model(str(broken), "cpu")
    _lightglue_model.cache_clear()


def test_match_record_rejects_corrupt_cache_geometry():
    mask = np.zeros((8, 8), bool)
    with pytest.raises(ValueError, match="affine"):
        MatchRecord(mask, mask, np.eye(3))
    with pytest.raises(ValueError, match="binary"):
        MatchRecord(np.full((8, 8), np.nan), mask, np.array([[1., 0., 0.], [0., 1., 0.]]))
