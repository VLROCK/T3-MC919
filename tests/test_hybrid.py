"""Pair identity, selective gates, and neural fallback behavior."""
import numpy as np
import pytest

from forgery.hybrid import associate_records, fuse_instances, fuse_with_diagnostics, HybridPredictor
from forgery.matching import MatchRecord


def rect(box, shape=(48, 80)):
    x0, y0, x1, y1 = box
    mask = np.zeros(shape, bool); mask[y0:y1, x0:x1] = True
    return mask


def pair(a=(4, 4, 14, 14), b=(44, 28, 54, 38), quality=1.):
    return MatchRecord(rect(a), rect(b), np.array([[1., 0., b[0]-a[0]], [0., 1., b[1]-a[1]]]), quality=quality)


def test_classical_pair_is_one_disconnected_instance():
    record = pair()
    masks = fuse_instances([record], None, {"mode": "classical"})
    assert len(masks) == 1
    np.testing.assert_array_equal(masks[0], record.source_mask | record.target_mask)


def test_graph_merges_duplicate_pairs_but_not_unrelated_pairs():
    a, b = pair(), pair((5, 5, 15, 15), (45, 29, 55, 39))
    c = pair((4, 28, 14, 38), (64, 4, 74, 14))
    assert associate_records([a, b, c]) == [[0, 1], [2]]
    assert associate_records([a, b, c], {"instance_graph": False}) == [[0], [1], [2]]
    assert len(fuse_instances([a, b, c], config={"mode": "classical"})) == 2
    assert len(fuse_instances([a, b, c], config={"mode": "classical", "fusion": {"instance_graph": False}})) == 3


def test_graph_avoids_transitive_bridge_and_shared_endpoint_is_explicit():
    a = pair((0, 0, 10, 10), (30, 20, 40, 30))
    b = pair((4, 0, 14, 10), (34, 20, 44, 30))
    c = pair((8, 0, 18, 10), (38, 20, 48, 30))
    assert len(associate_records([a, b, c], {"merge_iomin": .5})) == 2
    shared = pair((0, 0, 10, 10), (60, 20, 70, 30))
    assert len(associate_records([a, shared])) == 2
    assert len(associate_records([a, shared], {"graph_allow_shared_endpoint": True})) == 1


def test_neural_only_grouping_documents_disconnected_identity_limit():
    probability = (rect((2, 2, 12, 12)) | rect((60, 30, 70, 40))).astype(np.float32)
    masks, diag = fuse_with_diagnostics([], probability, {"mode": "neural"})
    assert len(masks) == 1 and diag["fallback_identity_limitation"]
    assert len(fuse_instances([], probability, {"mode": "neural", "fusion": {"fallback_grouping": "components"}})) == 2


def test_weak_geometry_requires_neural_support_but_strong_geometry_can_rescue():
    probability = np.zeros((48, 80), np.float32)
    assert fuse_instances([pair(quality=.2)], probability) == []
    assert len(fuse_instances([pair(quality=.8)], probability)) == 1
    record = pair(quality=.2)
    probability[record.source_mask | record.target_mask] = .8
    assert len(fuse_instances([record], probability)) == 1


def test_ambiguous_neural_bridge_is_not_duplicated_or_used_to_merge_instances():
    a = pair()
    b = pair((4, 28, 14, 38), (44, 4, 54, 14))
    probability = np.ones((48, 80), np.float32)
    masks, diag = fuse_with_diagnostics([a, b], probability, {"fusion": {"growth_radius": 0}})
    assert len(masks) == 2
    assert diag["n_ambiguous_neural_components"] == 1
    assert diag["n_neural_fallback_instances"] == 0
    assert all(m.sum() == 200 for m in masks)


def test_unmatched_fallback_keeps_remote_pixels_and_can_be_disabled():
    record = pair()
    probability = np.zeros((48, 80), np.float32)
    probability[18:26, 68:78] = .99
    masks, diag = fuse_with_diagnostics([record], probability)
    assert len(masks) == 2
    assert diag["n_neural_fallback_instances"] == 1
    assert len(fuse_instances([record], probability, {"fusion": {"fallback_policy": "disabled"}})) == 1


def test_zero_fallback_threshold_does_not_resurrect_claimed_or_low_support_pixels():
    record = pair()
    probability = (record.source_mask | record.target_mask).astype(np.float32)
    masks = fuse_instances([record], probability, {"fusion": {"fallback_threshold": 0., "growth_radius": 0}})
    assert len(masks) == 1 and masks[0].sum() == 200


def test_fusion_configuration_shape_and_checkpoint_requirements():
    with pytest.raises(ValueError, match="checkpoint"):
        HybridPredictor({"mode": "hybrid"})
    with pytest.raises(ValueError, match="probabilities"):
        fuse_instances([], None)
    with pytest.raises(ValueError, match="different image shapes"):
        fuse_instances([pair()], np.zeros((8, 8), np.float32))
    with pytest.raises(ValueError, match="finite"):
        fuse_instances([], np.full((8, 8), np.nan))
    with pytest.raises(ValueError, match="threshold"):
        fuse_instances([], np.zeros((8, 8)), {"fusion": {"threshold": 2}})
