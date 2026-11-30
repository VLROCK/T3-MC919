"""V2 instance identity, verified gates and native neural panel geometry."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from forgery.matching import MatchRecord
from forgery.hybrid_v2 import V2Predictor, associate_records_v2, fuse_v2


SHAPE = (128, 256)
REGIONS = [(0, 0, 256, 128), (0, 0, 128, 128), (128, 0, 256, 128)]


def rectangle(box, shape=SHAPE):
    x0, y0, x1, y1 = box
    result = np.zeros(shape, bool)
    result[y0:y1, x0:x1] = True
    return result


def record(box=(4, 4, 12, 12), shift=(128, 0), regions=(1, 2), shape=SHAPE, reverse=False):
    target = tuple(v+shift[i % 2] for i, v in enumerate(box))
    source_mask, target_mask = rectangle(box, shape), rectangle(target, shape)
    matrix = np.array([[1., 0., shift[0]], [0., 1., shift[1]]])
    if reverse:
        source_mask, target_mask = target_mask, source_mask
        regions = regions[::-1]
        matrix[:, 2] *= -1
    return MatchRecord(source_mask, target_mask, matrix, inlier_count=12,
                       inlier_ratio=.9, quality=.9, residual=.5, region_pair=regions)


def context(records, regions=REGIONS, **overrides):
    return {"regions": regions, "record_verification": [
        {"verified": True, "bidirectional_error": .2, "photometric_error": .05,
         "photometric_fraction": .9, "text_overlap": 0., **overrides}
        for _ in records]}


def test_fragments_of_same_pair_and_transform_form_one_disconnected_instance():
    records = [record(), record((20, 4, 28, 12))]
    masks, diagnostic = fuse_v2(records, config={"mode": "classical"}, matching_diagnostics=context(records))
    assert len(masks) == 1
    assert diagnostic["record_groups"] == [[0, 1]]
    expected = np.logical_or.reduce([r.source_mask | r.target_mask for r in records])
    np.testing.assert_array_equal(masks[0], expected)


def test_unrelated_distant_operations_with_same_transform_stay_separate():
    records = [record(), record((80, 80, 88, 88))]
    assert associate_records_v2(records, REGIONS) == [[0], [1]]


def test_reverse_endpoint_order_uses_inverse_transform_before_association():
    records = [record(), record((20, 4, 28, 12), reverse=True)]
    assert associate_records_v2(records, REGIONS) == [[0, 1]]


def test_inverse_scaled_transform_preserves_pair_identity():
    shape = (128, 384)
    regions = [(0, 0, 384, 128), (0, 0, 128, 64), (128, 0, 384, 128)]
    first = MatchRecord(rectangle((4, 4, 12, 12), shape), rectangle((136, 8, 152, 24), shape),
                        np.array([[2., 0., 128.], [0., 2., 0.]]), region_pair=(1, 2))
    reverse = MatchRecord(rectangle((168, 8, 184, 24), shape), rectangle((20, 4, 28, 12), shape),
                          np.array([[.5, 0., -64.], [0., .5, 0.]]), region_pair=(2, 1))
    assert associate_records_v2([first, reverse], regions) == [[0, 1]]


def test_transform_mismatch_and_transitive_bridges_do_not_join():
    records = [record(), record((20, 4, 28, 12), shift=(138, 0))]
    assert associate_records_v2(records, REGIONS) == [[0], [1]]
    chain = [record((4, 4, 12, 12)), record((24, 4, 32, 12)), record((44, 4, 52, 12))]
    assert associate_records_v2(chain, REGIONS) == [[0, 1], [2]]
    assert associate_records_v2(chain, REGIONS, {"instance_graph": False}) == [[0], [1], [2]]


def test_small_copy_survives_area_threshold_relative_to_native_panel():
    shape = (512, 2048)
    regions = [(0, 0, 2048, 512), (0, 0, 64, 64), (1280, 0, 1344, 64)]
    records = [record(shift=(1280, 0), shape=shape)]
    masks, diagnostic = fuse_v2(records, config={"mode": "classical", "fusion": {"min_area_fraction": .001}},
                                matching_diagnostics=context(records, regions))
    assert len(masks) == 1 and masks[0].sum() == 128
    assert masks[0].sum() < shape[0]*shape[1]*.001
    assert diagnostic["area_reference"] == "native_panel"


@pytest.mark.parametrize("override,reason", [
    ({"verified": False}, "unverified"), ({"bidirectional_error": 10.}, "bidirectional_error"),
    ({"photometric_error": .8}, "photometric_error"), ({"text_overlap": .8}, "text_overlap"),
])
def test_high_quality_never_bypasses_verification(override, reason):
    records = [record()]
    records[0].quality = .999
    masks, diagnostic = fuse_v2(records, np.ones(SHAPE, np.float32),
                                matching_diagnostics=context(records, **override))
    assert masks == [] and diagnostic["rejected"][reason] == 1


def test_missing_verification_is_rejected_and_neural_support_requires_both_endpoints():
    records = [record()]
    masks, diagnostic = fuse_v2(records, config={"mode": "classical"}, matching_diagnostics={"regions": REGIONS})
    assert masks == [] and diagnostic["rejected"]["unverified"] == 1
    probability = records[0].source_mask.astype(np.float32)
    masks, diagnostic = fuse_v2(records, probability, matching_diagnostics=context(records))
    assert masks == [] and diagnostic["rejected"]["neural_support"] == 1


def test_neural_mode_keeps_independent_panels_separate_and_fallback_is_explicit():
    probability = np.ones(SHAPE, np.float32)
    assert fuse_v2([], probability, matching_diagnostics={"regions": REGIONS})[0] == []
    masks, diagnostic = fuse_v2([], probability, {"mode": "neural", "fusion": {"fallback_grouping": "panel"}},
                                {"regions": REGIONS})
    assert len(masks) == 2 and diagnostic["fallback_identity_limitation"]
    assert not np.any(masks[0] & masks[1])
    assert all(m.sum() == 128*128 for m in masks)


def test_text_boxes_exclude_semantic_only_false_alarms():
    probability = rectangle((20, 20, 30, 30)).astype(np.float32)
    masks, _ = fuse_v2([], probability, {"mode": "neural"},
                       {"regions": REGIONS, "text_boxes": [[20, 20, 30, 30]]})
    assert masks == []


def test_neural_refinement_is_local_and_ambiguous_added_pixels_are_unassigned():
    records = [record(), record((4, 24, 12, 32))]
    probability = np.ones(SHAPE, np.float32)
    masks, diagnostic = fuse_v2(records, probability,
                                {"fusion": {"associate_fragments": False, "growth_radius": 8}}, context(records))
    assert len(masks) == 2
    assert not np.any(masks[0] & masks[1])
    assert diagnostic["n_ambiguous_refinement_pixels"] > 0
    assert not any(mask[90, 90] for mask in masks)


def test_unmatched_semantic_components_are_not_unioned_across_panels():
    records = [record()]
    probability = (records[0].source_mask | records[0].target_mask).astype(np.float32)
    probability[80:88, 40:48] = 1.
    probability[80:88, 180:188] = 1.
    masks, diagnostic = fuse_v2(records, probability,
                                {"fusion": {"growth_radius": 0, "fallback_policy": "unmatched"}}, context(records))
    assert len(masks) == 3 and diagnostic["n_neural_fallback_instances"] == 2


def mock_predictor(monkeypatch, boxes, config=None):
    calls = []
    class FakeNeural:
        def __init__(self, checkpoint, device):
            pass
        def predict_proba(self, image):
            calls.append(image.shape)
            return np.full(image.shape[:2], image[0, 0, 0]/255., np.float32)
    import forgery.neural
    monkeypatch.setattr(forgery.neural, "NeuralPredictor", FakeNeural)
    monkeypatch.setitem(sys.modules, "forgery.matching_v2", SimpleNamespace(
        propose_regions_native=lambda image, config: boxes,
        panel_context=lambda image, config: {"regions": boxes, "text_boxes": []},
        detect_matches_v2=lambda image, config: ([], {"regions": boxes, "record_verification": []})))
    predictor = V2Predictor({"mode": "neural", **(config or {})}, "synthetic-checkpoint", "cpu")
    return predictor, calls


def test_neural_panels_are_cropped_from_original_image_and_have_native_geometry(monkeypatch):
    boxes = [(0, 0, 800, 400), (0, 0, 400, 400), (400, 0, 800, 400)]
    predictor, calls = mock_predictor(monkeypatch, boxes)
    image = np.full((400, 800, 3), 51, np.uint8); image[:, 400:] = 204
    _, probability, diagnostic = predictor.evidence(image)
    assert calls == [(400, 400, 3), (400, 400, 3)]
    np.testing.assert_allclose(probability[:, :400], .2)
    np.testing.assert_allclose(probability[:, 400:], .8)
    assert diagnostic["neural_views"]["covered_pixels"] == 400*800
    assert diagnostic["neural_views"]["global_max_fusion"] is False


def test_neural_panel_budget_and_whole_image_fallback_are_explicit(monkeypatch):
    boxes = [(0, 0, 800, 400), (0, 0, 400, 400), (400, 0, 800, 400)]
    predictor, calls = mock_predictor(monkeypatch, boxes, {"neural_views": {"max_panels": 1}})
    _, probability, diagnostic = predictor.evidence(np.full((400, 800, 3), 200, np.uint8))
    assert len(calls) == 1 and diagnostic["neural_views"]["n_views"] == 1
    assert not probability[:, 400:].any()
    predictor, calls = mock_predictor(monkeypatch, [(0, 0, 300, 100)])
    _, probability, diagnostic = predictor.evidence(np.full((100, 300, 3), 255, np.uint8))
    assert calls == [(100, 300, 3)] and probability.min() == 1.
    assert diagnostic["neural_views"]["region_indexes"] == [0]


def test_overlapping_panels_do_not_take_global_maximum(monkeypatch):
    boxes = [(0, 0, 16, 8), (0, 0, 8, 8), (2, 2, 6, 6)]
    predictor, _ = mock_predictor(monkeypatch, boxes)
    image = np.full((8, 16, 3), 230, np.uint8)
    image[2:6, 2:6] = 30
    _, probability, _ = predictor.evidence(image)
    np.testing.assert_allclose(probability[2:6, 2:6], 30/255.)
    assert probability[0, 0] == pytest.approx(230/255.)


def test_v2_shape_metadata_and_budget_contracts():
    records = [record()]
    with pytest.raises(ValueError, match="align exactly"):
        fuse_v2(records, config={"mode": "classical"}, matching_diagnostics={"record_verification": []})
    with pytest.raises(ValueError, match="shapes differ"):
        fuse_v2(records, np.zeros((10, 10), np.float32))
    with pytest.raises(ValueError, match="checkpoint"):
        V2Predictor({"mode": "hybrid"})
    with pytest.raises(ValueError, match="256"):
        fuse_v2([], np.zeros((10, 10), np.float32), {"fusion": {"max_instances": 1000}})
    records[0].matrix[:] = 0.
    masks, diagnostic = fuse_v2(records, config={"mode": "classical"}, matching_diagnostics=context(records))
    assert masks == [] and diagnostic["rejected"]["singular_transform"] == 1
    with pytest.raises(ValueError, match="reference area"):
        fuse_v2([record()], config={"mode": "classical"},
                matching_diagnostics=context([record()], reference_area=1.))
