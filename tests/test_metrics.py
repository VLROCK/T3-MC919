"""Known-answer tests against the actual, hash-verified official evaluator."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forgery.metrics import (
    DEFAULT_METRIC,
    OfficialEvaluator,
    encode_masks,
    load_official_metric,
    validate_annotation,
)


@pytest.fixture(scope="module")
def official():
    # No replacement/mock metric: failures here reveal missing dependencies,
    # missing provenance, or changes to the vendored official evaluator.
    return load_official_metric()


@pytest.fixture
def two_instance_case(tmp_path):
    shape = (4, 5)
    first = np.zeros(shape, bool)
    second = np.zeros(shape, bool)
    extra = np.zeros(shape, bool)
    first[:2, :2] = True
    second[2:, 3:] = True
    extra[2:, :2] = True
    np.save(tmp_path / "forged.npy", np.stack([first, second]))
    manifest = pd.DataFrame([
        {"image_id": "authentic-case", "label": 0, "height": 4, "width": 5, "mask_path": ""},
        {"image_id": "forged-case", "label": 1, "height": 4, "width": 5, "mask_path": "forged.npy"},
    ])
    return tmp_path, manifest, first, second, extra


def test_rle_uses_column_major_positions_and_round_trips(official):
    mask = np.array([[1, 0, 1, 0], [0, 1, 1, 0], [0, 0, 0, 1]], np.uint8)
    encoded = encode_masks([mask], mask.shape, official)
    assert json.loads(encoded) == [1, 1, 5, 1, 7, 2, 12, 1]
    decoded = validate_annotation(encoded, mask.shape, official)
    assert len(decoded) == 1
    np.testing.assert_array_equal(decoded[0], mask.astype(bool))
    assert encode_masks([], mask.shape, official) == "authentic"
    assert encode_masks([np.zeros_like(mask)], mask.shape, official) == "authentic"


def test_ids_and_instance_order_are_aligned_before_official_scoring(two_instance_case):
    root, manifest, first, second, _ = two_instance_case
    evaluator = OfficialEvaluator(manifest, root)
    # Both dictionary insertion order and within-image instance order differ.
    result = evaluator.score({"forged-case": [second, first], "authentic-case": []})
    assert result["S"] == pytest.approx(1.0)
    assert result["confusion_matrix"] == [[1, 0], [0, 1]]
    assert result["oF1_detected_forged"] == pytest.approx(1.0)
    assert [item["image_id"] for item in result["per_image"]] == manifest.image_id.tolist()


def test_authentic_baseline_and_two_detection_errors(two_instance_case):
    root, manifest, first, _, _ = two_instance_case
    evaluator = OfficialEvaluator(manifest, root)
    baseline = evaluator.score({"authentic-case": [], "forged-case": []})
    assert baseline["S"] == pytest.approx(0.5)
    assert baseline["authentic_baseline_S"] == pytest.approx(0.5)
    assert baseline["oF1_detected_forged"] is None
    assert baseline["oF1_all_forged"] == pytest.approx(0.0)
    wrong = evaluator.score({"authentic-case": [first], "forged-case": []})
    assert wrong["S"] == pytest.approx(0.0)
    assert wrong["confusion_matrix"] == [[0, 1], [1, 0]]
    assert wrong["authentic_false_positive_rate"] == pytest.approx(1.0)


@pytest.mark.parametrize("mode,forged_score", [("missing", 0.5), ("extra", 2 / 3)])
def test_missing_and_extra_instances_have_official_penalties(two_instance_case, mode, forged_score):
    root, manifest, first, second, extra = two_instance_case
    evaluator = OfficialEvaluator(manifest, root)
    predicted = [first] if mode == "missing" else [first, second, extra]
    result = evaluator.score({"authentic-case": [], "forged-case": predicted})
    assert result["S"] == pytest.approx((1 + forged_score) / 2)
    assert result["oF1_detected_forged"] == pytest.approx(forged_score)


@pytest.mark.parametrize("predictions", [
    {"authentic-case": []},
    {"authentic-case": [], "forged-case": [], "unknown-case": []},
])
def test_missing_or_extra_prediction_ids_fail(two_instance_case, predictions):
    root, manifest, *_ = two_instance_case
    evaluator = OfficialEvaluator(manifest, root)
    with pytest.raises(ValueError, match="IDs do not match"):
        evaluator.score(predictions)


def test_duplicate_manifest_ids_fail(two_instance_case):
    root, manifest, *_ = two_instance_case
    manifest.loc[1, "image_id"] = manifest.loc[0, "image_id"]
    with pytest.raises(ValueError, match="unique image_id"):
        OfficialEvaluator(manifest, root)


@pytest.mark.parametrize("value", [0.5, -1, 2, np.nan, np.inf])
def test_predictions_must_be_binary_and_finite(official, value):
    mask = np.zeros((4, 5), np.float64)
    mask[0, 0] = value
    with pytest.raises(ValueError, match="finite binary"):
        encode_masks([mask], (4, 5), official)


def test_prediction_shape_is_checked(official):
    with pytest.raises(ValueError, match="prediction shape"):
        encode_masks([np.zeros((5, 4), bool)], (4, 5), official)
    with pytest.raises(ValueError, match="prediction shape"):
        encode_masks([np.zeros((1, 4, 5), bool)], (4, 5), official)


@pytest.mark.parametrize("annotation", [
    "[0, 1]", "[1, 0]", "[21, 1]", "[20, 2]", "[1]", "[]",
    "[1.0, 1]", "[true, 1]", "[1, 2];", "not-json",
])
def test_invalid_rle_is_rejected_before_scoring(official, annotation):
    with pytest.raises(ValueError):
        validate_annotation(annotation, (4, 5), official)


@pytest.mark.parametrize("annotation", ["[10, 1, 1, 1]", "[1, 3, 2, 1]"])
def test_official_decoder_rejects_unsorted_and_overlapping_runs(official, annotation):
    with pytest.raises(official.ParticipantVisibleError):
        validate_annotation(annotation, (4, 5), official)


def test_official_metric_tampering_is_detected(tmp_path):
    target = tmp_path / "recodai_f1.py"
    target.write_bytes(Path(DEFAULT_METRIC).read_bytes() + b"\n# modified\n")
    provenance = Path(DEFAULT_METRIC).with_name("provenance.json")
    (tmp_path / "provenance.json").write_bytes(provenance.read_bytes())
    with pytest.raises(ValueError, match="hash differs"):
        load_official_metric(str(target))
