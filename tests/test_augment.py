import numpy as np
import pandas as pd
from PIL import Image
import pytest
from scipy import ndimage

from forgery.augment import compound_figure, copy_move_authentic, image_degradation


def test_synthetic_copy_move_preserves_source_and_annotates_both_regions():
    image = np.random.default_rng(10).integers(0, 256, (96, 128, 3), dtype=np.uint8)
    empty = np.zeros(image.shape[:2], bool)
    cfg = {"copy_photometric_probability": 0}
    result, mask = copy_move_authentic(image, empty, np.random.default_rng(42), cfg)
    labels, count = ndimage.label(mask, np.ones((3, 3)))
    assert count == 2
    areas = np.bincount(labels.ravel())[1:]
    assert areas[0] == areas[1] > 0
    changed = np.any(result != image, axis=2)
    assert changed.any() and not changed[~mask].any()
    # The unchanged source is positive too, not merely the pasted destination.
    assert mask[~changed].sum() >= mask.sum() // 2
    again = copy_move_authentic(image, empty, np.random.default_rng(42), cfg)
    np.testing.assert_array_equal(result, again[0])
    np.testing.assert_array_equal(mask, again[1])
    with pytest.raises(ValueError, match="authentic"):
        copy_move_authentic(image, mask, np.random.default_rng(0))


@pytest.mark.parametrize("shape", [(1001, 124), (64, 1192)])
@pytest.mark.parametrize("log_uniform", [False, True])
def test_copy_move_extreme_aspect_rotations_fit_without_cutting(shape, log_uniform):
    image = np.random.default_rng(31).integers(0, 256, (*shape, 3), dtype=np.uint8)
    empty = np.zeros(shape, dtype=bool)
    cfg = {"copy_area_fraction": [.001, .04] if log_uniform else [.02, .12],
           "copy_area_log_uniform": log_uniform, "copy_photometric_probability": 0}
    for seed in range(80):
        result, mask = copy_move_authentic(image, empty, np.random.default_rng(seed), cfg)
        assert result.shape == image.shape and mask.shape == shape
        labels, count = ndimage.label(mask, np.ones((3, 3)))
        assert count == 2, seed
        regions = ndimage.find_objects(labels)
        # Minimum source/destination extent survives even for a small sampled
        # area, and a rotated copy retains exactly the source rectangle area.
        assert all(s.stop - s.start >= 3 for region in regions for s in region)
        areas = np.bincount(labels.ravel())[1:]
        assert areas[0] == areas[1] >= 9
        changed = np.any(result != image, axis=2)
        assert changed.any() and not changed[~mask].any()
        assert mask[~changed].sum() >= mask.sum() // 2


def test_compound_keeps_semantic_truth_and_does_not_invent_negative_masks():
    a = np.full((40, 120, 3), 40, np.uint8)
    b = np.full((120, 40, 3), 160, np.uint8)
    mask = np.zeros(a.shape[:2], bool); mask[10:25, 30:60] = True
    result, target = compound_figure([(a, mask), (b, np.zeros(b.shape[:2], bool))],
                                     np.random.default_rng(2), 128)
    assert result.shape == (128, 128, 3) and target.shape == (128, 128)
    assert target.any() and not target[0].any()
    assert np.all(result[target] == 40)
    _, negative = compound_figure([(a, np.zeros_like(mask)), (b, np.zeros(b.shape[:2], bool))],
                                   np.random.default_rng(2), 128)
    assert not negative.any()


def test_compound_refuses_to_erase_only_positive_pixels():
    a = np.zeros((50, 50, 3), np.uint8)
    tiny = np.zeros((2000, 2000), bool); tiny[1, 1] = True
    image, mask = compound_figure([(a, np.zeros((50, 50), bool)),
                                   (np.zeros((2000, 2000, 3), np.uint8), tiny)],
                                  np.random.default_rng(2), 64)
    assert image.shape == a.shape and not mask.any()


def test_inter_panel_copy_marks_both_whole_panels():
    source = np.random.default_rng(21).integers(0, 256, (50, 80, 3), dtype=np.uint8)
    other = np.full_like(source, 200)
    empty = np.zeros(source.shape[:2], bool)
    image, mask = compound_figure([(source, empty), (other, empty)], np.random.default_rng(7), 160, 1)
    labels, count = ndimage.label(mask, np.ones((3, 3)))
    areas = np.bincount(labels.ravel())[1:]
    assert count == 2 and areas[0] == areas[1] > 0
    boxes = ndimage.find_objects(labels)
    a, b = image[boxes[0]], image[boxes[1]]
    assert any(np.allclose(a, transformed, atol=1) for transformed in
               (b, np.flip(b, axis=0), np.flip(b, axis=1), np.rot90(b, 2)))
    assert image.shape == (160, 160, 3)


def test_degradation_preserves_geometry_and_uint8():
    image = np.random.default_rng(3).integers(0, 256, (23, 57, 3), dtype=np.uint8)
    result = image_degradation(image, np.random.default_rng(4),
                               {"jpeg_probability": 1, "gaussian_blur_probability": 1})
    assert result.shape == image.shape and result.dtype == np.uint8


@pytest.mark.neural
def test_dataset_augmentation_is_train_only_deterministic_and_guards_donor_cases(tmp_path):
    pytest.importorskip("torch")
    from forgery.training import ForgeryDataset
    records = []
    for i in range(2):
        rgb = np.random.default_rng(i).integers(0, 256, (48, 64, 3), dtype=np.uint8)
        path = f"{i}.png"; Image.fromarray(rgb).save(tmp_path / path)
        records.append({"image_id": str(i), "case_id": "same-case", "group_id": "same-group",
                        "image_path": path, "mask_path": "", "label": 0, "split": "train"})
    frame = pd.DataFrame(records)
    config = {"model": {"family": "dino", "input_size": 64},
              "training": {"seed": 42}, "augmentation": {
                  "synthetic_copy_move_probability": 1, "compound_probability": 1,
                  "horizontal_flip": 0, "vertical_flip": 0, "rotate90": 0,
                  "brightness_contrast_probability": 0}}
    dataset = ForgeryDataset(frame, tmp_path, config, augment=True)
    sample, repeated = dataset[0], dataset[0]
    assert sample["mask"].sum() > 0
    np.testing.assert_array_equal(sample["image"], repeated["image"])
    # Same-case donors are excluded: the result remains the original panel,
    # rather than a square synthetic compound with duplicated biological input.
    assert tuple(sample["geometry"][:2]) == (48, 64)
    val = frame.copy(); val["split"] = "val"
    with pytest.raises(ValueError, match="explicitly marked as train"):
        ForgeryDataset(val, tmp_path, config, augment=True)
    assert ForgeryDataset(val, tmp_path, config, augment=False)[0]["mask"].sum() == 0
