"""Training-only domain controls and annotation semantics for augmentation V2."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image
import pytest
from scipy import ndimage

from forgery.augment_v2 import augment_v2_sample, modality_proxy, repeated_annotations


def fake_dataset(config=None):
    from forgery.training import ForgeryDataset
    rng = np.random.default_rng(3)
    gray = rng.integers(0, 256, (96, 96, 1), dtype=np.uint8)
    other = rng.integers(0, 256, (96, 96, 1), dtype=np.uint8)
    images = [np.repeat(gray, 3, axis=2), np.repeat(other, 3, axis=2),
              rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)]
    images += [images[0].copy(), images[0].copy()]
    records = [{"image_id": str(i), "case_id": str(i), "group_id": f"g{i}",
                "pixel_sha256": f"hash{i}", "label": 0, "split": "train"} for i in range(len(images))]
    records[3]["case_id"] = records[0]["case_id"]
    records[4]["pixel_sha256"] = records[0]["pixel_sha256"]
    reads = []
    def read(index):
        reads.append(index)
        return images[index], np.zeros(images[index].shape[:2], bool)
    cfg = {"version": 2, "compound_probability": 1, "compound_hard_negative_probability": 1,
           "synthetic_copy_move_probability": 0, "same_modality_probability": 1,
           "repeated_annotations_probability": 0, "cross_panel_copy_probability": 0,
           "donor_attempts": 64, **(config or {})}
    dataset = SimpleNamespace(records=records, augmentation=cfg, size=128, augment=True,
                              authentic_indices=list(range(len(images))), _read_record=read,
                              _identity_keys=ForgeryDataset._identity_keys)
    return dataset, images, reads


def test_sampling_buckets_are_explicit_coarse_proxies():
    assert modality_proxy(np.zeros((64, 64, 3), np.uint8)) == "proxy:gray_texture"
    assert modality_proxy(np.zeros((20, 120, 3), np.uint8)) == "proxy:gray_strip"
    color = np.zeros((64, 64, 3), np.uint8); color[:, :, 1] = 100
    assert modality_proxy(color) == "proxy:color"


def test_legitimate_repeated_annotations_leave_gt_unchanged():
    image = np.full((96, 400, 3), 180, np.uint8)
    mask = np.zeros((96, 400), bool); mask[4:12, 4:12] = True
    result, target = repeated_annotations(image, mask, np.random.default_rng(5))
    np.testing.assert_array_equal(result[:96], image)
    np.testing.assert_array_equal(target[:96], mask)
    assert target.sum() == mask.sum() and not target[96:].any()
    assert (result[96:] != 255).any()
    np.testing.assert_array_equal(result[96:, :100], result[96:, 100:200])


def test_partial_copy_marks_source_and_destination_without_changing_other_pixels():
    dataset, _, _ = fake_dataset({"compound_probability": 0, "synthetic_copy_move_probability": 1,
                                  "copy_area_fraction": [.005, .005], "copy_photometric_probability": 0})
    image = np.random.default_rng(41).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    out, mask = augment_v2_sample(dataset, 0, image, np.zeros((256, 256), bool), np.random.default_rng(13))
    labels, count = ndimage.label(mask, np.ones((3, 3)))
    assert count == 2
    areas = np.bincount(labels.ravel())[1:]
    assert areas[0] == areas[1] and areas[0] < image.shape[0]*image.shape[1]*.01
    changed = np.any(out != image, axis=2)
    assert changed.any() and not changed[~mask].any()
    assert mask[~changed].sum() >= mask.sum()/2


def test_same_proxy_sampling_excludes_case_and_pixel_duplicates(monkeypatch):
    dataset, images, reads = fake_dataset()
    captured = []
    def compound(samples, rng, size, copy_probability):
        captured.extend(samples)
        assert copy_probability == 0
        return samples[0][0].copy(), samples[0][1].copy()
    monkeypatch.setattr("forgery.augment_v2.compound_figure", compound)
    _, mask = augment_v2_sample(dataset, 0, images[0], np.zeros((96, 96), bool), np.random.default_rng(42))
    assert len(captured) == 2 and not mask.any()
    assert np.array_equal(captured[1][0], images[1])
    assert 3 not in reads and 4 not in reads


def test_manual_modality_overrides_color_proxy(tmp_path, monkeypatch):
    csv = tmp_path / "train_modality.csv"
    csv.write_text("image_id,modality\n0,microscopy\n1,blot\n2,microscopy\n")
    dataset, images, _ = fake_dataset({"modality_csv": str(csv)})
    captured = []
    def compound(samples, rng, size, copy_probability):
        captured.extend(samples)
        return samples[0][0].copy(), samples[0][1].copy()
    monkeypatch.setattr("forgery.augment_v2.compound_figure", compound)
    augment_v2_sample(dataset, 0, images[0], np.zeros((96, 96), bool), np.random.default_rng(42))
    assert len(captured) == 2 and np.array_equal(captured[1][0], images[2])


def test_hard_negative_path_never_inserts_copy_even_when_copy_probability_one(monkeypatch):
    dataset, images, _ = fake_dataset({"synthetic_copy_move_probability": 1,
                                      "repeated_annotations_probability": 1})
    def forbidden(*args, **kwargs):
        raise AssertionError("Hard-negative composition inserted a synthetic copy")
    monkeypatch.setattr("forgery.augment_v2.copy_move_authentic", forbidden)
    image, mask = augment_v2_sample(dataset, 0, images[0], np.zeros((96, 96), bool), np.random.default_rng(42))
    assert image.shape[0] > dataset.size and not mask.any()


@pytest.mark.parametrize("invalid", [{"split": "val"}, {"split": "test"}, {"source": "supplemental"}])
def test_held_out_donors_are_rejected_before_reading_images(invalid):
    dataset, images, reads = fake_dataset()
    dataset.records[1].update(invalid)
    with pytest.raises(ValueError, match="train-only"):
        augment_v2_sample(dataset, 0, images[0], np.zeros((96, 96), bool), np.random.default_rng(42))
    assert reads == []


def test_manual_metadata_cannot_reference_held_out_ids(tmp_path):
    csv = tmp_path / "wrong.csv"; csv.write_text("image_id,modality\nvalidation-only,microscopy\n")
    dataset, images, reads = fake_dataset({"modality_csv": str(csv)})
    with pytest.raises(ValueError, match="only images in this training"):
        augment_v2_sample(dataset, 0, images[0], np.zeros((96, 96), bool), np.random.default_rng(42))
    assert reads == []


def test_manual_metadata_change_is_detected_before_loading_donors(tmp_path):
    import hashlib
    csv = tmp_path / "train.csv"; csv.write_text("image_id,modality\n0,microscopy\n")
    dataset, images, reads = fake_dataset({"modality_csv": str(csv)})
    dataset._v2_modality_sha256 = hashlib.sha256(csv.read_bytes()).hexdigest()
    csv.write_text("image_id,modality\n0,blot\n")
    with pytest.raises(ValueError, match="changed after dataset"):
        augment_v2_sample(dataset, 0, images[0], np.zeros((96, 96), bool), np.random.default_rng(42))
    assert reads == []


def test_v2_does_not_silently_keep_v1_whole_panel_copy_option():
    dataset, images, _ = fake_dataset({"cross_panel_copy_probability": .35})
    with pytest.raises(ValueError, match="partial within-panel"):
        augment_v2_sample(dataset, 0, images[0], np.zeros((96, 96), bool), np.random.default_rng(42))


@pytest.mark.neural
def test_dataset_v2_is_repeatable_and_validation_never_augments(tmp_path):
    pytest.importorskip("torch")
    from forgery.training import ForgeryDataset
    rows = []
    for i in range(4):
        pixels = np.random.default_rng(i).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(tmp_path / f"{i}.png")
        rows.append({"image_id": str(i), "case_id": str(i), "group_id": f"g{i}", "label": 0,
                     "split": "train", "image_path": f"{i}.png", "mask_path": "", "modality": "manual-color"})
    frame = pd.DataFrame(rows)
    config = {"model": {"family": "dino", "input_size": 64}, "training": {"seed": 42},
              "augmentation": {"version": 2, "compound_probability": 1, "compound_hard_negative_probability": 1,
                               "repeated_annotations_probability": 1, "synthetic_copy_move_probability": 1,
                               "horizontal_flip": 0, "vertical_flip": 0, "rotate90": 0,
                               "brightness_contrast_probability": 0}}
    dataset = ForgeryDataset(frame, tmp_path, config, augment=True)
    a, b = dataset[0], dataset[0]
    np.testing.assert_array_equal(a["image"], b["image"])
    assert a["mask"].sum() == b["mask"].sum() == 0
    val = frame.copy(); val["split"] = "val"
    sample = ForgeryDataset(val, tmp_path, config, augment=False)[0]
    assert tuple(sample["geometry"][:2]) == (64, 64) and sample["mask"].sum() == 0


@pytest.mark.neural
def test_default_and_explicit_v1_augmentation_remain_identical(tmp_path):
    pytest.importorskip("torch")
    from forgery.training import ForgeryDataset
    image = np.random.default_rng(7).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    Image.fromarray(image).save(tmp_path / "image.png")
    frame = pd.DataFrame([{"image_id": "train", "case_id": "train", "label": 0, "split": "train",
                           "image_path": "image.png", "mask_path": ""}])
    cfg = {"model": {"family": "dino", "input_size": 64},
           "augmentation": {"synthetic_copy_move_probability": 1, "compound_probability": 1,
                            "horizontal_flip": .5, "brightness_contrast_probability": .5}}
    expected = ForgeryDataset(frame, tmp_path, cfg, True)[0]
    cfg["augmentation"]["version"] = 1
    actual = ForgeryDataset(frame, tmp_path, cfg, True)[0]
    for name in ("image", "mask", "valid", "geometry"):
        np.testing.assert_array_equal(actual[name], expected[name])
