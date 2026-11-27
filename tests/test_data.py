"""Regression checks for the experimental protocol, independent of Kaggle data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from forgery.data import (
    audit_splits,
    load_instance_masks,
    load_manifest,
    prepare_data,
    resolve_path,
)


def _dataset(root: Path, n_cases: int = 20) -> Path:
    for directory in ("train_images/authentic", "train_images/forged", "train_masks"):
        (root / directory).mkdir(parents=True)
    rng = np.random.default_rng(372)
    for case in range(n_cases):
        rgb = rng.integers(10, 240, (24, 32, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(root / "train_images/authentic" / f"{case:04d}.png")
        forged = rgb.copy()
        forged[16:20, 24:29] = forged[2:6, 3:8]
        Image.fromarray(forged).save(root / "train_images/forged" / f"{case:04d}.png")
        masks = np.zeros((1, 24, 32), dtype=np.uint8)
        masks[0, 2:6, 3:8] = 1
        masks[0, 16:20, 24:29] = 1
        np.save(root / "train_masks" / f"{case:04d}.npy", masks)
    return root


def test_stratified_groups_keep_mixed_labels_and_pixel_duplicates_together(tmp_path):
    root = _dataset(tmp_path / "data")
    # Different PNG encodings of the same decoded pixels are duplicates too.
    with Image.open(root / "train_images/authentic/0000.png") as image:
        image.save(root / "train_images/authentic/duplicate-case.png", compress_level=0)
    metadata = prepare_data(root, tmp_path / "splits", seed=42)
    manifest = load_manifest(tmp_path / "splits/manifest.csv")
    audit_splits(manifest)
    assert metadata["method"].startswith("StratifiedGroupKFold")
    assert manifest.groupby("case_id").split.nunique().max() == 1
    assert manifest.groupby("group_id").split.nunique().max() == 1
    assert manifest.groupby("pixel_sha256").split.nunique().max() == 1
    assert manifest.groupby("case_id").label.nunique().loc["0000"] == 2
    source = manifest[manifest.image_path == "train_images/authentic/0000.png"].iloc[0]
    duplicate = manifest[manifest.image_path.str.endswith("duplicate-case.png")].iloc[0]
    assert source.sha256 != duplicate.sha256
    assert source.group_id == duplicate.group_id
    assert source.split == duplicate.split
    assert [metadata["partitions"][part]["groups"] for part in ("train", "val", "test")] == [14, 3, 3]
    assert manifest.image_id.is_unique


def test_existing_splits_reuse_exact_bytes_and_reject_seed_change(tmp_path):
    root = _dataset(tmp_path / "data", n_cases=4)
    split_dir = tmp_path / "splits"
    with pytest.warns(UserWarning):
        metadata = prepare_data(root, split_dir, seed=42)
    previous = {path.name: path.read_bytes() for path in split_dir.iterdir()}
    assert prepare_data(root, split_dir, seed=42) == metadata
    assert {path.name: path.read_bytes() for path in split_dir.iterdir()} == previous
    with pytest.raises(FileExistsError, match="different data or seed"):
        prepare_data(root, split_dir, seed=99)
    assert {path.name: path.read_bytes() for path in split_dir.iterdir()} == previous


@pytest.mark.parametrize("changed", ["source", "mask", "csv"])
def test_frozen_splits_detect_input_or_csv_mutations(tmp_path, changed):
    root = _dataset(tmp_path / "data", n_cases=4)
    split_dir = tmp_path / "splits"
    with pytest.warns(UserWarning):
        prepare_data(root, split_dir)
    if changed == "source":
        path = root / "train_images/authentic/0000.png"
        with Image.open(path) as image:
            pixels = np.array(image)
        pixels[0, 0] = [1, 2, 3]
        Image.fromarray(pixels).save(path)
    elif changed == "mask":
        path = root / "train_masks/0000.npy"
        array = np.load(path)
        array[0, 0, 0] = 1
        np.save(path, array)
    else:
        path = split_dir / "train.csv"
        frame = load_manifest(path)
        frame.loc[0, "image_path"] = "train_images/authentic/incorrect.png"
        frame.to_csv(path, index=False)
    before = {path.name: path.read_bytes() for path in split_dir.iterdir()}
    with pytest.raises((FileExistsError, ValueError)):
        prepare_data(root, split_dir)
    # Detection itself must not replace any of the frozen experimental files.
    assert {path.name: path.read_bytes() for path in split_dir.iterdir()} == before


def test_small_group_fallback_and_impossible_three_way_split(tmp_path):
    root = _dataset(tmp_path / "small", n_cases=8)
    with pytest.warns(UserWarning):
        metadata = prepare_data(root, tmp_path / "small_splits")
    assert "fallback" in metadata["method"]
    frame = load_manifest(tmp_path / "small_splits/manifest.csv")
    audit_splits(frame)
    assert all(metadata["partitions"][part]["groups"] > 0 for part in ("train", "val", "test"))
    impossible = _dataset(tmp_path / "impossible", n_cases=2)
    with pytest.raises(ValueError, match="At least three"):
        prepare_data(impossible, tmp_path / "impossible_splits")


@pytest.mark.parametrize("orientation", ["NHW", "HWN"])
def test_stacked_masks_preserve_instances_and_disconnected_pieces(tmp_path, orientation):
    masks = np.zeros((2, 11, 17), dtype=np.uint8)
    masks[0, 1:3, 1:4] = 255
    masks[0, 8:10, 12:16] = 255
    masks[1, 4:6, 7:10] = 1
    array = masks if orientation == "NHW" else np.moveaxis(masks, 0, -1)
    path = tmp_path / "masks.npy"
    np.save(path, array)
    loaded = load_instance_masks(path, 11, 17)
    assert len(loaded) == 2
    assert all(mask.dtype == bool for mask in loaded)
    np.testing.assert_array_equal(loaded[0], masks[0] != 0)
    np.testing.assert_array_equal(loaded[1], masks[1] != 0)


def test_binary_and_instance_label_map_masks(tmp_path):
    binary = np.zeros((10, 14), dtype=np.uint8)
    binary[1:4, 1:4] = 255
    binary[6:8, 8:11] = 255
    np.save(tmp_path / "binary.npy", binary)
    assert len(load_instance_masks(tmp_path / "binary.npy", 10, 14)) == 1
    labels = np.zeros((10, 14), dtype=np.int32)
    labels[1:4, 1:4] = 1
    labels[6:8, 8:11] = 2
    np.save(tmp_path / "labels.npy", labels)
    assert len(load_instance_masks(tmp_path / "labels.npy", 10, 14)) == 2


@pytest.mark.parametrize("kind", ["dimensions", "cube", "object", "nan", "nonbinary_stack"])
def test_unsafe_or_ambiguous_masks_fail_explicitly(tmp_path, kind):
    if kind == "dimensions":
        array, dimensions = np.zeros((8, 9)), (10, 14)
    elif kind == "cube":
        array, dimensions = np.zeros((5, 5, 5)), (5, 5)
    elif kind == "object":
        array, dimensions = np.array([{"not": "a mask"}], dtype=object), (10, 14)
    elif kind == "nan":
        array, dimensions = np.full((10, 14), np.nan), (10, 14)
    else:
        array, dimensions = np.zeros((1, 10, 14)), (10, 14)
        array[0, 0, 0], array[0, 0, 1] = 1, 2
    path = tmp_path / "invalid.npy"
    np.save(path, array)
    with pytest.raises(ValueError):
        load_instance_masks(path, *dimensions)


@pytest.mark.parametrize("empty", [None, "", float("nan")])
def test_authentic_images_allow_no_mask(empty):
    assert load_instance_masks(empty, 10, 14) == []


def test_case_mapping_and_path_containment(tmp_path):
    root = _dataset(tmp_path / "data", n_cases=8)
    pd.DataFrame([
        {"image_path": "train_images/authentic/0000.png", "case_id": "paper-A"},
        {"image_path": "train_images/forged/0001.png", "case_id": "paper-A"},
    ]).to_csv(root / "case_mapping.csv", index=False)
    with pytest.warns(UserWarning):
        prepare_data(root, tmp_path / "splits")
    frame = load_manifest(tmp_path / "splits/manifest.csv")
    related = frame[frame.case_id == "paper-A"]
    assert len(related) == 2 and related.group_id.nunique() == 1
    with pytest.raises(ValueError, match="escapes"):
        resolve_path(root, "../outside.png")
