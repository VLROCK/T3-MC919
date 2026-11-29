"""The external-domain diagnostic cannot silently contaminate frozen splits."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from forgery import supplemental
from forgery.data import load_manifest, prepare_data, verify_manifest_files


def _fixture(tmp_path):
    root = tmp_path / "data"
    for folder in ("train_images/authentic", "train_images/forged", "train_masks", "supplemental_images", "supplemental_masks"):
        (root / folder).mkdir(parents=True)
    rng = np.random.default_rng(29)
    originals = {}
    for case in range(8):
        rgb = rng.integers(0, 256, (18, 26, 3), dtype=np.uint8)
        originals[f"{case:04d}"] = rgb
        Image.fromarray(rgb).save(root / "train_images/authentic" / f"{case:04d}.png")
        forged = rgb.copy(); forged[12:15, 18:22] = forged[2:5, 2:6]
        Image.fromarray(forged).save(root / "train_images/forged" / f"{case:04d}.png")
        mask = np.zeros((1, 18, 26), dtype=np.uint8); mask[0, 2:5, 2:6] = 1; mask[0, 12:15, 18:22] = 1
        np.save(root / "train_masks" / f"{case:04d}.npy", mask)
    splits = tmp_path / "splits"
    with pytest.warns(UserWarning):
        prepare_data(root, splits)
    return root, splits, originals


def _add(root, name, rgb, authentic=False, compression=6):
    Image.fromarray(rgb).save(root / "supplemental_images" / f"{name}.png", compress_level=compression)
    mask = np.zeros((1, *rgb.shape[:2]), dtype=np.uint8)
    if not authentic:
        mask[0, 2:5, 2:6] = 1
    np.save(root / "supplemental_masks" / f"{name}.npy", mask)


def test_overlap_exclusions_read_only_inventory_not_original_test_pixels(tmp_path, monkeypatch):
    root, splits, originals = _fixture(tmp_path)
    frozen = load_manifest(splits / "manifest.csv")
    heldout = frozen[(frozen.split == "test") & (frozen.label == 0)].iloc[0]
    rng = np.random.default_rng(30)
    unique = rng.integers(0, 256, (18, 26, 3), dtype=np.uint8)
    _add(root, "new", unique)
    _add(root, "new-reencoded", unique, compression=0)
    case_collision = rng.integers(0, 256, (18, 26, 3), dtype=np.uint8)
    _add(root, "0000", case_collision)
    _add(root, "alias-of-colliding-case", case_collision)
    _add(root, "pixel-copy-of-test", originals[heldout.case_id], compression=0)
    snapshots = {p.name: p.read_bytes() for p in splits.iterdir()}
    original_loader = supplemental.load_rgb
    def guarded(path):
        assert "supplemental_images" in Path(path).parts, "Must never open a frozen train/val/test image"
        return original_loader(path)
    monkeypatch.setattr(supplemental, "load_rgb", guarded)
    output = tmp_path / "domain"
    result = supplemental.prepare_supplemental(root, splits, output)
    assert result["input_images"] == 5
    assert result["diagnostic_images"] == 2
    assert result["diagnostic_groups"] == 1
    assert result["excluded_images"] == 3
    assert not result["selection_allowed"] and not result["training_allowed"]
    included = load_manifest(output / "diagnostic.csv")
    assert set(included.split) == {"diagnostic"}
    excluded = pd.read_csv(output / "excluded.csv")
    assert "pixel_sha256:test" in excluded.loc[excluded.case_id == "pixel-copy-of-test", "exclusion_reason"].iloc[0]
    assert excluded.loc[excluded.case_id == "alias-of-colliding-case", "exclusion_reason"].str.contains("case_id:").all()
    assert {p.name: p.read_bytes() for p in splits.iterdir()} == snapshots
    written = {p.name: p.read_bytes() for p in output.iterdir()}
    assert supplemental.prepare_supplemental(root, splits, output) == result
    assert {p.name: p.read_bytes() for p in output.iterdir()} == written


def test_existing_diagnostic_rejects_changed_data_or_modified_csv(tmp_path):
    root, splits, _ = _fixture(tmp_path)
    rgb = np.full((18, 26, 3), 12, dtype=np.uint8)
    _add(root, "independent", rgb)
    out = tmp_path / "domain"
    supplemental.prepare_supplemental(root, splits, out)
    original = (out / "diagnostic.csv").read_bytes()
    (out / "diagnostic.csv").write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="modified"):
        supplemental.prepare_supplemental(root, splits, out)
    (out / "diagnostic.csv").write_bytes(original)
    rgb[0, 0, 0] = 13
    _add(root, "independent", rgb)
    with pytest.raises(FileExistsError, match="changed"):
        supplemental.prepare_supplemental(root, splits, out)
    assert (out / "diagnostic.csv").read_bytes() == original


def test_missing_mask_does_not_silently_create_authentic_label(tmp_path):
    root, splits, _ = _fixture(tmp_path)
    Image.new("RGB", (26, 18), "gray").save(root / "supplemental_images/unlabelled.png")
    with pytest.raises(FileNotFoundError, match="no verified annotation"):
        supplemental.prepare_supplemental(root, splits, tmp_path / "domain")
    assert not (tmp_path / "domain").exists()


def test_verified_empty_mask_is_authentic_and_compatible_with_integrity_guard(tmp_path):
    root, splits, _ = _fixture(tmp_path)
    _add(root, "independent", np.full((18, 26, 3), 10, dtype=np.uint8), authentic=True)
    output = tmp_path / "domain"
    result = supplemental.prepare_supplemental(root, splits, output)
    frame = load_manifest(output / "diagnostic.csv")
    assert result["diagnostic_images"] == 1
    assert frame.label.tolist() == [0]
    assert frame.mask_path.tolist() == [""]
    assert frame.provided_mask_path.str.endswith(".npy").all()
    verify_manifest_files(frame, root)
    supplemental.validate_diagnostic_manifest(output / "diagnostic.csv", frame, root)
    np.save(root / "supplemental_masks/independent.npy", np.ones((1, 18, 26), dtype=np.uint8))
    with pytest.raises(ValueError, match="mask changed"):
        supplemental.validate_diagnostic_manifest(output / "diagnostic.csv", frame, root)


def test_prepared_domain_checks_resolvable_frozen_csvs_without_reading_gt(tmp_path):
    root, splits, _ = _fixture(tmp_path)
    _add(root, "independent", np.full((18, 26, 3), 10, dtype=np.uint8))
    output = tmp_path / "domain"
    supplemental.prepare_supplemental(root, splits, output)
    assert supplemental.validate_diagnostic_manifest(output / "diagnostic.csv")["frozen_split_recheck"] == "passed"
    with (splits / "test.csv").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="Frozen partition changed"):
        supplemental.validate_diagnostic_manifest(output / "diagnostic.csv")
