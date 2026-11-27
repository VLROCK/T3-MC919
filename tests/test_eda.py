"""EDA must preserve the held-out test protocol and finite exported results."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from forgery import eda
from forgery.data import load_manifest, prepare_data


def _tiny_dataset(root, include_forged=False):
    for name in ("train_images/authentic", "train_images/forged", "train_masks"):
        (root / name).mkdir(parents=True)
    rng = np.random.default_rng(18)
    for case in range(3):
        rgb = rng.integers(10, 240, (20, 30, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(root / "train_images/authentic" / f"{case}.png")
        if include_forged:
            rgb[14:16, 24:28] = rgb[2:4, 2:6]
            Image.fromarray(rgb).save(root / "train_images/forged" / f"{case}.png")
            masks = np.zeros((2, 20, 30), dtype=np.uint8)
            masks[0, 2:4, 2:6] = 1
            masks[0, 14:16, 24:28] = 1
            masks[1, 8:10, 13:15] = 1
            np.save(root / "train_masks" / f"{case}.npy", masks)
    return root


def _skip_histogram_render(monkeypatch):
    # Plot appearance is visually checked during development; these tests cover
    # the analysis/protocol without spending seconds rendering six histograms.
    def placeholder(values, path, *args, **kwargs):
        Image.new("RGB", (8, 8), "white").save(path)
    monkeypatch.setattr(eda, "_histogram", placeholder)


def test_eda_refuses_test_partition_even_after_renaming_csv(tmp_path):
    root = _tiny_dataset(tmp_path / "data")
    with pytest.warns(UserWarning):
        prepare_data(root, tmp_path / "splits")
    renamed = tmp_path / "train.csv"
    renamed.write_bytes((tmp_path / "splits/test.csv").read_bytes())
    with pytest.raises(ValueError, match="only 'train'"):
        eda.run_eda(root, renamed, tmp_path / "must_not_exist")
    assert not (tmp_path / "must_not_exist").exists()


def test_all_authentic_training_report_is_finite_and_reproducible(tmp_path, monkeypatch):
    _skip_histogram_render(monkeypatch)
    root = _tiny_dataset(tmp_path / "data")
    with pytest.warns(UserWarning):
        prepare_data(root, tmp_path / "splits")
    output = tmp_path / "eda"
    summary = eda.run_eda(root, tmp_path / "splits/train.csv", output, n_examples=0)
    assert summary["images"] == 1
    assert summary["instances"] == 0
    assert summary["authentic_baseline_S_on_train"] == 1.0
    assert summary["dimension_summary"]["width"]["std"] is None
    saved = (output / "summary.json").read_text(encoding="utf-8")
    def reject_constant(value):
        raise AssertionError(f"Non-finite JSON constant {value}")
    assert json.loads(saved, parse_constant=reject_constant) == summary
    assert "somente treino" in (output / "index.html").read_text(encoding="utf-8")
    assert pd.read_csv(output / "instance_statistics.csv").empty
    assert eda.run_eda(root, tmp_path / "splits/train.csv", output, n_examples=0) == summary


def test_training_eda_counts_instances_separately_from_components(tmp_path, monkeypatch):
    _skip_histogram_render(monkeypatch)
    root = _tiny_dataset(tmp_path / "data", include_forged=True)
    with pytest.warns(UserWarning):
        prepare_data(root, tmp_path / "splits")
    manifest = tmp_path / "splits/train.csv"
    output = tmp_path / "eda"
    summary = eda.run_eda(root, manifest, output, seed=42, n_examples=0)
    assert summary["forged"] == 1
    assert summary["instances"] == 2
    assert summary["disconnected_instances"] == 1
    instances = pd.read_csv(output / "instance_statistics.csv")
    assert instances.components_8_connected.tolist() == [2, 1]
    assert instances.area_pixels.tolist() == [16, 4]
    images = pd.read_csv(output / "image_statistics.csv")
    assert set(images.image_id).issubset(set(load_manifest(manifest).image_id))
    assert np.isclose(images.loc[images.label == 1, "foreground_fraction"].iloc[0], 20 / 600)
