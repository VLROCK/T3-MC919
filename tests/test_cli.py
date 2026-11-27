"""CLI integration checks using tiny synthetic cases and the real metric."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from forgery import cli
from forgery.data import load_instance_masks, load_manifest, resolve_path
from forgery.metrics import encode_masks, validate_annotation


ROOT = Path(__file__).resolve().parents[1]


def _command(*arguments):
    return cli.main(["--threads", "1", *[str(value) for value in arguments]])


def _subprocess(*arguments):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + environment.get("PYTHONPATH", "")
    environment["PYTHONIOENCODING"] = "utf-8"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        environment[name] = "1"
    return subprocess.run(
        [sys.executable, "-m", "forgery", "--threads", "1", *map(str, arguments)],
        cwd=ROOT, env=environment, capture_output=True, text=True,
        encoding="utf-8", timeout=30, check=False,
    )


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    directory = tmp_path_factory.mktemp("cli-experiment")
    data = directory / "data"
    for name in ("train_images/authentic", "train_images/forged", "train_masks"):
        (data / name).mkdir(parents=True)
    rng = np.random.default_rng(717)
    for case in range(6):
        rgb = rng.integers(10, 240, (16, 20, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(data / "train_images/authentic" / f"{case:03d}.png")
        forged = rgb.copy()
        forged[10:12, 12:14] = forged[2:4, 2:4]
        Image.fromarray(forged).save(data / "train_images/forged" / f"{case:03d}.png")
        mask = np.zeros((1, 16, 20), dtype=np.uint8)
        mask[0, 2:4, 2:4] = 1
        mask[0, 10:12, 12:14] = 1
        np.save(data / "train_masks" / f"{case:03d}.npy", mask)
    splits = directory / "splits"
    with pytest.warns(UserWarning):
        _command("prepare", "--data-root", data, "--split-dir", splits)
    assert all(load_manifest(splits / f"{part}.csv").label.nunique() == 2 for part in ("train", "val", "test"))
    return data, splits


def _cache(tmp_path, data, manifest):
    frame = load_manifest(manifest)
    cache = tmp_path / "cache"
    cache.mkdir()
    records = []
    for index, row in enumerate(frame.itertuples(index=False)):
        probability = np.full((row.height, row.width), 0.05, dtype=np.float32)
        if row.label:
            masks = load_instance_masks(resolve_path(data, row.mask_path), row.height, row.width)
            probability[np.logical_or.reduce(masks)] = 0.9
        else:
            # A low-confidence false positive makes threshold calibration matter.
            probability[5:7, 5:7] = 0.4
        filename = f"{index}.npz"
        np.savez_compressed(cache / filename, probability=probability)
        records.append({"image_id": row.image_id, "probability_path": filename})
    # Reverse the index to check identity alignment independently of row order.
    pd.DataFrame(records).iloc[::-1].to_csv(cache / "index.csv", index=False)
    # Calibration hashes the checkpoint without loading the network. This tiny
    # placeholder makes that provenance link testable without a training run.
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"synthetic-probability-fixture")
    metadata = {
        "split": "val", "val_csv_sha256": cli.file_hash(manifest),
        "checkpoint_sha256": cli.file_hash(checkpoint),
        "probability_dtype": "float32",
    }
    (cache / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return cache


def test_module_help_subprocess_and_authentic_baseline_end_to_end(experiment, tmp_path):
    help_result = _subprocess("--help")
    assert help_result.returncode == 0, help_result.stderr
    assert "prepare" in help_result.stdout and "final-test" in help_result.stdout
    data, splits = experiment
    output = tmp_path / "authentic"
    _command(
        "baseline", "--data-root", data, "--manifest", splits / "val.csv",
        "--method", "authentic", "--output-dir", output,
    )
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    frame = load_manifest(splits / "val.csv")
    assert metrics["S"] == float((frame.label == 0).mean()) == 0.5
    predictions = pd.read_csv(output / "predictions.csv", keep_default_na=False)
    assert predictions.image_id.tolist() == frame.image_id.tolist()
    assert set(predictions.annotation) == {"authentic"}


def test_cli_training_eda_exports_only_training_rows(experiment, tmp_path, monkeypatch):
    from forgery import eda
    monkeypatch.setattr(eda, "_histogram", lambda values, path, *args, **kwargs: Image.new("RGB", (8, 8)).save(path))
    data, splits = experiment
    output = tmp_path / "eda"
    _command("eda", "--data-root", data, "--manifest", splits / "train.csv", "--output-dir", output, "--examples", "0")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    train = load_manifest(splits / "train.csv")
    assert summary["partition"] == "train" and summary["images"] == len(train)
    assert set(pd.read_csv(output / "image_statistics.csv").image_id) == set(train.image_id)
    assert (output / "index.html").is_file()


def test_existing_prediction_csv_is_aligned_by_image_id(experiment, tmp_path):
    data, splits = experiment
    manifest = splits / "val.csv"
    frame = load_manifest(manifest)
    records = []
    for row in frame.itertuples(index=False):
        masks = load_instance_masks(resolve_path(data, row.mask_path) if row.mask_path else None, row.height, row.width)
        records.append({"image_id": row.image_id, "case_id": row.case_id, "annotation": encode_masks(masks, (row.height, row.width))})
    predictions = pd.DataFrame(records).iloc[::-1]
    path = tmp_path / "shuffled.csv"
    predictions.to_csv(path, index=False)
    output = tmp_path / "evaluated"
    _command("evaluate", "--data-root", data, "--manifest", manifest, "--predictions", path, "--output-dir", output)
    assert json.loads((output / "metrics.json").read_text(encoding="utf-8"))["S"] == 1.0
    assert pd.read_csv(output / "predictions.csv").image_id.tolist() == frame.image_id.tolist()
    # Mixed-label cases intentionally repeat case_id; image_id is mandatory.
    predictions.drop(columns="image_id").to_csv(path, index=False)
    with pytest.raises(ValueError, match="Repeated case_id"):
        _command("evaluate", "--data-root", data, "--manifest", manifest, "--predictions", path, "--output-dir", tmp_path / "bad_case_ids")
    predictions.iloc[:1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="uniquely and exactly"):
        _command("evaluate", "--data-root", data, "--manifest", manifest, "--predictions", path, "--output-dir", tmp_path / "missing_ids")


def test_development_baseline_refuses_renamed_test_csv(experiment, tmp_path):
    data, splits = experiment
    disguised = tmp_path / "val.csv"
    disguised.write_bytes((splits / "test.csv").read_bytes())
    with pytest.raises(ValueError, match="cannot read the test"):
        _command("baseline", "--data-root", data, "--manifest", disguised, "--method", "authentic", "--output-dir", tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_cached_validation_calibration_selects_threshold_and_grouping(experiment, tmp_path):
    data, splits = experiment
    manifest = splits / "val.csv"
    cache = _cache(tmp_path, data, manifest)
    output = tmp_path / "calibration"
    _command(
        "calibrate", "--data-root", data, "--manifest", manifest,
        "--cache-dir", cache, "--output-dir", output,
        "--thresholds", "0.3", "0.6", "--areas", "0", "--groupings", "components", "all",
    )
    selected = json.loads((output / "postprocess.json").read_text(encoding="utf-8"))["postprocess"]
    assert selected == {"threshold": 0.6, "min_area_fraction": 0.0, "grouping": "all"}
    search = pd.read_csv(output / "search.csv")
    assert len(search) == 4 and search.S.max() == 1.0 and search.S.min() < 1.0
    assert json.loads((output / "metrics.json").read_text(encoding="utf-8"))["S"] == 1.0


def test_calibration_preserves_checkpoint_instance_cap_and_minimum_pixels(experiment, tmp_path):
    from forgery.neural import probability_to_instances
    data, splits = experiment
    manifest = splits / "val.csv"
    frame = load_manifest(manifest)
    cache = _cache(tmp_path, data, manifest)
    metadata_path = cache / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["postprocess"] = {"max_instances": 1, "min_area_pixels": 3}
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    cache_index = pd.read_csv(cache / "index.csv").set_index("image_id")
    # A one-pixel high-confidence false positive must be discarded by the
    # checkpoint's minimum size, independently of the searched probability cut.
    authentic = frame[frame.label == 0].iloc[0]
    authentic_path = cache / cache_index.loc[authentic.image_id, "probability_path"]
    with np.load(authentic_path) as stored:
        probability = stored["probability"].copy()
    probability[0, 0] = 0.9
    np.savez_compressed(authentic_path, probability=probability)
    output = tmp_path / "calibrated_custom_decode"
    _command(
        "calibrate", "--data-root", data, "--manifest", manifest,
        "--cache-dir", cache, "--output-dir", output,
        "--thresholds", "0.6", "--areas", "0", "--groupings", "components",
    )
    selected = json.loads((output / "postprocess.json").read_text(encoding="utf-8"))["postprocess"]
    assert selected["max_instances"] == 1
    assert selected["min_area_pixels"] == 3
    predictions = pd.read_csv(output / "predictions.csv").set_index("image_id").annotation.to_dict()
    for row in frame.itertuples(index=False):
        path = cache / cache_index.loc[row.image_id, "probability_path"]
        with np.load(path) as stored:
            probability = stored["probability"]
        decoded = probability_to_instances(probability, selected)
        assert predictions[row.image_id] == encode_masks(decoded, probability.shape)
        assert len(validate_annotation(predictions[row.image_id], probability.shape)) == int(row.label)
        if row.label:
            # The true instance has two disconnected four-pixel pieces. A cap
            # of one predicts only one piece: F1=2*4/(4+8)=2/3 for this image.
            without_cap = {key: value for key, value in selected.items() if key != "max_instances"}
            assert len(probability_to_instances(probability, without_cap)) == 2
        else:
            without_minimum = {**selected, "min_area_pixels": 1}
            assert len(probability_to_instances(probability, without_minimum)) == 1
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["S"] == pytest.approx((1 + 2 / 3) / 2)


@pytest.mark.parametrize("invalid", ["missing_manifest_hash", "wrong_manifest_hash", "wrong_checkpoint_hash", "wrong_precision", "test_cache", "invalid_probability"])
def test_calibration_rejects_invalid_cache_provenance_and_values(experiment, tmp_path, invalid):
    data, splits = experiment
    manifest = splits / "val.csv"
    cache = _cache(tmp_path, data, manifest)
    metadata_path = cache / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if invalid == "missing_manifest_hash":
        metadata.pop("val_csv_sha256")
    elif invalid == "wrong_manifest_hash":
        metadata["val_csv_sha256"] = "0" * 64
    elif invalid == "wrong_checkpoint_hash":
        metadata["checkpoint_sha256"] = "0" * 64
    elif invalid == "wrong_precision":
        metadata["probability_dtype"] = "float16"
    elif invalid == "test_cache":
        metadata["split"] = "test"
    else:
        np.savez_compressed(cache / "0.npz", probability=np.full((16, 20), np.nan))
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError):
        _command("calibrate", "--data-root", data, "--manifest", manifest, "--cache-dir", cache, "--output-dir", tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def _freeze(splits, bundle):
    _command("freeze", "--split-dir", splits, "--methods", "authentic", "--output", bundle)


def test_freeze_and_final_test_are_once_only(experiment, tmp_path):
    data, splits = experiment
    bundle = tmp_path / "frozen.json"
    _freeze(splits, bundle)
    with pytest.raises(FileExistsError, match="already exists"):
        _freeze(splits, bundle)
    output = tmp_path / "final"
    _command("final-test", "--data-root", data, "--bundle", bundle, "--output-dir", output)
    comparison = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    assert comparison[0]["method"] == "authentic" and comparison[0]["S"] == 0.5
    ledger = bundle.with_suffix(".json.test-used.json")
    assert json.loads(ledger.read_text(encoding="utf-8"))["status"] == "complete"
    with pytest.raises(FileExistsError):
        _command("final-test", "--data-root", data, "--bundle", bundle, "--output-dir", tmp_path / "again")
    assert not (tmp_path / "again").exists()


@pytest.mark.parametrize("changed", ["group_id", "case_id", "pixel_sha256", "sha256", "removed_group"])
def test_freeze_rejects_partition_overlap_or_inventory_omission(experiment, tmp_path, changed):
    _, original_splits = experiment
    splits = tmp_path / "edited_splits"
    splits.mkdir()
    for name in ("train.csv", "val.csv", "test.csv", "manifest.csv", "split_metadata.json"):
        (splits / name).write_bytes((original_splits / name).read_bytes())
    train, val = load_manifest(splits / "train.csv"), load_manifest(splits / "val.csv")
    if changed == "removed_group":
        # This retains disjoint partitions, so leakage checks alone cannot find
        # the lost cases. Comparing against the persisted full inventory can.
        train = train[train.group_id != train.iloc[0].group_id]
    else:
        train.loc[0, changed] = val.iloc[0][changed]
    train.to_csv(splits / "train.csv", index=False)
    bundle = tmp_path / "must_not_freeze.json"
    with pytest.raises(ValueError, match="Leakage|inventory"):
        _freeze(splits, bundle)
    assert not bundle.exists()


@pytest.mark.parametrize("changed", ["split", "image", "mask"])
def test_final_rejects_frozen_artifact_or_raw_data_mutation_before_ledger(experiment, tmp_path, changed):
    data, splits = experiment
    bundle = tmp_path / "frozen.json"
    _freeze(splits, bundle)
    if changed == "split":
        changed_path = splits / "val.csv"
    else:
        frame = load_manifest(splits / "test.csv")
        row = frame[frame.label == (1 if changed == "mask" else 0)].iloc[0]
        changed_path = resolve_path(data, row.mask_path if changed == "mask" else row.image_path)
    original = changed_path.read_bytes()
    try:
        if changed == "split":
            changed_path.write_bytes(original + b"\n")
        elif changed == "image":
            with Image.open(changed_path) as image:
                rgb = np.array(image)
            rgb[0, 0] = [1, 2, 3]
            Image.fromarray(rgb).save(changed_path)
        else:
            masks = np.load(changed_path)
            masks.flat[0] = 1
            np.save(changed_path, masks)
        with pytest.raises(ValueError, match="changed"):
            _command("final-test", "--data-root", data, "--bundle", bundle, "--output-dir", tmp_path / "invalid_final")
        assert not bundle.with_suffix(".json.test-used.json").exists()
        assert not (tmp_path / "invalid_final").exists()
    finally:
        changed_path.write_bytes(original)
