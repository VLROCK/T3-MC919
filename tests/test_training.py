"""Tiny real-data-format integration test, including official validation S."""
import hashlib
import json
import copy

import numpy as np
import pandas as pd
from PIL import Image
import pytest


def _partition(root, split, count):
    records = []
    for index in range(count):
        image_id = f"{split}-{index}"
        rng = np.random.default_rng(1000 + index + (100 if split == "val" else 0))
        image = rng.integers(0, 256, (64, 80, 3), dtype=np.uint8)
        label = index % 2
        mask_path = ""
        if label:
            image[35:47, 45:57] = image[10:22, 15:27]
            mask = np.zeros((1, 64, 80), dtype=np.uint8)
            mask[0, 10:22, 15:27] = 1
            mask[0, 35:47, 45:57] = 1
            mask_path = f"{image_id}.npy"
            np.save(root / mask_path, mask, allow_pickle=False)
        image_path = f"{image_id}.png"
        Image.fromarray(image).save(root / image_path)
        records.append({"image_id": image_id, "case_id": image_id, "group_id": image_id,
                        "image_path": image_path, "mask_path": mask_path, "label": label,
                        "height": 64, "width": 80, "split": split,
                        "sha256": hashlib.sha256(image.tobytes()).hexdigest()})
    path = root / f"{split}.csv"
    pd.DataFrame(records).to_csv(path, index=False)
    return path


@pytest.mark.neural
def test_train_select_official_checkpoint_resume_and_cache(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    pytest.importorskip("segmentation_models_pytorch")
    from forgery.data import load_manifest
    from forgery.metrics import OfficialEvaluator
    from forgery.neural import NeuralPredictor, load_checkpoint
    from forgery.training import train_neural
    torch.set_num_threads(1)
    train_csv = _partition(tmp_path, "train", 4)
    val_csv = _partition(tmp_path, "val", 2)
    evaluator = OfficialEvaluator(load_manifest(val_csv), tmp_path)
    callback = lambda frame, predictions: evaluator.score(predictions, detailed=False)
    config = {
        "method": "cnn", "model": {"family": "cnn", "pretrained": False, "input_size": 64},
        "training": {"epochs": 2, "warmup_epochs": 1, "batch_size": 2, "accumulation_steps": 3,
                     "workers": 0, "seed": 42, "device": "cpu", "amp": False, "patience": 8},
        "postprocess": {"threshold": 0.5, "min_area_fraction": 0.0001, "grouping": "all"},
    }
    full_dir = tmp_path / "full"
    full_path = train_neural(tmp_path, train_csv, val_csv, config, full_dir, evaluate_callback=callback)
    full_state = load_checkpoint(full_dir / "last.pt")
    resumed_dir = tmp_path / "resumed"
    config["training"]["epochs"] = 1
    train_neural(tmp_path, train_csv, val_csv, config, resumed_dir, evaluate_callback=callback)
    config["training"]["epochs"] = 2
    resumed_path = train_neural(tmp_path, train_csv, val_csv, config, resumed_dir,
                                resume=resumed_dir / "last.pt", evaluate_callback=callback)
    resumed_state = load_checkpoint(resumed_dir / "last.pt")
    assert full_state["epoch"] == resumed_state["epoch"] == 1
    assert full_state["history"][1]["encoder_lr"] > 0  # warmup encoder was thawed
    for key, value in full_state["model_state"].items():
        assert torch.equal(value, resumed_state["model_state"][key]), key
    assert full_state["history"][0]["encoder_lr"] == 0
    assert 0 <= resumed_state["best_score"] <= 1
    assert full_path.exists() and resumed_path.exists()
    predictor = NeuralPredictor(resumed_path, device="cpu")
    assert predictor.predict_proba(np.zeros((23, 37, 3), dtype=np.uint8)).shape == (23, 37)
    cache = resumed_dir / "validation_probabilities"
    metadata = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["split"] == "val"
    assert metadata["val_csv_sha256"] == hashlib.sha256(val_csv.read_bytes()).hexdigest()
    assert metadata["checkpoint_sha256"] == hashlib.sha256(resumed_path.read_bytes()).hexdigest()
    assert metadata["index_sha256"] == hashlib.sha256((cache / "index.csv").read_bytes()).hexdigest()
    index = pd.read_csv(cache / "index.csv", dtype=str)
    assert set(index.image_id) == {"val-0", "val-1"}
    for row in index.itertuples(index=False):
        assert row.sha256 == hashlib.sha256((cache / row.probability_path).read_bytes()).hexdigest()
        with np.load(cache / row.probability_path) as stored:
            assert stored["probability"].shape == (64, 80)
    assert not list(resumed_dir.glob(".validation-*"))
    with pytest.raises(ValueError, match="existing run directory"):
        train_neural(tmp_path, train_csv, val_csv, config, tmp_path / "mixed_run",
                     resume=resumed_dir / "last.pt", evaluate_callback=callback)


def test_training_refuses_missing_official_evaluator(tmp_path):
    from forgery.training import train_neural
    with pytest.raises(ValueError, match="official-metric"):
        train_neural(tmp_path, tmp_path / "train.csv", tmp_path / "val.csv", {}, tmp_path / "output")


def test_training_partition_guards_include_tags_and_decoded_duplicates(tmp_path):
    from forgery.training import _check_disjoint, _read_partition
    train_csv = _partition(tmp_path, "train", 2)
    with pytest.raises(ValueError, match="Expected only"):
        _read_partition(train_csv, expected_split="val")
    disguised_test = _partition(tmp_path, "test", 2).rename(tmp_path / "renamed.csv")
    with pytest.raises(ValueError, match="Test rows"):
        _read_partition(disguised_test, expected_split="val")
    train = pd.DataFrame({"image_id": ["a"], "case_id": ["a"], "group_id": ["a"], "pixel_sha256": ["same"]})
    val = pd.DataFrame({"image_id": ["b"], "case_id": ["b"], "group_id": ["b"], "pixel_sha256": ["same"]})
    with pytest.raises(ValueError, match="pixel_sha256"):
        _check_disjoint(train, val)


@pytest.mark.neural
@pytest.mark.parametrize("changed_field", ["postprocess", "optimizer"])
def test_resume_rejects_changed_evaluation_or_optimizer_before_model_build(tmp_path, monkeypatch, changed_field):
    torch = pytest.importorskip("torch")
    import forgery.training as training
    train_csv = _partition(tmp_path, "train", 2)
    val_csv = _partition(tmp_path, "val", 2)
    config = {
        "method": "cnn", "model": {"family": "cnn", "pretrained": False, "input_size": 64},
        "training": {"epochs": 1, "warmup_epochs": 3, "batch_size": 2, "accumulation_steps": 8,
                     "workers": 0, "seed": 42, "encoder_lr": 1e-4, "decoder_lr": 3e-4, "device": "cpu"},
        "postprocess": {"threshold": 0.5, "grouping": "all"},
    }
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    checkpoint = run_dir / "last.pt"
    torch.save({"config": config, "model_state": {}, "data_fingerprints": {
        "train": hashlib.sha256(train_csv.read_bytes()).hexdigest(),
        "val": hashlib.sha256(val_csv.read_bytes()).hexdigest(),
    }}, checkpoint)

    def forbidden_build(*args, **kwargs):
        raise AssertionError("An incompatible resume must be rejected before constructing its model.")

    monkeypatch.setattr(training, "build_model", forbidden_build)
    requested = copy.deepcopy(config)
    if changed_field == "postprocess":
        requested["postprocess"]["threshold"] = 0.8
        expected = "postprocess.threshold"
    else:
        requested["training"]["encoder_lr"] = 2e-4
        expected = "training.encoder_lr"
    with pytest.raises(ValueError, match=expected):
        training.train_neural(tmp_path, train_csv, val_csv, requested, run_dir, resume=checkpoint,
                              evaluate_callback=lambda *_: {"S": 1.0})
    assert not (run_dir / "config.json").exists()
