"""Portable deployment checks; synthetic weights/data are never benchmark results."""
import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


exporter = module("kaggle_export", "scripts/export_kaggle.py")
runner = module("kaggle_runner", "kaggle/predict_kaggle.py")


def calibration_fixture(directory, checkpoint=None):
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint or directory / "best.pt"
    if not checkpoint.exists():
        checkpoint.write_bytes(b"synthetic packaging fixture, not neural weights")
    val = directory / "val.csv"
    val.write_text("image_id,split\nfixture,val\n")
    search = directory / "search.csv"
    search.write_text("candidate,S\n0,0.5\n")
    chosen = {"config": {"mode": "hybrid", "matching": {"backend": "rootsift", "panel_proposals": False},
                         "fusion": {"instance_graph": False}},
              "checkpoint_sha256": exporter.sha256(checkpoint), "split": "val",
              "val_csv_sha256": exporter.sha256(val), "selected_ablation": "hybrid_no_graph",
              "validation_S": .5, "matching_weights": None}
    calibrated = directory / "calibrated.json"
    calibrated.write_text(json.dumps(chosen))
    provenance = {"split": "val", "manifest_sha256": exporter.sha256(val),
                  "validation_manifest": str(val), "search_sha256": exporter.sha256(search),
                  "calibrated_sha256": exporter.sha256(calibrated),
                  "classical_cache": {"source_hashes": {"matching.py": exporter.sha256(ROOT / "src/forgery/matching.py")}}}
    (directory / "calibration_provenance.json").write_text(json.dumps(provenance))
    return calibrated, checkpoint, val


def test_portable_export_integrity_and_narrow_contents(tmp_path):
    calibrated, checkpoint, val = calibration_fixture(tmp_path / "experiment")
    (tmp_path / "experiment/kaggle.json").write_text('{"key":"DO_NOT_EXPORT"}')
    (tmp_path / "experiment/train_masks.npy").write_bytes(b"DO_NOT_EXPORT")
    output = exporter.export_package(calibrated, checkpoint, tmp_path / "bundle.zip", val, False)
    with zipfile.ZipFile(output) as archive:
        names = archive.namelist()
        assert "model/best.pt" in names and "predict_kaggle.py" in names
        assert not any("DO_NOT_EXPORT" in archive.read(name).decode(errors="ignore") for name in names)
        assert not any(name.startswith(("data/", "splits/", ".venv/")) for name in names)
        archive.extractall(tmp_path / "migrated")
    payload, exported_checkpoint = runner.verify_package(tmp_path / "migrated")
    assert exported_checkpoint.read_bytes() == checkpoint.read_bytes()
    assert payload["selection"]["config"]["fusion"]["instance_graph"] is False
    (tmp_path / "migrated/src/forgery/matching.py").write_text("changed")
    with pytest.raises(ValueError, match="changed artifact"):
        runner.verify_package(tmp_path / "migrated")


def test_export_rejects_checkpoint_from_another_run(tmp_path):
    calibrated, checkpoint, val = calibration_fixture(tmp_path / "experiment")
    checkpoint.write_bytes(b"different model")
    with pytest.raises(ValueError, match="another checkpoint"):
        exporter.export_package(calibrated, checkpoint, tmp_path / "bundle.zip", val, False)
    assert not (tmp_path / "bundle.zip").exists()


def test_runtime_ids_preserve_zeros_and_sample_order(tmp_path):
    images = tmp_path / "test_images"
    images.mkdir()
    for name in ("001.png", "020.jpg"):
        (images / name).touch()
    sample = tmp_path / "sample_submission.csv"
    sample.write_text("case_id,annotation\n020,authentic\n001,authentic\n")
    assert [p.stem for p in runner.image_inventory(images, sample)] == ["020", "001"]
    sample.write_text("case_id,annotation\nother,authentic\n")
    with pytest.raises(ValueError, match="IDs do not match"):
        runner.image_inventory(images, sample)
    (images / "001.jpg").touch()
    with pytest.raises(ValueError, match="unique filename stems"):
        runner.image_inventory(images)


def test_notebook_is_valid_and_cells_compile():
    nbformat = pytest.importorskip("nbformat")
    notebook = nbformat.read(ROOT / "notebooks/kaggle_submission.ipynb", as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, "kaggle_submission.ipynb", "exec")


@pytest.mark.neural
def test_real_dino_checkpoint_runs_offline_after_export(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    import numpy as np
    from PIL import Image
    from forgery.neural import build_model
    from forgery.metrics import validate_annotation
    config = {"model": {"family": "dino", "backbone": "vit_small_patch16_dinov3.lvd1689m",
                        "pretrained": False, "input_size": 64, "decoder_channels": 16},
              "training": {"amp": False}}
    torch.set_num_threads(1)
    model = build_model(config, pretrained=False)
    checkpoint = tmp_path / "synthetic.pt"
    torch.save({"config": config, "model_state": model.state_dict()}, checkpoint)
    calibrated, checkpoint, val = calibration_fixture(tmp_path / "experiment", checkpoint)
    archive = exporter.export_package(calibrated, checkpoint, tmp_path / "bundle.zip", val, False)
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(tmp_path / "portable")
    images = tmp_path / "test_images"
    images.mkdir()
    Image.fromarray(np.random.default_rng(7).integers(0, 256, (64, 80, 3), dtype=np.uint8)).save(images / "001.png")
    output = tmp_path / "submission.csv"
    environment = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
    result = subprocess.run([sys.executable, str(tmp_path / "portable/predict_kaggle.py"),
                             "--images", str(images), "--output", str(output),
                             "--device", "cpu", "--threads", "1"],
                            cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    with output.open(newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["case_id", "annotation"]
        rows = list(reader)
    assert len(rows) == 1 and rows[0]["case_id"] == "001"
    validate_annotation(rows[0]["annotation"], (64, 80))
    metadata = json.loads(output.with_suffix(".provenance.json").read_text())
    assert metadata["n_images"] == 1 and metadata["evaluation_performed"] is False
