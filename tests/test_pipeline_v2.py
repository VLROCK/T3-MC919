"""V2 provenance, official calibration, portable deployment and parity contracts."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from test_cli import experiment
from forgery import pipeline_v2_cli as cli
from forgery.cli import file_hash
from forgery.data import _pixel_sha256, load_manifest
from forgery.v2_controls import prepare_controls, validate_controls
from forgery.v2_evidence import cache_v2, guarded_frame, load_v2_cache

ROOT = Path(__file__).resolve().parents[1]


def external(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT/relative)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


def test_candidates_are_bounded_and_keep_explicit_controls():
    choices = list(cli.candidates({"fusion": {"associate_fragments": True}}, ["cnn", "vit", "dino"]))
    assert len(choices) == 38
    assert {cfg['fusion']['fallback_grouping'] for name, _, cfg in choices if 'neural_t' in name} == {'components', 'panel'}
    for name, _, cfg in choices:
        if name.endswith("ungrouped"):
            assert cfg["fusion"]["associate_fragments"] is False
        if "hybrid" in name and not name.endswith("fallback"):
            assert cfg["fusion"]["fallback_policy"] == "disabled"


@pytest.fixture
def calibrated(experiment, tmp_path, monkeypatch):
    root, splits = experiment
    config = {"method": "hybrid_v2", "matching": {"panel_proposals": False, "text_exclusion": False},
              "fusion": {"min_area_pixels": 1}, "neural_views": {"panel_inference": True}}
    path = tmp_path/"config.json"; path.write_text(json.dumps(config))
    class FakeNeural:
        def __init__(self, *args, **kwargs): pass
        def predict(self, image): return []
        def evidence(self, image):
            h, w = image.shape[:2]
            return [], np.zeros((h, w), np.float32), {"regions": [[0, 0, w, h]], "text_boxes": [], "record_verification": []}
    monkeypatch.setattr("forgery.hybrid_v2.V2Predictor", FakeNeural)
    classical = tmp_path/"classical"
    cache_v2(root, splits/"val.csv", config, classical, "classical")
    checkpoints, caches = {}, {}
    arguments = ["--threads", "1", "calibrate", "--data-root", root, "--manifest", splits/"val.csv",
                 "--config", path, "--classical-cache", classical, "--output-dir", tmp_path/"calibration"]
    for name in ("cnn", "vit", "dino"):
        checkpoint = tmp_path/f"{name}.pt"; checkpoint.write_bytes(name.encode())
        cache = tmp_path/name
        cache_v2(root, splits/"val.csv", config, cache, "neural", checkpoint)
        checkpoints[name], caches[name] = checkpoint, cache
        arguments.extend(["--checkpoint", f"{name}={checkpoint}", "--neural-cache", f"{name}={cache}"])
    cli.main(list(map(str, arguments)))
    return root, splits, path, classical, checkpoints, caches, tmp_path/"calibration"


def test_official_calibration_has_complete_provenance_and_neural_layout_seal(calibrated):
    root, splits, path, classical, checkpoints, caches, output = calibrated
    selected, checkpoint = cli.verified_selection(output/"selected.json")
    assert selected["n_candidates"] == 38 and selected["backbone"] is None and checkpoint is None
    assert selected["validation_S"] == .5
    assert set(selected["validation_winners"]) == {"classical", "cnn", "vit", "dino"}
    cfg = json.loads(path.read_text()); cfg["matching"]["proposal_max_side"] = 32
    with pytest.raises(ValueError, match="provenance"):
        load_v2_cache(caches["cnn"], splits/"val.csv", cfg, "neural", checkpoints["cnn"], root)
    index = pd.read_csv(classical/"index.csv")
    (classical/index.context_path.iloc[0]).write_text("{}")
    with pytest.raises(ValueError, match="modified"):
        load_v2_cache(classical, splits/"val.csv", json.loads(path.read_text()), "classical", data_root=root)


def test_sealed_supplemental_evaluates_frozen_variants_without_selection(calibrated, tmp_path):
    from forgery.supplemental import prepare_supplemental
    root, splits, config_path, _, checkpoints, _, output = calibrated
    (root/"supplemental_images").mkdir(exist_ok=True)
    (root/"supplemental_masks").mkdir(exist_ok=True)
    image = np.random.default_rng(281).integers(0, 256, (20, 24, 3), dtype=np.uint8)
    Image.fromarray(image).save(root/"supplemental_images/unique.png")
    mask = np.zeros((1, 20, 24), np.uint8); mask[:, 2:4, 3:6] = 1
    np.save(root/"supplemental_masks/unique.npy", mask)
    protocol = tmp_path/"protocol"
    prepare_supplemental(root, splits, protocol)
    manifest = protocol/"diagnostic.csv"
    cfg = json.loads(config_path.read_text())
    classical, neural = tmp_path/"domain_classical", tmp_path/"domain_neural"
    cache_v2(root, manifest, cfg, classical, "classical", allow_diagnostic=True)
    cache_v2(root, manifest, cfg, neural, "neural", checkpoints["cnn"], allow_diagnostic=True)
    selected_hash = file_hash(output/"selected.json")
    cli.main(list(map(str, ["evaluate", "--data-root", root, "--manifest", manifest,
        "--selected", output/"selected.json", "--classical-cache", classical, "--neural-cache", neural,
        "--variant", "cnn", "--output-dir", tmp_path/"domain_result"])))
    metrics = json.loads((tmp_path/"domain_result/metrics.json").read_text())
    assert metrics["authentic_false_positive_rate"] is None
    assert metrics["selection_allowed"] is False and metrics["variant"] == "cnn"
    assert file_hash(output/"selected.json") == selected_hash
    with pytest.raises(ValueError, match="test rows"):
        guarded_frame(splits/"test.csv", root, True)


def test_controls_require_validation_and_preserve_source_pixels(tmp_path):
    root = tmp_path/"raw"; root.mkdir()
    rows = []
    for i in range(4):
        rgb = np.random.default_rng(i).integers(0, 256, (48, 64, 3), np.uint8)
        path = root/f"{i}.png"; Image.fromarray(rgb).save(path)
        rows.append({"image_id": str(i), "case_id": str(i), "group_id": str(i), "split": "val", "label": 0,
                     "width": 64, "height": 48, "image_path": path.name, "mask_path": "", "mask_sha256": "",
                     "sha256": file_hash(path), "pixel_sha256": _pixel_sha256(rgb)})
    manifest = tmp_path/"val.csv"; pd.DataFrame(rows).to_csv(manifest, index=False)
    out = tmp_path/"controls"
    result = prepare_controls(root, manifest, out, n_figures=1)
    assert validate_controls(result)["n_figures"] == 1
    frame = guarded_frame(result, out, True)
    assert len(frame) == 1 and int(frame.label.iloc[0]) == 0
    assert len(pd.read_csv(out/"sources.csv").source_sha256.unique()) == 4
    manifest.write_text(manifest.read_text().replace(",val,", ",test,"))
    with pytest.raises(ValueError, match="Validation changed"):
        validate_controls(result)


def test_exported_classical_v2_runs_outside_repository(calibrated, tmp_path):
    _, _, _, _, _, _, output = calibrated
    exporter = external("export_v2", "scripts/export_kaggle_v2.py")
    archive = tmp_path/"hybrid_v2.zip"
    exporter.export(output/"selected.json", archive, download_wheel=False)
    package = tmp_path/"portable"
    with zipfile.ZipFile(archive) as zipped:
        assert not any(x.startswith(("data/", "splits/")) for x in zipped.namelist())
        assert "model/best.pt" not in zipped.namelist()
        zipped.extractall(package)
    images = tmp_path/"images"; images.mkdir()
    Image.fromarray(np.zeros((48, 64, 3), np.uint8)).save(images/"001.png")
    sample = tmp_path/"sample.csv"; sample.write_text("case_id,annotation\n001,authentic\n")
    prediction = tmp_path/"submission.csv"
    done = subprocess.run([sys.executable, str(package/"predict_kaggle_v2.py"), "--images", str(images),
                           "--sample-submission", str(sample), "--output", str(prediction), "--device", "cpu"],
                          cwd=tmp_path, env={**os.environ, "HF_HUB_OFFLINE": "1"}, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout+done.stderr
    assert pd.read_csv(prediction, dtype=str).to_dict("records") == [{"case_id": "001", "annotation": "authentic"}]
    meta = json.loads(prediction.with_suffix(".provenance.json").read_text())
    assert meta["id_order"] == "sample_submission" and meta["n_images"] == 1


def test_parity_tool_preserves_ids_and_detects_changed_instances(calibrated, tmp_path):
    root, splits, _, _, _, _, output = calibrated
    tool = external("parity_tool", "scripts/kaggle_parity.py")
    subset = tmp_path/"parity"
    tool.prepare_subset(root, splits/"val.csv", output/"classical/predictions.csv", subset, samples=4)
    result = tool.compare(subset, subset/"expected.csv", tmp_path/"exact.json")
    assert result["all_exact"] and result["mean_union_IoU"] == 1
    actual = pd.read_csv(subset/"expected.csv", dtype=str)
    actual.loc[0, "annotation"] = "[1, 1]"
    actual.to_csv(tmp_path/"actual.csv", index=False)
    result = tool.compare(subset, tmp_path/"actual.csv", tmp_path/"different.json")
    assert not result["all_exact"] and result["detection_disagreements"] == 1


def test_new_notebooks_are_valid_and_compile():
    nbformat = pytest.importorskip("nbformat")
    for name in ("kaggle_parity.ipynb", "kaggle_submission_v2.ipynb", "kaggle_v2_profile.ipynb"):
        notebook = nbformat.read(ROOT/"notebooks"/name, as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                compile(cell.source, name, "exec")


def test_final_holdout_is_shared_and_cannot_be_consumed_twice(calibrated, tmp_path):
    root, splits, _, _, _, _, output = calibrated
    bundle = tmp_path/"frozen.json"
    cli.main(list(map(str, ["freeze", "--selected", output/"selected.json", "--split-dir", splits, "--output", bundle])))
    cli.main(list(map(str, ["final-test", "--bundle", bundle, "--data-root", root,
                           "--output-dir", tmp_path/"final", "--device", "cpu"])))
    ledger = json.loads((splits/".holdout-used.json").read_text())
    assert ledger["status"] == "complete"
    assert (tmp_path/"final/predicoes_teste.csv").exists()
    with pytest.raises(FileExistsError, match="already started"):
        cli.main(list(map(str, ["final-test", "--bundle", bundle, "--data-root", root,
                               "--output-dir", tmp_path/"another", "--device", "cpu"])))


def test_interrupted_cache_and_calibration_resume_without_repeating_work(calibrated, monkeypatch):
    root, splits, config_path, classical, checkpoints, caches, output = calibrated
    config = json.loads(config_path.read_text())
    metadata = json.loads((classical/"metadata.json").read_text())
    metadata["complete"] = False
    (classical/"metadata.json").write_text(json.dumps(metadata))
    def must_not_repeat(*args, **kwargs):
        raise AssertionError("Completed evidence/calibration was repeated")
    monkeypatch.setattr("forgery.matching_v2.detect_matches_v2", must_not_repeat)
    cache_v2(root, splits/"val.csv", config, classical, "classical")
    assert json.loads((classical/"metadata.json").read_text())["complete"] is True
    # Complete stream, interrupted before the final selection seal was emitted.
    (output/"selected.json").unlink()
    monkeypatch.setattr(cli, "_score_image", must_not_repeat)
    arguments = ["calibrate", "--data-root", root, "--manifest", splits/"val.csv", "--config", config_path,
                 "--classical-cache", classical, "--output-dir", output]
    for name in checkpoints:
        arguments.extend(["--checkpoint", f"{name}={checkpoints[name]}", "--neural-cache", f"{name}={caches[name]}"])
    cli.main(list(map(str, arguments)))
    assert cli.verified_selection(output/"selected.json")[0]["validation_S"] == .5


@pytest.mark.neural
def test_real_dino_forward_restores_each_native_panel(tmp_path):
    torch = pytest.importorskip("torch")
    from forgery.neural import build_model
    from forgery.hybrid_v2 import V2Predictor
    torch.set_num_threads(1)
    model_config = {"model": {"family": "dino", "backbone": "vit_small_patch16_dinov3.lvd1689m",
                              "pretrained": False, "input_size": 64, "decoder_channels": 16},
                    "training": {"amp": False}}
    checkpoint = tmp_path/"tiny_dino.pt"
    model = build_model(model_config, pretrained=False)
    torch.save({"config": model_config, "model_state": model.state_dict()}, checkpoint)
    image = np.full((144, 144, 3), 255, np.uint8)
    rng = np.random.default_rng(8)
    for x in (0, 80):
        for y in (0, 80):
            image[y:y+64, x:x+64] = rng.integers(10, 220, (64, 64, 3), dtype=np.uint8)
    predictor = V2Predictor({"mode": "neural", "matching": {"text_exclusion": False},
                             "neural_views": {"max_panels": 4}}, checkpoint, "cpu")
    records, probability, context = predictor.evidence(image)
    assert records == [] and probability.shape == image.shape[:2] and probability.dtype == np.float32
    assert np.isfinite(probability).all() and 0 <= probability.min() <= probability.max() <= 1
    assert context["neural_views"]["n_views"] == 4
    assert context["neural_views"]["global_max_fusion"] is False


def test_db_text_weights_are_portable_with_the_exported_model(calibrated, tmp_path, monkeypatch):
    from forgery import text_regions
    from forgery.cli import read_config
    from forgery.v2_evidence import text_assets
    if not Path(text_regions.DEFAULT_MODEL_PATH).is_file():
        pytest.skip("Optional generic text weights not cached; no download in tests")
    _, _, _, _, _, _, output = calibrated
    chosen, _ = cli.verified_selection(output/"selected.json")
    chosen = copy.deepcopy(chosen)
    cfg = read_config(ROOT/"configs/pipeline_v2_db.yaml")
    cfg["mode"] = "classical"
    chosen["config"], chosen["text_model"] = cfg, text_assets(cfg)
    # Isolate packaging from model selection (already tested with the official evaluator).
    monkeypatch.setattr(cli, "verified_selection", lambda *a, **k: (chosen, None))
    exporter = external("export_db_v2", "scripts/export_kaggle_v2.py")
    archive, package = tmp_path/"db.zip", tmp_path/"portable_db"
    exporter.export(output/"selected.json", archive, download_wheel=False)
    with zipfile.ZipFile(archive) as zipped:
        assert "model/text_detector.onnx" in zipped.namelist()
        assert "vendor/text_detection_db/LICENSE" in zipped.namelist()
        zipped.extractall(package)
    images = tmp_path/"db_images"; images.mkdir()
    Image.fromarray(np.full((48, 64, 3), 255, np.uint8)).save(images/"001.png")
    sample = tmp_path/"sample_db.csv"; sample.write_text("case_id,annotation\n001,authentic\n")
    prediction = tmp_path/"db_submission.csv"
    result = subprocess.run([sys.executable, str(package/"predict_kaggle_v2.py"), "--images", str(images),
         "--sample-submission", str(sample), "--output", str(prediction), "--device", "cpu", "--threads", "1"],
         cwd=tmp_path, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout+result.stderr
    assert pd.read_csv(prediction, dtype=str).annotation.tolist() == ["authentic"]
