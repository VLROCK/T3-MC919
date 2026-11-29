"""Integration/provenance tests of hybrid experiments using tiny synthetic GT."""
from pathlib import Path
import copy
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml

from test_cli import experiment, _cache
from forgery import cli, pipeline_cli
from forgery.data import load_manifest
from forgery.evidence import cache_evidence, load_cache, read_evidence, save_evidence
from forgery.holdout import claim_holdout
from forgery.matching import MatchRecord


def command(*args):
    pipeline_cli.main(["--threads", "1", *map(str, args)])


@pytest.fixture
def cached_experiment(experiment, tmp_path):
    root, splits = experiment
    manifest = splits / "val.csv"
    config = {"matching": {"panel_proposals": False}, "mode": "hybrid",
              "fusion": {"min_area_pixels": 1, "fallback_grouping": "all"},
              "calibration": {"thresholds": [.6], "min_area_fractions": [0.], "fallback_thresholds": [.8]}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    classical = tmp_path / "classical"
    cache_evidence(root, manifest, config, classical, "classical")
    trained = _cache(tmp_path, root, manifest)
    index = pd.read_csv(trained / "index.csv")
    index["sha256"] = [cli.file_hash(trained / p) for p in index.probability_path]
    index.to_csv(trained / "index.csv", index=False)
    metadata = json.loads((trained / "metadata.json").read_text())
    metadata["index_sha256"] = cli.file_hash(trained / "index.csv")
    cli.write_json(trained / "metadata.json", metadata)
    checkpoint = tmp_path / "best.pt"
    neural = tmp_path / "neural"
    cache_evidence(root, manifest, config, neural, "neural", checkpoint=checkpoint, from_neural_cache=trained)
    return root, splits, path, classical, neural, checkpoint


def test_evidence_roundtrip_preserves_correspondence_geometry_and_precision(tmp_path):
    a = np.zeros((17, 23), bool); a[2:6, 3:7] = True
    b = np.zeros_like(a); b[10:14, 14:18] = True
    matrix = np.array([[1, 0, 11], [0, 1, 8]], float)
    source = np.array([[3, 2], [5, 2], [3, 5]], np.float32)
    record = MatchRecord(a, b, matrix, 3, 1., .9, .01, source, source+[11, 8], (0, 1), "rootsift")
    probability = np.random.default_rng(1).random(a.shape, dtype=np.float32)
    path = tmp_path / "evidence.npz"
    save_evidence(path, [record], probability, a.shape)
    restored, p = read_evidence(path, a.shape)
    assert np.array_equal(restored[0].source_mask, a)
    assert np.array_equal(restored[0].target_mask, b)
    assert np.array_equal(restored[0].target_points, record.target_points)
    assert np.array_equal(p, probability) and p.dtype == np.float32
    with pytest.raises(ValueError):
        read_evidence(path, (23, 17))


def test_streamed_calibration_ablation_matches_official_scores(cached_experiment, tmp_path):
    root, splits, config, classical, neural, checkpoint = cached_experiment
    output = tmp_path / "calibrated"
    command("calibrate", "--data-root", root, "--manifest", splits/"val.csv", "--config", config,
            "--classical-cache", classical, "--neural-cache", neural, "--checkpoint", checkpoint, "--output-dir", output)
    search = pd.read_csv(output/"search.csv")
    assert len(search) == 4 and search.S.max() == 1.
    chosen = pipeline_cli.verified_calibration(output/"calibrated.json", checkpoint)
    assert chosen["selected_ablation"] == "neural" and chosen["validation_S"] == 1.
    for mode in pipeline_cli.MODES:
        assert (output/mode/"per_image_scores.csv").is_file()
    modified = copy.deepcopy(chosen); modified["config"]["fusion"]["threshold"] = .1
    cli.write_json(output/"calibrated.json", modified)
    with pytest.raises(ValueError, match="provenance"):
        pipeline_cli.verified_calibration(output/"calibrated.json", checkpoint)


def test_cache_rejects_changed_npz_and_test_manifest(cached_experiment):
    root, splits, config_path, classical, neural, checkpoint = cached_experiment
    config = cli.read_config(config_path)
    with pytest.raises(ValueError, match="test"):
        load_cache(classical, splits/"test.csv", "classical", config)
    index = pd.read_csv(classical/"index.csv")
    with (classical/index.iloc[0].evidence_path).open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        load_cache(classical, splits/"val.csv", "classical", config)


def test_import_rejects_corrupted_producer_probabilities(experiment, tmp_path):
    root, splits = experiment
    trained = _cache(tmp_path, root, splits/"val.csv")
    checkpoint = tmp_path/"best.pt"
    with pytest.raises(ValueError, match="producer hashes"):
        cache_evidence(root, splits/"val.csv", {}, tmp_path/"imported", "neural", checkpoint, from_neural_cache=trained)


def test_search_is_bounded_and_default_has_48_candidates():
    assert len(pipeline_cli.calibration_candidates({})) == 48
    with pytest.raises(ValueError, match="128"):
        pipeline_cli.calibration_candidates({"calibration":{"thresholds":[.5]*100}})


def test_shared_holdout_marker_blocks_other_bundle_and_keeps_running_on_failure(tmp_path):
    test = tmp_path/"test.csv"; test.write_text("split\ntest\n")
    bundle = tmp_path/"bundle.json"; bundle.write_text("{}")
    marker = claim_holdout(test, bundle)
    assert json.loads(marker.read_text())["status"] == "running"
    other = tmp_path/"other.json"; other.write_text("{}")
    with pytest.raises(FileExistsError, match="already started"):
        claim_holdout(test, other)


def test_legacy_holdout_ledger_is_respected(tmp_path):
    test = tmp_path/"test.csv"; test.write_text("split\ntest\n")
    old = tmp_path/"old.json"; cli.write_json(old, {"test_csv": str(test)})
    cli.write_json(tmp_path/"old.json.test-used.json", {"status":"complete"})
    new = tmp_path/"new.json"; new.write_text("{}")
    with pytest.raises(FileExistsError, match="legacy"):
        claim_holdout(test, new)


def test_frozen_classical_final_export_and_label_free_inference(cached_experiment, tmp_path):
    root, splits, config, classical, neural, checkpoint = cached_experiment
    selected = tmp_path / "selection"
    command("calibrate", "--data-root", root, "--manifest", splits/"val.csv", "--config", config,
            "--classical-cache", classical, "--neural-cache", neural, "--checkpoint", checkpoint,
            "--select-mode", "classical", "--output-dir", selected)
    bundle = tmp_path / "frozen.json"
    command("freeze", "--calibrated", selected/"calibrated.json", "--checkpoint", checkpoint,
            "--split-dir", splits, "--output", bundle)
    final = tmp_path / "final"
    command("final-test", "--data-root", root, "--bundle", bundle, "--output-dir", final, "--device", "cpu")
    exported = pd.read_csv(final/"predicoes_teste.csv", dtype=str)
    assert exported.columns.tolist() == ["case_id", "annotation"]
    assert exported.case_id.is_unique
    assert (final/"id_mapping.csv").is_file()
    assert json.loads((splits/".holdout-used.json").read_text())["status"] == "complete"
    # Even the old baseline CLI cannot reopen a holdout consumed by the hybrid.
    baseline_bundle = tmp_path / "baseline.json"
    cli.main(["freeze", "--split-dir", str(splits), "--methods", "authentic", "--output", str(baseline_bundle)])
    with pytest.raises(FileExistsError, match="already started"):
        cli.main(["final-test", "--data-root", str(root), "--bundle", str(baseline_bundle), "--output-dir", str(tmp_path/"again")])
    images = tmp_path/"unlabelled"; images.mkdir()
    train = load_manifest(splits/"train.csv")
    for i, row in enumerate(train.iloc[:2].itertuples(index=False)):
        shutil.copyfile(root/row.image_path, images/f"{100+i}.png")
    submission = tmp_path/"submission.csv"
    command("predict-images", "--images", images, "--bundle", bundle, "--output", submission, "--device", "cpu")
    inferred = pd.read_csv(submission, dtype=str)
    assert inferred.case_id.tolist() == ["100", "101"]
    assert json.loads(submission.with_suffix(".provenance.json").read_text())["evaluation_performed"] is False


def test_two_column_local_image_ids_are_evaluated_without_case_collision(experiment, tmp_path):
    root, splits = experiment
    frame = load_manifest(splits/"val.csv")
    predictions = pd.DataFrame({"case_id": frame.image_id, "annotation": "authentic"})
    path = tmp_path/"local.csv"; predictions.to_csv(path,index=False)
    cli.main(["evaluate", "--data-root", str(root), "--manifest", str(splits/"val.csv"),
              "--predictions", str(path), "--output-dir", str(tmp_path/"evaluation")])
    assert json.loads((tmp_path/"evaluation/metrics.json").read_text())["S"] == .5
