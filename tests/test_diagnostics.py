"""Official scoring, paired groups, holdout guards and diagnostic exports."""
import json

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from forgery import diagnostics
from forgery.data import _sha256, _pixel_sha256
from forgery.metrics import encode_masks


def _fixture(tmp_path):
    root = tmp_path / "data"; root.mkdir()
    rows, truths = [], {}
    for i, (case, label, n) in enumerate((("a", 0, 0), ("a", 1, 1), ("b", 1, 2), ("c", 0, 0))):
        rgb = np.full((20, 30, 3), 10 + i, dtype=np.uint8)
        image = root / f"image{i}.png"; Image.fromarray(rgb).save(image)
        masks = np.zeros((n, 20, 30), dtype=np.uint8)
        for index in range(n):
            masks[index, 1+index*5:3+index*5, 1:4] = 1
            masks[index, 14+index*3:16+index*3, 20:23] = 1
        mask = root / f"mask{i}.npy"
        if n:
            np.save(mask, masks)
        image_id = f"id:{i}"
        truths[image_id] = encode_masks(masks, rgb.shape[:2])
        rows.append({"image_id": image_id, "case_id": case, "group_id": f"g:{case}", "image_path": image.name,
                     "mask_path": mask.name if n else "", "sha256": _sha256(image),
                     "pixel_sha256": _pixel_sha256(rgb), "mask_sha256": _sha256(mask) if n else "",
                     "width": 30, "height": 20, "label": label, "split": "val"})
    frame = pd.DataFrame(rows); manifest = tmp_path / "val.csv"; frame.to_csv(manifest, index=False)
    predicted = {"a": {x: "authentic" for x in truths}, "b": {x: "authentic" for x in truths}}
    predicted["a"]["id:1"] = truths["id:1"]
    predicted["b"]["id:0"] = truths["id:1"]  # deliberate false positive
    predicted["b"]["id:2"] = truths["id:2"]
    files = {}
    for name, values in predicted.items():
        directory = tmp_path / name; directory.mkdir()
        path = directory / "predictions.csv"
        pd.DataFrame({"image_id": list(values), "annotation": list(values.values())}).to_csv(path, index=False)
        files[name] = path
    return root, manifest, frame, files


def test_group_bootstrap_keeps_image_weighting_and_is_reproducible():
    result = diagnostics.paired_group_bootstrap([1, 1, 0], [0, 0, 0], ["a", "a", "b"], draws=200, seed=42)
    assert result["difference"] == pytest.approx(2/3)
    assert result["ci95_descriptive"] == [0.0, 1.0]
    assert result == diagnostics.paired_group_bootstrap([1, 1, 0], [0, 0, 0], ["a", "a", "b"], draws=200, seed=42)
    assert diagnostics.paired_group_bootstrap([.5], [.25], ["a"], draws=2)["ci95_descriptive"] == [.25, .25]


def test_diagnostics_official_scores_complementarity_strata_and_gallery(tmp_path):
    root, manifest, _, files = _fixture(tmp_path)
    output = tmp_path / "analysis"
    result = diagnostics.run_diagnostics(root, manifest, files, output, bootstrap_draws=100, max_examples=4)
    assert result["metrics"]["a"]["S"] == .75
    assert result["metrics"]["a"]["case_macro_S"] == pytest.approx(2/3)
    assert result["metrics"]["b"]["S"] == .5
    assert result["class_counts"] == {"authentic": 2, "forged": 2}
    pair = result["paired_comparisons"][0]
    assert pair["forged"] == {"n": 2, "both_detect": 0, "only_a_detects": 1, "only_b_detects": 1, "neither_detects": 0}
    assert pair["authentic"]["only_b_detects"] == 1
    assert pair["oF1_same_detected_forged"] == {"n": 0, "scores": {"a": None, "b": None}}
    assert pair["bootstrap"]["difference"] == .25
    strata = pd.read_csv(output / "ground_truth_strata.csv")
    assert strata.loc[strata.image_id == "id:2", "n_instances"].iloc[0] == 2
    assert strata.loc[strata.image_id == "id:2", "gt_components"].iloc[0] == 4
    cohorts = pd.read_csv(output / "strata.csv")
    assert cohorts.loc[cohorts.n_authentic == 0, "authentic_false_positive_rate"].isna().all()
    assert len(result["examples"]) == 4
    assert len(list((output / "examples").glob("*.png"))) == 4
    assert not result["inference_metadata"]["a"]["available"]
    assert json.loads((output / "summary.json").read_text(encoding="utf-8"))["partition"] == "val"


def test_diagnostics_rejects_test_before_opening_ground_truth(tmp_path, monkeypatch):
    root, _, frame, files = _fixture(tmp_path)
    renamed = tmp_path / "innocent.csv"
    frame.assign(split="test").to_csv(renamed, index=False)
    monkeypatch.setattr(diagnostics, "verify_manifest_files", lambda *a: pytest.fail("Read before holdout guard"))
    with pytest.raises(ValueError, match="test is reserved"):
        diagnostics.run_diagnostics(root, renamed, files, tmp_path / "analysis", max_examples=0)
    assert not (tmp_path / "analysis").exists()


def test_diagnostics_requires_exact_prediction_ids_and_explicit_domain_provenance(tmp_path):
    root, manifest, frame, files = _fixture(tmp_path)
    submission = pd.read_csv(files["a"])
    submission.iloc[:-1].to_csv(files["a"], index=False)
    with pytest.raises(ValueError, match="exactly match"):
        diagnostics.run_diagnostics(root, manifest, files, tmp_path / "analysis", max_examples=0)
    frame.assign(split="diagnostic", source="supplemental").to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="test is reserved"):
        diagnostics.run_diagnostics(root, manifest, files, tmp_path / "analysis", max_examples=0)
    with pytest.raises(ValueError, match="preparation provenance"):
        diagnostics.run_diagnostics(root, manifest, files, tmp_path / "analysis", max_examples=0, allow_diagnostic=True)


def test_verified_modality_annotations_remain_analysis_only_and_missing_tags_are_explicit(tmp_path):
    root, manifest, _, files = _fixture(tmp_path)
    tags = tmp_path / "tags.csv"
    pd.DataFrame({"image_id": ["id:1"], "modality": ["microscopy"], "layout": ["single_panel"]}).to_csv(tags, index=False)
    output = tmp_path / "analysis"
    diagnostics.run_diagnostics(root, manifest, files, output, bootstrap_draws=10, max_examples=0, strata_csv=tags)
    strata = pd.read_csv(output / "strata.csv")
    assert set(strata.loc[strata.stratum == "modality", "value"]) == {"microscopy", "unlabelled"}
    assert (output / "index.html").is_file()
    assert (output / "modality_annotations_template.csv").is_file()
    pd.DataFrame({"image_id": ["outside"], "modality": ["microscopy"]}).to_csv(tags, index=False)
    with pytest.raises(ValueError, match="no outside IDs"):
        diagnostics.run_diagnostics(root, manifest, files, tmp_path / "invalid", bootstrap_draws=10, max_examples=0, strata_csv=tags)
