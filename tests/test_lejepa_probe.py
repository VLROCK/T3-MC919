"""The SSL proxy measures representation agreement, never detector accuracy."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from test_cli import experiment

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lejepa_probe", ROOT/"scripts/probe_lejepa.py")
probe = importlib.util.module_from_spec(spec); spec.loader.exec_module(probe)


def test_retrieval_identity_and_collapsed_ties_are_distinguished():
    identity = np.eye(4, dtype=np.float32)
    result, details = probe.retrieval_metrics(identity, identity)
    assert result["top1_bidirectional_mean"] == result["unique_top1_forward"] == 1
    assert all(x["margin_forward"] == 1 for x in details)
    collapsed = np.ones((4, 8), np.float32)
    result, _ = probe.retrieval_metrics(collapsed, collapsed)
    assert result["unique_top1_forward"] == 0
    assert result["positive_max_tie_rate_forward"] == 1


def test_zero_or_misaligned_descriptors_cannot_define_a_valid_probe():
    with pytest.raises(ValueError, match="Zero descriptors"):
        probe.retrieval_metrics(np.zeros((3, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError, match="matching finite"):
        probe.retrieval_metrics(np.ones((3, 2)), np.ones((2, 2)))


def test_proxy_only_selects_original_authentic_validation(experiment, tmp_path):
    import shutil
    import pandas as pd
    _, splits = experiment
    # The six-case integration fixture has only one validation case. Build a
    # separate canonical fixture with two groups, leaving the shared one intact.
    copied = tmp_path/"splits"
    shutil.copytree(splits, copied)
    splits = copied
    inventory = pd.read_csv(splits/"manifest.csv", dtype=str, keep_default_na=False)
    donor = inventory[inventory.split == "train"].group_id.iloc[0]
    inventory.loc[inventory.group_id == donor, "split"] = "val"
    inventory.to_csv(splits/"manifest.csv", index=False)
    for name in ("train", "val", "test"):
        inventory[inventory.split == name].to_csv(splits/f"{name}.csv", index=False)
    rows = probe.validation_sources(splits/"val.csv", splits, max_cases=2)
    assert rows.label.astype(int).eq(0).all() and set(rows.split) == {"val"}
    for name in ("train", "test"):
        with pytest.raises(ValueError, match="canonical val.csv"):
            probe.validation_sources(splits/f"{name}.csv", splits, max_cases=2)


def test_paired_views_have_fixed_geometry_and_reproducible_augmentations():
    image = np.random.default_rng(5).integers(0, 256, (96, 128, 3), dtype=np.uint8)
    first = probe.paired_views(image, 128, 42)
    second = probe.paired_views(image, 128, 42)
    assert all(a.shape == (128, 128, 3) and a.dtype == np.uint8 for a in first)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
