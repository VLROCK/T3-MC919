"""Cheap structural checks before downloading models or submitting any jobs."""
from pathlib import Path
import argparse

from forgery.cli import read_config, assert_partition
from forgery.data import load_manifest, audit_splits
from forgery.hybrid import fusion_configuration
from forgery.matching import configuration
import pandas as pd


def check(data_root, split_dir, dino_config, hybrid_config, output_dir, resume=None):
    data_root, split_dir, output_dir = map(Path, (data_root, split_dir, output_dir))
    for name in ("train_images", "train_masks"):
        if not (data_root / name).is_dir():
            raise FileNotFoundError(f"Dataset missing {name}: {data_root}. Set DATA_ROOT to the existing extracted dataset.")
    frames = []
    for split in ("train", "val", "test"):
        frame = load_manifest(split_dir / f"{split}.csv")
        assert_partition(frame, split_dir / f"{split}.csv", split)
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    audit_splits(combined)
    pd.testing.assert_frame_equal(combined.sort_values("image_id").reset_index(drop=True),
                                  load_manifest(split_dir/"manifest.csv").sort_values("image_id").reset_index(drop=True), check_dtype=False)
    dino, hybrid = read_config(dino_config), read_config(hybrid_config)
    if dino.get("model", {}).get("family") != "dino" or not dino["model"].get("pretrained", True):
        raise ValueError("Production pipeline needs an explicit generic pretrained DINO config; no random-weight training is submitted.")
    cfg = configuration(hybrid)
    fusion_configuration(hybrid)
    if cfg["backend"] == "lightglue" and cfg["lightglue_device"] != "cpu":
        raise ValueError("This CPU extraction chain requires matching.lightglue_device: cpu for consistent cached/frozen inference.")
    if (output_dir / "calibration/calibrated.json").exists():
        raise FileExistsError("Experiment already calibrated. Preserve it and choose a new PIPELINE_OUT.")
    if (output_dir/"dino/last.pt").exists() and resume is None:
        raise FileExistsError("Existing training checkpoint: explicitly set RESUME_CHECKPOINT or choose another experiment directory.")
    if resume and (not Path(resume).is_file() or Path(resume).resolve().parent != (output_dir/"dino").resolve()):
        raise ValueError("Resume checkpoint must exist in this experiment's dino/ directory.")
    print("Preflight passed: split structure/configurations valid; test image/mask contents not read.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--split-dir", type=Path, required=True)
    p.add_argument("--dino-config", type=Path, required=True)
    p.add_argument("--hybrid-config", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    a = p.parse_args()
    check(a.data_root, a.split_dir, a.dino_config, a.hybrid_config, a.output_dir, a.resume)


if __name__ == "__main__":
    main()
