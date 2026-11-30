"""Read-only checks before any V2 job is submitted."""
import os
from pathlib import Path

from forgery.cli import assert_partition, read_config
from forgery.data import load_manifest, audit_splits
from forgery.hybrid_v2 import fusion_configuration_v2
from forgery.matching_v2 import configuration


def check():
    import pandas as pd
    root = Path(os.environ.get("PROJECT_ROOT", ".")).resolve()
    data = Path(os.environ.get("DATA_ROOT", root/"data/raw"))
    split = Path(os.environ.get("SPLIT_DIR", root/"splits"))
    for name in ("train_images", "train_masks", "supplemental_images", "supplemental_masks"):
        if not (data/name).is_dir():
            raise FileNotFoundError(f"Missing {name}. Extract supplied supplementals before submitting; set DATA_ROOT correctly.")
    frames = []
    for name in ("train", "val", "test"):
        frame = load_manifest(split/f"{name}.csv")
        assert_partition(frame, split/f"{name}.csv", name)
        frames.append(frame)
    inventory = pd.concat(frames, ignore_index=True)
    audit_splits(inventory)
    pd.testing.assert_frame_equal(inventory.sort_values("image_id").reset_index(drop=True),
        load_manifest(split/"manifest.csv").sort_values("image_id").reset_index(drop=True), check_dtype=False)
    config = read_config(Path(os.environ.get("V2_CONFIG", root/"configs/pipeline_v2_db.yaml")))
    configuration(config); fusion_configuration_v2(config)
    from forgery.v2_evidence import text_assets
    text_assets(config)  # verify required generic text weights before scheduling.
    output = Path(os.environ.get("V2_OUT", root/"outputs/pipeline_v2"))
    if (output/"calibration/selected.json").exists():
        raise FileExistsError("V2 already selected; preserve the run and use a new V2_OUT.")
    from forgery.neural import load_checkpoint
    defaults = {"cnn": "outputs/cnn/best.pt", "vit": "outputs/vit/best.pt", "dino": "outputs/pipeline_v1/dino/best.pt"}
    for name, path in defaults.items():
        path = Path(os.environ.get(f"{name.upper()}_CHECKPOINT", root/path))
        saved = load_checkpoint(path)
        model = saved["config"]["model"]
        if model.get("family", saved["config"].get("method")) != name:
            raise ValueError(f"Wrong backbone at {name}: {path}")
        del saved
    print("V2 preflight passed: three existing checkpoints, unchanged split inventory, supplied supplementals. No test images/masks opened.")


if __name__ == "__main__":
    check()
