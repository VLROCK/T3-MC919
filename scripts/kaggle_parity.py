"""Prepare a fixed validation subset, run the exact exported package, compare RLEs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from forgery.cli import file_hash, write_json


def prepare_subset(data_root, val_csv, reference, output, samples=32):
    from forgery.cli import assert_partition
    from forgery.data import load_manifest, resolve_path
    from PIL import Image
    import pandas as pd
    frame = load_manifest(val_csv)
    assert_partition(frame, val_csv, "val")
    reference = Path(reference)
    saved = pd.read_csv(reference, dtype=str, keep_default_na=False)
    if saved.image_id.duplicated().any() or set(saved.image_id) != set(frame.image_id):
        raise ValueError("Reference predictions must cover exactly the frozen validation.")
    output = Path(output)
    if output.exists():
        raise FileExistsError("Preserve an existing parity subset.")
    # Fixed balanced label strata, selected by stable hash; this is never a tuning set.
    frame = frame.copy()
    frame["order"] = frame.image_id.map(lambda x: hashlib.sha256(("parity42:"+str(x)).encode()).hexdigest())
    selected = []
    quota = max(1, int(samples)//2)
    for label in (0, 1):
        selected.extend(frame[frame.label.astype(int) == label].sort_values("order").head(quota).to_dict("records"))
    if not selected:
        raise ValueError("No validation examples selected.")
    expected = dict(zip(saved.image_id, saved.annotation))
    images = output / "images"
    images.mkdir(parents=True)
    inventory, predictions = [], []
    for i, row in enumerate(selected):
        source = resolve_path(data_root, row["image_path"])
        if file_hash(source) != row["sha256"]:
            raise ValueError("Validation image changed.")
        case_id = f"parity_{i:04d}"
        target = images / (case_id + source.suffix.lower())
        shutil.copyfile(source, target)
        with Image.open(source) as im:
            width, height = im.size
        inventory.append({"case_id": case_id, "image_id": row["image_id"], "width": width,
                          "height": height, "filename": target.name, "sha256": file_hash(target)})
        predictions.append({"case_id": case_id, "annotation": expected[str(row["image_id"])]})
    pd.DataFrame(predictions).to_csv(output / "expected.csv", index=False)
    pd.DataFrame({"case_id": [x["case_id"] for x in predictions], "annotation": "authentic"}).to_csv(output / "sample_submission.csv", index=False)
    shutil.copyfile(__file__, output / "compare_parity.py")
    write_json(output / "parity.json", {"kind": "fixed_validation_parity", "selection_allowed": False,
               "manifest_sha256": file_hash(val_csv), "reference_sha256": file_hash(reference),
               "expected_sha256": file_hash(output / "expected.csv"), "images": inventory,
               "comparator_sha256": file_hash(output / "compare_parity.py"),
               "note": "Expected annotations are saved model predictions, not ground truth. No test images/masks included."})
    archive = output.with_suffix(".zip")
    if archive.exists():
        raise FileExistsError(archive)
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as zipped:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                zipped.write(path, path.relative_to(output))
    print(f"Prepared {len(inventory)} fixed validation images: {archive}")


def verify_input(directory):
    directory = Path(directory).resolve()
    meta = json.loads((directory / "parity.json").read_text())
    if meta.get("kind") != "fixed_validation_parity" or file_hash(directory / "expected.csv") != meta.get("expected_sha256"):
        raise ValueError("Parity reference changed.")
    for image in meta["images"]:
        path = (directory / "images" / image["filename"]).resolve()
        if not path.is_relative_to(directory) or file_hash(path) != image["sha256"]:
            raise ValueError("Parity image changed.")
    return meta


def compare(directory, actual, report):
    from forgery.metrics import validate_annotation
    import numpy as np
    meta = verify_input(directory)
    def read(path):
        with Path(path).open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != len({x["case_id"] for x in rows}):
            raise ValueError("Duplicate parity IDs.")
        return {r["case_id"]: r["annotation"] for r in rows}
    expected, observed = read(Path(directory) / "expected.csv"), read(actual)
    if set(expected) != set(observed):
        raise ValueError("Parity ID mismatch; compare complete outputs only.")
    rows = []
    for image in meta["images"]:
        case_id = image["case_id"]
        shape = int(image["height"]), int(image["width"])
        first, second = (validate_annotation(ann, shape) for ann in (expected[case_id], observed[case_id]))
        a = np.logical_or.reduce(first) if first else np.zeros(shape, bool)
        b = np.logical_or.reduce(second) if second else np.zeros(shape, bool)
        union = int((a | b).sum())
        rows.append({"case_id": case_id, "reference_instances": len(first), "actual_instances": len(second),
                     "same_instances": sorted(expected[case_id].split(";")) == sorted(observed[case_id].split(";")),
                     "same_detection": bool(first) == bool(second),
                     "union_IoU": float((a & b).sum()/union) if union else 1.})
    value = {"kind": "deployment_parity_not_accuracy", "n_images": len(rows),
             "exact_instances": sum(x["same_instances"] for x in rows),
             "detection_disagreements": sum(not x["same_detection"] for x in rows),
             "mean_union_IoU": float(np.mean([x["union_IoU"] for x in rows])),
             "all_exact": all(x["same_instances"] for x in rows), "images": rows,
             "note": "Compare pipeline outputs only; no scientific accuracy or ground-truth score is measured."}
    write_json(report, value)
    print(json.dumps({k:v for k,v in value.items() if k != "images"}, indent=2))
    return value


def run_package(package, directory, output, device="cuda"):
    verify_input(directory)
    with tempfile.TemporaryDirectory(prefix="t3-parity-") as temp:
        base = Path(package)
        if base.is_file():
            base = Path(temp)
            with zipfile.ZipFile(package) as zipped:
                for member in zipped.infolist():
                    if not (base / member.filename).resolve().is_relative_to(base.resolve()):
                        raise ValueError("Unsafe model archive.")
                zipped.extractall(base)
        runner = base / "predict_kaggle.py"
        if not runner.is_file():
            raise FileNotFoundError("Use the exact V1 Kaggle package, including predict_kaggle.py.")
        subprocess.run([sys.executable, str(runner.resolve()), "--package", str(base.resolve()),
                        "--images", str((Path(directory)/"images").resolve()),
                        "--sample-submission", str((Path(directory)/"sample_submission.csv").resolve()),
                        "--output", str(Path(output).resolve()), "--device", device, "--threads", "4"], check=True)
    return compare(directory, output, Path(output).with_suffix(".parity.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--data-root", type=Path, required=True)
    a.add_argument("--val-csv", type=Path, default=Path("splits/val.csv"))
    a.add_argument("--reference", type=Path, default=Path("outputs/pipeline_v1/calibration/hybrid_no_graph/predictions.csv"))
    a.add_argument("--output", type=Path, default=Path("outputs/parity_v1"))
    a.add_argument("--samples", type=int, default=32)
    a = sub.add_parser("run")
    a.add_argument("--package", type=Path, required=True)
    a.add_argument("--input", type=Path, default=Path("outputs/parity_v1"))
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--device", default="cuda")
    a = sub.add_parser("compare")
    a.add_argument("--input", type=Path, required=True)
    a.add_argument("--actual", type=Path, required=True)
    a.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    if args.command == "prepare":
        prepare_subset(args.data_root, args.val_csv, args.reference, args.output, args.samples)
    elif args.command == "run":
        run_package(args.package, args.input, args.output, args.device)
    else:
        compare(args.input, args.actual, args.report)


if __name__ == "__main__":
    main()
