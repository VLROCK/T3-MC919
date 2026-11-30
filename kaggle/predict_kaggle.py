"""Portable, offline inference. Never trains or opens any ground-truth masks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_package(root):
    root = Path(root).resolve()
    bundle = json.loads((root / "bundle.json").read_text())
    if bundle.get("kind") != "kaggle_hybrid_inference" or bundle.get("schema_version") != 1:
        raise ValueError("Unsupported portable package.")
    for name, expected in bundle["sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha256(path) != expected:
            raise ValueError(f"Missing or changed artifact: {name}")
    checkpoint = (root / bundle["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(root):
        raise ValueError("Checkpoint must remain inside the package.")
    if sha256(checkpoint) != bundle["selection"]["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the validation-selected model.")
    if importlib.metadata.version("timm") != bundle["timm_version"]:
        raise ValueError(f"Install the bundled timm=={bundle['timm_version']} wheel before inference.")
    return bundle, checkpoint


def image_inventory(folder, sample_submission=None):
    # IDs always come from actual runtime images, including Kaggle's hidden rerun.
    suffixes = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
    paths = sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in suffixes)
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError("Expected a nonempty test_images folder with unique filename stems.")
    lookup = {p.stem: p for p in paths}
    if sample_submission is not None:
        with Path(sample_submission).open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["case_id", "annotation"]:
                raise ValueError("Unexpected sample submission columns.")
            ids = [row["case_id"] for row in reader]
        if len(ids) != len(set(ids)) or set(ids) != set(lookup):
            raise ValueError("Sample submission IDs do not match runtime test images.")
        paths = [lookup[case_id] for case_id in ids]
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--sample-submission", type=Path)
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/submission.csv"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-seconds", type=float, default=13800, help="Fail rather than emit partial predictions after 3h50m.")
    args = parser.parse_args(argv)
    if args.threads < 1 or args.max_seconds <= 0:
        raise ValueError("Positive threads and time budget are required.")
    root = args.package.resolve()
    bundle, checkpoint = verify_package(root)
    paths = image_inventory(args.images, args.sample_submission)
    if args.output.exists():
        raise FileExistsError(f"Preserve the existing output: {args.output}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    sys.path.insert(0, str(root / "src"))
    import cv2
    import torch
    from forgery.data import load_rgb
    from forgery.hybrid import HybridPredictor
    from forgery.metrics import encode_masks
    cv2.setNumThreads(args.threads)
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU accelerator before running this notebook.")
    started = time.perf_counter()
    predictor = HybridPredictor(bundle["selection"]["config"], checkpoint, args.device)
    rows = []
    for i, path in enumerate(paths, 1):
        if time.perf_counter() - started > args.max_seconds:
            raise TimeoutError("Inference budget exceeded; no partial submission was saved.")
        image = load_rgb(path)
        masks = predictor.predict(image)
        rows.append({"case_id": path.stem, "annotation": encode_masks(masks, image.shape[:2])})
        if i % 25 == 0 or i == len(paths):
            print(f"Inference: {i}/{len(paths)} | {time.perf_counter()-started:.1f}s", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case_id", "annotation"])
        writer.writeheader()
        writer.writerows(rows)
    environment = {name: importlib.metadata.version(name) for name in
                   ("torch", "torchvision", "timm", "numpy", "pandas", "scipy", "scikit-learn", "numba")}
    metadata = {"label_free_inference": True, "evaluation_performed": False, "n_images": len(rows),
                "bundle_sha256": sha256(root / "bundle.json"), "checkpoint_sha256": sha256(checkpoint),
                "selected_ablation": bundle["selection"]["selected_ablation"],
                "seconds": time.perf_counter()-started, "environment": environment,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    args.output.with_suffix(".provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {args.output}. Accuracy/leaderboard score is computed by Kaggle only.")


if __name__ == "__main__":
    main()
