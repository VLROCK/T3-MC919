"""Offline V2 inference with per-image geometry/fallback diagnostics."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--sample-submission", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("/kaggle/working/submission.csv"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-seconds", type=float, default=13800)
    args = p.parse_args(argv)
    if args.threads < 1 or args.max_seconds <= 0:
        raise ValueError("Positive resources/time budget required.")
    root = args.package.resolve()
    bundle = json.loads((root/"bundle.json").read_text())
    if bundle.get("kind") != "kaggle_native_panel_v2" or bundle.get("schema_version") != 2:
        raise ValueError("Expected the portable native-panel V2 package.")
    for name, expected in bundle["sha256"].items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or file_hash(path) != expected:
            raise ValueError(f"Missing/changed V2 artifact: {name}")
    checkpoint = (root/bundle["checkpoint"]).resolve() if bundle.get("checkpoint") else None
    if checkpoint and (not checkpoint.is_relative_to(root) or file_hash(checkpoint) != bundle["selection"]["checkpoint_sha256"]):
        raise ValueError("Wrong V2 checkpoint.")
    if bundle.get("text_model"):
        model = (root/bundle["text_model"]["path"]).resolve()
        if not model.is_relative_to(root) or file_hash(model) != bundle["text_model"]["sha256"]:
            raise ValueError("Wrong portable text detector.")
        matching = bundle["selection"]["config"]["matching"]
        matching.get("v2", matching)["text_model_path"] = str(model)
    if importlib.metadata.version("timm") != bundle["timm_version"]:
        raise ValueError("Install the bundled timm wheel offline first.")
    sys.path.insert(0, str(root/"src"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    import cv2
    cv2.setNumThreads(args.threads)
    from forgery.data import IMAGE_SUFFIXES, load_rgb
    from forgery.hybrid_v2 import V2Predictor
    from forgery.metrics import encode_masks
    from forgery.v2_evidence import serializable
    paths = [path for path in args.images.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
    lookup = {path.stem: path for path in paths}
    with args.sample_submission.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["case_id", "annotation"]:
            raise ValueError("Unexpected sample submission schema.")
        ids = [row["case_id"] for row in reader]
    if not ids or len(ids) != len(set(ids)) or len(paths) != len(lookup) or set(ids) != set(lookup):
        raise ValueError("Runtime test images must match unique sample IDs; never assume row order.")
    if args.output.exists():
        raise FileExistsError("Preserve existing submission output.")
    predictor = V2Predictor(bundle["selection"]["config"], checkpoint, args.device)
    rows, diagnostics, started = [], [], time.perf_counter()
    for i, case_id in enumerate(ids, 1):
        image = load_rgb(lookup[case_id])
        begin = time.perf_counter()
        masks, diagnostic = predictor.predict_with_diagnostics(image)
        if time.perf_counter()-started > args.max_seconds:
            raise TimeoutError("V2 inference budget exceeded; partial submissions are not emitted.")
        rows.append({"case_id": case_id, "annotation": encode_masks(masks, image.shape[:2])})
        diagnostics.append({"case_id": case_id, "height": image.shape[0], "width": image.shape[1],
                            "n_instances": len(masks), "union_area_pixels": int(np_union_area(masks)),
                            "seconds": time.perf_counter()-begin, "diagnostic": serializable(diagnostic)})
        if i % 25 == 0 or i == len(ids):
            print(f"V2 inference: {i}/{len(ids)} | {time.perf_counter()-started:.1f}s", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case_id", "annotation"])
        writer.writeheader(); writer.writerows(rows)
    provenance = {"n_images": len(ids), "evaluation_performed": False, "label_free_inference": True,
                  "checkpoint_sha256": bundle["selection"]["checkpoint_sha256"],
                  "bundle_sha256": file_hash(root/"bundle.json"), "sample_submission_sha256": file_hash(args.sample_submission),
                  "id_order": "sample_submission", "selected_variant": bundle["selection"]["variant"],
                  "seconds": time.perf_counter()-started,
                  "environment": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "timm", "torch", "torchvision")}}
    provenance["environment"]["opencv"] = cv2.__version__
    args.output.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    args.output.with_suffix(".diagnostics.json").write_text(json.dumps(diagnostics, allow_nan=False)+"\n")
    print(f"Saved {args.output}; hidden accuracy is evaluated by Kaggle.")


def np_union_area(masks):
    import numpy as np
    return int(np.logical_or.reduce(masks).sum()) if masks else 0


if __name__ == "__main__":
    main()
