"""Small, validation-only postprocessing search over cached probability maps."""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_manifest, verify_manifest_files
from .metrics import OfficialEvaluator, encode_masks


def calibrate(args):
    from .cli import assert_partition, file_hash, save_run, write_json
    from .neural import probability_to_instances
    frame = load_manifest(args.manifest)
    assert_partition(frame, args.manifest, "val")
    verify_manifest_files(frame, args.data_root)
    cache = args.cache_dir.resolve()
    metadata = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("split") != "val":
        raise ValueError("Calibration requires a validation cache.")
    if metadata.get("val_csv_sha256") != file_hash(args.manifest):
        raise ValueError("Validation cache was generated with a different manifest.")
    checkpoint = getattr(args, "checkpoint", None) or cache.parent / "best.pt"
    if not checkpoint.is_file() or metadata.get("checkpoint_sha256") != file_hash(checkpoint):
        raise ValueError("Validation cache does not match the selected best checkpoint.")
    if metadata.get("probability_dtype") != "float32":
        raise ValueError("Calibration requires float32 probabilities, matching inference precision.")
    index = pd.read_csv(cache / "index.csv", dtype=str, keep_default_na=False)
    if index.image_id.duplicated().any() or set(index.image_id) != set(frame.image_id):
        raise ValueError("Validation probability cache IDs do not exactly match the manifest.")
    paths = {}
    for row in index.itertuples(index=False):
        path = (cache / row.probability_path).resolve()
        if not path.is_relative_to(cache):
            raise ValueError("Probability path escapes cache directory.")
        paths[row.image_id] = path
    if any(not 0 < x < 1 for x in args.thresholds) or any(not 0 <= x < 1 for x in args.areas):
        raise ValueError("Pixel thresholds must be in (0,1) and relative areas in [0,1).")
    evaluator = OfficialEvaluator(frame, args.data_root)
    candidates = list(itertools.product(args.thresholds, args.areas, args.groupings))
    base_postprocess = dict(metadata.get("postprocess", {}))
    # Keep memory proportional to RLEs, not number of full-resolution maps.
    all_predictions = [dict() for _ in candidates]
    for row in frame.itertuples(index=False):
        with np.load(paths[str(row.image_id)], allow_pickle=False) as stored:
            probability = stored["probability"].astype(np.float32)
        if probability.shape != (int(row.height), int(row.width)):
            raise ValueError(f"Cached probability shape is wrong for {row.image_id}")
        if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
            raise ValueError(f"Cached probabilities must be finite and in [0,1]: {row.image_id}")
        for i, (threshold, area, grouping) in enumerate(candidates):
            post = {**base_postprocess, "threshold": threshold, "min_area_fraction": area, "grouping": grouping}
            all_predictions[i][str(row.image_id)] = encode_masks(probability_to_instances(probability, post), probability.shape)
    records = []
    for (threshold, area, grouping), predictions in zip(candidates, all_predictions):
        result = evaluator.score(predictions, detailed=False)
        records.append({"threshold": threshold, "min_area_fraction": area, "grouping": grouping, "S": result["S"]})
    # Stable ties preserve the earlier candidate; all choices use validation only.
    best_index = max(range(len(records)), key=lambda i: records[i]["S"])
    best = records[best_index]
    post = {**base_postprocess, **{k: v for k, v in best.items() if k != "S"}}
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output / "search.csv", index=False)
    write_json(output / "postprocess.json", {"postprocess": post, "checkpoint_sha256": metadata["checkpoint_sha256"], "val_csv_sha256": metadata["val_csv_sha256"], "split": "val", "selection_metric": "official S"})
    write_json(output / "calibration_provenance.json", {"split": "val", "manifest_sha256": file_hash(args.manifest), "cache_metadata": metadata, "n_candidates": len(records), "selection_metric": "official S"})
    save_run(frame, all_predictions[best_index], output, evaluator.score(all_predictions[best_index]), {"postprocess": post})
    return best
