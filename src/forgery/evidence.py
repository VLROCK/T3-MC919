"""Bounded, pickle-free caches of geometric evidence and float32 probabilities.

Classical extraction runs on CPU separately from neural inference. Calibration
streams one image at a time; masks are bit-packed on disk, never pickled.
"""
from __future__ import annotations

from pathlib import Path
import copy
import hashlib
import json
import time

import numpy as np
import pandas as pd

from .cli import file_hash, write_json
from .data import load_manifest, load_rgb, resolve_path, verify_manifest_files


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def guard_manifest(frame, allow_diagnostic=False):
    if frame.empty or frame.image_id.duplicated().any() or "split" not in frame:
        raise ValueError("A nonempty, unique, persisted manifest is required.")
    splits = set(frame.split.astype(str))
    if splits <= {"train", "val"}:
        return
    if (allow_diagnostic and splits == {"diagnostic"} and "source" in frame
            and set(frame.source) == {"supplemental"}):
        return
    raise ValueError("Development evidence cannot read test data; diagnostic data require an explicit flag.")


def code_hashes(branch):
    root = Path(__file__).parent
    names = ["evidence.py", "data.py", "matching.py"] if branch == "classical" else ["evidence.py", "data.py", "neural.py"]
    return {name: file_hash(root / name) for name in names}


def save_evidence(path, records, probability, shape):
    height, width = map(int, shape)
    if len(records) > 256:
        raise ValueError("Too many geometric records for one bounded cache entry.")
    if height < 1 or width < 1:
        raise ValueError("Invalid evidence shape")
    packed_size = (height * width + 7) // 8
    sources, targets, matrices, numbers, pairs, backend = [], [], [], [], [], []
    source_points, target_points, offsets = [], [], [0]
    for r in records:
        for mask in (r.source_mask, r.target_mask):
            if np.asarray(mask).shape != (height, width) or not np.isin(mask, [0, 1]).all():
                raise ValueError("Evidence masks must be binary and in original image coordinates.")
        sources.append(np.packbits(np.asarray(r.source_mask, bool).ravel()))
        targets.append(np.packbits(np.asarray(r.target_mask, bool).ravel()))
        matrices.append(np.asarray(r.matrix, dtype=np.float64).reshape(2, 3))
        numbers.append([r.inlier_count, r.inlier_ratio, r.quality, r.residual])
        a = np.asarray(r.source_points, np.float32).reshape(-1, 2)
        b = np.asarray(r.target_points, np.float32).reshape(-1, 2)
        if a.shape != b.shape:
            raise ValueError("Source/target keypoint counts differ.")
        source_points.append(a); target_points.append(b); offsets.append(offsets[-1] + len(a))
        pairs.append(r.region_pair); backend.append(r.backend)
    proba = np.empty((0, 0), np.float32) if probability is None else np.asarray(probability)
    if probability is not None:
        if proba.dtype != np.float32 or proba.shape != (height, width):
            raise ValueError("Neural evidence must contain original-resolution float32 probabilities.")
        if not np.isfinite(proba).all() or ((proba < 0) | (proba > 1)).any():
            raise ValueError("Invalid probability values.")
    payload = dict(shape=np.asarray(shape, np.int64), probability=proba,
                   source_masks=np.asarray(sources, np.uint8).reshape(-1, packed_size),
                   target_masks=np.asarray(targets, np.uint8).reshape(-1, packed_size),
                   matrices=np.asarray(matrices, np.float64).reshape(-1, 2, 3),
                   numbers=np.asarray(numbers, np.float64).reshape(-1, 4),
                   region_pairs=np.asarray(pairs, np.int64).reshape(-1, 2),
                   backend=np.asarray(backend, dtype="U32"), offsets=np.asarray(offsets, np.int64),
                   source_points=np.concatenate(source_points) if source_points else np.empty((0, 2), np.float32),
                   target_points=np.concatenate(target_points) if target_points else np.empty((0, 2), np.float32))
    for key in ("matrices", "numbers", "source_points", "target_points"):
        if not np.isfinite(payload[key]).all():
            raise ValueError(f"Nonfinite geometric evidence: {key}")
    path = Path(path)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **payload)
    temporary.replace(path)


def read_evidence(path, expected_shape):
    from .matching import MatchRecord
    h, w = map(int, expected_shape)
    with np.load(path, allow_pickle=False) as f:
        # The existing training cache stores only the probability array.
        if "shape" not in f:
            p = f["probability"].copy()
            records = []
        else:
            if tuple(f["shape"].tolist()) != (h, w):
                raise ValueError("Cached evidence dimensions changed.")
            n = len(f["numbers"])
            if n > 256 or f["source_masks"].shape != (n, (h*w+7)//8) or f["target_masks"].shape != f["source_masks"].shape:
                raise ValueError("Malformed or unbounded geometric cache.")
            if (f["numbers"].shape != (n, 4) or f["matrices"].shape != (n, 2, 3)
                    or f["region_pairs"].shape != (n, 2) or f["backend"].shape != (n,)
                    or f["offsets"].shape != (n+1,) or f["offsets"].dtype.kind not in "iu"
                    or f["offsets"][0] != 0 or (np.diff(f["offsets"]) < 0).any()
                    or f["source_points"].shape != f["target_points"].shape
                    or f["source_points"].ndim != 2 or f["source_points"].shape[1] != 2
                    or f["offsets"][-1] != len(f["source_points"])):
                raise ValueError("Malformed geometric cache arrays or point offsets.")
            records = []
            for i in range(n):
                begin, end = map(int, f["offsets"][i:i+2])
                values = f["numbers"][i]
                records.append(MatchRecord(
                    source_mask=np.unpackbits(f["source_masks"][i], count=h*w).reshape(h, w).astype(bool),
                    target_mask=np.unpackbits(f["target_masks"][i], count=h*w).reshape(h, w).astype(bool),
                    matrix=f["matrices"][i].copy(), inlier_count=int(values[0]),
                    inlier_ratio=float(values[1]), quality=float(values[2]), residual=float(values[3]),
                    source_points=f["source_points"][begin:end].copy(), target_points=f["target_points"][begin:end].copy(),
                    region_pair=tuple(map(int, f["region_pairs"][i])), backend=str(f["backend"][i])))
            p = f["probability"].copy()
    if p.size == 0:
        return records, None
    if p.dtype != np.float32 or p.shape != (h, w) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Cached probabilities must be original-resolution finite float32 in [0,1].")
    return records, p


def load_cache(directory, manifest, branch, config=None, checkpoint=None, allow_diagnostic=False):
    if branch not in {"classical", "neural"}:
        raise ValueError("Invalid evidence branch.")
    directory = Path(directory).resolve()
    frame = load_manifest(manifest)
    guard_manifest(frame, allow_diagnostic)
    if set(frame.split) == {"diagnostic"}:
        from .supplemental import validate_diagnostic_manifest
        validate_diagnostic_manifest(manifest, frame)
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if (meta.get("schema_version") != 1 or not meta.get("complete") or meta.get("branch") != branch
            or meta.get("manifest_sha256") != file_hash(manifest)):
        raise ValueError("Evidence cache is incomplete or belongs to another manifest/branch.")
    if meta.get("source_hashes") != code_hashes(branch):
        raise ValueError("Evidence code changed; create a new evidence cache.")
    if config is not None and branch == "classical" and meta.get("matching_sha256") != json_hash(config.get("matching", {})):
        raise ValueError("Classical evidence configuration changed.")
    weights = meta.get("matching_weights")
    if weights and file_hash(weights["path"]) != weights["sha256"]:
        raise ValueError("Matching weights changed after evidence extraction.")
    if branch == "neural" and (not checkpoint or meta.get("checkpoint_sha256") != file_hash(checkpoint)):
        raise ValueError("Neural evidence belongs to a different checkpoint.")
    if meta.get("index_sha256") != file_hash(directory / "index.csv"):
        raise ValueError("Evidence index was modified.")
    index = pd.read_csv(directory / "index.csv", dtype=str, keep_default_na=False)
    if index.image_id.duplicated().any() or set(index.image_id) != set(frame.image_id):
        raise ValueError("Evidence IDs must exactly match the manifest.")
    base = Path(meta.get("source_directory", directory)).resolve()
    paths = {}
    for row in index.itertuples(index=False):
        p = (base / row.evidence_path).resolve()
        if not p.is_relative_to(base) or file_hash(p) != row.sha256:
            raise ValueError("Evidence path escaped its directory or contents changed.")
        paths[str(row.image_id)] = p
    return frame, paths, meta


def cache_evidence(data_root, manifest, config, output_dir, branch, checkpoint=None,
                   device="auto", allow_diagnostic=False, from_neural_cache=None):
    if branch not in {"classical", "neural"}:
        raise ValueError("Cache branch must be classical or neural.")
    matching = config.get("matching", {})
    if branch == "classical" and matching.get("backend") == "lightglue":
        selected = matching.get("lightglue_device", "auto")
        if selected not in {"cpu", "cuda"} or (device == "cpu" and selected != "cpu"):
            raise ValueError("Set matching.lightglue_device explicitly, using cpu for CPU evidence jobs; inference must use the same backend device.")
    frame = load_manifest(manifest)
    guard_manifest(frame, allow_diagnostic)
    if set(frame.split) == {"diagnostic"}:
        from .supplemental import validate_diagnostic_manifest
        validate_diagnostic_manifest(manifest, frame, data_root)
    verify_manifest_files(frame, data_root)
    output = Path(output_dir)
    expected = {"schema_version": 1, "branch": branch, "manifest_sha256": file_hash(manifest),
                "split": str(frame.split.iloc[0]), "image_count": len(frame), "source_hashes": code_hashes(branch),
                "matching_sha256": json_hash(config.get("matching", {})) if branch == "classical" else None,
                "checkpoint_sha256": file_hash(checkpoint) if branch == "neural" and checkpoint else None}
    if branch == "classical" and matching.get("backend") == "lightglue":
        from .matching import check_lightglue_cache
        expected["matching_weights"] = check_lightglue_cache(config)
    if branch == "neural" and not expected["checkpoint_sha256"]:
        raise ValueError("Neural evidence requires a checkpoint.")
    if (output / "metadata.json").exists():
        old = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
        if any(old.get(k) != v for k, v in expected.items()):
            raise ValueError("Existing cache belongs to another experiment. Use a new output directory.")
        if old.get("complete"):
            load_cache(output, manifest, branch, config, checkpoint, allow_diagnostic)
            return old
    output.mkdir(parents=True, exist_ok=True)
    meta = {**expected, "complete": False, "config": copy.deepcopy(config), "probability_dtype": "float32"}
    write_json(output / "metadata.json", meta)
    rows = []
    if from_neural_cache:
        if branch != "neural" or set(frame.split) != {"val"}:
            raise ValueError("Import of training probabilities requires the validation neural branch.")
        source = Path(from_neural_cache).resolve()
        m = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
        if (m.get("split") != "val" or m.get("val_csv_sha256") != expected["manifest_sha256"]
                or m.get("checkpoint_sha256") != expected["checkpoint_sha256"] or m.get("probability_dtype") != "float32"):
            raise ValueError("Training probability provenance mismatch.")
        index = pd.read_csv(source / "index.csv", dtype=str, keep_default_na=False)
        if m.get("index_sha256") != file_hash(source / "index.csv") or "sha256" not in index:
            raise ValueError("Training cache has no valid producer hashes. Recompute neural evidence from the checkpoint.")
        if index.image_id.duplicated().any() or set(index.image_id) != set(frame.image_id):
            raise ValueError("Training probability IDs do not exactly match validation.")
        for row in index.itertuples(index=False):
            path = (source / row.probability_path).resolve()
            if not path.is_relative_to(source):
                raise ValueError("Probability path escapes source cache.")
            if row.sha256 != file_hash(path):
                raise ValueError("Training probability file changed after production.")
            rows.append({"image_id": row.image_id, "evidence_path": row.probability_path,
                         "sha256": file_hash(path), "seconds": "", "n_records": 0})
        meta["source_directory"] = str(source)
        meta["timing_note"] = "Imported best-checkpoint validation maps; no standalone inference timing measured."
    else:
        previous = {}
        if (output / "index.csv").exists():
            previous = pd.read_csv(output / "index.csv", dtype=str, keep_default_na=False).set_index("image_id").to_dict("index")
        if branch == "classical":
            from .matching import detect_matches
            predictor = None
        else:
            from .neural import NeuralPredictor
            predictor = NeuralPredictor(checkpoint, device=device)
        for i, row in enumerate(frame.itertuples(index=False)):
            key = str(row.image_id)
            filename = hashlib.sha256(key.encode()).hexdigest() + ".npz"
            path = output / filename
            if key in previous and path.is_file():
                record = {"image_id": key, **previous[key]}
                if record["sha256"] != file_hash(path) or record["evidence_path"] != filename:
                    raise ValueError("Partial cache integrity failure.")
            else:
                image = load_rgb(resolve_path(data_root, row.image_path))
                started = time.perf_counter()
                if branch == "classical":
                    matches, _ = detect_matches(image, config.get("matching", {}))
                    probability = None
                else:
                    matches, probability = [], predictor.predict_proba(image)
                seconds = time.perf_counter() - started
                save_evidence(path, matches, probability, image.shape[:2])
                record = {"image_id": key, "evidence_path": filename, "sha256": file_hash(path),
                          "seconds": seconds, "n_records": len(matches)}
            rows.append(record)
            if (i+1) % 20 == 0 or i+1 == len(frame):
                pd.DataFrame(rows).to_csv(output / "index.csv", index=False)
                print(f"{branch} evidence: {i+1}/{len(frame)}", flush=True)
        meta["timing_note"] = "Branch prediction only; excludes image loading, cache compression and official metric."
    pd.DataFrame(rows).to_csv(output / "index.csv", index=False)
    meta.update(complete=True, index_sha256=file_hash(output / "index.csv"))
    write_json(output / "metadata.json", meta)
    return meta
