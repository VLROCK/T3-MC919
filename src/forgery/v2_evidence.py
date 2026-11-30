"""Versioned evidence for native-panel experiments; V1 caches remain untouched."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .cli import file_hash, write_json
from .data import load_manifest, load_rgb, resolve_path, verify_manifest_files
from .evidence import json_hash, read_evidence, save_evidence


def implementation_files():
    root = Path(__file__).parent
    names = ("v2_evidence.py", "v2_controls.py", "text_regions.py", "matching_v2.py", "hybrid_v2.py", "pipeline_v2_cli.py",
             "matching.py", "hybrid.py", "neural.py", "data.py", "metrics.py", "evidence.py")
    files = {name: root/name for name in names}
    for name in ("recodai_f1.py", "provenance.json"):
        files[f"vendor/metric/{name}"] = root.parents[1]/"vendor/metric"/name
    return files


def implementation_hashes():
    return {name: file_hash(path) for name, path in implementation_files().items()}


def text_assets(config):
    matching = dict(config.get("matching", {}))
    matching.update(matching.pop("v2", {}))
    if matching.get("text_detector") == "opencv_db":
        from .text_regions import check_cached_text_model
        return check_cached_text_model(config)
    return None


def serializable(value):
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def guarded_frame(manifest, data_root=None, allow_diagnostic=False):
    frame = load_manifest(manifest)
    if frame.empty or frame.image_id.duplicated().any() or "split" not in frame:
        raise ValueError("Persisted, nonempty, unique manifest required.")
    split = set(frame.split.astype(str))
    if split in ({"train"}, {"val"}):
        return frame
    if allow_diagnostic and split == {"diagnostic"}:
        sources = set(frame.source.astype(str)) if "source" in frame else set()
        if sources == {"supplemental"}:
            from .supplemental import validate_diagnostic_manifest
            validate_diagnostic_manifest(manifest, frame, data_root)
            return frame
        if sources == {"synthetic_val_control"}:
            from .v2_controls import validate_controls
            validate_controls(manifest, data_root)
            return frame
    raise ValueError("V2 development refuses test rows and unsealed diagnostics.")


def cache_v2(data_root, manifest, config, output, branch, checkpoint=None,
             device="cpu", allow_diagnostic=False, classical_context_cache=None):
    if branch not in {"classical", "neural"}:
        raise ValueError("Choose classical or neural evidence.")
    frame = guarded_frame(manifest, data_root, allow_diagnostic)
    verify_manifest_files(frame, data_root)
    output = Path(output)
    expected = {"schema_version": 2, "branch": branch, "manifest_sha256": file_hash(manifest),
                "source_hashes": implementation_hashes(), "n_images": len(frame),
                "config_sha256": json_hash({"matching": config.get("matching", {})} if branch == "classical"
                                           else {"matching": config.get("matching", {}), "neural_views": config.get("neural_views", {})}),
                "checkpoint_sha256": file_hash(checkpoint) if checkpoint else None,
                "text_model": text_assets(config)}
    contexts = None
    if classical_context_cache:
        if branch != "neural":
            raise ValueError("Only neural extraction reuses the classical layout.")
        _, contexts, _ = load_v2_cache(classical_context_cache, manifest, config, "classical", data_root=data_root,
                                       allow_diagnostic=allow_diagnostic)
        expected["classical_layout_metadata_sha256"] = file_hash(Path(classical_context_cache)/"metadata.json")
    metadata = output / "metadata.json"
    old = json.loads(metadata.read_text()) if metadata.exists() else None
    if old and any(old.get(k) != v for k, v in expected.items()):
        raise ValueError("V2 evidence changed; preserve cache and choose another directory.")
    if old and old.get("complete"):
        load_v2_cache(output, manifest, config, branch, checkpoint, data_root, allow_diagnostic)
        print(f"Verified existing {branch} cache: {output}")
        return
    if output.exists() and any(output.iterdir()) and old is None:
        raise FileExistsError("Nonempty evidence directory has no valid metadata.")
    output.mkdir(parents=True, exist_ok=True)
    write_json(metadata, {**expected, "complete": False})
    progress = output / "progress.json"
    completed = {}
    if progress.exists():
        sealed = json.loads(progress.read_text())
        if sealed.get("expected") != expected:
            raise ValueError("Partial V2 evidence belongs to another experiment.")
        for item in sealed["rows"]:
            for path_key, hash_key in (("evidence_path", "sha256"), ("context_path", "context_sha256")):
                path = (output / item[path_key]).resolve()
                if not path.is_relative_to(output.resolve()) or file_hash(path) != item[hash_key]:
                    raise ValueError("Partial V2 evidence was modified.")
            if item["image_id"] in completed or item["image_id"] not in set(frame.image_id.astype(str)):
                raise ValueError("Partial evidence IDs changed.")
            completed[item["image_id"]] = item
    predictor = None
    if branch == "neural":
        if checkpoint is None:
            raise ValueError("Neural cache needs an existing checkpoint; no training is run.")
        from .hybrid_v2 import V2Predictor
        predictor = V2Predictor({**config, "mode": "neural"}, checkpoint, device)
    from .matching_v2 import detect_matches_v2
    rows = []
    for i, row in enumerate(frame.itertuples(index=False), 1):
        if str(row.image_id) in completed:
            rows.append(completed[str(row.image_id)])
            continue
        image = load_rgb(resolve_path(data_root, row.image_path))
        key = hashlib.sha256(str(row.image_id).encode()).hexdigest()
        path, diagnostic = output / f"{key}.npz", output / f"{key}.json"
        # Partial files are deliberately recomputed, not trusted without an index seal.
        start = time.perf_counter()
        if branch == "classical":
            records, context = detect_matches_v2(image, config)
            probability = None
        else:
            if contexts is None:
                records, probability, context = predictor.evidence(image)
            else:
                # Reuse verified panel/text boxes; do not run a text detector for each backbone.
                prior = json.loads(contexts[str(row.image_id)][1].read_text())
                records, probability, context = predictor.evidence(image, matching_diagnostics=prior)
            if records:
                raise RuntimeError("Neural evidence must not repeat classical extraction.")
        seconds = time.perf_counter() - start
        save_evidence(path, records, probability, image.shape[:2])
        write_json(diagnostic, serializable(context))
        rows.append({"image_id": str(row.image_id), "evidence_path": path.name,
                     "sha256": file_hash(path), "context_path": diagnostic.name,
                     "context_sha256": file_hash(diagnostic), "inference_seconds": seconds})
        write_json(progress, {"expected": expected, "rows": rows})
        if i % 20 == 0 or i == len(frame):
            print(f"V2 {branch}: {i}/{len(frame)}", flush=True)
    pd.DataFrame(rows).to_csv(output / "index.csv", index=False)
    write_json(metadata, {**expected, "complete": True, "index_sha256": file_hash(output / "index.csv"),
                          "inference_seconds_total": sum(r["inference_seconds"] for r in rows),
                          "timing_scope": "Branch inference only; excludes image I/O, cache writing, RLE and scoring."})


def load_v2_cache(directory, manifest, config, branch, checkpoint=None, data_root=None,
                  allow_diagnostic=False):
    frame = guarded_frame(manifest, data_root, allow_diagnostic)
    directory = Path(directory).resolve()
    meta = json.loads((directory / "metadata.json").read_text())
    expected_config = {"matching": config.get("matching", {})} if branch == "classical" else {"matching": config.get("matching", {}), "neural_views": config.get("neural_views", {})}
    if (meta.get("schema_version") != 2 or not meta.get("complete") or meta.get("branch") != branch
            or meta.get("manifest_sha256") != file_hash(manifest)
            or meta.get("source_hashes") != implementation_hashes()
            or meta.get("config_sha256") != json_hash(expected_config)
            or meta.get("text_model") != text_assets(config)
            or meta.get("checkpoint_sha256") != (file_hash(checkpoint) if checkpoint else None)
            or meta.get("index_sha256") != file_hash(directory / "index.csv")):
        raise ValueError("V2 evidence provenance mismatch.")
    index = pd.read_csv(directory / "index.csv", dtype=str, keep_default_na=False)
    if index.image_id.duplicated().any() or set(index.image_id) != set(frame.image_id.astype(str)):
        raise ValueError("V2 evidence IDs differ from the manifest.")
    lookup = {}
    for row in index.itertuples(index=False):
        paths = []
        for name, expected in ((row.evidence_path, row.sha256), (row.context_path, row.context_sha256)):
            path = (directory / name).resolve()
            if not path.is_relative_to(directory) or file_hash(path) != expected:
                raise ValueError("V2 evidence or context was modified.")
            paths.append(path)
        lookup[str(row.image_id)] = tuple(paths)
    return frame, lookup, meta


def read_v2_entry(paths, shape):
    records, probability = read_evidence(paths[0], shape)
    return records, probability, json.loads(paths[1].read_text())
