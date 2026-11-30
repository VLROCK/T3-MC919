"""Frozen before/after representation proxy on authentic canonical validation cases.

Never selects an SSL checkpoint or tunes the detector. Retrieval of an augmented
view of the same crop is not forgery detection, instance segmentation or S.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from forgery.cli import file_hash, write_json
from forgery.data import audit_splits, load_manifest, load_rgb, resolve_path, verify_manifest_files
from forgery.ssl_lejepa import FrozenLeJEPAEncoder, _shared_crop, representation_diagnostics


def validation_sources(manifest, split_dir, max_cases=64, seed=42):
    if not 2 <= int(max_cases) <= 64:
        raise ValueError("The fixed proxy needs 2..64 distinct authentic validation cases.")
    manifest, split_dir = Path(manifest), Path(split_dir)
    if file_hash(manifest) != file_hash(split_dir / "val.csv"):
        raise ValueError("Proxy requires the unchanged canonical val.csv; train/test/supplemental are forbidden.")
    inventory = load_manifest(split_dir / "manifest.csv")
    audit_splits(inventory)  # Metadata only; no reserved-test image/mask is opened.
    frame = load_manifest(manifest)
    if "split" not in frame or set(frame.split.astype(str)) != {"val"}:
        raise ValueError("Proxy may consume validation rows only.")
    expected = inventory[inventory.split.astype(str) == "val"]
    pd.testing.assert_frame_equal(frame.sort_values("image_id").reset_index(drop=True),
                                  expected.sort_values("image_id").reset_index(drop=True), check_dtype=False)
    rows = frame[frame.label.astype(int) == 0].sort_values("image_id")
    rows = rows.drop_duplicates("group_id").drop_duplicates("case_id")
    if not rows.image_path.astype(str).map(lambda p: Path(p.replace("\\", "/")).parts[:2] == ("train_images", "authentic")).all():
        raise ValueError("Proxy sources must be the original authentic files assigned to validation.")
    if len(rows) < 2:
        raise ValueError("At least two distinct authentic validation cases are required.")
    return rows.sample(n=min(int(max_cases), len(rows)), random_state=int(seed)).sort_values("image_id").reset_index(drop=True)


def paired_views(rgb, size, seed):
    """Two light photometric/geometric views of exactly the same spatial crop."""
    rng = np.random.default_rng(int(seed))
    crop = _shared_crop(Image.fromarray(rgb), rng, int(size))
    first = ImageEnhance.Brightness(crop).enhance(float(rng.uniform(.9, 1.1)))
    # A rotation/flip should preserve identity, not introduce a different panel.
    second = ImageOps.mirror(crop).rotate(int(rng.integers(1, 4)) * 90)
    second = ImageEnhance.Contrast(second).enhance(float(rng.uniform(.8, 1.2)))
    second = ImageEnhance.Brightness(second).enhance(float(rng.uniform(.9, 1.1)))
    return np.asarray(first, dtype=np.uint8).copy(), np.asarray(second, dtype=np.uint8).copy()


def distribution(values):
    x = np.asarray(values, dtype=np.float64)
    return {"mean": float(x.mean()), "std": float(x.std()), "min": float(x.min()),
            "q05": float(np.quantile(x, .05)), "median": float(np.median(x)),
            "q95": float(np.quantile(x, .95)), "max": float(x.max())}


def retrieval_metrics(first, second):
    x, y = np.asarray(first, dtype=np.float32), np.asarray(second, dtype=np.float32)
    if x.ndim != 2 or x.shape != y.shape or len(x) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected matching finite [cases>=2,dimensions] descriptor arrays.")
    nx, ny = np.linalg.norm(x, axis=1, keepdims=True), np.linalg.norm(y, axis=1, keepdims=True)
    if (nx <= 1e-12).any() or (ny <= 1e-12).any():
        raise ValueError("Zero descriptors cannot define cosine retrieval.")
    x, y = x / nx, y / ny
    similarity = np.clip(x @ y.T, -1., 1.)
    positive = similarity.diagonal().copy()
    negative = similarity.copy(); np.fill_diagonal(negative, -np.inf)
    hard_forward, hard_reverse = negative.max(axis=1), negative.max(axis=0)
    correct_forward = similarity.argmax(axis=1) == np.arange(len(x))
    correct_reverse = similarity.argmax(axis=0) == np.arange(len(x))
    # Report ties explicitly so a collapsed representation cannot look useful.
    unique_forward, unique_reverse = positive > hard_forward + 1e-6, positive > hard_reverse + 1e-6
    details = [{"index": i, "cos_positive": float(positive[i]),
                "cos_hard_negative_forward": float(hard_forward[i]),
                "cos_hard_negative_reverse": float(hard_reverse[i]),
                "margin_forward": float(positive[i]-hard_forward[i]),
                "margin_reverse": float(positive[i]-hard_reverse[i]),
                "top1_forward": bool(correct_forward[i]), "top1_reverse": bool(correct_reverse[i])}
               for i in range(len(x))]
    return {"n_cases": len(x), "dimensions": x.shape[1],
            "top1_forward": float(correct_forward.mean()), "top1_reverse": float(correct_reverse.mean()),
            "top1_bidirectional_mean": float((correct_forward.mean()+correct_reverse.mean())/2),
            "unique_top1_forward": float(unique_forward.mean()), "unique_top1_reverse": float(unique_reverse.mean()),
            "positive_max_tie_rate_forward": float(np.isclose(positive, hard_forward, atol=1e-6, rtol=0).mean()),
            "cos_positive": distribution(positive),
            "cos_hard_negative_forward": distribution(hard_forward),
            "cos_hard_negative_reverse": distribution(hard_reverse),
            "margin_forward": distribution(positive-hard_forward), "margin_reverse": distribution(positive-hard_reverse),
            "encoder_descriptor_diagnostics": representation_diagnostics(torch.from_numpy(np.concatenate([x, y])))}, details


def run(args):
    if args.input_size not in (128, 224) or not 1 <= args.threads <= 2:
        raise ValueError("Bounded proxy uses 128 or224 pixels, and at most two CPU threads.")
    for path in (args.generic, args.adapted):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Checkpoint missing: {path}. Prefetch/train explicitly before the offline proxy.")
    generic = torch.load(args.generic, map_location="cpu", weights_only=True)
    adapted = torch.load(args.adapted, map_location="cpu", weights_only=True)
    if generic.get("kind") != "generic_resnet18_imagenet" or adapted.get("kind") != "lejepa_encoder" or adapted.get("schema_version") != 1:
        raise ValueError("Expected one generic ResNet18 initialization and one adapted LeJEPA checkpoint.")
    selection = adapted.get("selection", {})
    if (selection.get("initial_weights_sha256") != file_hash(args.generic)
            or selection.get("train_csv_sha256") != file_hash(args.split_dir / "train.csv")
            or adapted.get("config", {}).get("model", {}).get("backbone") != generic.get("backbone")):
        raise ValueError("Adapted initialization/backbone/training provenance differs from the generic control.")
    if adapted.get("selection_metric") != "mean train SSL loss only":
        raise ValueError("The adapted checkpoint must have been selected by train SSL loss only.")
    rows = validation_sources(args.manifest, args.split_dir, args.max_cases, args.seed)
    verify_manifest_files(rows, args.data_root)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Preserve this fixed proxy result; use a new output directory.")
    if args.device == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise ValueError("GPU proxy requires exactly one allocated visible GPU; use --device cpu otherwise.")
    torch.set_num_threads(args.threads)
    started = time.perf_counter()
    views = []
    for index, row in enumerate(rows.itertuples(index=False)):
        views.append(paired_views(load_rgb(resolve_path(args.data_root, row.image_path)),
                                  args.input_size, args.seed + index))
    results, per_case = {}, []
    for name, checkpoint in (("generic_imagenet", args.generic), ("lejepa_adapted", args.adapted)):
        encoder = FrozenLeJEPAEncoder(checkpoint, device=args.device)
        # Identical, explicitly reported proxy resolution on both frozen encoders.
        encoder.size = args.input_size
        first = np.stack([encoder.encode(a) for a, _ in views])
        second = np.stack([encoder.encode(b) for _, b in views])
        metrics, details = retrieval_metrics(first, second)
        results[name] = metrics
        for row, detail in zip(rows.itertuples(index=False), details):
            per_case.append({"method": name, "image_id": row.image_id, "case_id": row.case_id,
                             "group_id": row.group_id, **detail})
        del encoder
        if args.device == "cuda":
            torch.cuda.empty_cache()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output_dir / "proxy_sources.csv", index=False)
    pd.DataFrame(per_case).to_csv(args.output_dir / "per_case.csv", index=False)
    payload = {"purpose": "frozen_representation_proxy_only", "source_partition": "val_authentic",
               "forgery_evaluation_performed": False, "local_test_opened": False,
               "training_performed": False, "checkpoint_selection_allowed": False,
               "detector_hyperparameter_selection_allowed": False,
               "seed": args.seed, "input_size": args.input_size, "threads": args.threads,
               "preprocessing": "same RGB/BICUBIC square resize/ImageNet normalization on both encoders",
               "manifest_sha256": file_hash(args.manifest),
               "selected_sources_sha256": file_hash(args.output_dir / "proxy_sources.csv"),
               "checkpoint_sha256": {"generic": file_hash(args.generic), "adapted": file_hash(args.adapted)},
               "packages": {name: importlib.metadata.version(name) for name in ("torch", "timm", "numpy")},
               "device": args.device, "seconds": time.perf_counter()-started, "results": results,
               "notes": ["Augmented-view retrieval is not forgery detection, segmentation or official S.",
                         "No threshold search or SSL-checkpoint selection occurs in this proxy.",
                         "Hard negatives are different case/group IDs, not guaranteed semantic nonduplicates.",
                         "Top1 uses deterministic argmax; unique-top1 and ties diagnose collapsed/ambiguous embeddings.",
                         "Do not tune repeatedly on this fixed validation probe or reinterpret it as independent test evidence."]}
    write_json(args.output_dir / "proxy.json", payload)
    print(json.dumps({"n_cases": len(rows), "results": results}, indent=2))
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generic", type=Path, default=Path(".cache/lejepa/resnet18_imagenet.pt"))
    parser.add_argument("--adapted", type=Path, default=Path("outputs/lejepa_v1/best.pt"))
    parser.add_argument("--manifest", type=Path, default=Path("splits/val.csv"))
    parser.add_argument("--split-dir", type=Path, default=Path("splits"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lejepa_proxy_v1"))
    parser.add_argument("--max-cases", type=int, default=64)
    parser.add_argument("--input-size", type=int, default=128, choices=(128, 224))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
