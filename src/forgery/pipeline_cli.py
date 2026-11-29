"""Hybrid experiments: cached ablations, domain diagnostics and frozen inference.

Development never evaluates the reserved test. No job is submitted by Python;
the bounded SLURM chain is available in slurm/submit_pipeline.sh.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .cli import ROOT, assert_partition, file_hash, read_config, save_run, write_json
from .data import audit_splits, load_manifest, load_rgb, resolve_path, verify_manifest_files
from .evidence import cache_evidence, guard_manifest, load_cache, read_evidence
from .metrics import OfficialEvaluator, encode_masks
from PIL import Image

MODES = ("classical", "neural", "hybrid_no_graph", "hybrid")


def mode_config(config, mode):
    if mode not in MODES:
        raise ValueError(f"Unknown ablation: {mode}")
    cfg = copy.deepcopy(config)
    cfg.pop("instance_graph", None)
    cfg["mode"] = "hybrid" if mode == "hybrid_no_graph" else mode
    cfg.setdefault("fusion", {})["instance_graph"] = mode != "hybrid_no_graph"
    return cfg


def _cache_pair(args, config, needs_neural=True):
    frame, classical, cm = load_cache(args.classical_cache, args.manifest, "classical", config,
                                      allow_diagnostic=getattr(args, "allow_diagnostic", False))
    neural, nm = {}, None
    if needs_neural:
        if not args.neural_cache:
            raise ValueError("Neural/hybrid modes require --neural-cache and --checkpoint.")
        _, neural, nm = load_cache(args.neural_cache, args.manifest, "neural", checkpoint=args.checkpoint,
                                   allow_diagnostic=getattr(args, "allow_diagnostic", False))
    return frame, classical, neural, cm, nm


def _probability_and_matches(row, classical, neural):
    shape = (int(row.height), int(row.width))
    records, _ = read_evidence(classical[str(row.image_id)], shape)
    probability = read_evidence(neural[str(row.image_id)], shape)[1] if neural else None
    return records, probability


def _predictions(frame, classical, neural, config):
    from .hybrid import fuse_instances
    predictions, times = {}, []
    for row in frame.itertuples(index=False):
        records, probability = _probability_and_matches(row, classical, neural)
        start = time.perf_counter()
        masks = fuse_instances(records, probability, config)
        predictions[str(row.image_id)] = encode_masks(masks, (int(row.height), int(row.width)))
        times.append(time.perf_counter() - start)
    return predictions, {"fusion_seconds_mean": float(np.mean(times)),
                          "timing_note": "Fusion and RLE over cached evidence only; not end-to-end inference latency."}


def calibration_candidates(config, modes=MODES):
    search = config.get("calibration", {})
    thresholds = search.get("thresholds", [.5, .65, .8])
    areas = search.get("min_area_fractions", [0., .0001, .001])
    fallbacks = search.get("fallback_thresholds", [.85, .95])
    if (any(not 0 < float(t) < 1 for t in thresholds + fallbacks)
            or any(not 0 <= float(a) < 1 for a in areas)):
        raise ValueError("Invalid calibration thresholds/areas.")
    result = []
    for mode in modes:
        ts = thresholds if mode != "classical" else [config.get("fusion", {}).get("threshold", .65)]
        fs = fallbacks if mode.startswith("hybrid") else [config.get("fusion", {}).get("fallback_threshold", .85)]
        for threshold, area, fallback in itertools.product(ts, areas, fs):
            cfg = mode_config(config, mode)
            cfg["fusion"].update(threshold=float(threshold), min_area_fraction=float(area), fallback_threshold=float(fallback))
            result.append((mode, cfg))
    if not result or len(result) > 128:
        raise ValueError("Calibration requires 1..128 candidates. Keep the search small and explicit.")
    return result


def run_calibration(args):
    from .hybrid import fuse_instances
    config = read_config(args.config)
    modes = tuple(args.modes)
    frame, classical, neural, cm, nm = _cache_pair(args, config, any(m != "classical" for m in modes))
    assert_partition(frame, args.manifest, "val")
    verify_manifest_files(frame, args.data_root)
    output = Path(args.output_dir)
    if (output / "calibrated.json").exists():
        raise FileExistsError("Calibration already exists. Preserve it and use a new output directory.")
    output.mkdir(parents=True, exist_ok=True)
    evaluator = OfficialEvaluator(frame, args.data_root)
    candidates = calibration_candidates(config, modes)
    scores = np.zeros((len(candidates), len(frame)), np.float64)
    for j, row in enumerate(frame.itertuples(index=False)):
        records, probability = _probability_and_matches(row, classical, neural)
        # The official implementation aligns pandas rows by their index while
        # assigning predictions. A one-image slice must use the same index.
        solution = evaluator.solution.iloc[[j]].reset_index(drop=True).copy()
        for i, (_, cfg) in enumerate(candidates):
            annotation = encode_masks(fuse_instances(records, probability, cfg), (int(row.height), int(row.width)))
            prediction = pd.DataFrame({"image_id": [str(row.image_id)], "annotation": [annotation]})
            # The unmodified official metric is additive over images. Streaming
            # avoids keeping 48 full RLE prediction sets or image masks in RAM.
            scores[i, j] = float(evaluator.official.score(solution.copy(), prediction, "image_id"))
        if (j+1) % 25 == 0 or j+1 == len(frame):
            print(f"Calibration: {j+1}/{len(frame)} images, {len(candidates)} candidates", flush=True)
    table = [{"candidate": i, "mode": mode, **{k: cfg["fusion"][k] for k in ("threshold", "min_area_fraction", "fallback_threshold")},
              "instance_graph": cfg["fusion"]["instance_graph"], "S": float(scores[i].mean())}
             for i, (mode, cfg) in enumerate(candidates)]
    pd.DataFrame(table).to_csv(output / "search.csv", index=False)
    results, selected_indices = [], {}
    for mode in modes:
        indices = [i for i, (m, _) in enumerate(candidates) if m == mode]
        best = max(indices, key=lambda i: table[i]["S"])
        selected_indices[mode] = best
        cfg = candidates[best][1]
        predictions, timings = _predictions(frame, classical, neural, cfg)
        metrics = evaluator.score(predictions)
        if not np.isclose(metrics["S"], table[best]["S"], atol=1e-10):
            raise RuntimeError("Streaming calibration disagrees with full official evaluation.")
        save_run(frame, predictions, output / mode, metrics, cfg, timings)
        results.append({"mode": mode, "candidate": best, **{k: v for k, v in metrics.items() if k != "per_image"}})
    pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v, (dict,list))} for r in results]).to_csv(output / "ablations.csv", index=False)
    selected_mode = args.select_mode or config.get("calibration", {}).get("select_mode", "best")
    if selected_mode == "best":
        chosen = max(selected_indices.values(), key=lambda i: table[i]["S"])
    elif selected_mode in selected_indices:
        chosen = selected_indices[selected_mode]
    else:
        raise ValueError("Selected mode is not among the evaluated ablations.")
    provenance = {
        "split": "val", "n_candidates": len(candidates), "selection_metric": "official S",
        "manifest_sha256": file_hash(args.manifest), "classical_cache": cm, "neural_cache": nm,
        "validation_manifest": str(Path(args.manifest).resolve()),
        "search_sha256": file_hash(output / "search.csv"),
        "notes": ["Each ablation selects its own parameters on the same validation split.",
                  "Scores are validation-selected, not unbiased test estimates.",
                  "Neural checkpoint selected earlier by the fixed neural decoding policy."]}
    chosen_mode, chosen_config = candidates[chosen]
    write_json(output / "calibrated.json", {
        "config": chosen_config, "selected_ablation": chosen_mode, "candidate": chosen,
        "checkpoint_sha256": file_hash(args.checkpoint) if args.checkpoint else None,
        "val_csv_sha256": file_hash(args.manifest), "selection_metric": "official S", "split": "val",
        "validation_S": table[chosen]["S"], "n_candidates": len(candidates),
        "matching_weights": cm.get("matching_weights"),
        "classical_cache_metadata_sha256": file_hash(Path(args.classical_cache) / "metadata.json")})
    provenance["calibrated_sha256"] = file_hash(output / "calibrated.json")
    write_json(output / "calibration_provenance.json", provenance)
    print(f"Selected {chosen_mode}: validation S={table[chosen]['S']:.6f}; test remains unopened.")


def verified_calibration(path, checkpoint=None, validation_manifest=None):
    path = Path(path)
    chosen = read_config(path)
    provenance = read_config(path.parent / "calibration_provenance.json")
    val_path = Path(validation_manifest or provenance["validation_manifest"])
    if (provenance.get("calibrated_sha256") != file_hash(path)
            or provenance.get("search_sha256") != file_hash(path.parent / "search.csv")
            or chosen.get("split") != "val" or provenance.get("split") != "val"
            or chosen.get("val_csv_sha256") != file_hash(val_path)
            or provenance.get("manifest_sha256") != file_hash(val_path)):
        raise ValueError("Calibration provenance or validation manifest changed.")
    if chosen.get("checkpoint_sha256") and (not checkpoint or chosen["checkpoint_sha256"] != file_hash(checkpoint)):
        raise ValueError("Selected configuration belongs to another checkpoint.")
    weights = chosen.get("matching_weights")
    if weights and file_hash(weights["path"]) != weights["sha256"]:
        raise ValueError("Selected matching weights changed.")
    return chosen


def run_cached_evaluation(args):
    chosen = verified_calibration(args.calibrated, args.checkpoint)
    config = chosen["config"]
    if chosen.get("split") != "val" or (args.checkpoint and chosen.get("checkpoint_sha256") != file_hash(args.checkpoint)):
        raise ValueError("Selected configuration/checkpoint provenance mismatch.")
    frame, classical, neural, _, _ = _cache_pair(args, config, config["mode"] != "classical")
    if set(frame.split) == {"diagnostic"} and not args.allow_diagnostic:
        raise ValueError("Supplemental diagnostic needs explicit permission in the command.")
    if set(frame.split) == {"diagnostic"}:
        from .supplemental import validate_diagnostic_manifest
        validate_diagnostic_manifest(args.manifest, frame, args.data_root)
    verify_manifest_files(frame, args.data_root)
    predictions, timings = _predictions(frame, classical, neural, config)
    result = OfficialEvaluator(frame, args.data_root).score(predictions)
    result["evaluation_scope"] = "supplemental_domain_diagnostic" if set(frame.split) == {"diagnostic"} else "development"
    result["selection_allowed"] = False if set(frame.split) == {"diagnostic"} else True
    result["class_counts"] = {"authentic": int((frame.label == 0).sum()), "forged": int((frame.label == 1).sum())}
    result["authentic_false_positive_rate_estimable"] = bool((frame.label == 0).any())
    save_run(frame, predictions, args.output_dir, result, config, timings)


def run_prepare(args):
    from .supplemental import prepare_supplemental
    frames = []
    for split in ("train", "val", "test"):
        path = args.split_dir / f"{split}.csv"
        frame = load_manifest(path)
        assert_partition(frame, path, split)
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    audit_splits(combined)
    inventory = load_manifest(args.split_dir / "manifest.csv")
    pd.testing.assert_frame_equal(combined.sort_values("image_id").reset_index(drop=True),
                                  inventory.sort_values("image_id").reset_index(drop=True), check_dtype=False)
    for frame in frames[:2]:
        verify_manifest_files(frame, args.data_root)
    if (args.data_root / "supplemental_images").is_dir() and (args.data_root / "supplemental_masks").is_dir():
        prepare_supplemental(args.data_root, args.split_dir, args.output_dir, args.seed)
    elif args.require_supplemental:
        raise FileNotFoundError("Supplemental data missing. Extract the supplied supplemental folders first.")
    else:
        write_json(args.output_dir / "unavailable.json", {
            "diagnostic_images": 0, "status": "not_available", "selection_allowed": False,
            "note": "No domain diagnosis performed. Extract supplemental folders and prepare a new protocol before interpreting domain performance."})
        print("Supplemental folders absent: domain diagnostic will be skipped, not treated as a measured result.")
    print("Frozen splits audited. Test image/mask contents were not opened.")


def run_probe(args):
    import torch
    from .neural import build_model, configure_encoder_trainability, select_device
    from .training import segmentation_loss
    config = read_config(args.config)
    device = select_device(args.device)
    if device.type == "cuda" and torch.cuda.device_count() != 1:
        raise RuntimeError("The memory probe expects exactly one allocated visible GPU.")
    torch.manual_seed(42)
    model = build_model(config, pretrained=False).to(device)
    cfg = config["training"]
    state = configure_encoder_trainability(model, cfg, int(cfg.get("warmup_epochs", 3)))
    model.train()
    size = int(config["model"]["input_size"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    pixels = torch.zeros((int(cfg["batch_size"]), 3, size, size), device=device)
    target = torch.zeros((len(pixels), 1, size, size), device=device)
    target[:, :, size//4:size//2, size//4:size//2] = 1
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        logits = model(pixels)
        loss = segmentation_loss(logits, target, torch.ones_like(target))
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    write_json(args.output, {"synthetic_memory_probe": True, "pretrained_weights_used": False,
                             "device": str(device), "input_shape": list(pixels.shape),
                             "trainability": state, "seconds": time.perf_counter() - start,
                             "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                             "note": "Single synthetic forward/backward; not a training result or full dataloader/optimizer memory measurement."})


def run_profile(args):
    config = read_config(args.config)
    frame = load_manifest(args.manifest)
    guard_manifest(frame)
    if args.samples < 1:
        raise ValueError("Profiling sample count must be positive.")
    selected = frame.sample(n=min(len(frame), args.samples), random_state=42).sort_index()
    from .hybrid import HybridPredictor
    predictor = HybridPredictor(config, args.checkpoint, args.device)
    elapsed, shapes = [], []
    try:
        import torch
        cuda = args.device != "cpu" and torch.cuda.is_available()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        torch, cuda = None, False
    for row in selected.itertuples(index=False):
        rgb = load_rgb(resolve_path(args.data_root, row.image_path))
        start = time.perf_counter()
        masks = predictor.predict(rgb)
        if cuda:
            torch.cuda.synchronize()
        elapsed.append(time.perf_counter()-start)
        shapes.append({"image_id": row.image_id, "height": rgb.shape[0], "width": rgb.shape[1], "n_predictions": len(masks)})
    write_json(args.output, {"purpose": "bounded_inference_profile_not_accuracy_evaluation", "config": config,
                             "checkpoint_sha256": file_hash(args.checkpoint) if args.checkpoint else None,
                             "n_images": len(selected), "samples": shapes,
                             "inference_seconds_mean": float(np.mean(elapsed)),
                             "inference_seconds_median": float(np.median(elapsed)),
                             "inference_seconds_total": float(sum(elapsed)),
                             "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated() if cuda else 0,
                             "timing_note": "Prototype configuration; first prediction includes warmup. Excludes image loading/RLE/GT; not selected-model throughput."})


def run_freeze(args):
    chosen = verified_calibration(args.calibrated, args.checkpoint, args.split_dir / "val.csv")
    val = args.split_dir / "val.csv"
    if chosen.get("split") != "val" or chosen.get("val_csv_sha256") != file_hash(val):
        raise ValueError("Selection does not belong to the frozen validation split.")
    if chosen["config"]["mode"] != "classical" and not args.checkpoint:
        raise ValueError("Selected neural/hybrid model requires a checkpoint.")
    if chosen.get("checkpoint_sha256") and (not args.checkpoint or chosen["checkpoint_sha256"] != file_hash(args.checkpoint)):
        raise ValueError("Selection and checkpoint disagree.")
    frame = pd.concat([load_manifest(args.split_dir / f"{split}.csv") for split in ("train", "val", "test")], ignore_index=True)
    audit_splits(frame)
    for split in ("train", "val", "test"):
        assert_partition(load_manifest(args.split_dir / f"{split}.csv"), args.split_dir / f"{split}.csv", split)
    inventory = load_manifest(args.split_dir / "manifest.csv")
    pd.testing.assert_frame_equal(frame.sort_values("image_id").reset_index(drop=True), inventory.sort_values("image_id").reset_index(drop=True), check_dtype=False)
    files = [args.calibrated, args.calibrated.parent / "calibration_provenance.json", args.calibrated.parent / "search.csv",
             *sorted((ROOT / "src/forgery").glob("*.py")), ROOT / "pyproject.toml",
             ROOT / "vendor/metric/recodai_f1.py", ROOT / "vendor/metric/provenance.json"]
    files += [args.split_dir / name for name in ("train.csv", "val.csv", "test.csv", "manifest.csv", "split_metadata.json")]
    if args.checkpoint:
        files.append(args.checkpoint)
    if chosen.get("matching_weights"):
        files.append(Path(chosen["matching_weights"]["path"]))
    if args.output.exists():
        raise FileExistsError("Frozen bundle already exists. Preserve it.")
    payload = {"kind": "hybrid_pipeline", "frozen_utc": datetime.now(timezone.utc).isoformat(),
               "selection": chosen, "checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
               "test_csv": str((args.split_dir / "test.csv").resolve()),
               "sha256": {str(Path(p).resolve()): file_hash(p) for p in files}}
    write_json(args.output, payload)
    print(f"Frozen: {args.output}; no test scores computed.")


def verified_bundle(path):
    bundle = read_config(path)
    if bundle.get("kind") != "hybrid_pipeline":
        raise ValueError("Expected a frozen hybrid pipeline bundle.")
    for name, expected in bundle["sha256"].items():
        if file_hash(name) != expected:
            raise ValueError(f"Frozen artifact changed: {name}")
    weights = bundle["selection"].get("matching_weights")
    if weights:
        bundle["selection"]["config"].setdefault("matching", {})["lightglue_weights"] = weights["path"]
    return bundle


def _infer(frame, root, config, checkpoint, device):
    from .hybrid import HybridPredictor
    predictor = HybridPredictor(config, checkpoint=checkpoint, device=device)
    predictions, timings = {}, []
    for i, row in enumerate(frame.itertuples(index=False)):
        image = load_rgb(resolve_path(root, row.image_path))
        start = time.perf_counter()
        masks = predictor.predict(image)
        timings.append(time.perf_counter() - start)
        predictions[str(row.image_id)] = encode_masks(masks, image.shape[:2])
        if (i+1) % 25 == 0 or i+1 == len(frame):
            print(f"Inference: {i+1}/{len(frame)}", flush=True)
    return predictions, {"inference_seconds_mean": float(np.mean(timings)),
                          "inference_seconds_total": float(sum(timings)),
                          "timing_note": "End-to-end model prediction; excludes image loading and RLE. First image includes warmup."}


def run_final(args):
    bundle = verified_bundle(args.bundle)
    manifest = Path(bundle["test_csv"])
    frame = load_manifest(manifest)
    assert_partition(frame, manifest, "test")
    verify_manifest_files(frame, args.data_root)
    # Shared across new hybrid bundles for this split, not just one file name.
    from .holdout import claim_holdout
    marker = claim_holdout(manifest, args.bundle)
    predictions, timings = _infer(frame, args.data_root, bundle["selection"]["config"], bundle.get("checkpoint"), args.device)
    evaluator = OfficialEvaluator(frame, args.data_root)
    output = args.output_dir
    save_run(frame, predictions, output / "pipeline", evaluator.score(predictions), bundle["selection"]["config"], timings)
    authentic = {str(x): "authentic" for x in frame.image_id}
    save_run(frame, authentic, output / "authentic", evaluator.score(authentic))
    source = output / "pipeline/submission.csv"
    if source.exists():
        (output / "predicoes_teste.csv").write_bytes(source.read_bytes())
    else:
        # Some original/forged filenames share a case ID. Keep an unambiguous
        # local evaluation export rather than silently collapsing their rows.
        saved = pd.read_csv(output / "pipeline/predictions.csv", dtype=str, keep_default_na=False)
        # Two-column submission schema with unique local IDs. Original case IDs
        # remain in id_mapping.csv and the complete pipeline/predictions.csv.
        saved[["image_id", "annotation"]].rename(columns={"image_id": "case_id"}).to_csv(output / "predicoes_teste.csv", index=False)
        saved[["image_id", "case_id"]].to_csv(output / "id_mapping.csv", index=False)
    write_json(marker, {"status": "complete", "bundle_sha256": file_hash(args.bundle),
                        "completed_utc": datetime.now(timezone.utc).isoformat()})


def run_predict_images(args):
    """Frozen, label-free inference for a Kaggle image folder; no evaluation."""
    from .data import IMAGE_SUFFIXES
    bundle = verified_bundle(args.bundle)
    folder = args.images.resolve()
    paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError("Image folder must contain files with unique filename stems.")
    if args.output.exists():
        raise FileExistsError("Submission output already exists; preserve it.")
    rows = []
    for path in paths:
        with Image.open(path) as im:
            width, height = im.size
        rows.append({"image_id": path.stem, "case_id": path.stem,
                     "image_path": path.relative_to(folder).as_posix(), "width": width, "height": height})
    frame = pd.DataFrame(rows)
    predictions, timings = _infer(frame, folder, bundle["selection"]["config"], bundle.get("checkpoint"), args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame["annotation"] = frame.image_id.map(predictions)
    frame[["case_id", "annotation"]].to_csv(args.output, index=False)
    write_json(args.output.with_suffix(".provenance.json"), {
        "label_free_inference": True, "evaluation_performed": False, "bundle_sha256": file_hash(args.bundle),
        "images": [{"case_id": p.stem, "sha256": file_hash(p)} for p in paths], **timings})


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=int(os.getenv("SLURM_CPUS_PER_TASK", "4")))
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--data-root", type=Path, required=True)
    prepare.add_argument("--split-dir", type=Path, default=Path("splits"))
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--require-supplemental", action="store_true")
    cache = commands.add_parser("cache")
    cache.add_argument("--data-root", type=Path, required=True)
    cache.add_argument("--manifest", type=Path, required=True)
    cache.add_argument("--config", type=Path, required=True)
    cache.add_argument("--branch", choices=["classical", "neural"], required=True)
    cache.add_argument("--checkpoint", type=Path)
    cache.add_argument("--device", default="auto")
    cache.add_argument("--output-dir", type=Path, required=True)
    cache.add_argument("--from-neural-cache", type=Path)
    cache.add_argument("--allow-diagnostic", action="store_true")
    for name in ("calibrate", "evaluate-cache"):
        command = commands.add_parser(name)
        command.add_argument("--data-root", type=Path, required=True)
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--classical-cache", type=Path, required=True)
        command.add_argument("--neural-cache", type=Path)
        command.add_argument("--checkpoint", type=Path)
        command.add_argument("--output-dir", type=Path, required=True)
        if name == "calibrate":
            command.add_argument("--config", type=Path, required=True)
            command.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
            command.add_argument("--select-mode", choices=["best", *MODES])
        else:
            command.add_argument("--calibrated", type=Path, required=True)
            command.add_argument("--allow-diagnostic", action="store_true")
    analysis = commands.add_parser("analyze")
    analysis.add_argument("--data-root", type=Path, required=True)
    analysis.add_argument("--manifest", type=Path, required=True)
    analysis.add_argument("--predictions", nargs="+", required=True, help="name=predictions.csv")
    analysis.add_argument("--output-dir", type=Path, required=True)
    analysis.add_argument("--allow-diagnostic", action="store_true")
    analysis.add_argument("--bootstrap-draws", type=int, default=2000)
    analysis.add_argument("--max-examples", type=int, default=8)
    analysis.add_argument("--strata-csv", type=Path, help="Optional manual modality/layout labels; template is exported by analyze")
    profile = commands.add_parser("profile")
    profile.add_argument("--data-root", type=Path, required=True)
    profile.add_argument("--manifest", type=Path, required=True)
    profile.add_argument("--config", type=Path, required=True)
    profile.add_argument("--checkpoint", type=Path)
    profile.add_argument("--samples", type=int, default=8)
    profile.add_argument("--device", default="auto")
    profile.add_argument("--output", type=Path, required=True)
    probe = commands.add_parser("probe")
    probe.add_argument("--config", type=Path, required=True)
    probe.add_argument("--device", default="cuda")
    probe.add_argument("--output", type=Path, required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--calibrated", type=Path, required=True)
    freeze.add_argument("--checkpoint", type=Path)
    freeze.add_argument("--split-dir", type=Path, default=Path("splits"))
    freeze.add_argument("--output", type=Path, required=True)
    final = commands.add_parser("final-test")
    final.add_argument("--data-root", type=Path, required=True)
    final.add_argument("--bundle", type=Path, required=True)
    final.add_argument("--output-dir", type=Path, required=True)
    final.add_argument("--device", default="auto")
    predict = commands.add_parser("predict-images", help="Frozen inference over an unlabelled image folder, without evaluation")
    predict.add_argument("--images", type=Path, required=True)
    predict.add_argument("--bundle", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--device", default="auto")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.threads < 1:
        raise ValueError("--threads must be positive.")
    import cv2
    from threadpoolctl import threadpool_limits
    cv2.setNumThreads(args.threads)
    with threadpool_limits(limits=args.threads):
        if args.command == "prepare":
            run_prepare(args)
        elif args.command == "cache":
            cache_evidence(args.data_root, args.manifest, read_config(args.config), args.output_dir,
                           args.branch, args.checkpoint, args.device, args.allow_diagnostic, args.from_neural_cache)
        elif args.command == "calibrate":
            run_calibration(args)
        elif args.command == "evaluate-cache":
            run_cached_evaluation(args)
        elif args.command == "analyze":
            from .diagnostics import run_diagnostics
            paths = {}
            for value in args.predictions:
                name, path = value.split("=", 1)
                if name in paths:
                    raise ValueError("Duplicate prediction method name.")
                paths[name] = Path(path)
            run_diagnostics(args.data_root, args.manifest, paths, args.output_dir,
                             bootstrap_draws=args.bootstrap_draws, max_examples=args.max_examples,
                             allow_diagnostic=args.allow_diagnostic, strata_csv=args.strata_csv)
        elif args.command == "profile":
            run_profile(args)
        elif args.command == "probe":
            run_probe(args)
        elif args.command == "freeze":
            run_freeze(args)
        elif args.command == "final-test":
            run_final(args)
        elif args.command == "predict-images":
            run_predict_images(args)


if __name__ == "__main__":
    main()
