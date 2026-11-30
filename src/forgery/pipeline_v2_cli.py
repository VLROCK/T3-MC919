"""Native-panel V2: existing checkpoints, bounded ablations, sealed diagnostics."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .cli import assert_partition, file_hash, read_config, save_run, write_json
from .data import audit_splits, load_manifest
from .metrics import OfficialEvaluator, encode_masks
from .evidence import json_hash
from .v2_evidence import (cache_v2, guarded_frame, implementation_hashes,
                          implementation_files, load_v2_cache, read_v2_entry, serializable, text_assets)


def named_paths(values):
    result = {}
    for value in values or []:
        name, separator, path = value.partition("=")
        if not separator or not name or name in result or name not in {"cnn", "vit", "dino"}:
            raise ValueError("Use unique cnn=PATH, vit=PATH or dino=PATH entries.")
        if not Path(path).exists():
            raise FileNotFoundError(path)
        result[name] = Path(path)
    return result


def candidates(config, backbones):
    """38 candidates for three checkpoints, including fair neural grouping controls."""
    base = copy.deepcopy(config)
    base["method"], base["version"] = "hybrid_v2", 2
    for graph in (True, False):
        value = copy.deepcopy(base); value["mode"] = "classical"
        value.setdefault("fusion", {}).update(instance_graph=graph, associate_fragments=graph, fallback_policy="disabled")
        yield f"classical{'_ungrouped' if not graph else ''}", None, value
    for backbone in backbones:
        # .7 recovers the earlier CNN/ViT operating point; .8 was DINO's best
        # earlier neural threshold. Source/destination may be disconnected, so
        # components alone would unfairly force a worse instance representation.
        for threshold in (.7, .8):
            for area in (.0001, .001):
                for grouping in ("components", "panel"):
                    value = copy.deepcopy(base); value["mode"] = "neural"
                    value.setdefault("fusion", {}).update(threshold=threshold, min_area_fraction=area,
                        fallback_policy="unmatched", instance_graph=True, associate_fragments=True, fallback_grouping=grouping)
                    yield f"{backbone}_neural_t{threshold}_a{area}_g{grouping}", backbone, value
        for area in (.0001, .001):
            value = copy.deepcopy(base); value["mode"] = "hybrid"
            value.setdefault("fusion", {}).update(threshold=.8, min_area_fraction=area,
                                                   fallback_policy="disabled", instance_graph=True, associate_fragments=True)
            yield f"{backbone}_hybrid_a{area}", backbone, value
        for label, graph, fallback in (("fallback", True, "unmatched"), ("ungrouped", False, "disabled")):
            value = copy.deepcopy(base); value["mode"] = "hybrid"
            value.setdefault("fusion", {}).update(threshold=.8, min_area_fraction=.0001, instance_graph=graph, associate_fragments=graph,
                                                   fallback_policy=fallback, fallback_threshold=.95)
            yield f"{backbone}_hybrid_{label}", backbone, value


def _score_image(evaluator, annotation, prediction, shape):
    if annotation == "authentic" or prediction == "authentic":
        return float(annotation == prediction)
    return float(evaluator.official.evaluate_single_image(annotation, prediction, shape))


def cached_predictions(frame, classical, neural, config):
    from .hybrid_v2 import fuse_v2
    predictions, diagnostics = {}, []
    for row in frame.itertuples(index=False):
        shape = int(row.height), int(row.width)
        records, _, context = read_v2_entry(classical[str(row.image_id)], shape)
        probability = read_v2_entry(neural[str(row.image_id)], shape)[1] if neural else None
        started = time.perf_counter()
        masks, diagnostic = fuse_v2(records, probability, config, context)
        predictions[str(row.image_id)] = encode_masks(masks, shape)
        diagnostics.append({"image_id": str(row.image_id), "n_predictions": len(masks),
                            "fusion_seconds": time.perf_counter()-started, **serializable(diagnostic)})
    return predictions, diagnostics


def calibrate(args):
    frame = guarded_frame(args.manifest, args.data_root)
    assert_partition(frame, args.manifest, "val")
    checkpoints, neural_dirs = named_paths(args.checkpoint), named_paths(args.neural_cache)
    if set(checkpoints) != set(neural_dirs):
        raise ValueError("Checkpoint and neural-cache names must agree.")
    config = read_config(args.config)
    _, classical, cm = load_v2_cache(args.classical_cache, args.manifest, config, "classical", data_root=args.data_root)
    neural, metadata = {}, {}
    for name in checkpoints:
        _, neural[name], metadata[name] = load_v2_cache(neural_dirs[name], args.manifest, config, "neural", checkpoints[name], args.data_root)
        dependency = metadata[name].get("classical_layout_metadata_sha256")
        if dependency and dependency != file_hash(args.classical_cache/"metadata.json"):
            raise ValueError("Neural evidence used a different classical layout cache.")
    output = args.output_dir
    if (output/"selected.json").exists():
        raise FileExistsError("Preserve the completed calibration run; select a new output directory.")
    if output.exists() and any(output.iterdir()) and not (output/"progress.json").exists():
        raise FileExistsError("Nonempty calibration directory has no valid progress seal.")
    output.mkdir(parents=True, exist_ok=True)
    evaluator = OfficialEvaluator(frame, args.data_root)
    choices = list(candidates(config, checkpoints))
    totals = np.zeros(len(choices), float)
    signature = {"manifest_sha256": file_hash(args.manifest), "source_hashes": implementation_hashes(),
                 "candidates_sha256": json_hash(choices), "classical_cache_sha256": file_hash(args.classical_cache/"metadata.json"),
                 "neural_cache_sha256": {name:file_hash(path/"metadata.json") for name,path in neural_dirs.items()}}
    next_image = 0
    progress = output/"progress.json"
    if progress.exists():
        old = read_config(progress)
        if old.get("signature") != signature:
            raise ValueError("Calibration progress differs from this exact experiment.")
        totals = np.asarray(old["totals"], float)
        next_image = int(old["next_image"])
        if totals.shape != (len(choices),) or not np.isfinite(totals).all() or not 0 <= next_image <= len(frame):
            raise ValueError("Invalid calibration progress.")
    else:
        write_json(progress, {"signature": signature, "totals": totals.tolist(), "next_image": 0})
    # Extract/decompress each image once, rather than once per candidate.
    from .hybrid_v2 import fuse_v2
    for i, (row, truth) in enumerate(zip(frame.itertuples(index=False), evaluator.solution.itertuples(index=False)), 1):
        if i <= next_image:
            continue
        shape = int(row.height), int(row.width)
        records, _, context = read_v2_entry(classical[str(row.image_id)], shape)
        probabilities = {name: read_v2_entry(paths[str(row.image_id)], shape)[1] for name, paths in neural.items()}
        for j, (_, backbone, candidate) in enumerate(choices):
            masks, _ = fuse_v2(records, probabilities.get(backbone), candidate, context)
            prediction = encode_masks(masks, shape)
            totals[j] += _score_image(evaluator, truth.annotation, prediction, truth.shape)
        write_json(progress, {"signature": signature, "totals": totals.tolist(), "next_image": i})
        if i % 20 == 0 or i == len(frame):
            print(f"V2 calibration: {i}/{len(frame)} x {len(choices)} candidates", flush=True)
    rows = [{"candidate": j, "variant": name, "backbone": backbone or "none", "S": float(totals[j]/len(frame))}
            for j, (name, backbone, _) in enumerate(choices)]
    pd.DataFrame(rows).to_csv(output / "search.csv", index=False)
    # Export one winner per backbone plus classical, with independent validation selection.
    winners = {}
    for key in [None, *checkpoints]:
        indexes = [i for i, (_, backbone, _) in enumerate(choices) if backbone == key]
        winners[key or "classical"] = max(indexes, key=lambda i: rows[i]["S"])
    ablations = []
    for label, selected in winners.items():
        name, backbone, cfg = choices[selected]
        predictions, diagnostics = cached_predictions(frame, classical, neural.get(backbone), cfg)
        metrics = evaluator.score(predictions)
        if not np.isclose(metrics["S"], rows[selected]["S"], atol=1e-10):
            raise RuntimeError("V2 streamed score differs from the full official evaluator.")
        save_run(frame, predictions, output / label, metrics, cfg)
        write_json(output / label / "diagnostics.json", diagnostics)
        ablations.append({"variant": label, "selected_candidate": name, **{k:v for k,v in metrics.items() if not isinstance(v, (dict,list))}})
    pd.DataFrame(ablations).to_csv(output / "ablations.csv", index=False)
    best = max(range(len(choices)), key=lambda j: rows[j]["S"])
    name, backbone, cfg = choices[best]
    selected = {"kind": "native_panel_v2_selection", "schema_version": 2, "config": cfg,
                "variant": name, "backbone": backbone, "split": "val", "validation_S": rows[best]["S"],
                "n_candidates": len(choices), "val_csv_sha256": file_hash(args.manifest),
                "validation_manifest": str(args.manifest.resolve()),
                "checkpoint_sha256": file_hash(checkpoints[backbone]) if backbone else None,
                "checkpoint": str(checkpoints[backbone].resolve()) if backbone else None,
                "text_model": text_assets(cfg),
                "source_hashes": implementation_hashes(), "search_sha256": file_hash(output / "search.csv"),
                "classical_cache_metadata_sha256": file_hash(args.classical_cache / "metadata.json"),
                "neural_cache_metadata_sha256": {key: file_hash(path / "metadata.json") for key,path in neural_dirs.items()},
                "selection_scope": "Validation only; diagnostic sets and Kaggle scores never enter this search."}
    selected["validation_winners"] = {
        key: {"variant": choices[index][0], "backbone": choices[index][1], "config": choices[index][2],
              "validation_S": rows[index]["S"],
              "checkpoint": str(checkpoints[key].resolve()) if key in checkpoints else None,
              "checkpoint_sha256": file_hash(checkpoints[key]) if key in checkpoints else None}
        for key, index in winners.items()}
    write_json(output / "selected.json", selected)
    write_json(output / "provenance.json", {"selected_sha256": file_hash(output / "selected.json"),
               "source_hashes": implementation_hashes(), "calibration_config_sha256": file_hash(args.config)})
    print(f"Selected {name}: validation S={rows[best]['S']:.6f}; holdout remains unopened.")


def verified_selection(path, checkpoint=None):
    path = Path(path)
    value = read_config(path)
    provenance = read_config(path.parent / "provenance.json")
    if (value.get("kind") != "native_panel_v2_selection" or value.get("split") != "val"
            or value.get("source_hashes") != implementation_hashes()
            or provenance.get("selected_sha256") != file_hash(path)
            or value.get("search_sha256") != file_hash(path.parent / "search.csv")):
        raise ValueError("V2 selection provenance changed.")
    weight = checkpoint or value.get("checkpoint")
    if file_hash(value["validation_manifest"]) != value["val_csv_sha256"]:
        raise ValueError("Frozen validation manifest changed after V2 selection.")
    if value.get("checkpoint_sha256") and (not weight or file_hash(weight) != value["checkpoint_sha256"]):
        raise ValueError("Wrong V2 checkpoint.")
    if value.get("text_model") != text_assets(value["config"]):
        raise ValueError("Selected text detector changed.")
    return value, Path(weight) if weight else None


def evaluate(args):
    selected, checkpoint = verified_selection(args.selected)
    chosen = selected if args.variant == "selected" else selected["validation_winners"][args.variant]
    checkpoint = args.checkpoint or chosen.get("checkpoint")
    if chosen.get("checkpoint_sha256") and (not checkpoint or file_hash(checkpoint) != chosen["checkpoint_sha256"]):
        raise ValueError("Diagnostic variant belongs to another checkpoint.")
    config = chosen["config"]
    frame, classical, _ = load_v2_cache(args.classical_cache, args.manifest, config, "classical",
                                       data_root=args.data_root, allow_diagnostic=True)
    if set(frame.split) != {"diagnostic"}:
        raise ValueError("Use evaluate only for sealed diagnostics, never the local test.")
    neural = None
    if config["mode"] != "classical":
        _, neural, neural_metadata = load_v2_cache(args.neural_cache, args.manifest, config, "neural", checkpoint,
                                     args.data_root, allow_diagnostic=True)
        dependency = neural_metadata.get("classical_layout_metadata_sha256")
        if dependency and dependency != file_hash(args.classical_cache/"metadata.json"):
            raise ValueError("Diagnostic neural cache used a different layout.")
    seal = args.output_dir/"result_provenance.json"
    expected_seal = {"selection_sha256": file_hash(args.selected), "manifest_sha256": file_hash(args.manifest), "variant": args.variant}
    if seal.exists():
        previous = read_config(seal)
        if (any(previous.get(k) != v for k,v in expected_seal.items())
                or previous.get("metrics_sha256") != file_hash(args.output_dir/"metrics.json")
                or previous.get("predictions_sha256") != file_hash(args.output_dir/"predictions.csv")):
            raise ValueError("Existing diagnostic result changed.")
        print(f"Verified existing diagnostic: {args.output_dir}")
        return
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Preserve partial diagnostic results; investigate before retrying.")
    predictions, diagnostics = cached_predictions(frame, classical, neural, config)
    metrics = OfficialEvaluator(frame, args.data_root).score(predictions)
    if not frame.label.astype(int).eq(0).any():
        metrics["authentic_false_positive_rate"] = None
    metrics.update(selection_allowed=False, training_allowed=False, diagnostic_only=True, variant=args.variant)
    save_run(frame, predictions, args.output_dir, metrics, config)
    write_json(args.output_dir / "diagnostics.json", diagnostics)
    write_json(seal, {**expected_seal, "metrics_sha256": file_hash(args.output_dir/"metrics.json"),
                      "predictions_sha256": file_hash(args.output_dir/"predictions.csv")})
    print(json.dumps({k:v for k,v in metrics.items() if k != "per_image"}, indent=2))


def freeze(args):
    selected, checkpoint = verified_selection(args.selected)
    val = args.split_dir / "val.csv"
    if selected["val_csv_sha256"] != file_hash(val):
        raise ValueError("Selection belongs to another validation partition.")
    files = [args.selected, args.selected.parent / "provenance.json", args.selected.parent / "search.csv"]
    for name in ("train", "val", "test"):
        path = args.split_dir / f"{name}.csv"
        assert_partition(load_manifest(path), path, name)
        files.append(path)
    audit_splits(pd.concat([load_manifest(args.split_dir/f"{name}.csv") for name in ("train", "val", "test")]))
    inventory = load_manifest(args.split_dir/"manifest.csv")
    pd.testing.assert_frame_equal(pd.concat([load_manifest(args.split_dir/f"{name}.csv") for name in ("train", "val", "test")]).sort_values("image_id").reset_index(drop=True),
                                  inventory.sort_values("image_id").reset_index(drop=True), check_dtype=False)
    files.extend([args.split_dir/"manifest.csv", args.split_dir/"split_metadata.json"])
    if checkpoint:
        files.append(checkpoint)
    if selected.get("text_model"):
        files.append(Path(selected["text_model"]["path"]))
    files.extend(implementation_files().values())
    if args.output.exists():
        raise FileExistsError("Preserve the existing frozen V2 bundle.")
    write_json(args.output, {"kind": "frozen_native_panel_v2", "selection": selected,
               "checkpoint": str(checkpoint.resolve()) if checkpoint else None,
               "test_csv": str((args.split_dir/"test.csv").resolve()),
               "sha256": {str(path.resolve()): file_hash(path) for path in files}})


def final_test(args):
    from .data import load_rgb, resolve_path, verify_manifest_files
    from .hybrid_v2 import V2Predictor
    from .holdout import claim_holdout
    bundle = read_config(args.bundle)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Preserve the existing final-test output.")
    if bundle.get("kind") != "frozen_native_panel_v2":
        raise ValueError("Expected a frozen V2 bundle.")
    for path, expected in bundle["sha256"].items():
        if file_hash(path) != expected:
            raise ValueError("Frozen artifact changed.")
    manifest = Path(bundle["test_csv"])
    frame = load_manifest(manifest)
    assert_partition(frame, manifest, "test")
    verify_manifest_files(frame, args.data_root)
    marker = claim_holdout(manifest, args.bundle)
    predictor = V2Predictor(bundle["selection"]["config"], bundle.get("checkpoint"), args.device)
    predictions = {}
    for row in frame.itertuples(index=False):
        image = load_rgb(resolve_path(args.data_root, row.image_path))
        predictions[str(row.image_id)] = encode_masks(predictor.predict(image), image.shape[:2])
    evaluator = OfficialEvaluator(frame, args.data_root)
    save_run(frame, predictions, args.output_dir / "pipeline", evaluator.score(predictions), bundle["selection"]["config"])
    authentic = {str(row.image_id): "authentic" for row in frame.itertuples(index=False)}
    save_run(frame, authentic, args.output_dir / "authentic", evaluator.score(authentic))
    saved = pd.read_csv(args.output_dir/"pipeline/predictions.csv", dtype=str, keep_default_na=False)
    saved[["image_id", "annotation"]].rename(columns={"image_id": "case_id"}).to_csv(args.output_dir/"predicoes_teste.csv", index=False)
    saved[["image_id", "case_id"]].to_csv(args.output_dir/"id_mapping.csv", index=False)
    write_json(marker, {"status": "complete", "bundle_sha256": file_hash(args.bundle)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--data-root", type=Path, required=True)
    prepare.add_argument("--split-dir", type=Path, default=Path("splits"))
    prepare.add_argument("--output-dir", type=Path, required=True)
    cache = commands.add_parser("cache")
    for p in (cache, commands.add_parser("calibrate"), commands.add_parser("evaluate")):
        p.add_argument("--data-root", type=Path, required=True)
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--output-dir", type=Path, required=True)
        if p.prog.endswith("cache"):
            p.add_argument("--config", type=Path, required=True)
            p.add_argument("--branch", choices=("classical", "neural"), required=True)
            p.add_argument("--checkpoint", type=Path)
            p.add_argument("--device", default="cpu")
            p.add_argument("--allow-diagnostic", action="store_true")
            p.add_argument("--classical-context-cache", type=Path)
        else:
            p.add_argument("--classical-cache", type=Path, required=True)
            if p.prog.endswith("calibrate"):
                p.add_argument("--config", type=Path, required=True)
                p.add_argument("--checkpoint", action="append", default=[])
                p.add_argument("--neural-cache", action="append", default=[])
            else:
                p.add_argument("--selected", type=Path, required=True)
                p.add_argument("--checkpoint", type=Path)
                p.add_argument("--neural-cache", type=Path)
                p.add_argument("--variant", choices=("selected", "classical", "cnn", "vit", "dino"), default="selected")
    p = commands.add_parser("freeze")
    p.add_argument("--selected", type=Path, required=True)
    p.add_argument("--split-dir", type=Path, default=Path("splits"))
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("final-test")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.threads < 1:
        raise ValueError("Positive thread limit required.")
    import cv2
    cv2.setNumThreads(args.threads)
    if args.command == "prepare":
        from .supplemental import prepare_supplemental
        from .v2_controls import prepare_controls
        parts = [load_manifest(args.split_dir / f"{name}.csv") for name in ("train", "val", "test")]
        for name, frame in zip(("train", "val", "test"), parts):
            assert_partition(frame, args.split_dir / f"{name}.csv", name)
        audit_splits(pd.concat(parts, ignore_index=True))
        pd.testing.assert_frame_equal(pd.concat(parts).sort_values("image_id").reset_index(drop=True),
            load_manifest(args.split_dir/"manifest.csv").sort_values("image_id").reset_index(drop=True), check_dtype=False)
        # Missing supplemental data are now a hard failure before any expensive run.
        prepare_supplemental(args.data_root, args.split_dir, args.output_dir / "supplemental")
        prepare_controls(args.data_root, args.split_dir / "val.csv", args.output_dir / "negative_control")
    elif args.command == "cache":
        cache_v2(args.data_root, args.manifest, read_config(args.config), args.output_dir, args.branch,
                 args.checkpoint, args.device, args.allow_diagnostic, args.classical_context_cache)
    elif args.command == "calibrate":
        calibrate(args)
    elif args.command == "evaluate":
        evaluate(args)
    elif args.command == "freeze":
        freeze(args)
    elif args.command == "final-test":
        final_test(args)


if __name__ == "__main__":
    main()
