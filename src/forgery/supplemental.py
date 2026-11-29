"""An immutable, separate domain diagnostic from the supplied supplemental data.

This does not add images to training or replace the 70/15/15 CSVs.  Overlap
checks use IDs and hashes in the frozen inventory, including the reserved test
rows, without opening any original training/validation/test image or mask.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from .data import IMAGE_SUFFIXES, _pixel_sha256, _sha256, _UnionFind, audit_splits, load_instance_masks, load_manifest, load_rgb, resolve_path


def validate_diagnostic_manifest(manifest_path: Path | str, frame: pd.DataFrame | None = None,
                                 data_root: Path | str | None = None) -> dict:
    """Verify an explicit supplemental diagnostic and its preparation seal.

    Optional ``data_root`` also verifies supplied mask bytes for authentic
    diagnostic entries, whose verified empty masks are omitted from mask_path
    to stay compatible with the ordinary manifest integrity checker.
    """
    path = Path(manifest_path)
    frame = load_manifest(path) if frame is None else frame
    provenance = path.parent / "provenance.json"
    meta = json.loads(provenance.read_text(encoding="utf-8")) if provenance.is_file() else {}
    if ("split" not in frame or set(frame.split.astype(str)) != {"diagnostic"}
            or "source" not in frame or set(frame.source.astype(str)) != {"supplemental"}
            or meta.get("purpose") != "separate_domain_diagnostic_only"
            or meta.get("selection_allowed") is not False or meta.get("training_allowed") is not False
            or meta.get("diagnostic_images") != len(frame)
            or meta.get("output_sha256", {}).get(path.name) != _sha256(path)):
        raise ValueError("Explicit domain diagnostic requires unchanged preparation provenance and CSV.")
    frozen_hashes = meta.get("frozen_split_sha256", {})
    if (set(frozen_hashes) != {"train.csv", "val.csv", "test.csv", "manifest.csv"}
            or any(len(str(value)) != 64 for value in frozen_hashes.values())):
        raise ValueError("Supplemental preparation provenance lacks the frozen split hashes.")
    # The CSV seal remains portable. When its original split directory is
    # available, reject later mutations there as well, without reading test GT.
    registered = meta.get("frozen_split_directory")
    split_root = Path(registered).expanduser() if registered else None
    if split_root is not None and split_root.is_dir():
        for name, digest in frozen_hashes.items():
            path_to_check = split_root / name
            if not path_to_check.is_file() or _sha256(path_to_check) != digest:
                raise ValueError(f"Frozen partition changed since supplemental preparation: {name}")
        meta = {**meta, "frozen_split_recheck": "passed"}
    else:
        meta = {**meta, "frozen_split_recheck": "unavailable_original_directory; recorded hashes retained"}
    if data_root is not None:
        if not {"provided_mask_path", "provided_mask_sha256"}.issubset(frame):
            raise ValueError("Prepared supplemental manifest lacks provided mask integrity columns.")
        for row in frame.itertuples(index=False):
            if _sha256(resolve_path(data_root, row.provided_mask_path)) != row.provided_mask_sha256:
                raise ValueError(f"Supplied supplemental mask changed: {row.image_id}")
    return meta


def prepare_supplemental(data_root: Path | str, split_dir: Path | str,
                         output_dir: Path | str, seed: int = 42) -> dict:
    """Inventory supplied images and write ``diagnostic.csv`` after exclusions.

    Any supplemental group sharing a case ID, encoded file hash, or decoded RGB
    pixel hash with *any* frozen partition is excluded.  ``split='diagnostic'``
    is intentional: ordinary train/validation commands must not consume this
    manifest silently.  Repeated calls verify their fingerprint rather than
    replacing an existing different diagnostic.  Missing supplemental masks
    fail explicitly; absence of annotation is not inferred as authenticity.
    """
    data_root = Path(data_root).expanduser().resolve()
    split_dir, output_dir = Path(split_dir).resolve(), Path(output_dir).resolve()
    inventory_path = split_dir / "manifest.csv"
    frozen = load_manifest(inventory_path)
    if "split" not in frozen or not set(frozen.split).issubset({"train", "val", "test"}):
        raise ValueError("Frozen inventory must identify the train/val/test partitions.")
    audit_splits(frozen)
    for column in ("sha256", "pixel_sha256"):
        if column not in frozen or not frozen[column].astype(str).str.fullmatch(r"[0-9a-f]{64}").all():
            raise ValueError(f"Frozen inventory needs valid {column}; recreate the original inventory explicitly.")
    # Assert that the saved partition lists really agree with the inventory.
    split_hashes = {"manifest.csv": _sha256(inventory_path)}
    for partition in ("train", "val", "test"):
        path = split_dir / f"{partition}.csv"
        part = load_manifest(path)
        if "split" not in part or set(part.split) != {partition}:
            raise ValueError(f"Unexpected partition in {path}")
        try:
            pd.testing.assert_frame_equal(
                part.sort_values("image_id").reset_index(drop=True),
                frozen[frozen.split == partition].sort_values("image_id").reset_index(drop=True), check_dtype=False)
        except AssertionError as exc:
            raise ValueError("Partition CSVs differ from the frozen inventory.") from exc
        split_hashes[path.name] = _sha256(path)

    images_dir = resolve_path(data_root, "supplemental_images")
    masks_dir = resolve_path(data_root, "supplemental_masks")
    if not images_dir.is_dir() or not masks_dir.is_dir():
        raise FileNotFoundError("Expected supplemental_images/ and supplemental_masks/ supplied by the competition.")
    images = sorted(p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError("No supplemental images found.")
    rows = []
    for path in images:
        resolve_path(data_root, path)
        relative = path.relative_to(images_dir)
        mask_path = masks_dir / relative.with_suffix(".npy")
        if not mask_path.is_file():
            raise FileNotFoundError(f"Supplemental image has no verified annotation: {relative}")
        resolve_path(data_root, mask_path)
        rgb = load_rgb(path)
        h, w = rgb.shape[:2]
        masks = load_instance_masks(mask_path, h, w)
        rows.append({
            "image_id": "diagnostic:supplemental:" + relative.with_suffix("").as_posix(),
            "case_id": path.stem, "image_path": path.relative_to(data_root).as_posix(),
            "mask_path": mask_path.relative_to(data_root).as_posix() if masks else "",
            "label": int(bool(masks)), "width": w, "height": h,
            "sha256": _sha256(path), "pixel_sha256": _pixel_sha256(rgb),
            "mask_sha256": _sha256(mask_path) if masks else "",
            "provided_mask_path": mask_path.relative_to(data_root).as_posix(),
            "provided_mask_sha256": _sha256(mask_path), "source": "supplemental", "split": "diagnostic",
        })
    supplemental = pd.DataFrame(rows)
    if supplemental.image_id.duplicated().any():
        raise ValueError("Supplemental image IDs are not unique.")
    uf = _UnionFind(len(supplemental))
    for column in ("case_id", "pixel_sha256", "sha256"):
        seen = {}
        for i, value in enumerate(supplemental[column]):
            if value in seen:
                uf.union(i, seen[value])
            else:
                seen[value] = i
    supplemental["group_id"] = [f"supplemental:g{uf.find(i):06d}" for i in range(len(supplemental))]
    lookup = {}
    for column in ("case_id", "pixel_sha256", "sha256"):
        mapping = {}
        for value, partition in zip(frozen[column].astype(str), frozen.split):
            mapping.setdefault(value, set()).add(str(partition))
        lookup[column] = mapping
    group_reasons = {}
    for row in supplemental.itertuples(index=False):
        for column in ("case_id", "pixel_sha256", "sha256"):
            for partition in lookup[column].get(str(getattr(row, column)), ()):
                group_reasons.setdefault(row.group_id, set()).add(f"{column}:{partition}")
    supplemental["exclusion_reason"] = supplemental.group_id.map(
        lambda group: ";".join(sorted(group_reasons.get(group, ()))))
    included = supplemental[supplemental.exclusion_reason == ""].drop(columns="exclusion_reason").copy()
    excluded = supplemental[supplemental.exclusion_reason != ""].copy()

    stable_payload = {"seed": int(seed), "split_hashes": split_hashes,
                      "inventory": supplemental.to_dict(orient="records")}
    fingerprint = hashlib.sha256(json.dumps(stable_payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    summary = {
        "schema_version": 1, "purpose": "separate_domain_diagnostic_only", "selection_allowed": False,
        "training_allowed": False, "seed": int(seed), "input_images": len(supplemental),
        "diagnostic_images": len(included), "diagnostic_groups": int(included.group_id.nunique()),
        "excluded_images": len(excluded), "fingerprint": fingerprint, "frozen_split_sha256": split_hashes,
        "frozen_split_directory": str(split_dir),
        "notes": [
            "Original train/validation/test CSVs are unchanged. Test image pixels and masks were not read.",
            "An entire supplemental group is excluded for any case/file/pixel collision with a frozen partition.",
            "This diagnostic is not a final holdout score and is not used for training or hyperparameter selection.",
            "Changing its role requires an explicit new protocol and a new output directory before model selection.",
            "This procedure detects exact/case overlaps, not semantic near-duplicates or shared article origin.",
        ],
    }
    outputs = {"inventory.csv": supplemental, "diagnostic.csv": included, "excluded.csv": excluded}
    summary["output_sha256"] = {name: hashlib.sha256(frame.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()
                                for name, frame in outputs.items()}
    output_dir.mkdir(parents=True, exist_ok=True)
    provenance_path = output_dir / "provenance.json"
    if provenance_path.exists():
        saved = json.loads(provenance_path.read_text(encoding="utf-8"))
        if saved.get("fingerprint") != fingerprint:
            raise FileExistsError("Supplemental diagnostic changed; preserve it and choose a new output directory.")
        for filename, frame in outputs.items():
            expected = frame.to_csv(index=False, lineterminator="\n")
            if not (output_dir / filename).is_file() or (output_dir / filename).read_text(encoding="utf-8") != expected:
                raise ValueError(f"Saved supplemental diagnostic was modified: {filename}")
        return saved
    if any((output_dir / name).exists() for name in outputs):
        raise FileExistsError("Unversioned supplemental output already exists; use a new directory.")
    for filename, frame in outputs.items():
        frame.to_csv(output_dir / filename, index=False, lineterminator="\n")
    provenance_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return summary
