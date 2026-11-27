"""Dataset inventory, safe mask loading and reproducible case-grouped splits.

Only the labelled competition training set is indexed. Paths in CSV files are
relative to ``data_root`` so that the same split can be used on a SLURM cluster.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
PARTITIONS = ("train", "val", "test")
RATIOS = np.array([0.70, 0.15, 0.15], dtype=float)


def resolve_path(data_root: Path | str, value: str | Path) -> Path:
    """Resolve a stored POSIX path, keeping dataset files inside their root."""
    root = Path(data_root).expanduser().resolve()
    path = Path(str(value).replace("\\", "/"))
    resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Dataset path escapes data_root: {value}")
    return resolved


def load_rgb(path: Path | str) -> np.ndarray:
    """Load an image without applying EXIF rotations to its annotation geometry."""
    with Image.open(path) as image:
        image.load()
        return np.array(image.convert("RGB"), dtype=np.uint8)


def _mask_planes(array: np.ndarray, height: int, width: int, path: Path) -> list[np.ndarray]:
    if array.dtype.hasobject or not (np.issubdtype(array.dtype, np.number) or array.dtype == bool):
        raise ValueError(f"Masks must contain numerical or boolean arrays: {path}")
    if not np.isfinite(array).all():
        raise ValueError(f"Mask contains NaN or infinity: {path}")
    if array.ndim == 2:
        if array.shape != (height, width):
            raise ValueError(f"Mask/image dimensions disagree: {path}: {array.shape} vs {(height, width)}")
        values = np.unique(array)
        # A 2-D integer instance-label map is also supported. Common binary
        # encodings 0/1 and 0/255 remain a single instance.
        positive = values[values > 0]
        if np.any(values < 0):
            raise ValueError(f"Negative mask values: {path}")
        if len(positive) <= 1:
            return [array != 0] if len(positive) else []
        if not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f"Non-binary floating-point mask: {path}")
        return [array == value for value in positive]
    if array.ndim != 3:
        raise ValueError(f"Expected HxW, NxHxW or HxWxN masks; found {array.shape}: {path}")
    first = array.shape[1:] == (height, width)
    last = array.shape[:2] == (height, width)
    if first and last:
        raise ValueError(f"Ambiguous mask instance axis in {array.shape}: {path}")
    if first:
        stack = array
    elif last:
        stack = np.moveaxis(array, -1, 0)
    else:
        raise ValueError(f"Mask/image dimensions disagree: {path}: {array.shape} vs {(height, width)}")
    result = []
    for plane in stack:
        values = np.unique(plane)
        if np.any(values < 0) or len(values[values > 0]) > 1:
            raise ValueError(f"Each stacked mask must be binary: {path}")
        if np.any(plane):
            result.append(plane != 0)
    return result


def load_instance_masks(
    path_or_none: Path | str | None, height: int, width: int
) -> list[np.ndarray]:
    """Read annotated instances, preserving disconnected pieces of each plane.

    ``None``, an empty CSV value and NaN mean an authentic image. Numpy pickle
    loading is deliberately disabled. A directory of per-instance ``.npy``
    files is accepted in addition to the competition's stacked ``.npy`` file.
    """
    if path_or_none is None or str(path_or_none).strip().lower() in {"", "nan", "none"}:
        return []
    path = Path(path_or_none)
    if not path.exists():
        raise FileNotFoundError(f"Mask does not exist: {path}")
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() == ".npy")
        if not files:
            raise ValueError(f"No .npy mask files inside {path}")
    else:
        files = [path]
    instances = []
    for mask_file in files:
        if mask_file.suffix.lower() == ".npy":
            array = np.load(mask_file, allow_pickle=False)
        elif mask_file.suffix.lower() in IMAGE_SUFFIXES:
            with Image.open(mask_file) as mask_image:
                array = np.asarray(mask_image)
        else:
            raise ValueError(f"Unsupported mask format: {mask_file}")
        instances.extend(_mask_planes(array, height, width, mask_file))
    return [np.ascontiguousarray(mask, dtype=bool) for mask in instances]


def load_manifest(path: Path | str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"image_id": str, "case_id": str, "group_id": str}, keep_default_na=False)
    required = {"image_id", "case_id", "image_path", "mask_path", "label", "width", "height", "group_id"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    if frame.empty or frame.image_id.duplicated().any():
        raise ValueError("Manifest must be nonempty and image_id must be unique")
    for name in ("label", "width", "height"):
        frame[name] = pd.to_numeric(frame[name], errors="raise").astype(int)
    if not frame.label.isin([0, 1]).all() or (frame[["width", "height"]] <= 0).any().any():
        raise ValueError("Manifest labels must be 0/1 and image dimensions must be positive")
    return frame


def verify_manifest_files(frame: pd.DataFrame, data_root: Path | str) -> None:
    """Verify raw bytes against the immutable dataset inventory before a run.

    This is independent of CSV hashing: an unchanged split file must not hide
    changed images or annotations. Matching file hashes avoid decoding images.
    """
    required = {"image_id", "image_path", "mask_path", "label", "sha256", "mask_sha256"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Manifest lacks integrity columns {sorted(missing)}; generate it with prepare")

    def expected_hash(value, description):
        value = str(value)
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError(f"Missing or invalid SHA256 for {description}; generate the manifest with prepare")
        return value

    for row in frame.itertuples(index=False):
        image_path = resolve_path(data_root, row.image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Manifest image does not exist: {row.image_id}: {image_path}")
        expected = expected_hash(row.sha256, f"image {row.image_id}")
        if _sha256(image_path) != expected:
            raise ValueError(f"Manifest image bytes changed: {row.image_id}: {image_path}")
        if int(row.label):
            if not str(row.mask_path).strip():
                raise ValueError(f"Forged image has no mask path: {row.image_id}")
            mask_path = resolve_path(data_root, row.mask_path)
            if not mask_path.exists():
                raise FileNotFoundError(f"Manifest mask does not exist: {row.image_id}: {mask_path}")
            if mask_path.is_dir():
                mask_files = sorted(mask_path.glob("*.npy"))
                if not mask_files:
                    raise ValueError(f"Manifest mask directory is empty: {row.image_id}: {mask_path}")
                for file in mask_files:
                    resolve_path(data_root, file)
            expected = expected_hash(row.mask_sha256, f"mask {row.image_id}")
            if _sha256(mask_path) != expected:
                raise ValueError(f"Manifest mask bytes changed: {row.image_id}: {mask_path}")
        elif str(row.mask_path).strip() or str(row.mask_sha256).strip():
            raise ValueError(f"Authentic image unexpectedly has a mask path/hash: {row.image_id}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(path.glob("*.npy")) if path.is_dir() else [path]
    for file in files:
        if path.is_dir():
            digest.update(file.name.encode("utf-8"))
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _pixel_sha256(rgb: np.ndarray) -> str:
    digest = hashlib.sha256(np.asarray(rgb.shape, dtype="<i8").tobytes())
    digest.update(rgb.tobytes())
    return digest.hexdigest()


class _UnionFind:
    def __init__(self, size: int):
        self.parents = list(range(size))

    def find(self, item: int) -> int:
        while self.parents[item] != item:
            self.parents[item] = self.parents[self.parents[item]]
            item = self.parents[item]
        return item

    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parents[max(a, b)] = min(a, b)


def _index_training(data_root: Path) -> pd.DataFrame:
    mapping_path = data_root / "case_mapping.csv"
    case_mapping = {}
    if mapping_path.exists():
        mapping = pd.read_csv(mapping_path, dtype=str, keep_default_na=False)
        if not {"image_path", "case_id"}.issubset(mapping.columns):
            raise ValueError("case_mapping.csv needs image_path and case_id columns")
        keys = mapping.image_path.str.replace("\\", "/", regex=False)
        if keys.duplicated().any() or mapping.case_id.str.strip().eq("").any():
            raise ValueError("case_mapping.csv contains duplicate paths or empty case_id values")
        case_mapping = dict(zip(keys, mapping.case_id))
    rows = []
    for class_name, label in (("authentic", 0), ("forged", 1)):
        image_dir = data_root / "train_images" / class_name
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Required training image directory not found: {image_dir}")
        for path in sorted(p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES):
            relative = path.relative_to(data_root).as_posix()
            rgb = load_rgb(path)
            height, width = rgb.shape[:2]
            mask_path = None
            if label:
                candidates = [
                    data_root / "train_masks" / f"{path.stem}.npy",
                    data_root / "train_masks" / path.stem,
                    data_root / "train_masks" / "forged" / f"{path.stem}.npy",
                ]
                found = [candidate for candidate in candidates if candidate.exists()]
                if len(found) != 1:
                    raise ValueError(f"Expected exactly one mask file/directory for {relative}; found {len(found)}")
                mask_path = found[0]
                if not load_instance_masks(mask_path, height, width):
                    raise ValueError(f"Forged image has no nonempty annotated instances: {relative}")
            rows.append({
                "image_id": f"train:{class_name}:{path.relative_to(image_dir).with_suffix('').as_posix()}",
                "case_id": case_mapping.get(relative, path.stem),
                "image_path": relative,
                "mask_path": mask_path.relative_to(data_root).as_posix() if mask_path else "",
                "label": label,
                "width": width,
                "height": height,
                "sha256": _sha256(path),
                "pixel_sha256": _pixel_sha256(rgb),
                "mask_sha256": _sha256(mask_path) if mask_path else "",
            })
    if not rows:
        raise ValueError("No labelled training images were found")
    frame = pd.DataFrame(rows).sort_values("image_id").reset_index(drop=True)
    if frame.image_id.duplicated().any():
        raise ValueError("Image IDs are not unique; check repeated file stems/extensions")
    groups = _UnionFind(len(frame))
    # Case grouping takes priority even for cases with both image classes.
    for key in ("case_id", "pixel_sha256"):
        first_seen = {}
        for i, value in enumerate(frame[key]):
            if value in first_seen:
                groups.union(i, first_seen[value])
            else:
                first_seen[value] = i
    conflicting = frame.groupby("pixel_sha256").label.nunique()
    if (conflicting > 1).any():
        raise ValueError("Identical decoded images have conflicting authentic/forged labels; resolve before splitting")
    frame["group_id"] = [f"g{groups.find(i):06d}" for i in range(len(frame))]
    return frame


def _small_group_split(frame: pd.DataFrame, seed: int) -> np.ndarray:
    """Deterministic greedy fallback when 20 stratified folds are impossible."""
    counts = pd.crosstab(frame.group_id, frame.label).reindex(columns=[0, 1], fill_value=0)
    if len(counts) < 3:
        raise ValueError("At least three independent case/duplicate groups are needed for a three-way split")
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(counts.index.to_numpy()))
    order.sort(key=lambda group: -int(counts.loc[group].sum()))
    targets = RATIOS[:, None] * counts.sum(axis=0).to_numpy()[None, :]
    allocated = np.zeros_like(targets, dtype=float)
    assignments = {}
    for i, group in enumerate(order):
        values = counts.loc[group].to_numpy()
        # Guarantee nonempty splits, including very small development fixtures.
        if i < 3:
            chosen = i
        else:
            costs = []
            for split in range(3):
                trial = allocated.copy()
                trial[split] += values
                costs.append(float(np.sum((trial - targets) ** 2 / np.maximum(targets, 1))))
            chosen = int(np.argmin(costs))
        allocated[chosen] += values
        assignments[group] = PARTITIONS[chosen]
    return frame.group_id.map(assignments).to_numpy()


def audit_splits(frame: pd.DataFrame) -> None:
    """Raise on group, case, duplicate or row leakage across partitions."""
    if frame.image_id.duplicated().any() or set(frame.split) != set(PARTITIONS):
        raise ValueError("Each image must belong to exactly one of three nonempty partitions")
    for name in ("group_id", "case_id", "pixel_sha256", "sha256"):
        if name in frame and (frame.groupby(name).split.nunique() > 1).any():
            raise ValueError(f"Leakage across partitions detected for {name}")


def prepare_data(
    data_root: Path | str, split_dir: Path | str, seed: int = 42
) -> dict:
    """Index training data, freeze a split, and return its metadata.

    Existing split files are never silently replaced. Re-running with identical
    input and seed verifies and reuses them; changes require a new split_dir.
    """
    data_root = Path(data_root).expanduser().resolve()
    split_dir = Path(split_dir).expanduser().resolve()
    frame = _index_training(data_root)
    class_group_counts = frame.groupby("label").group_id.nunique()
    if frame.group_id.nunique() >= 20 and len(class_group_counts) == 2 and int(class_group_counts.min()) >= 20:
        splitter = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
        split = np.full(len(frame), "", dtype=object)
        for fold, (_, indices) in enumerate(splitter.split(frame, frame.label, frame.group_id)):
            split[indices] = "train" if fold < 14 else "val" if fold < 17 else "test"
        method = "StratifiedGroupKFold(n_splits=20), folds 0:14/14:17/17:20"
    else:
        split = _small_group_split(frame, seed)
        method = "deterministic greedy grouped fallback (too few groups for 20 folds)"
    frame["split"] = split
    audit_splits(frame)
    fingerprint_columns = ["image_id", "case_id", "image_path", "mask_path", "label", "width", "height", "sha256", "pixel_sha256", "mask_sha256"]
    fingerprint = hashlib.sha256(frame[fingerprint_columns].to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()
    messages = []
    for partition, target in zip(PARTITIONS, RATIOS):
        subset = frame[frame.split == partition]
        if len(subset) / len(frame) - target > 0.03 or target - len(subset) / len(frame) > 0.03:
            messages.append(f"{partition}: image fraction differs from its target by over 3 percentage points because groups are indivisible")
        if subset.label.nunique() < frame.label.nunique():
            messages.append(f"{partition}: a class is absent; stratification is limited by the available groups")
    metadata = {
        "schema_version": 1,
        "seed": int(seed),
        "method": method,
        "dataset_fingerprint": fingerprint,
        "case_id_source": "case_mapping.csv image_path/case_id when provided; otherwise exact filename stem",
        "grouping": "union of equal case_id and equal SHA256 of decoded RGB pixels plus image dimensions",
        "target_fractions": dict(zip(PARTITIONS, RATIOS.tolist())),
        "total_images": len(frame),
        "total_groups": int(frame.group_id.nunique()),
        "partitions": {
            name: {
                "images": int((frame.split == name).sum()),
                "fraction": float((frame.split == name).mean()),
                "groups": int(frame.loc[frame.split == name, "group_id"].nunique()),
                "authentic": int(((frame.split == name) & (frame.label == 0)).sum()),
                "forged": int(((frame.split == name) & (frame.label == 1)).sum()),
            }
            for name in PARTITIONS
        },
        "warnings": messages,
    }
    expected = [split_dir / f"{name}.csv" for name in PARTITIONS] + [split_dir / "manifest.csv", split_dir / "split_metadata.json"]
    if any(path.exists() for path in expected):
        if not all(path.exists() for path in expected):
            raise FileExistsError("Incomplete existing split directory; use a new split_dir instead of overwriting it")
        existing_metadata = json.loads(expected[-1].read_text(encoding="utf-8"))
        if existing_metadata.get("dataset_fingerprint") != fingerprint or existing_metadata.get("seed") != int(seed):
            raise FileExistsError("Existing split has different data or seed; choose a new split_dir to keep the original experiment reproducible")
        existing = pd.concat([load_manifest(split_dir / f"{name}.csv") for name in PARTITIONS], ignore_index=True)
        audit_splits(existing)
        comparison = frame.sort_values("image_id").reset_index(drop=True)
        existing = existing.sort_values("image_id").reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(
                existing[fingerprint_columns + ["group_id", "split"]],
                comparison[fingerprint_columns + ["group_id", "split"]],
                check_dtype=False,
            )
        except AssertionError as exc:
            raise ValueError("Existing split contents do not match the deterministic inventory; files may have been edited") from exc
        return existing_metadata
    split_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(split_dir / "manifest.csv", index=False, lineterminator="\n")
    for name in PARTITIONS:
        frame[frame.split == name].to_csv(split_dir / f"{name}.csv", index=False, lineterminator="\n")
    (split_dir / "split_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for message in messages:
        warnings.warn(message, stacklevel=2)
    return metadata
