"""Sealed negative controls derived from authentic validation cases only."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .cli import file_hash, write_json
from .data import _pixel_sha256, load_manifest, load_rgb, resolve_path


def prepare_controls(data_root, val_csv, output, n_figures=8, seed=42):
    data_root, output = Path(data_root).resolve(), Path(output).resolve()
    frame = load_manifest(val_csv)
    if set(frame.split) != {"val"} or int(n_figures) < 1:
        raise ValueError("Negative controls require the frozen validation manifest.")
    pool = frame[frame.label.astype(int) == 0].sort_values("image_id")
    pool = pool.drop_duplicates("group_id" if "group_id" in pool else "case_id")
    n_figures = min(int(n_figures), len(pool) // 4)
    if not n_figures:
        raise ValueError("At least four distinct authentic validation cases are required.")
    rng = np.random.default_rng(seed)
    selected = pool.iloc[rng.permutation(len(pool))[:4*n_figures]]
    expected = {"kind": "v2_negative_controls", "validation_manifest": str(Path(val_csv).resolve()),
                "val_csv_sha256": file_hash(val_csv), "n_figures": n_figures, "seed": seed,
                "selection_allowed": False, "training_allowed": False,
                "generator_sha256": file_hash(__file__)}
    manifest = output / "diagnostic.csv"
    if manifest.exists():
        meta = validate_controls(manifest, data_root)
        if any(meta.get(k) != value for k, value in expected.items()):
            raise ValueError("Existing controls differ; preserve them and choose another output.")
        return manifest
    output.mkdir(parents=True, exist_ok=True)
    images = output / "images"
    images.mkdir(exist_ok=True)
    records, sources = [], []
    for index in range(n_figures):
        canvas = Image.new("RGB", (1056, 1056), "white")
        draw = ImageDraw.Draw(canvas)
        donors = selected.iloc[4*index:4*index+4]
        for j, row in enumerate(donors.itertuples(index=False)):
            path = resolve_path(data_root, row.image_path)
            if file_hash(path) != row.sha256:
                raise ValueError("A source validation image changed.")
            image = Image.fromarray(load_rgb(path))
            image.thumbnail((500, 500), Image.Resampling.LANCZOS)
            x, y = 16+(j % 2)*524, 24+(j//2)*524
            canvas.paste(image, (x, y))
            draw.text((x, y-14), chr(65+j), fill="black")
            sources.append({"control_id": f"v2_negative_{index:03d}", "panel": j,
                            "image_id": row.image_id, "source_sha256": row.sha256})
        path = images / f"v2_negative_{index:03d}.png"
        canvas.save(path)
        rgb = np.asarray(canvas)
        records.append({"image_id": path.stem, "case_id": path.stem, "group_id": path.stem,
                        "label": 0, "width": canvas.width, "height": canvas.height,
                        "image_path": str(path), "mask_path": "", "mask_sha256": "",
                        "sha256": file_hash(path), "pixel_sha256": _pixel_sha256(rgb),
                        "split": "diagnostic", "source": "synthetic_val_control"})
    pd.DataFrame(records).to_csv(manifest, index=False)
    pd.DataFrame(sources).to_csv(output / "sources.csv", index=False)
    write_json(output / "provenance.json", {**expected, "manifest_sha256": file_hash(manifest),
               "sources_sha256": file_hash(output / "sources.csv"),
               "note": "Four distinct authentic cases per figure, no inserted copy; resizing and composition change together. Small diagnostic, not real-world FPR."})
    return manifest


def validate_controls(manifest, data_root=None):
    import json
    path = Path(manifest)
    frame = load_manifest(path)
    meta = json.loads((path.parent / "provenance.json").read_text())
    if (meta.get("kind") != "v2_negative_controls" or meta.get("selection_allowed") is not False
            or meta.get("training_allowed") is not False or meta.get("manifest_sha256") != file_hash(path)
            or meta.get("sources_sha256") != file_hash(path.parent / "sources.csv")
            or set(frame.split) != {"diagnostic"} or set(frame.source) != {"synthetic_val_control"}
            or not frame.label.astype(int).eq(0).all()):
        raise ValueError("Unsealed synthetic validation controls.")
    original = Path(meta["validation_manifest"])
    if original.exists() and file_hash(original) != meta["val_csv_sha256"]:
        raise ValueError("Validation changed since control construction.")
    return meta
