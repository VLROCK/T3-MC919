"""Package the validation-selected V2, without datasets or local holdout files."""
from pathlib import Path
import argparse
import importlib.metadata
import json
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def export(selected_path, output, download_wheel=True):
    from forgery.cli import file_hash
    from forgery.pipeline_v2_cli import verified_selection
    chosen, checkpoint = verified_selection(selected_path)
    output = Path(output)
    if output.exists():
        raise FileExistsError("Preserve the existing V2 archive.")
    if importlib.metadata.version("timm") != "1.0.31":
        raise ValueError("Export from the verified environment with timm==1.0.31.")
    files = {f"src/forgery/{path.name}": path for path in (ROOT / "src/forgery").glob("*.py")}
    files.update({"predict_kaggle_v2.py": ROOT / "kaggle/predict_kaggle_v2.py",
                  "vendor/metric/recodai_f1.py": ROOT / "vendor/metric/recodai_f1.py",
                  "vendor/metric/provenance.json": ROOT / "vendor/metric/provenance.json"})
    for name in ("LICENSE", "provenance.json"):
        files[f"vendor/text_detection_db/{name}"] = ROOT/"vendor/text_detection_db"/name
    if checkpoint:
        files["model/best.pt"] = checkpoint
    if chosen.get("text_model"):
        files["model/text_detector.onnx"] = Path(chosen["text_model"]["path"])
    with tempfile.TemporaryDirectory(prefix="kaggle-v2-") as temporary:
        if download_wheel:
            subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:",
                            "timm==1.0.31", "--dest", temporary], check=True)
            files.update({f"wheels/{p.name}": p for p in Path(temporary).glob("*.whl")})
        selection = {key: chosen[key] for key in ("config", "variant", "backbone", "validation_S",
                     "checkpoint_sha256", "val_csv_sha256", "n_candidates")}
        selection = json.loads(json.dumps(selection))
        text_model = None
        if chosen.get("text_model"):
            text_model = {**chosen["text_model"], "path": "model/text_detector.onnx"}
            matching = selection["config"].setdefault("matching", {})
            target = matching.get("v2", matching)
            target["text_model_path"] = "model/text_detector.onnx"
        bundle = {"kind": "kaggle_native_panel_v2", "schema_version": 2, "selection": selection,
                  "checkpoint": "model/best.pt" if checkpoint else None, "timm_version": "1.0.31",
                  "text_model": text_model,
                  "selection_sha256": file_hash(selected_path),
                  "sha256": {name: file_hash(path) for name, path in files.items()}}
        output.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as zipped:
            for name, path in files.items():
                zipped.write(path, name)
            zipped.writestr("bundle.json", json.dumps(bundle, indent=2)+"\n")
    print(f"Exported {output}; selected {chosen['variant']}. No evaluation or upload performed.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selected", type=Path, default=Path("outputs/pipeline_v2/calibration/selected.json"))
    p.add_argument("--output", type=Path, default=Path("outputs/kaggle/hybrid_v2.zip"))
    p.add_argument("--skip-wheel-download", action="store_true")
    args = p.parse_args()
    export(args.selected, args.output, not args.skip_wheel_download)


if __name__ == "__main__":
    main()
