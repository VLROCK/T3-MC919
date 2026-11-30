"""Export the validation-selected hybrid pipeline, without images or credentials."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TIMM_VERSION = "1.0.31"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_package(calibrated, checkpoint, output, val_csv, download_wheels=True):
    calibrated, checkpoint, output, val_csv = map(Path, (calibrated, checkpoint, output, val_csv))
    if output.exists():
        raise FileExistsError(f"Preserve the existing package: {output}")
    # Read only validation metadata. No dataset images, masks or local test are used.
    sys.path.insert(0, str(ROOT / "src"))
    from forgery.pipeline_cli import verified_calibration
    chosen = verified_calibration(calibrated, checkpoint, val_csv)
    if chosen["config"].get("matching", {}).get("backend", "rootsift") != "rootsift":
        raise ValueError("This exporter supports the evaluated RootSIFT pipeline only.")
    if chosen.get("matching_weights"):
        raise ValueError("Exporting optional matcher weights is not supported by this package.")
    provenance = json.loads((calibrated.parent / "calibration_provenance.json").read_text())
    for branch in ("classical_cache", "neural_cache"):
        for name, expected in (provenance.get(branch) or {}).get("source_hashes", {}).items():
            if Path(name).name != name or sha256(ROOT / "src/forgery" / name) != expected:
                raise ValueError(f"Source changed since calibration: {name}")

    files = {f"src/forgery/{p.name}": p for p in sorted((ROOT / "src/forgery").glob("*.py"))}
    files.update({"model/best.pt": checkpoint,
                  "predict_kaggle.py": ROOT / "kaggle/predict_kaggle.py",
                  "vendor/metric/recodai_f1.py": ROOT / "vendor/metric/recodai_f1.py",
                  "vendor/metric/provenance.json": ROOT / "vendor/metric/provenance.json"})
    environment = {}
    for name in ("torch", "torchvision", "timm", "numpy", "opencv-python-headless", "scikit-learn"):
        try:
            environment[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            environment[name] = None
    if environment["timm"] != TIMM_VERSION:
        raise ValueError(f"Export from the training environment with timm=={TIMM_VERSION}; found {environment['timm']}.")
    with tempfile.TemporaryDirectory(prefix="t3-kaggle-") as temporary:
        wheel_dir = Path(temporary) / "wheels"
        if download_wheels:
            subprocess.run([sys.executable, "-m", "pip", "download", "--only-binary=:all:",
                            "--no-deps", f"timm=={TIMM_VERSION}", "--dest", str(wheel_dir)], check=True)
            files.update({f"wheels/{p.name}": p for p in wheel_dir.glob("*.whl")})
        # Only explicitly selected files are included: no .venv, data, caches or secrets.
        payload = {"kind": "kaggle_hybrid_inference", "schema_version": 1,
                   "selection": chosen, "checkpoint": "model/best.pt",
                   "selection_source_sha256": sha256(calibrated),
                   "export_environment": environment, "timm_version": TIMM_VERSION,
                   "sha256": {name: sha256(path) for name, path in files.items()}}
        output.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for name, path in files.items():
                archive.write(path, name)
            archive.writestr("bundle.json", json.dumps(payload, indent=2) + "\n")
    print(f"Exported {output} ({output.stat().st_size / 1024**2:.1f} MiB)")
    print(f"Selection: {chosen['selected_ablation']}; validation S={chosen['validation_S']:.6f}")
    print("No inference, local test evaluation, or Kaggle upload was performed.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibrated", type=Path, default=Path("outputs/pipeline_v1/calibration/calibrated.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/pipeline_v1/dino/best.pt"))
    parser.add_argument("--val-csv", type=Path, default=Path("splits/val.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/kaggle/hybrid_v1.zip"))
    parser.add_argument("--skip-wheel-download", action="store_true", help="Only if timm==1.0.31 is already available offline on Kaggle.")
    args = parser.parse_args()
    export_package(args.calibrated, args.checkpoint, args.output, args.val_csv, not args.skip_wheel_download)


if __name__ == "__main__":
    main()
