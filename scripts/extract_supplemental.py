"""Extract only supplied supplemental folders from an existing Kaggle ZIP.

No authentication/network access. Existing identical files are preserved;
different existing files are never replaced. Original train/test are untouched.
"""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import shutil
import zipfile


def extract(archive, output, max_gb=2.):
    output = Path(output).resolve()
    with zipfile.ZipFile(archive) as zipped:
        selected = []
        for member in zipped.infolist():
            path = PurePosixPath(member.filename.replace("\\", "/"))
            if member.is_dir() or not path.parts or path.parts[0] not in {"supplemental_images", "supplemental_masks"}:
                continue
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unsafe supplemental archive member.")
            selected.append((member, path))
        if not selected:
            raise ValueError("Archive has no supplemental_images/ or supplemental_masks/.")
        if max_gb <= 0 or sum(m.file_size for m, _ in selected) > max_gb * 1024**3:
            raise ValueError("Supplemental content exceeds the explicit extraction cap.")
        for member, relative in selected:
            destination = (output / relative.as_posix()).resolve()
            if not destination.is_relative_to(output):
                raise ValueError("Supplemental path escapes output directory.")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                with zipped.open(member) as stream:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: stream.read(1024*1024), b""):
                        digest.update(chunk)
                existing = hashlib.sha256(destination.read_bytes()).hexdigest()
                if existing != digest.hexdigest():
                    raise FileExistsError(f"Different existing dataset file: {destination}")
                continue
            temporary = destination.with_name(destination.name + ".extracting")
            with zipped.open(member) as source, temporary.open("xb") as target:
                shutil.copyfileobj(source, target, 1024*1024)
            temporary.replace(destination)
    return len(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--max-gb", type=float, default=2.)
    args = parser.parse_args()
    print(f"Verified/extracted {extract(args.archive, args.output_dir, args.max_gb)} supplemental files.")


if __name__ == "__main__":
    main()
