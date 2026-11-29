"""Supplemental extraction is narrow, bounded and preserves existing data."""
import importlib.util
from pathlib import Path
import zipfile

import pytest

path = Path(__file__).resolve().parents[1]/"scripts/extract_supplemental.py"
spec = importlib.util.spec_from_file_location("extract_sup_test", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def archive(tmp_path, extra=None):
    path = tmp_path/"input.zip"
    with zipfile.ZipFile(path,"w") as z:
        z.writestr("train_images/authentic/1.png", b"unchanged-training")
        z.writestr("test_images/1.png", b"reserved")
        z.writestr("supplemental_images/1.png", b"sup-image")
        z.writestr("supplemental_masks/1.npy", b"sup-mask")
        if extra:
            z.writestr(*extra)
    return path


def test_only_supplemental_is_extracted_and_identical_files_are_preserved(tmp_path):
    source, out = archive(tmp_path), tmp_path/"data"
    assert module.extract(source,out)==2
    assert not (out/"train_images").exists() and not (out/"test_images").exists()
    image = out/"supplemental_images/1.png"
    before=image.stat().st_mtime_ns
    assert module.extract(source,out)==2
    assert image.read_bytes()==b"sup-image" and image.stat().st_mtime_ns==before


def test_different_existing_file_is_never_replaced(tmp_path):
    source,out=archive(tmp_path),tmp_path/"data"
    (out/"supplemental_images").mkdir(parents=True)
    image=out/"supplemental_images/1.png";image.write_bytes(b"keep")
    with pytest.raises(FileExistsError):module.extract(source,out)
    assert image.read_bytes()==b"keep"


def test_unsafe_member_and_size_cap_fail_before_extraction(tmp_path):
    source=archive(tmp_path,("supplemental_images/../escape.png",b"bad"))
    with pytest.raises(ValueError,match="Unsafe"):module.extract(source,tmp_path/"out")
    source=archive(tmp_path)
    with pytest.raises(ValueError,match="cap"):module.extract(source,tmp_path/"out",max_gb=1e-10)
    assert not (tmp_path/"out").exists()
