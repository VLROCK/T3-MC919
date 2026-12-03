import errno
import io
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from forgery import v4_io
from forgery.detectors_v3 import save_yolo
from forgery.v4_common import write
from forgery.v3_artifacts import read_json


def test_yolo_and_jpeg_bytes_are_unchanged(tmp_path):
    image = Image.fromarray(np.random.default_rng(14).integers(0, 256, (96, 180, 3), np.uint8))
    boxes, labels = [[10, 5, 80, 90], [90, 4, 170, 70]], [0, 2]
    for count, (boxes, labels) in enumerate([(boxes, labels), ([], [])]):
        save_yolo(image, boxes, labels, tmp_path / 'old', 'train', count)
        v4_io.yolo_sample(image, boxes, labels, tmp_path / 'new', 'train', count)
        for sub, suffix in [('images', 'jpg'), ('labels', 'txt')]:
            relative = Path(sub) / 'train' / f'{count:06d}.{suffix}'
            a, b = [(tmp_path / part / relative).read_bytes() for part in ('old', 'new')]
            if suffix == 'txt': a, b = a.replace(b'\r\n', b'\n'), b.replace(b'\r\n', b'\n')
            assert a == b
    old = tmp_path / 'crop.jpg'; image.save(old, quality=97)
    new = tmp_path / 'new_crop.jpg'; v4_io.jpeg(image, new, quality=97)
    assert old.read_bytes() == new.read_bytes()


def test_retry_uses_new_inode_and_preserves_destination_until_publication(tmp_path, monkeypatch, capsys):
    path = tmp_path / 'final.jpg'; path.write_bytes(b'previous intact file')
    original = v4_io.os.fsync; attempts = []
    def flaky(fd):
        attempts.append(fd)
        assert path.read_bytes() == b'previous intact file'
        if len(attempts) == 1: raise OSError(errno.EIO, 'simulated NFS writeback failure')
        return original(fd)
    monkeypatch.setattr(v4_io.os, 'fsync', flaky)
    monkeypatch.setattr(v4_io.time, 'sleep', lambda seconds: None)
    assert v4_io.atomic_bytes(path, b'complete new content', context='train:authentic:sample crop=2') == 'written'
    assert len(attempts) == 2 and path.read_bytes() == b'complete new content'
    assert not list(tmp_path.glob('.v4-*.part'))
    log = capsys.readouterr().out
    assert 'operation=fsync' in log and str(path) in log and 'crop=2' in log


@pytest.mark.parametrize('error', [errno.EIO, errno.ESTALE])
def test_bad_existing_inode_does_not_block_fresh_publication(tmp_path, monkeypatch, error):
    path = tmp_path / 'damaged.jpg'; path.write_bytes(b'damaged')
    original = Path.read_bytes
    def read(current):
        if current == path: raise OSError(error, 'bad existing inode', str(path))
        return original(current)
    monkeypatch.setattr(Path, 'read_bytes', read)
    assert v4_io.atomic_bytes(path, b'valid') == 'written'
    assert original(path) == b'valid'


def test_identical_output_is_reused_without_rewriting(tmp_path, monkeypatch):
    path = tmp_path / 'existing'; path.write_bytes(b'valid')
    monkeypatch.setattr(v4_io.os, 'fsync', lambda fd: pytest.fail('An identical file should not be rewritten.'))
    assert v4_io.atomic_bytes(path, b'valid') == 'reused'


def test_corrupted_readback_is_not_published(tmp_path, monkeypatch):
    path = tmp_path / 'final'; path.write_bytes(b'old')
    original = Path.read_bytes
    def read(current):
        if current.name.startswith('.v4-'): return b'simulated truncated readback'
        return original(current)
    monkeypatch.setattr(Path, 'read_bytes', read)
    monkeypatch.setattr(v4_io.time, 'sleep', lambda seconds: None)
    with pytest.raises(OSError, match='read_back'):
        v4_io.atomic_bytes(path, b'new complete file', attempts=2)
    assert path.read_bytes() == b'old'
    assert not list(tmp_path.glob('.v4-*.part'))


@pytest.mark.parametrize('error', [errno.ENOSPC, errno.EDQUOT, errno.EACCES])
def test_persistent_capacity_and_permission_errors_are_not_retried(tmp_path, monkeypatch, error):
    calls = []
    def fail(fd):
        calls.append(fd); raise OSError(error, 'simulated persistent error')
    monkeypatch.setattr(v4_io.os, 'fsync', fail)
    monkeypatch.setattr(v4_io.time, 'sleep', lambda seconds: pytest.fail('Must not retry quota/capacity/permission.'))
    with pytest.raises(OSError) as exc: v4_io.atomic_bytes(tmp_path / 'new', b'new')
    assert exc.value.errno == error and len(calls) == 1
    assert not (tmp_path / 'new').exists()


def test_publish_failure_is_bounded_and_does_not_destroy_old_file(tmp_path, monkeypatch):
    path = tmp_path / 'final'; path.write_bytes(b'old')
    calls = []
    def fail(source, target):
        calls.append(source); raise OSError(errno.EIO, 'simulated rename failure')
    monkeypatch.setattr(v4_io.os, 'replace', fail)
    monkeypatch.setattr(v4_io.time, 'sleep', lambda seconds: None)
    with pytest.raises(OSError, match='publish'): v4_io.atomic_bytes(path, b'new', attempts=3)
    assert len(calls) == 3 and len(set(map(str, calls))) == 3
    assert path.read_bytes() == b'old' and not list(tmp_path.glob('.v4-*.part'))


def test_metadata_uses_verified_atomic_writer(tmp_path, monkeypatch):
    calls = []; original = v4_io.os.fsync
    def sync(fd): calls.append(fd); original(fd)
    monkeypatch.setattr(v4_io.os, 'fsync', sync)
    path = tmp_path / 'metadata.json'; write(path, {'complete': True, 'texto': 'validação'})
    assert calls and read_json(path) == {'complete': True, 'texto': 'validação'}


def test_batch_probe_cleans_up_only_its_own_files(tmp_path):
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('storage_probe', root / 'scripts/check_v4_storage.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    keep = tmp_path / 'user_file'; keep.write_bytes(b'keep')
    module.main(['--directory', str(tmp_path), '--files', '2'])
    assert list(tmp_path.iterdir()) == [keep]
