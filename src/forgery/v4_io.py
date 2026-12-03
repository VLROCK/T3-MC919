"""Bounded, verified writes for generated V4 artifacts on shared filesystems.

The data encoder is unchanged. A fresh inode is written, fsynced, read back,
and renamed within the destination directory. Persistent filesystem failures
still stop the run; disk-full/quota/permission errors are never retried.
"""
from __future__ import annotations
import errno
import io
import os
from pathlib import Path
import socket
import tempfile
import time

from PIL import Image

TRANSIENT = {errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.ECONNRESET, errno.EAGAIN}


def _log(path, operation, error, context, attempt):
    print(f'V4_STORAGE node={socket.gethostname()} operation={operation} attempt={attempt} '
          f'errno={error.errno} target={path} context={context!r} error={error}', flush=True)


def atomic_bytes(path, payload, *, context='', attempts=3):
    """Reuse identical data; replace partial files without truncating their inode."""
    path = Path(path).absolute()
    if not isinstance(payload, bytes) or attempts < 1: raise ValueError('Expected bytes and positive attempts.')
    try:
        if path.read_bytes() == payload: return 'reused'
    except FileNotFoundError:
        pass
    except OSError as exc:
        _log(path, 'read_existing', exc, context, 0)
        if exc.errno not in TRANSIENT: raise
        # A damaged existing inode must not prevent trying a fresh temporary file.
    for attempt in range(1, attempts + 1):
        temporary = None; operation = 'mkdir'
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            operation = 'create_temporary'
            descriptor, name = tempfile.mkstemp(prefix='.v4-', suffix='.part', dir=path.parent)
            temporary = Path(name)
            with os.fdopen(descriptor, 'wb') as stream:
                operation = 'write'
                if stream.write(payload) != len(payload): raise OSError(errno.EIO, 'Short write', str(temporary))
                operation = 'flush'; stream.flush()
                operation = 'fsync'; os.fsync(stream.fileno())
                operation = 'close'
            operation = 'read_back'
            if temporary.read_bytes() != payload:
                raise OSError(errno.EIO, 'Read-back bytes differ from generated content', str(temporary))
            operation = 'publish'
            os.replace(temporary, path)
            return 'written'
        except OSError as exc:
            _log(path, operation, exc, context, attempt)
            if exc.errno not in TRANSIENT or attempt == attempts:
                hint = ('Check user quota/free space.' if exc.errno in (errno.ENOSPC, errno.EDQUOT)
                        else 'Check shared storage/NFS access on this node; no sample was skipped.')
                raise OSError(exc.errno, f'V4 write failed during {operation}; context={context!r}; {hint}', str(path)) from exc
            time.sleep(min(2., .5 * 2 ** (attempt - 1)))
        finally:
            if temporary is not None:
                try: temporary.unlink(missing_ok=True)
                except OSError as exc: _log(temporary, 'cleanup_owned_temporary', exc, context, attempt)


def jpeg(image, path, *, quality=97, context=''):
    # Preserve Pillow's original JPEG encoding settings; encoding does not open
    # a destination on the NFS mount and thus cannot leave a partial final file.
    buffer = io.BytesIO(); image.save(buffer, format='JPEG', quality=quality)
    payload = buffer.getvalue()
    with Image.open(io.BytesIO(payload)) as check:
        check.load()
        if check.size != image.size or check.format != 'JPEG': raise ValueError('Generated JPEG validation failed.')
    return atomic_bytes(path, payload, context=context)


def text(path, value, *, context=''):
    return atomic_bytes(path, value.encode('utf-8'), context=context)


def yolo_sample(image, boxes, labels, root, partition, index):
    """Same JPEG/YOLO bytes as V3's writer, without modifying the frozen module."""
    root = Path(root); width, height = image.size; rows = []
    if len(boxes) != len(labels): raise ValueError('Mismatched box/label counts.')
    for (x0, y0, x1, y1), label in zip(boxes, labels):
        if not 0 <= x0 < x1 <= width or not 0 <= y0 < y1 <= height: raise ValueError('Synthetic annotation outside image.')
        rows.append(f'{label} {(x0+x1)/(2*width):.8f} {(y0+y1)/(2*height):.8f} {(x1-x0)/width:.8f} {(y1-y0)/height:.8f}')
    context = f'YOLO {root.name}/{partition}/{index:06d}'
    jpeg(image, root / 'images' / partition / f'{index:06d}.jpg', quality=95, context=context)
    text(root / 'labels' / partition / f'{index:06d}.txt', '\n'.join(rows) + '\n', context=context)
