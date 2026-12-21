"""Checked array storage shared by the column tables and prepared geometry."""

from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import io
import json
import os
import re
import tempfile
import time
import warnings
import zipfile
import zlib
from pathlib import Path
import numpy as np


def array_hash(value):
    """Hash a numeric array in C order without a second copy of its contiguous bytes."""
    a = np.ascontiguousarray(value)
    return dict(
        shape=list(a.shape), dtype=a.dtype.str, sha256=hashlib.sha256(memoryview(a.reshape(-1).view('u1'))).hexdigest()
    )


class CacheUnavailable(RuntimeError):
    """A filesystem failure requires the caller's uncached calculation."""


def unavailable(code, path, error):
    reason = code + ': ' + str(path)
    warnings.warn(reason, RuntimeWarning)
    raise CacheUnavailable(reason) from error


def housekeeping(folder, token):
    """Remove abandoned temp files only; report other generations unchanged."""
    cutoff = time.time() - 3600
    for path in folder.glob('*.tmp'):
        try:
            if path.is_symlink() or path.stat().st_mtime > cutoff:
                continue
            with path.open('rb') as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if os.fstat(f.fileno()).st_mtime <= cutoff:
                    path.unlink()
        except FileNotFoundError:
            pass  # Another builder cleaned or published it.
    stale = []
    for path in folder.iterdir():
        if re.fullmatch(r'[0-9a-f]{64}\..+', path.name) and not path.name.startswith(token + '.'):
            try:
                if path.is_file() and not path.is_symlink():
                    info = path.stat()
                    if info.st_mtime <= cutoff:
                        stale.append(info.st_size)
            except FileNotFoundError:
                pass
    if stale:
        warnings.warn(f'HOST_CACHE_STALE n={len(stale)} bytes={sum(stale)}', RuntimeWarning)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


_INVALID_ENTRY = (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile, zlib.error)


def _descriptors(arrays):
    return {name: dict(shape=list(a.shape), dtype=a.dtype.str) for name, a in arrays.items()}


def _read(path, key):
    """Validate the envelope and decode its NPZ from the same file descriptor."""
    with path.open('rb') as stream:
        header = json.loads(stream.readline(1 << 20))
        start = stream.tell()
        if header['key'] != key or os.fstat(stream.fileno()).st_size - start != header['size']:
            raise ValueError('cache key or size')

        # The JSON line precedes a standalone ZIP stream. Seek back to its
        # magic bytes for np.load, keeping the entire archive off the heap.
        checksum = hashlib.sha256()
        while block := stream.read(1 << 20):
            checksum.update(block)
        if checksum.hexdigest() != header['sha256']:
            raise ValueError('cache checksum')
        stream.seek(start)
        with np.load(stream, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
    if _descriptors(arrays) != header['arrays']:
        raise ValueError('cache array descriptors')
    return arrays


def _lookup(path, key, *, locked=False):
    """A concurrent writer can replace an invalid file before we get the lock."""
    attempts = 2 if locked else 1
    for attempt in range(attempts):
        try:
            return _read(path, key)
        except FileNotFoundError:
            return None
        except PermissionError as error:
            unavailable('E_HOST_CACHE_PERMISSION', path, error)
        except _INVALID_ENTRY:
            if attempt + 1 < attempts:
                time.sleep(0.01)
    if locked and path.exists():
        warnings.warn('E_HOST_CACHE_CORRUPT: ' + path.name, RuntimeWarning)
    return None


@contextmanager
def _builder_lock(folder, token):
    with ExitStack() as stack:
        try:
            lock = stack.enter_context((folder / (token + '.lock')).open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX)
        except OSError as error:
            unavailable('E_HOST_CACHE_UNWRITABLE', folder, error)
        yield


def _encode(key, arrays, compressed):
    buf = io.BytesIO()
    save = np.savez_compressed if compressed else np.savez
    save(buf, **arrays)
    data = buf.getvalue()
    header = dict(
        key=key,
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        arrays=_descriptors(arrays),
    )
    return json.dumps(header, sort_keys=True).encode() + b'\n', data


def _publish(path, header, data):
    """Keep the temporary file locked through rename so housekeeping skips it."""
    temp = tempfile.NamedTemporaryFile(prefix=path.stem + '.', suffix='.tmp', dir=path.parent, delete=False)
    try:
        with temp:
            fcntl.flock(temp, fcntl.LOCK_EX)
            temp.write(header)
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
            os.fchmod(temp.fileno(), 0o644)
            os.replace(temp.name, path)
    except BaseException:
        Path(temp.name).unlink(missing_ok=True)
        raise


def cached(folder, key, build, compressed=False):
    """Read checked arrays, or let one process build and publish a complete entry."""
    folder = Path(folder)
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        unavailable('E_HOST_CACHE_UNWRITABLE', folder, error)
    token = digest(key)
    path = folder / (token + '.hcache')
    arrays = _lookup(path, key)
    if arrays is not None:
        return arrays

    with _builder_lock(folder, token):
        arrays = _lookup(path, key, locked=True)
        if arrays is not None:
            return arrays
        try:
            housekeeping(folder, token)
        except OSError as error:
            unavailable('E_HOST_CACHE_UNWRITABLE', folder, error)
        # Propagate calculation errors. Only storage failures ask callers to
        # recompute without the cache.
        arrays = {name: np.ascontiguousarray(a) for name, a in build().items()}
        header, data = _encode(key, arrays, compressed)
        try:
            _publish(path, header, data)
        except OSError as error:
            unavailable('E_HOST_CACHE_UNWRITABLE', folder, error)
        return arrays
