"""Checked array storage shared by the column tables and prepared geometry."""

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
from pathlib import Path
import numpy as np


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


def cached(folder, key, build, compressed=False):
    """One builder across processes; retry reads after acquiring the writer lock.

    SHA/size checks cover the NPZ payload; array descriptors check decoded shape
    and dtype as well. Keys cover semantic inputs. A failed build publishes nothing.
    """
    folder = Path(folder)
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        unavailable('E_HOST_CACHE_UNWRITABLE', folder, error)
    token = digest(key)
    path = folder / (token + '.hcache')

    def read():
        with path.open('rb') as f:
            header = json.loads(f.readline(1024 * 1024))
            data = f.read()
        if header['key'] != key or len(data) != header['size'] or hashlib.sha256(data).hexdigest() != header['sha256']:
            raise ValueError('envelope')
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            arrays = {name: z[name] for name in z.files}
        if {name: dict(shape=list(a.shape), dtype=a.dtype.str) for name, a in arrays.items()} != header['arrays']:
            raise ValueError('arrays')
        return arrays

    failures = (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile)
    try:
        return read()
    except PermissionError as error:
        unavailable('E_HOST_CACHE_PERMISSION', path, error)
    except failures:
        pass
    try:
        lock = (folder / (token + '.lock')).open('a')
    except OSError as error:
        unavailable('E_HOST_CACHE_UNWRITABLE', folder, error)
    with lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
        except OSError as error:
            unavailable('E_HOST_CACHE_UNWRITABLE', folder, error)
        # A concurrent builder may have published while we waited.
        for attempt in range(2):
            try:
                return read()
            except PermissionError as error:
                unavailable('E_HOST_CACHE_PERMISSION', path, error)
            except FileNotFoundError:
                break
            except failures:
                if attempt == 0:
                    time.sleep(0.01)
        if path.exists():
            warnings.warn('E_HOST_CACHE_CORRUPT: ' + path.name, RuntimeWarning)
        try:
            housekeeping(folder, token)
        except OSError as error:
            unavailable('E_HOST_CACHE_UNWRITABLE', folder, error)
        arrays = {name: np.ascontiguousarray(a) for name, a in build().items()}
        buf = io.BytesIO()
        (np.savez_compressed if compressed else np.savez)(buf, **arrays)
        data = buf.getvalue()
        header = dict(
            key=key,
            size=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
            arrays={name: dict(shape=list(a.shape), dtype=a.dtype.str) for name, a in arrays.items()},
        )
        try:
            fd, name = tempfile.mkstemp(prefix=token + '.', suffix='.tmp', dir=folder)
        except OSError as error:
            unavailable('E_HOST_CACHE_UNWRITABLE', folder, error)
        try:
            with os.fdopen(fd, 'wb') as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                f.write(json.dumps(header, sort_keys=True).encode() + b'\n')
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
                os.chmod(name, 0o644)
                os.replace(name, path)
        except OSError as error:
            unavailable('E_HOST_CACHE_UNWRITABLE', folder, error)
        finally:
            try:
                os.unlink(name)
            except FileNotFoundError:
                pass
            except OSError:
                warnings.warn('E_HOST_CACHE_UNWRITABLE: ' + str(folder), RuntimeWarning)
        return arrays
