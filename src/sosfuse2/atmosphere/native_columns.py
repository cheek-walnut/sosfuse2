"""C99 quadrature shared by endpoint columns and solar tables.

Compile the exact text used for the table key. A missing compiler or a
failed build leaves callers on their NumPy path until the next retry.
"""

import ctypes
from functools import cache, lru_cache
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np

from ..foundation import dependencies, paths

CFLAGS = ('-std=c99', '-O3', '-ffp-contract=off', '-fPIC')
_LIBRARIES = {}
_RETRY_AFTER = {}


@cache
def source():
    return (paths.PKG / dependencies.COLUMN_SOURCE).read_text(encoding='utf-8')


@lru_cache(maxsize=2)
def _digest(flags, code):
    return hashlib.sha256('\0'.join((*flags, code)).encode()).hexdigest()


def source_hash():
    """Identify the native source and all flags that determine its arithmetic."""
    return _digest(CFLAGS, source())


def buffer(value, shape, *, writable=False):
    if (
        type(value) is not np.ndarray
        or value.dtype != np.float64
        or value.shape != shape
        or not value.flags.c_contiguous
        or not value.flags.aligned
        or (writable and not value.flags.writeable)
    ):
        raise ValueError(f'E_HOST_NATIVE_BUFFER: expected aligned contiguous float64 {shape}')
    return value


def _bind(path):
    lib = ctypes.CDLL(str(path))
    arr = np.ctypeslib.ndpointer(dtype='f8', flags=('C_CONTIGUOUS', 'ALIGNED'))
    size, real, integer = ctypes.c_size_t, ctypes.c_double, ctypes.c_int
    lib.profile_columns.argtypes = [
        size,
        size,
        size,
        arr,
        arr,
        arr,
        arr,
        arr,
        real,
        integer,
        integer,
        arr,
        size,
        real,
        arr,
        real,
        real,
        real,
        arr,
    ]
    lib.profile_columns.restype = integer
    lib.linear_columns_c.argtypes = [size, size, arr, arr, arr, arr, arr]
    lib.linear_columns_c.restype = None
    lib.squared_columns.argtypes = [
        size,
        size,
        size,
        arr,
        arr,
        arr,
        arr,
        arr,
        arr,
        arr,
        real,
        real,
        arr,
        integer,
        arr,
        arr,
        arr,
    ]
    lib.squared_columns.restype = None
    lib.build_table_c.argtypes = [
        size,
        size,
        integer,
        real,
        real,
        real,
        integer,
        arr,
        arr,
        size,
        real,
        arr,
        arr,
        arr,
        arr,
        arr,
        arr,
        arr,
        arr,
    ]
    lib.build_table_c.restype = None
    lib.sun_rays_c.argtypes = [size, arr, size, arr, real, arr, real, real, size, arr, arr, arr, arr]
    lib.sun_rays_c.restype = None
    return lib


def _compile(compiler, binary):
    path = binary.with_name('host_native.c')
    path.write_text(source(), encoding='utf-8')
    link = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
    subprocess.run(
        [compiler, *CFLAGS, link, path, '-o', binary, '-lm'],
        check=True,
        capture_output=True,
        text=True,
        errors='replace',
        timeout=30,
        cwd=binary.parent,
        env=dict(os.environ, TMPDIR=str(binary.parent)),
    )


def _existing(target):
    if target.is_file():
        try:
            return _bind(target)
        except (OSError, AttributeError) as exc:
            warnings.warn(f'E_HOST_NATIVE_LOAD ({type(exc).__name__}: {exc}): rebuilding', RuntimeWarning)
    return None


def _detail(exc):
    if isinstance(exc, subprocess.CalledProcessError):
        return f'exit {exc.returncode}: {(exc.stderr or str(exc))[-1000:]}'
    return f'{type(exc).__name__}: {exc}'


def load():
    """Return the native loops for this work root, or None for the NumPy fallback."""
    try:
        root = paths.work_root(create=False)
    except (OSError, RuntimeError) as exc:
        warnings.warn(f'E_HOST_NATIVE_WORK_ROOT ({_detail(exc)}): using NumPy', RuntimeWarning)
        return None
    digest = source_hash()
    arch = platform.machine()
    key = (root, arch, digest)
    if key in _LIBRARIES:
        return _LIBRARIES[key]
    if time.monotonic() < _RETRY_AFTER.get(key, 0):
        return None
    ext = '.dylib' if sys.platform == 'darwin' else '.so'
    target = root / 'build' / f'host_native_{arch}_{digest}{ext}'
    reason = 'E_HOST_NATIVE_WORK_ROOT'
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        lib = _existing(target)
        if lib is None:
            reason = 'E_HOST_NATIVE_COMPILER_MISSING'
            compiler = shutil.which('cc') or shutil.which('clang') or shutil.which('gcc')
            if compiler is None:
                raise FileNotFoundError('C compiler')
            reason = 'E_HOST_NATIVE_BUILD'
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                binary = Path(tmp) / target.name
                _compile(compiler, binary)
                # Bind before publishing. A stale image can remain mapped at the target.
                reason = 'E_HOST_NATIVE_LOAD'
                lib = _bind(binary)
                reason = 'E_HOST_NATIVE_BUILD'
                os.replace(binary, target)
                lib._name = str(target)
    except (OSError, subprocess.SubprocessError, AttributeError) as exc:
        _RETRY_AFTER[key] = time.monotonic() + 60.0
        warnings.warn(f'{reason} ({_detail(exc)}): using NumPy', RuntimeWarning)
        return None
    _RETRY_AFTER.pop(key, None)
    _LIBRARIES[key] = lib
    return lib
