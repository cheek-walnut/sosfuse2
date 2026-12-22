"""Disposable, content-addressed column arrays; no geometry/cache schema changes."""

from dataclasses import dataclass, replace
import fcntl
import hashlib
import json
from pathlib import Path
import time
import warnings
import zipfile
import numpy as np

from ..foundation.atomic_io import atomic_output
from ..foundation.events import worker_phase
from ..foundation import content_identity as source_identity, dependencies
from ..foundation.array_cache import array_hash as array_hash


def cache_key(kernel, bundle, c, kind):
    """Key: immutable Bundle starts/dirs/cell_off bytes+dtype+shape (memoized);
    strato center/sigma/norm exact float repr; density end_col bytes+dtype+shape,
    asset SHA256, mask and optical table bytes; GL=24, chunk=2048, format version;
    integrator, geometry_segments, probe boundaries/GL and engine source SHA256.
    Tau, aod and albedo are excluded. A changed array requires a fresh Bundle.
    """
    from ..foundation.paths import PKG
    from .column_parallel import CHUNK, GL_ORDER

    hashes = bundle.__dict__.setdefault('_column_array_hashes', {})
    names = ('starts', 'dirs', 'cell_off') + (('end_col',) if kind == 'density' else ())
    for name in names:
        if name not in hashes:
            original = getattr(bundle, 'host_coordinates', {})
            value = original[name] if name in original else kernel.host(bundle.arrays[name])
            hashes[name] = array_hash(value)
    optics = c['density_optics'] if kind == 'density' else None
    sources = {
        slot: source_identity.file_sha(PKG / name) for slot, name in dependencies.column_slots(optics is not None)
    }
    from ..atmosphere.density import column_identity as density_identity
    from ..atmosphere.slant_columns import identity as method_identity
    from ..foundation.top import Domain

    parameters = (
        density_identity(optics)
        if optics is not None
        else {k: repr(float(c['strato_profile'][k])) for k in ('center', 'sigma', 'norm')}
    )

    columns = c['columns']
    method = method_identity(columns.main_method)
    if kind == 'strato' and columns.main_method == 'gl24':
        from ..atmosphere.stratosphere import walk_key

        method = dict(method, walk=walk_key(columns))
    return hashlib.sha256(
        json.dumps(
            dict(
                version=3,
                domain=getattr(kernel, 'domain', Domain()).identity(),
                method=method,
                kind=kind,
                rays={k: hashes[k] for k in names},
                parameters=parameters,
                gl=GL_ORDER,
                chunk=CHUNK,
                sources=sources,
            ),
            sort_keys=True,
        ).encode()
    ).hexdigest()


def direct(build, shape):
    value = np.ascontiguousarray(build(), dtype='f4')
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError('E_COLUMN_CACHE_BUILD')
    return value


_READ_ERRORS = (OSError, ValueError, EOFError, zipfile.BadZipFile)


@dataclass(frozen=True, slots=True)
class _Access:
    """One column_cache event. Preserve the read result while checking a new publication."""

    key: str = ''
    result: str = 'disabled'
    reason: str | None = None
    verify: str | None = None
    payload: str = ''

    def report(self, kind, rays, started):
        worker_phase(
            'column_cache',
            kind=kind,
            result=self.result,
            key=self.key[:16],
            rays=rays,
            seconds=time.monotonic() - started,
            reason=self.reason,
            verify=self.verify,
            payload=self.payload[:16],
        )


def _load_array(stream):
    value = np.load(stream, allow_pickle=False)
    if not isinstance(value, np.ndarray):
        value.close()
        raise ValueError('E_COLUMN_CACHE_FORMAT')
    return value


def _read(path, shape, access):
    """Read and hash the same open file while holding the per-key lock."""
    if not path.exists():
        return None, access
    try:
        with path.open('rb') as stream:
            value = _load_array(stream)
            if value.shape != shape or value.dtype != np.dtype('f4') or not np.isfinite(value).all():
                raise ValueError('E_COLUMN_CACHE_ARRAY')
            stream.seek(0)
            access = replace(access, payload=hashlib.file_digest(stream, 'sha256').hexdigest())
        if access.payload != path.with_suffix('.sha256').read_text():
            raise ValueError('E_COLUMN_CACHE_CHECKSUM')
    except _READ_ERRORS as exc:
        reason = str(exc) if str(exc).startswith('E_COLUMN_CACHE_') else 'E_COLUMN_CACHE_READ'
        return None, replace(access, result='invalid', reason=reason)
    return value, replace(access, result='hit')


def _publish(path, value):
    """Publish the checksum first. A crash between renames leaves a detectable mismatch."""
    with atomic_output(path, mode=0o600) as array:
        np.save(array, value, allow_pickle=False)
        array.flush()
        digest = source_identity.raw_sha(array.name)
        with atomic_output(path.with_suffix('.sha256'), mode=0o600) as checksum:
            checksum.write(digest.encode('ascii'))
    return digest


def _first_use(job, access, value, build, shape, *, reference=None):
    """Verify once per job, key and payload. A mismatch leaves the shared file for diagnosis."""
    marker = job / '.column_cache_checks' / f'{access.key}.{access.payload}.json'
    if reference is None:
        try:
            status = json.loads(marker.read_text()).get('status')
        except (FileNotFoundError, ValueError, TypeError, AttributeError):
            status = None  # Missing or unreadable evidence requires a fresh comparison.
        if status == 'match':
            return value, replace(access, verify='compare_skip')
        if status == 'mismatch':
            return None, replace(access, result='disabled', verify='disabled', reason='E_COLUMN_CACHE_MISMATCH')
    fresh = direct(build, shape) if reference is None else reference
    # Compare the FP32 bits, including the sign of zero, without copying
    # both arrays to byte strings. np.array_equal also checks shape.
    equal = value.dtype == fresh.dtype and np.array_equal(value.view('u4'), fresh.view('u4'))
    marker.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(marker, mode=0o600) as stream:
        stream.write(json.dumps(dict(status='match' if equal else 'mismatch')).encode())
    access = replace(access, verify='first_compare' if reference is None else 'reload_compare')
    if equal:
        return value, access
    return fresh, replace(access, result='invalid', reason='E_COLUMN_CACHE_MISMATCH')


def _check_publication(job, access, path, build, shape, reference):
    """Check the round trip. The builder already has the direct bytes for this solve."""
    try:
        with path.open('rb') as stream:
            reloaded = _load_array(stream)
    except _READ_ERRORS:
        reason = 'E_COLUMN_CACHE_RELOAD' if access.reason is None else access.reason + ';E_COLUMN_CACHE_RELOAD'
        return replace(access, result='invalid', verify='reload_failed', reason=reason)
    _, checked = _first_use(job, access, reloaded, build, shape, reference=reference)
    return checked


def cached_columns(kernel, bundle, c, kind, build):
    """Read or rebuild a single column file. The lock also covers job-local verification."""
    started = time.monotonic()
    access = _Access()
    shape = (bundle.rays,) if kind == 'strato' else bundle.arrays['end_col'].shape
    folder = c['preparation'].column_cache
    try:
        if not folder:
            return build()
        access = _Access(result='miss')
        access = replace(access, key=cache_key(kernel, bundle, c, kind))
        job = c['preparation'].job_root
        root = Path(folder)
        root.mkdir(parents=True, exist_ok=True)
        path = root / (access.key + '.npy')
        with path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            value, access = _read(path, shape, access)
            if value is None:
                value = direct(build, shape)
                access = replace(access, payload=_publish(path, value))
                if job is not None:
                    access = _check_publication(job, access, path, build, shape, value)
            elif job is not None:
                value, access = _first_use(job, access, value, build, shape)
                if value is None:
                    return direct(build, shape)
            if access.reason == 'E_COLUMN_CACHE_MISMATCH':
                warnings.warn('E_COLUMN_CACHE_MISMATCH: ' + access.key[:16], RuntimeWarning)
            return value
    except OSError as exc:
        if not folder:
            raise
        access = replace(access, reason='E_COLUMN_CACHE_IO')
        raise RuntimeError(access.reason) from exc
    finally:
        access.report(kind, bundle.rays, started)
