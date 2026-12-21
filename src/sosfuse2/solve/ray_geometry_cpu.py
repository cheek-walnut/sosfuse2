"""Build the exact endpoint cache on the CPU without importing CuPy.

layers=1: ResidentGeometry (cache identity v2, packed layout v3; signature includes the scale height).
layers=2: EndpointTwoLayerGeometry = TwoLayerGeometry whose COMMON-layer
          signature hashes precompute/endpoint_identity.py instead of solve/ray_geometry.py.
          ensure_column() writes this state's aerosol column before the worker
          (or the CPU prefetch helper) hands over, so prepare() only loads it.
"""

import copy
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
import sys
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

if __name__ == '__main__':
    sys.dont_write_bytecode = True


def geometry_class(layers):
    """Return the same endpoint layout for planning and preparation."""
    from . import ray_geometry as gm

    if int(layers) == 2:
        from ..precompute import endpoint_identity

        endpoint_identity.check(gm)
        return gm.EndpointTwoLayerGeometry
    return gm.ResidentGeometry


def host_geometry(s, scope, cache, layers=1):
    """Prepare arrays on a private NumPy kernel before the worker promotes them to a device."""
    import numpy as np
    from ..atmosphere.stratosphere import attach
    from ..precompute import endpoint_identity

    attach(s, scope)
    cls = geometry_class(layers)
    host = copy.copy(s)
    host.kernel = copy.copy(s.kernel)
    host.kernel.xp = np
    geometry = cls(host, scope, cache, prepare_on_host=True)
    if int(layers) == 2:
        geometry.stats.update(layers=2, geometry_identity=endpoint_identity.VERSION)
    return geometry


def cache_complete(geometry):
    return geometry.packed().complete() and (
        not hasattr(geometry, 'column_path') or (geometry.cache / 'source_height.json').is_file()
    )


@dataclass(frozen=True, slots=True)
class CacheStatus:
    """Report what was ready on arrival separately from how the column was obtained."""

    cache: str
    common: str
    column: str | None


def prepare_cache(geometry, root):
    """Build common endpoints under the signature lock, then take only the height lock if needed."""
    with (root / (geometry.stats['signature'] + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        common = 'hit' if cache_complete(geometry) else 'miss'
        build_cells(geometry)
    if not hasattr(geometry, 'column_path'):  # One-layer endpoints include their own column.
        return CacheStatus(common, common, None)
    result = _resolve_column(geometry)
    return CacheStatus(common if result.ready else 'miss', common, result.method)


def column_ready(geometry):
    """Whether this state's aerosol column is reusable (layers=1: always True)."""
    if not hasattr(geometry, 'column_path'):
        return True
    rays = _packed_ray_count(geometry)
    return rays is not None and read_column(geometry.column_path(geometry.s.kernel.height), rays) is not None


def _packed_ray_count(geometry):
    try:
        rays = json.loads((geometry.cache / 'packed/layout.json').read_text())['rays']
        return rays if type(rays) is int and rays >= 0 else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def read_column(path, rays):
    """Read one checked snapshot of a raw aerosol column, or return None on a cache miss."""
    import numpy as np

    side = path.with_suffix('.f4.sha256')
    try:
        if path.is_symlink() or side.is_symlink() or not path.is_file() or not side.is_file():
            return None
        digest = side.read_bytes().strip()
        if path.stat().st_size != 4 * rays:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) != 4 * rays or hashlib.sha256(data).hexdigest().encode('ascii') != digest:
        return None
    column = np.frombuffer(data, 'f4')
    return column if np.isfinite(column).all() else None


@dataclass(frozen=True, slots=True, eq=False)
class _Column:
    values: 'np.ndarray'
    method: str
    source_height: float | None
    ready: bool  # True only for a verified snapshot found before acquiring the writer lock.


def ensure_column(geometry):
    """Prepare the aerosol column on the CPU, and return the cache outcome (None for layers=1)."""
    return _resolve_column(geometry).method if hasattr(geometry, 'column_path') else None


def load_or_build_column(geometry, host=None):
    """Return the checked values, how they were obtained and the original source height."""
    result = _resolve_column(geometry, host)
    return result.values, result.method, result.source_height


def _resolve_column(geometry, host=None):
    """Read one snapshot. After a miss, retry under the shared per-height writer lock."""
    import numpy as np
    from ..atmosphere.tropo_profile import same_source
    from ..foundation.timers import stage

    height = geometry.s.kernel.height
    preparing_on_cpu = host is None
    path = geometry.column_path(height)
    rays = _packed_ray_count(geometry) if host is None else len(host['dirs'])
    known_size = rays is not None
    if rays is None:
        host, _ = geometry.host_arrays()
        rays = len(host['dirs'])
    source = json.loads((geometry.cache / 'source_height.json').read_text())['height']
    with stage('aerosol_column_load'):
        column = read_column(path, rays)
    if column is not None:
        return _Column(column, 'cached', source, ready=known_size)
    path.parent.mkdir(exist_ok=True)
    with path.with_suffix('.f4.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        column = read_column(path, rays)
        if column is not None:
            return _Column(column, 'cached', source, ready=False)
        if host is None:
            host, _ = geometry.host_arrays()
        started = time.monotonic()
        if same_source(geometry.s, source, height):
            column = np.array(host['end_col'][:, 1])
            how = 'common layer (same height)'
        else:
            with stage('aerosol_column_compute'):
                column = geometry.recompute_column(host, height)
            how = 'computed'
        column = np.asarray(column, dtype='f4')
        if column.shape != (len(host['dirs']),):
            raise RuntimeError('E_AEROSOL_COLUMN: wrong length')
        if not np.isfinite(column).all():
            raise RuntimeError('E_AEROSOL_COLUMN: nonfinite values')
        data = column.tobytes()
        tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
        side = path.with_suffix('.f4.sha256')
        side_tmp = tmp.with_suffix('.sha256.tmp')
        try:
            tmp.write_bytes(data)
            side_tmp.write_text(hashlib.sha256(data).hexdigest() + '\n', encoding='ascii')
            os.replace(tmp, path)
            os.replace(side_tmp, side)
        finally:
            tmp.unlink(missing_ok=True)
            side_tmp.unlink(missing_ok=True)
        if preparing_on_cpu:
            print(f'CPU_AEROSOL_COLUMN height={height} how={how} seconds={time.monotonic() - started:.2f}', flush=True)
        return _Column(column, how, source, ready=False)


def build_cells(geometry, count=None):
    """Build/resume the packed cache (count is accepted for interface parity; the
    packed cache is always built for the whole grid).  Returns array bytes."""
    started = time.monotonic()
    geometry.build_packed()
    layout = json.loads((geometry.packed().folder / 'layout.json').read_text())
    import numpy as np

    total = sum(int(np.prod(shape)) * np.dtype(layout['dtypes'][k]).itemsize for k, shape in layout['shapes'].items())
    print(
        f'CPU_ENDPOINTS packed cells={layout["cells"]} bytes={total} seconds={time.monotonic() - started:.1f}',
        flush=True,
    )
    return total
