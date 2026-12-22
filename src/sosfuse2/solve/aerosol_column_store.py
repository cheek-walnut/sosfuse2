"""Read or build the checked aerosol column file of one scale height."""

from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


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
