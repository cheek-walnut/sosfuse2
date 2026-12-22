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
import json
import sys
import time

if __name__ == '__main__':
    sys.dont_write_bytecode = True
from .aerosol_column_store import packed_ray_count, read_column


def geometry_class(layers):
    """Return the same endpoint layout for planning and preparation."""
    from . import ray_geometry as gm

    if int(layers) == 2:
        from ..precompute import endpoint_identity

        from types import SimpleNamespace
        from ..precompute import packed_cache
        from . import endpoint_cells, ray_bundle

        endpoint_identity.check(
            SimpleNamespace(
                FIELDS=packed_cache.FIELDS,
                DTYPES=packed_cache.DTYPES,
                TRAIL=packed_cache.TRAIL,
                pack=endpoint_cells.pack,
                TransientGeometry=endpoint_cells.TransientGeometry,
                aerosol_column=gm.aerosol_column,
                _csr_vector=ray_bundle.csr_vector,
            )
        )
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
    # Keep device modules and mutable launch history private to each kernel.
    for name in ('raw', 'attributes', '_transport_sources', 'device_constants', 'ground_sh_tables'):
        setattr(host.kernel, name, {})
    for name in ('raw_options', 'device_profile_identity', 'device_layer_sha256', '_refracted_windows'):
        vars(host.kernel).pop(name, None)
    vars(host.kernel).pop('split', None)
    vars(host.kernel).pop('fast', None)
    vars(host.kernel).pop('budget', None)
    vars(host.kernel).pop('visitor_plans', None)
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
    from .ray_geometry import resolve_column

    result = resolve_column(geometry)
    return CacheStatus(common if result.ready else 'miss', common, result.method)


def column_ready(geometry):
    """Whether this state's aerosol column is reusable (layers=1: always True)."""
    if not hasattr(geometry, 'column_path'):
        return True
    rays = packed_ray_count(geometry)
    return rays is not None and read_column(geometry.column_path(geometry.s.kernel.height), rays) is not None


def ensure_column(geometry):
    """Prepare the aerosol column on the CPU, and return the cache outcome (None for layers=1)."""
    from .ray_geometry import resolve_column

    return resolve_column(geometry).method if hasattr(geometry, 'column_path') else None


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
