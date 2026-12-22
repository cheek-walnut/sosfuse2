"""Cached, straight observer rays for a batch of solar elevations.

The query packs are pure geometry. A capture for one sky grid can serve many
optical states. Replay still checks every direction in its original order.
"""

import time
from pathlib import Path

import numpy as np

from ..foundation import content_identity, dependencies, paths
from . import endpoint_identity, host_cache


def _location(solver, heights, elevation, azimuth):
    common, signature = endpoint_identity.identity(solver)
    grid = solver.ctx.b
    key = dict(
        kind='query02',
        common=common,
        observer_km=float(grid.sh.OBS),
        radius_km=float(grid.R),
        query_n=getattr(solver.geo, 'query_n', 24),
        sun_elevation_deg=[float(h) for h in heights],
        # Each angle reaches deg2rad with its own dtype. Stacking promotes mixed inputs.
        elevation=host_cache.array_hash(elevation),
        azimuth=host_cache.array_hash(azimuth),
        sources={
            'sosfuse2/' + name: content_identity.file_sha(paths.PKG / name) for name in dependencies.files('query')
        },
    )
    folder = Path(solver.host_cache_root) / ('endpoints_' + signature) / 'query_cache'
    return folder, key


class _IncompatiblePacks(ValueError):
    """A valid capture that cannot be stored as a single array per field."""

    pass


def _pack(captured):
    """Flatten elevations → packs → rays, saving both sets of lengths for replay."""
    packs = [pack for group in captured for pack in group]
    if not packs:
        raise _IncompatiblePacks('no rays')
    first = packs[0]
    names = [key for key in first if key != 'nq']
    for pack in packs:
        if list(pack) != names + ['nq'] or pack['nq'] != first['nq']:
            raise _IncompatiblePacks('different fields or quadrature')
        for name in names:
            data = pack[name]
            if data.shape != (len(pack['d']), *first[name].shape[1:]) or data.dtype != first[name].dtype:
                raise _IncompatiblePacks('incompatible ray arrays for ' + name)

    return dict(
        {key: np.concatenate([pack[key] for pack in packs]) for key in names},
        query_rays=np.array([len(pack['d']) for pack in packs], 'i8'),
        query_packs=np.array([len(group) for group in captured], 'i8'),
        query_nq=np.array([first['nq']], 'i8'),
    )


def _unpack(arrays):
    """Restore original field and pack order using views of the cached arrays."""
    ray_ends = np.cumsum(arrays['query_rays'])[:-1]
    fields = {name: np.split(value, ray_ends) for name, value in arrays.items() if not name.startswith('query_')}
    nq = int(arrays['query_nq'][0])
    packs = [dict({name: parts[i] for name, parts in fields.items()}, nq=nq) for i in range(len(arrays['query_rays']))]
    edges = np.r_[0, np.cumsum(arrays['query_packs'])]
    return [packs[lo:hi] for lo, hi in zip(edges[:-1], edges[1:])]


def get_or_capture(solver, heights, elevation, azimuth, capture):
    """Call capture at most once, including when an optional cache write fails."""
    if (
        getattr(solver, 'host_cache_root', None) is None
        or not solver.ctx.preparation.host_cache
        or getattr(solver, 'observer_refraction', False)
    ):
        return capture()

    folder, key = _location(solver, heights, elevation, azimuth)
    started = time.monotonic()
    captured = None

    def build():
        nonlocal captured
        captured = capture()
        return _pack(captured)

    try:
        arrays = host_cache.cached(folder, key, build)
    except host_cache.CacheUnavailable:
        if captured is None:
            captured = capture()
        result = 'unavailable'
    except _IncompatiblePacks:
        result = 'layout'
    else:
        result = 'miss' if captured is not None else 'hit'
        if captured is None:
            captured = _unpack(arrays)
    host_cache.cache_event('query', result, started)
    return captured
