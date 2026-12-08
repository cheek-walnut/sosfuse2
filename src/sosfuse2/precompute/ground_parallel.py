"""Spawn whole ground cells: preserve incoming quadrature and each cell's reduction order."""

import json
import multiprocessing
import os
import time
import types
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .column_parallel import default_workers, event_fields, freeze, thaw
from . import column_parallel as cp

ENV = 'SOSFUSE2_GROUND_WORKERS'
_STATE = None
_SOURCE_DRIFT = None


def workers():
    raw = os.environ.get(ENV, '').strip()
    if not raw:
        return default_workers()
    try:
        value = int(raw)
        if value > 0:
            return value
    except ValueError:
        pass
    raise ValueError('E_GROUND_WORKERS: expected positive integer')


def _functions(scope, sun):
    from ..foundation.top import Domain

    old = scope.b.sh.old
    incoming = scope.b.sh.incoming
    return types.SimpleNamespace(
        domain=getattr(old, 'domain', Domain()),
        incoming=incoming,
        frame=old.probe.frame,
        boundaries=old.probe.boundaries,
        gl=old.probe.gl,
        total_columns=old.total_columns,
        geometry_segments=old.geometry_segments,
        profiles=old.profiles,
        lookup=type(sun).lookup,
    )


def _init(frozen, data, kind, sources):
    global _STATE, _SOURCE_DRIFT
    _SOURCE_DRIFT = cp.source_drift(sources)
    if _SOURCE_DRIFT is not None:
        return
    f = thaw(frozen)
    f.probe = types.SimpleNamespace(boundaries=f.boundaries, gl=f.gl)
    _STATE = (f, data, kind)


def _run(task):
    cp.check_source(_SOURCE_DRIFT)
    return _cell(*_STATE, task)


def _cell(f, data, kind, task):
    if kind == 'aerosol':
        p, d = task
        return f.total_columns(p, d, 24)[:, 1]
    h, chi, radius, sun, optics, profile, suncol, method = data
    cell = task
    ih, ic = divmod(cell, len(chi))
    r = radius + h[ih]
    ch = chi[ic]
    loc, w = f.incoming(r, ch, 1)
    p, up, ex = f.frame(np.array(r), ch)
    ey = np.cross(up, ex)
    d = loc[:, 0, None] * ex + loc[:, 1, None] * ey + loc[:, 2, None] * up
    p = np.broadcast_to(p, d.shape)
    end = f.boundaries(p, d)[:, -1]
    q = p + end[:, None] * d
    re = np.linalg.norm(q, axis=-1)
    from ..rays.ray_columns import integrate, replace

    exact = optics is not None and method == 'exact'
    # exact (density.sun_method, T3g): the GL24 walk keeps the base and strato columns; the selected PROFILE columns
    # come from the closed form over the same [0, end] (host and strato kinds alike).
    col, corrected, st = integrate(
        p, d, f, 24, legacy=True, optics=None if exact else optics, profile=profile if kind in ('strato', 'refracted') else None
    )
    if exact:
        from ..atmosphere.density import exact_profile_columns

        corrected = exact_profile_columns(p, d, end, optics)
    if optics is not None:
        col = replace(col, corrected, optics)
    if kind == 'refracted':
        return loc, w, col, st, q[:, 2] / re, re < radius + 1e-5
    sc, lit = f.lookup(sun, q, np.maximum(radius, re))
    ec = np.arccos(np.clip(q[:, 2] / re, -1, 1))
    if kind == 'host':
        candidate = (np.cos(ec) > 0) & lit & (re < radius + 1e-5) & (w > 0)
        return loc, w, q, re, col[:, [0, 2, 3, 4]], candidate
    from ..atmosphere.stratosphere import sun_lookup

    ssc, _ = sun_lookup(q, np.maximum(radius, re), sun, suncol)
    return loc, w, sc, lit, col, st, ssc, ec, re


def _map(f, data, kind, tasks):
    count = workers()
    started = time.monotonic()
    if count > 1 and len(tasks) > 1:
        result, reason = 'parallel', None
        try:
            frozen = freeze(f, list(vars(f)))
            with ProcessPoolExecutor(
                min(count, len(tasks)),
                mp_context=multiprocessing.get_context('spawn'),
                initializer=_init,
                initargs=(frozen, data, kind, cp.SOURCE_HASHES),
            ) as pool:
                out = list(pool.map(_run, tasks))
        except Exception as exc:  # noqa: BLE001 - Fall back to serial ground preparation if any worker fails.
            result = 'fallback'
            reason = str(exc).split(':')[0] if str(exc).startswith('E_') else type(exc).__name__
        print(
            json.dumps(
                dict(
                    event='PHASE',
                    phase='ground_parallel',
                    **event_fields(),
                    kind=kind,
                    workers=count,
                    result=result,
                    reason=reason,
                    seconds=time.monotonic() - started,
                )
            ),
            flush=True,
        )
        if result == 'parallel':
            return out
    # No partial writes escape a failed map.
    f.probe = types.SimpleNamespace(boundaries=f.boundaries, gl=f.gl)
    return [_cell(f, data, kind, task) for task in tasks]


def cells(s, scope, kind, optics=None, profile=None, suncol=None, method=None):
    """method: density.sun_method() value for the PROFILE columns (resolved here when omitted), shipped to every worker."""
    from ..atmosphere.density import SUN_METHODS, sun_method

    method = 'gl' if optics is None else sun_method() if method is None else method
    if method not in SUN_METHODS:
        raise ValueError('E_SUN_METHOD: expected gl or exact')
    g = s.geo
    sun = types.SimpleNamespace(h=g.sun.h, x=g.sun.x, col=g.sun.col, domain=g.sun.domain)
    optics = None if optics is None else {k: v for k, v in optics.items() if k != 'old'}
    data = (g.h, g.chi, 6371.0 if kind == 'strato' else scope.b.R, sun, optics, profile, suncol, method)
    return _map(_functions(scope, g.sun), data, kind, list(range(g.ns)))


def aerosol(scope, sun, p, d):
    if not len(d):
        return np.empty(0)
    tasks = [(p[lo : lo + 8192], d[lo : lo + 8192]) for lo in range(0, len(d), 8192)]
    return np.concatenate(_map(_functions(scope, sun), None, 'aerosol', tasks))


_REFRACTED_GEOMETRY = {}


def refracted_ground_geometry(s, scope, layer):
    """Per cell (direction, weight, columns, layer column, solar cosine at the ray end, reaches the ground).

    These arrays do not depend on wavelength. With a stratospheric layer they are the ground
    geometry that the layer already holds; otherwise one state keeps its own copy in this process.
    """
    if layer and scope.b.R == 6371.0:
        from ..atmosphere.stratosphere import _ground_geometry

        _, held = _ground_geometry(s, scope, scope.b.sh.old, layer['profile'])
        return [(loc, w, col, st, np.cos(ec), re < 6371.0 + 1e-5) for loc, w, _, _, col, st, _, ec, re in held]
    import hashlib

    from ..atmosphere.density import profile_identity, sun_method

    optics = s.density_optics
    digest = hashlib.sha256()
    for a in (s.geo.h, s.geo.chi, s.geo.sun.h, s.geo.sun.x, s.geo.sun.col):
        digest.update(np.ascontiguousarray(a).tobytes())
    digest.update(json.dumps(dict(
        state=s.fuse_state, cfg=s.geo.cfg, radius=scope.b.R, domain=getattr(scope, 'domain', None) and scope.domain.identity(),
        layer=layer and [layer['profile'][k] for k in ('center', 'sigma', 'norm')],
        density=[optics['mask'], profile_identity(optics)['sha256'], sun_method()],
    ), sort_keys=True, default=str).encode())
    key = digest.hexdigest()
    if key not in _REFRACTED_GEOMETRY:
        _REFRACTED_GEOMETRY.clear()  # one state at a time
        _REFRACTED_GEOMETRY[key] = cells(s, scope, 'refracted', optics, layer['profile'] if layer else None)
    return _REFRACTED_GEOMETRY[key]


def prepare_refracted_ground(s, scope):
    from ..atmosphere.stratosphere import set_ground

    albedo = s.fuse_state['parameters']['albedo']
    if albedo == 0:
        return
    layer = getattr(s, 'strato', None)
    ext = np.vstack((s.ext, layer['ext'] if layer else np.zeros(s.W)))
    geometry = refracted_ground_geometry(s, scope, layer)
    scale = albedo / np.pi
    empty_loc = np.empty((0, 3), 'f8')
    empty_val = np.empty((0, s.W), 'f8')
    # Group lanes sharing the same beam and extinction vector (for example, padded tail wavelengths).
    lane_groups = {}
    for j, beam in enumerate(s.solar_beams):
        ext_j = np.ascontiguousarray(ext[:, j], 'f8')
        key = (beam.serial, ext_j.tobytes())
        lane_groups.setdefault(key, (beam, ext_j, []))[2].append(j)
    unique_lanes = list(lane_groups.values())

    def rows():
        # The bent beam is evaluated for rays that reach the ground only, many cells in one call.
        # Rays below the geometric horizon stay: refraction can still light their ground point.
        for lo in range(0, len(geometry), 128):
            part = geometry[lo : lo + 128]
            lengths = [len(g[4]) for g in part]
            cosine = np.concatenate([g[4] for g in part])
            hit_all = np.concatenate([g[5] for g in part])
            reached = np.flatnonzero(hit_all)
            if not len(reached):
                for _ in part:
                    yield empty_loc, empty_val
                continue
            direct_reached = np.zeros((len(reached), s.W))
            mu_reached = cosine[reached]
            for beam, ext_j, lanes in unique_lanes:
                values = beam.ground(mu_reached, ext_j)
                for j in lanes:
                    direct_reached[:, j] = values
            lit_mask = np.any(direct_reached > 0, axis=1)
            if not np.any(lit_mask):
                for _ in part:
                    yield empty_loc, empty_val
                continue
            # Evaluate optical depth and exponential only for ground-hitting, sunlit rays.
            lit_in_reached = np.flatnonzero(lit_mask)
            lit_global = reached[lit_in_reached]
            direct_lit = direct_reached[lit_in_reached]
            offsets = np.cumsum([0, *lengths])
            loc_parts, w_parts, col_parts, st_parts = [], [], [], []
            cell_counts = []
            for idx, (loc, w, col, st, _, _) in enumerate(part):
                a, b = int(offsets[idx]), int(offsets[idx + 1])
                c0 = int(np.searchsorted(lit_global, a, side='left'))
                c1 = int(np.searchsorted(lit_global, b, side='left'))
                cell_counts.append(c1 - c0)
                if c1 > c0:
                    local = lit_global[c0:c1] - a
                    loc_parts.append(loc[local])
                    w_parts.append(w[local])
                    col_parts.append(col[local])
                    if layer:
                        st_parts.append(st[local])
            col_lit = np.concatenate(col_parts, axis=0)
            optical = col_lit @ s.ext
            if layer:
                optical += np.concatenate(st_parts)[:, None] * layer['ext']
            val_lit = scale * direct_lit * np.exp(-optical) * np.concatenate(w_parts)[:, None]
            loc_lit = np.concatenate(loc_parts, axis=0)
            pos = 0
            for count in cell_counts:
                if count:
                    yield loc_lit[pos : pos + count], val_lit[pos : pos + count]
                    pos += count
                else:
                    yield empty_loc, empty_val

    set_ground(s, rows())
