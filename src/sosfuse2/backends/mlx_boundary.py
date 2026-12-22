"""Pack end columns for the Metal Lambert boundary, including profile corrections."""

import hashlib
import math

import numpy as np

from ..atmosphere.stratosphere import walk_key
from . import numpy_reference as ref


_RADIUS = 6371.0
_GL2 = (0.5 - 0.5 / math.sqrt(3.0), 0.5 + 0.5 / math.sqrt(3.0))


def _ground_integrator(constants):
    """Use shell quadrature only for profiles whose cutoffs lie on knots."""
    domain = constants.get('domain')
    if domain is None or constants['columns'].main_method == 'gl24':
        return None
    if ref.support_extended(domain):
        for edge in (domain.lower_end, domain.air_end):
            index = edge / float(domain.step_km)
            if abs(index - round(index)) >= 1e-9:
                return None
    return _GroundColumns(constants, domain)


class _GroundColumns:
    """Two Gauss points per radial interval of a monotone ground ray."""

    def __init__(self, constants, domain):
        self.step = float(domain.step_km)
        self.top = float(domain.top_km)
        self.extended = ref.support_extended(domain)
        self.lower_end = float(domain.lower_end)
        self.air_end = float(domain.air_end)
        self.max_end = max(self.air_end, self.lower_end) if self.extended else self.top
        self.limit = max(1, math.ceil(self.top / self.step))

        optics = constants.get('density_optics')
        self.table = None
        if optics is not None:
            self.table = np.asarray(optics['table'], 'f8')
            self.limit = len(self.table) - 1
            self.mask = int(optics['mask'])
            default = self.table[0, 0] if self.mask & 1 else 1.0
            self.air0 = float(optics.get('air_surface', default))

        self.strat = 'strato_ext' in constants
        if self.strat:
            profile = constants['strato_profile']
            self.center = float(profile['center'])
            self.inv_sigma = 1.0 / float(profile['sigma'])
            self.inv_norm = 1.0 / float(profile['norm'])

    def correct(self, g, rays, hits, data):
        """Return False when this cell needs the general reference integrator."""
        end = np.asarray(g['edges'][rays, -1], 'f8')
        active = hits & (end > 1e-8)
        if not np.any(active):
            return True
        p = np.asarray(g['p'][0], 'f8')
        d = np.asarray(g['d'][rays[active]], 'f8')
        end = end[active]
        radius = float(np.linalg.norm(p))
        b = d @ p
        terminal = np.linalg.norm(p[None, :] + end[:, None] * d, axis=1)
        downward = np.all(b < 0.0) and np.all(terminal <= _RADIUS + 1e-2)
        if not downward or not (_RADIUS - 1e-5 <= radius <= _RADIUS + self.top + 1e-5):
            return False

        columns = self._integrate(radius, b, end)
        if self.table is not None:
            if self.mask & 1:
                data[active, 0] = columns[:, 0]
            if self.mask & 2:
                data[active, 2] = columns[:, 1]
            data[active, 3:5] = columns[:, 2:4]
        if self.strat:
            data[active, 6] = columns[:, 4]
        return True

    def _integrate(self, radius, b, end):
        height = max(0.0, radius - _RADIUS)
        n = min(self.limit, max(1, math.ceil(min(height, self.max_end) / self.step)))
        knots = np.arange(n + 1, dtype='f8') * self.step
        shells = _RADIUS + knots
        delta = (radius - shells) * (radius + shells)
        if self.table is not None:
            base = self.table[:n]
            slope = self.table[1 : n + 1] - base

        # The temporary arrays scale as rays * knots. Stream one batch at
        # a time and round only the completed columns back to FP32.
        columns = np.zeros((len(b), 5), 'f8')
        for start in range(0, len(b), 4096):
            sl = slice(start, start + 4096)
            for h, weight in _quadrature(radius, height, b[sl], end[sl], delta, self.top):
                if self.table is not None:
                    fraction = np.clip((h - knots[:-1]) / self.step, 0.0, 1.0)
                    self._add_molecular(columns[sl], h, weight, base, slope, fraction)
                if self.strat:
                    t = (h - self.center) * self.inv_sigma
                    density = np.exp(-0.5 * (t * t)) * self.inv_norm
                    if self.extended:
                        density = np.where(h <= self.lower_end, density, 0.0)
                    columns[sl, 4] += np.sum(weight * density, axis=1)
        return columns

    def _add_molecular(self, columns, h, weight, base, slope, fraction):
        def interpolate(channel):
            return base[:, channel] + fraction * slope[:, channel]

        def lower(density):
            return np.where(h <= self.lower_end, density, 0.0) if self.extended else density

        air = interpolate(0) if self.mask & 1 else np.exp(-h / 8.0)
        if self.extended:
            air = np.where(h <= self.air_end, air, 0.0)
        if self.mask & 1:
            columns[:, 0] += np.sum(weight * air, axis=1)
        if self.mask & 2:
            columns[:, 1] += np.sum(weight * lower(interpolate(1)), axis=1)
        columns[:, 2] += np.sum(weight * lower(interpolate(2)), axis=1)
        columns[:, 3] += np.sum(weight * lower((air / self.air0) ** 2), axis=1)


def _quadrature(radius, height, b, end, delta, top):
    """Intersect the near side of each shell using the stable quadratic root."""
    b = b[:, None]
    rad = np.sqrt(np.maximum(0.0, b * b - delta))
    crossing = np.clip(delta / (-b + rad), 0.0, end[:, None])
    edges = np.where(delta > 0.0, crossing, 0.0)
    edges[:, 0] = end
    dt = np.maximum(0.0, edges[:, :-1] - edges[:, 1:])
    weight = 0.5 * dt
    for u in _GL2:
        t = edges[:, 1:] + u * dt
        dr2 = t * (2.0 * b + t)
        r = np.sqrt(np.maximum(0.0, radius * radius + dr2))
        yield np.clip(height + dr2 / (r + radius), 0.0, top), weight


def boundary_all(cells, order, constants):
    """Pack five optical columns, interpolation fraction and stratosphere by ray."""
    strat = 'strato_ext' in constants
    needs_columns = constants.get('density_optics') is not None or strat
    fast = _ground_integrator(constants) if needs_columns else None
    size = sum(map(len, order))
    data = np.zeros((size, 7), 'f4')
    indices = np.empty(size, 'i4')
    offset = 0
    for g, rays in zip(cells, order):
        if not len(rays):
            continue
        rows = slice(offset, offset + len(rays))
        offset += len(rays)
        hits = np.asarray(g['hits_ground'][rays], bool)
        indices[rows] = np.where(hits, g['end_index'][rays], -1)
        data[rows, 5] = g['end_fraction'][rays]
        data[rows, :5] = g['end_columns'][rays]
        if not needs_columns or (fast is not None and fast.correct(g, rays, hits, data[rows])):
            continue
        full, profile = ref.boundary_end_columns(g, constants, strat)
        data[rows, :5] = full[rays]
        if strat and profile is not None:
            data[rows, 6] = profile[rays]
    return data, indices


def boundary_key(constants):
    """Identify boundary data for reuse."""
    opt = constants.get('density_optics')
    strat = 'strato_ext' in constants
    method = constants['columns'].main_method if strat or opt is not None else None
    st_key = None
    if strat:
        sp = constants['strato_profile']
        st_key = (float(sp['center']), float(sp['sigma']), float(sp['norm']), sp.get('end_km'))
        if method == 'gl24':
            st_key += walk_key(constants['columns'])
    dom = getattr(opt.get('old'), 'domain', constants.get('domain')) if opt is not None else constants.get('domain')
    dom_key = None if dom is None else (dom.top_km, dom.step_km, dom.lower_end, dom.air_end)
    if opt is None:
        return (method, None, dom_key, st_key)
    return (
        method,
        int(opt['mask']),
        opt.get('air_surface'),
        dom_key,
        opt['table'].shape,
        hashlib.blake2b(np.ascontiguousarray(opt['table']).tobytes(), digest_size=16).digest(),
        st_key,
    )


_boundary_all = boundary_all
