"""Pack ray geometry, shadow crossings and device tiles for the Metal backend."""

from __future__ import annotations

from typing import NamedTuple

import mlx.core as mx
import numpy as np

from ..foundation.top import Domain
from . import numpy_reference as ref
from .arithmetic import split
from .mlx_boundary import boundary_all as _boundary_all, boundary_key as _boundary_key
from .mlx_inputs import domain_key as _domain_key
from .mlx_runtime import device as _device


_MIN_SPAN = 1e-8


def live_segments(edges, lower):
    """Row-major order also defines the rank of each retained interval."""
    row, col = np.nonzero(np.diff(edges, axis=1) > _MIN_SPAN)
    return row, edges[row, col], edges[row, col + 1], lower[row, col]


def shadow_rank(quad, ascending, delta, side):
    """Rank a crossing measured from the nearer quadrature endpoint."""
    up = np.searchsorted(quad * quad, delta, side)
    down = np.searchsorted(-((1.0 - quad) ** 2), delta, side)
    return np.where(ascending, up, down)


def shadow_interval(p, d):
    """Open interval behind the Earth inside the solar cylinder along each ray (km)."""
    r_earth = 6371.0
    rho = np.hypot(p[0], p[1])
    c = (rho - r_earth) * (rho + r_earth)
    a = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
    b = p[0] * d[:, 0] + p[1] * d[:, 1]
    disc = b * b - a * c
    q = -b - np.copysign(np.sqrt(np.maximum(disc, 0.0)), b)
    first = np.divide(q, a, out=np.zeros_like(a), where=a != 0.0)
    second = np.divide(c, q, out=np.zeros_like(q), where=q != 0.0)
    lo, hi = np.minimum(first, second), np.maximum(first, second)
    axial = a == 0.0
    lo[axial], hi[axial] = -np.inf, np.inf
    plane = np.divide(-p[2], d[:, 2], out=np.zeros_like(a), where=d[:, 2] != 0.0)
    lo = np.where(d[:, 2] < 0.0, np.maximum(lo, plane), lo)
    hi = np.where(d[:, 2] > 0.0, np.minimum(hi, plane), hi)
    active = np.where(axial, c < 0.0, disc > 0.0) & ((d[:, 2] != 0.0) | (p[2] < 0.0)) & (lo < hi)
    bound = float(np.finfo(np.float32).max)
    return (
        np.where(active, np.clip(lo, -bound, bound), 0.0),
        np.where(active, np.clip(hi, -bound, bound), 0.0),
    )


def _shadow_nodes(p, d, edges, lower, quad, counts):
    """Encode the open cylinder interval as two ranks in each compact ray."""
    lo, hi = shadow_interval(p, d)
    nq = len(quad)
    qu = np.asarray(quad, dtype=np.float64)

    def rank(t, side):
        result = np.zeros(len(t), np.int32)
        after = (t >= edges[:, -1]) & (hi > lo)
        result[after] = counts[after] * nq
        mid = np.flatnonzero((t > edges[:, 0]) & (t < edges[:, -1]) & (hi > lo))
        if len(mid):
            edge = edges[mid]
            j = (edge[:, 1:] <= t[mid, None]).sum(axis=1)
            a, b = edge[np.arange(len(j)), j], edge[np.arange(len(j)), j + 1]
            asc = lower[mid, j]
            x = (t[mid] - np.where(asc, a, b)) / (b - a)
            k = shadow_rank(qu, asc, x, side)
            before = (np.diff(edge, axis=1) > _MIN_SPAN) & (np.arange(edge.shape[1] - 1) < j[:, None])
            result[mid] = before.sum(axis=1) * nq + np.where(b - a > _MIN_SPAN, k, 0)
        return result

    return np.column_stack((rank(lo, 'right'), rank(hi, 'left')))


def segment_heights(p, d, e0, e1, anchor_h, domain_key):
    """Local radial origin for interior samples, and FP32 Simpson boundary geometry."""
    top, _, lower_end, air_end = domain_key
    # Measure radial displacement from a nearby shell before casting the anchor
    # to FP32. Adding a tiny step to a pre-rounded absolute height can otherwise
    # put an interior node on the wrong side of a half-ULP rounding threshold.
    shell = np.where(anchor_h < lower_end * 0.5, 0.0, lower_end)
    shell = np.where(abs(anchor_h - air_end) < abs(anchor_h - shell), air_end, shell)
    # SimpsonPrefix splits the original path coordinates, including the FP64
    # segment midpoint. Evaluate its three double-single radii in one batch.
    with ref.flush_to_zero():
        t = np.column_stack((e0, (e0 + e1) / 2, e1))
        radius = ref.path_point(split(p[..., None]), split(d[..., None]), split(t))[2]
        start, inside, end = ref.path_height(radius, Domain(top_km=top)).T
    return anchor_h - shell, shell, start, inside, end


def _ray_order(cell, counts, include_empty, upward_only):
    """Group similar walk lengths within each compensated cell projection."""
    mask = np.ones(len(counts), bool) if include_empty else counts > 0
    if upward_only and len(counts):
        mask &= np.asarray(cell['dloc'][:, 2], 'f4') > 0
        mask &= np.asarray(cell['weight'], 'f4') != 0
    rays = np.flatnonzero(mask)
    return rays[np.argsort(counts[rays], kind='stable')].astype('i4')


class TileSize(NamedTuple):
    rays: int
    nodes: int
    segments: int


class DeviceRays(NamedTuple):
    """One slice of the cell → ray → interval layout, with local offsets."""

    nr: int
    nseg: int
    cell_off: mx.array | None = None
    seg_off: mx.array | None = None
    rays: mx.array | None = None
    frames: mx.array | None = None
    intervals: mx.array | None = None
    polar: mx.array | None = None


class CompactRays:
    """Host-side ray inputs. Storage depends only on rays and retained intervals."""

    def __init__(self, cells, include_empty=False, upward_only=False):
        self.cells = tuple(cells)
        self.include_empty = include_empty
        self.upward_only = upward_only
        self._boundary_cache = {}
        self._shadow_cache = {}
        self._dev_tile_cache = {}
        self._ext_seg_cache = {}
        self._panels_cache = {}
        self._vp_cache = {}

        counts = [np.count_nonzero(np.diff(g['edges'], axis=1) > _MIN_SPAN, axis=1) for g in self.cells]
        self.order = [_ray_order(g, n, include_empty, upward_only) for g, n in zip(self.cells, counts)]
        self.cell_off = np.r_[0, np.cumsum([len(q) for q in self.order])].astype('i4')
        ordered = [n[q] for n, q in zip(counts, self.order)]
        ordered_counts = np.concatenate(ordered) if ordered else np.zeros(0, 'i4')
        self.seg_off = np.r_[0, ordered_counts.cumsum()].astype('i4')
        self.frames = np.empty((len(self.cells), 14), 'f4')
        self.rays = np.empty((self.cell_off[-1], 9), 'f4')
        self.mu = np.empty(self.cell_off[-1], 'f8')
        self.segments = np.empty((self.seg_off[-1], 2), 'f4')
        self.samples = [self._pack_cell(i, g) for i, g in enumerate(self.cells)]

    def _pack_cell(self, i, g):
        """Every direction in a cell shares its origin and target frame."""
        lo, hi = self.cell_off[i : i + 2]
        a, b = self.seg_off[[lo, hi]]
        if not len(g['d']):
            self.frames[i] = 0.0
            return 0
        p = np.asarray(g['p'][0], 'f8')
        self.frames[i, :3] = p
        self.frames[i, 3:12] = g['target'][0].T.ravel()
        self.frames[i, 12] = np.linalg.norm(p) - 6371.0
        rho_p = np.hypot(p[0], p[1])
        self.frames[i, 13] = (rho_p - 6371.0) * (rho_p + 6371.0)
        index = self.order[i]
        d = np.asarray(g['d'][index], 'f8')
        ray = self.rays[lo:hi]
        ray[:, :3], ray[:, 3:6] = d, g['dloc'][index]
        ray[:, 6] = np.hypot(d[:, 0], d[:, 1])
        ray[:, 7] = d @ p
        ray[:, 8] = g['weight'][index]
        self.mu[lo:hi] = d[:, 2]

        _, start, end, lower = live_segments(g['edges'][index], g['lower'][index])
        width = end - start
        self.segments[a:b, 0] = np.where(lower, start, end)
        self.segments[a:b, 1] = np.where(lower, width, -width)
        return int(b - a) * g['nq']

    def matches(self, cells):
        return len(cells) == len(self.cells) and all(old is new for old, new in zip(self.cells, cells))

    def tiles(self, limit):
        begin = used = 0
        for i, samples in enumerate(self.samples):
            if i > begin and (used + samples > limit or self.cells[i]['nq'] != self.cells[begin]['nq']):
                yield begin, i
                begin, used = i, 0
            used += samples
        if begin < len(self.cells):
            yield begin, len(self.cells)

    def capacity(self, tiles):
        """Fixed buffer sizes for the entire pass, including partial final tiles."""
        rays = nodes = segments = 0
        for lo, hi in tiles:
            begin, end = self.cell_off[[lo, hi]]
            rays = max(rays, int(end - begin))
            segments = max(segments, int(self.seg_off[end] - self.seg_off[begin]))
            nodes = max(nodes, sum(self.samples[lo:hi]))
        return TileSize(rays, nodes, segments)

    def tile(self, lo, hi):
        co = self.cell_off[lo : hi + 1]
        begin, end = co[[0, -1]]
        ro = self.seg_off[begin : end + 1]
        return co - begin, ro - ro[0], self.rays[begin:end], self.segments[ro[0] : ro[-1]], self.frames[lo:hi]

    def device_tile(self, lo, hi, L, bd, *, need_polar=True):
        key = (lo, hi, L if need_polar else -1)
        cached = self._dev_tile_cache.get(key)
        if cached is not None:
            return cached
        co, ro, host, intervals, frames = self.tile(lo, hi)
        nr, nseg = len(host), len(intervals)
        if not nr:
            return DeviceRays(0, 0)
        d_co, d_ro = _device(co, 'i4'), _device(ro, 'i4')
        d_host, d_frames = _device(host), _device(frames)
        d_intervals = _device(intervals) if nseg else bd
        if need_polar:
            polar = (128 * L / np.pi) * np.arccos(np.clip(self.mu[self.cell_off[lo] : self.cell_off[hi]], -1.0, 1.0))
            knot = np.rint(polar).astype('i4')
            d_polar = _device(np.column_stack((knot, polar - knot)))
        else:
            d_polar = None
        result = DeviceRays(nr, nseg, d_co, d_ro, d_host, d_frames, d_intervals, d_polar)
        nbytes = co.nbytes + ro.nbytes + host.nbytes + intervals.nbytes + frames.nbytes + (nr * 8 if need_polar else 0)
        if nbytes <= (8 << 20) and len(self._dev_tile_cache) < 4:
            self._dev_tile_cache[key] = result
        return result

    def shadow_tile(self, lo, hi, u):
        u_arr = np.asarray(u, 'f8')
        key = (lo, hi, u_arr.tobytes())
        cached = self._shadow_cache.get(key)
        if cached is not None:
            return cached
        co = self.cell_off[lo : hi + 1]
        begin, end = int(co[0]), int(co[-1])
        ro = self.seg_off[begin : end + 1] - self.seg_off[begin]
        shadow = np.empty((end - begin, 2), 'i4')
        for i in range(lo, hi):
            g = self.cells[i]
            index = self.order[i]
            if len(index):
                a, b = self.cell_off[i : i + 2] - begin
                shadow[a:b] = _shadow_nodes(
                    g['p'][0], g['d'][index], g['edges'][index], g['lower'][index], u_arr, np.diff(ro[a : b + 1])
                )
        d_shadow = _device(shadow, 'i4')
        if shadow.nbytes <= (4 << 20) and len(self._shadow_cache) < 4:
            self._shadow_cache[key] = d_shadow
        return d_shadow

    def ext_seg_tile(self, lo, hi, domain):
        """Local anchors and Simpson boundary geometry for extended domains."""
        if not ref.support_extended(domain):
            return None
        domain_key = _domain_key(domain)
        key = (lo, hi, domain_key)
        cached = self._ext_seg_cache.get(key)
        if cached is not None:
            return cached
        co = self.cell_off[lo : hi + 1]
        begin, end = int(co[0]), int(co[-1])
        ro = self.seg_off[begin : end + 1]
        nseg = int(ro[-1] - ro[0])
        if not nseg:
            return None
        ext = np.empty((nseg, 11), 'f4')
        R = 6371.0
        pos_off = 0
        for i in range(lo, hi):
            g = self.cells[i]
            index = self.order[i]
            if not len(index):
                continue
            d = np.asarray(g['d'][index], 'f8')
            edges = np.asarray(g['edges'][index], 'f8')
            row, lo_e, hi_e, asc = live_segments(edges, g['lower'][index])
            m = len(row)
            if not m:
                continue
            base = np.where(asc, lo_e, hi_e)
            dr = d[row]
            p = np.asarray(g['p'][index[row]], 'f8')
            pos = p + base[:, None] * dr
            r = np.linalg.norm(pos, axis=1)
            rho = np.hypot(pos[:, 0], pos[:, 1])
            sl = ext[pos_off : pos_off + m]
            sl[:, :3] = pos
            sl[:, 4] = np.sum(pos * dr, axis=1)
            sl[:, 5] = (rho - R) * (rho + R)
            sl[:, 6] = np.sum(pos[:, :2] * dr[:, :2], axis=1)
            sl[:, 3], sl[:, 7], sl[:, 8], sl[:, 9], sl[:, 10] = segment_heights(p, dr, lo_e, hi_e, r - R, domain_key)
            pos_off += m
        d_ext = _device(ext)
        if ext.nbytes <= (8 << 20) and len(self._ext_seg_cache) < 4:
            self._ext_seg_cache[key] = d_ext
        return d_ext

    def boundary_tile(self, lo, hi, constants):
        key = _boundary_key(constants)
        cached = self._boundary_cache.get(key)
        if cached is None:
            if len(self._boundary_cache) >= 2:
                self._boundary_cache.clear()
            all_data, all_indices = _boundary_all(self.cells, self.order, constants)
            dev = (
                (_device(all_data), _device(all_indices, 'i4'))
                if (all_data.nbytes + all_indices.nbytes) <= (8 << 20)
                else None
            )
            cached = self._boundary_cache[key] = (all_data, all_indices, dev)
        begin, end = int(self.cell_off[lo]), int(self.cell_off[hi])
        if cached[2] is not None and begin == 0 and end == int(self.cell_off[-1]):
            return cached[2]
        return _device(cached[0][begin:end]), _device(cached[1][begin:end], 'i4')
