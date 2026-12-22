"""Tiled cell transport and angular projection on Metal."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import NamedTuple

import mlx.core as mx
import numpy as np

from ..foundation.harmonics import mode_indices
from . import mlx_inputs, numpy_reference as ref
from .arithmetic import cosine, polar_basis
from .mlx_boundary import _boundary_key
from .mlx_constants import _constants
from .mlx_inputs import _validate_source
from .mlx_rays import CompactRays, TileSize
from .mlx_runtime import _device, _launch
from .sh_layout import count


@lru_cache(maxsize=None)
def _basis_table(L):
    """Cubic Taylor coefficients in polar angle for the associated Legendre functions."""
    intervals = 128 * L
    dt = np.pi / intervals
    theta = np.arange(intervals + 1) * dt

    def samples(x):
        return polar_basis(np.cos(x), np.sin(x), L, 'f8')

    center = samples(theta)
    left, right = samples(theta - dt), samples(theta + dt)
    left2, right2 = samples(theta - 2 * dt), samples(theta + 2 * dt)
    odd, odd2 = right - left, right2 - left2
    # Coefficients for powers of the offset in knot spacings, not radians.
    linear = (8 * odd - odd2) / 12
    quadratic = (16 * (right + left - 2 * center) - (right2 + left2 - 2 * center)) / 24
    cubic = (odd2 - 2 * odd) / 12
    return _device(np.stack((center, linear, quadratic, cubic), axis=-1))


def _project_dev(offsets, compact, basis, azimuth, weighted, nc, L, W, mode=0, premul=False):
    K = count(L)
    nwq = (W + 3) // 4
    tg = min(256, ((4 + K + 31) // 32) * 32)
    rows = 1 if mode == 2 else (5 + K if mode == 1 else 4 + K)
    proj_mode = _device([mode], 'i4')
    (moment,) = _launch(
        'project',
        [offsets, basis, azimuth, weighted, compact, proj_mode],
        dict(W=W, K=K, L=L, PREMUL=premul, TG=tg),
        (nwq * tg, nc, 1),
        (tg, 1, 1),
        [((nc, rows, W), mx.float32)],
    )
    return moment


def _reduce_tile(offsets, compact, basis, azimuth, weighted, nc, L, W, albedo, premul=False, ground_only=False):
    if ground_only:
        if albedo == 0:
            return None, np.zeros((nc, W), 'f8')
        f = _project_dev(offsets, compact, basis, azimuth, weighted, nc, L, W, mode=2, premul=premul)
        return None, np.asarray(f, 'f8')[:, 0, :] * (float(albedo) / math.pi)
    if albedo == 0:
        m = _project_dev(offsets, compact, basis, azimuth, weighted, nc, L, W, mode=0, premul=premul)
        return np.asarray(m, 'f8'), np.zeros((nc, W), 'f8')
    out = _project_dev(offsets, compact, basis, azimuth, weighted, nc, L, W, mode=1, premul=premul)
    host = np.asarray(out, 'f8')
    return host[:, :-1, :], host[:, -1, :] * (float(albedo) / math.pi)


def _project(offsets, basis, azimuth, weighted, nc, L, W, premul=False):
    dummy = _device([0.0])
    return np.asarray(_project_dev(offsets, dummy, basis, azimuth, weighted, nc, L, W, mode=0, premul=premul)).astype(
        'f8'
    )


def project_cell(g, c, radiance, basis):
    """Project first-light ray radiances using the same angular reduction."""
    L, W = c['L'], c['W']
    if not len(g['d']):
        return np.zeros((4 + count(L), W), 'f8')
    d = g['d']
    transverse = np.hypot(d[:, 0], d[:, 1])
    cp = np.divide(d[:, 0], transverse, out=np.ones_like(transverse), where=transverse > 1e-12)
    cm = _device(cosine(cp)[:, : L + 1])
    stokes = radiance.transpose(2, 0, 1)
    trace = (stokes[0] + stokes[1]) + stokes[2]
    weighted = mx.concatenate([stokes, trace[None, :, :]]) * _device(g['weight'])[None, :, None]
    return _project(_device([0, len(d)], 'i4'), _device(basis), cm, weighted, 1, L, W)[0]


@lru_cache(maxsize=4)
def _pack_sh_index(L):
    order = [degree * (degree + 1) // 2 + m for m in range(L + 1) for degree in range(m, L + 1)]
    ml_idx = mx.array(order, dtype=mx.int32)
    m_scale = mx.array(
        [1.0 if m == 0 else np.sqrt(2.0) for m in range(L + 1) for _ in range(m, L + 1)], dtype=mx.float32
    )
    return ml_idx, m_scale


def _combine_sh_device(raw_source, c, dc=None):
    """Combine tropospheric and stratospheric SH planes on device in FP32."""
    K = count(c['L'])
    nh, nc = len(c['h']), len(c['chi'])
    ha = dc['ha_dev'] if (dc is not None and 'ha_dev' in dc) else _device(c['ha'])
    hs = dc['hs_dev'] if (dc is not None and 'hs_dev' in dc) else _device(c['strato_density'])
    if c.get('sh_combine_skip', False) and nh <= 128:
        hr = dc['hr_dev'] if (dc is not None and 'hr_dev' in dc) else _device(c['hr'])
        cutoff = mx.array(np.float32(1e-7), dtype=mx.float32) * hr
        zero = mx.array(0.0, dtype=mx.float32)
        ha = mx.where(ha > cutoff, ha, zero)
        hs = mx.where(hs > cutoff, hs, zero)
    ha_cell = mx.broadcast_to(ha[:, None], (nh, nc)).reshape(nh * nc, 1, 1)
    hs_cell = mx.broadcast_to(hs[:, None], (nh, nc)).reshape(nh * nc, 1, 1)
    a = raw_source[:, 10 : 10 + K, :] * ha_cell
    b = raw_source[:, 10 + K : 10 + 2 * K, :] * hs_cell
    return a + b


def _pack_sh_plane(sh_plane, L, W):
    K = count(L)
    ns = sh_plane.shape[0]
    if L <= 16 and W <= 16:
        ml_idx, m_scale = _pack_sh_index(L)
        sh = mx.take(sh_plane, ml_idx, axis=1) * m_scale[None, :, None]
        if W < 16:
            sh = mx.pad(sh, [(0, 0), (0, 0), (0, 16 - W)])
        return mx.flatten(sh).reshape(ns, K, 16)
    return mx.flatten(sh_plane).reshape(ns, K, W)


class _PackedSource(NamedTuple):
    """Visitor kernels consume packed SH. Refinement reads the original planes."""

    rayleigh: mx.array
    packed: mx.array
    plane: mx.array
    upper_packed: mx.array | None = None
    upper_plane: mx.array | None = None

    def materialize(self):
        mx.eval(*(x for x in self if x is not None))


def _pack_source(raw_source, L, W, c=None, dc=None):
    K = count(L)
    ns = raw_source.shape[0]
    src_rayleigh = mx.flatten(raw_source[:, :4, :]).reshape(ns, 4, W)
    strat = c is not None and 'strato_ext' in c
    combine = bool(strat and c.get('sh_combine', False))
    raw = _combine_sh_device(raw_source, c, dc) if combine else raw_source[:, 10 : 10 + K, :]
    plane = mx.flatten(raw).reshape(ns, K, W)
    packed = _pack_sh_plane(plane, L, W)
    if strat and not combine:
        upper = mx.flatten(raw_source[:, 10 + K : 10 + 2 * K, :]).reshape(ns, K, W)
        return _PackedSource(src_rayleigh, packed, plane, _pack_sh_plane(upper, L, W), upper)
    return _PackedSource(src_rayleigh, packed, plane)


@lru_cache(maxsize=2)
def _angular_grid(L, intervals):
    from .arithmetic import basis

    theta = np.arange(intervals + 1) * (np.pi / intervals)
    y = basis(np.cos(theta), L)
    _, m = mode_indices(L)
    az = np.cos(theta[:, None] * m).astype('f4')
    return _device((y[:, None, :] * az[None, :, :]).reshape(-1, len(m)))


def _angular_field(sh_plane, c, intervals):
    n, _, w = sh_plane.shape
    sh = sh_plane.transpose(1, 0, 2).reshape(-1, n * w)
    return mx.matmul(_angular_grid(c['L'], intervals), sh)


_HOST_BOUND_LIMIT = 2_000_000


def _source_bounds_live(field, source, c):
    # By the addition theorem, ||Y||_2 <= (L+1)/sqrt(4*pi). A max-norm
    # bound avoids squaring subnormal or very large SH coefficients.
    K, nc = count(c['L']), len(c['chi'])
    nh = len(c['h'])
    factor = np.float32(1.001 * (c['L'] + 1) * np.sqrt(K / (4 * np.pi)))
    shape = (nh, nc, c['W'])
    strat = 'strato_ext' in c
    combine = bool(strat and c.get('sh_combine', False))
    skip_thin = bool(combine and c.get('sh_combine_skip', False))
    if field.size <= _HOST_BOUND_LIMIT:
        f = np.asarray(field, 'f4')
        hr = np.asarray(c['hr'], 'f4')
        ha = np.asarray(c['ha'], 'f4')
        ray_scale = np.max(np.abs(f[:, :4, :]), axis=1).reshape(shape) * np.abs(hr).reshape(-1, 1, 1)
        if strat:
            hs = np.asarray(c['strato_density'], 'f4')
            if skip_thin and nh <= 128:
                cutoff = np.float32(1e-7) * hr
                ha = np.where(ha > cutoff, ha, np.float32(0.0))
                hs = np.where(hs > cutoff, hs, np.float32(0.0))
            c1 = np.max(np.abs(f[:, 10 : 10 + K, :]), axis=1)
            c2 = np.max(np.abs(f[:, 10 + K : 10 + 2 * K, :]), axis=1)
            bound = (c1 * factor).reshape(shape) * np.abs(ha).reshape(-1, 1, 1) + (c2 * factor).reshape(shape) * np.abs(
                hs
            ).reshape(-1, 1, 1)
        else:
            coeff = np.max(np.abs(f[:, 10 : 10 + K, :]), axis=1)
            bound = (coeff * factor).reshape(shape) * np.abs(ha).reshape(-1, 1, 1)
        return np.any(bound > np.float32(2.0**-23) * ray_scale, axis=(1, 2))
    ray_scale = mx.max(mx.abs(source.rayleigh), axis=1).reshape(shape) * mx.abs(_device(c['hr'])).reshape(-1, 1, 1)
    coeff = mx.max(mx.abs(source.plane), axis=1)
    if combine:
        bound = (coeff * factor).reshape(shape)
    elif strat:
        coeff2 = mx.max(mx.abs(source.upper_plane), axis=1)
        bound = (coeff * factor).reshape(shape) * mx.abs(_device(c['ha'])).reshape(-1, 1, 1) + (
            coeff2 * factor
        ).reshape(shape) * mx.abs(_device(c['strato_density'])).reshape(-1, 1, 1)
    else:
        bound = (coeff * factor).reshape(shape) * mx.abs(_device(c['ha'])).reshape(-1, 1, 1)
    return np.asarray(mx.any(bound > (2.0**-23) * ray_scale, axis=(1, 2)))


class _Panels(NamedTuple):
    basis: mx.array
    azimuth: mx.array
    rays: mx.array
    points: mx.array
    corners: mx.array
    sums: mx.array
    owners: mx.array
    strato: mx.array
    depth: mx.array


class _Visitors(NamedTuple):
    pairs: mx.array
    slots: mx.array
    starts: mx.array
    blocks: mx.array
    capacity: int


def _remember(cache, key, value):
    # Release both prior plans at once when switching to a larger tile set.
    if key is not None:
        if len(cache) >= 2:
            cache.clear()
        cache[key] = value
    return value


def _wave_stride(L, W):
    return 16 if L <= 16 and W <= 16 else ((W + 3) // 4) * 4


class _CellTile:
    """Dispatch a contiguous set of cells with one quadrature order.

    The grid uses actual counts. Output buffers use the capacity of the largest
    tile in this pass so Metal can reuse them across launches.
    """

    def __init__(self, packed, lo, hi, c, dc, boundary, bd, capacity, *, first):
        self.packed = packed
        self.lo, self.hi = lo, hi
        self.c, self.dc = c, dc
        self.L, self.W = c['L'], c['W']
        self.strat = dc['strato']
        self.separate = self.strat and not dc['sh_combine']
        self.use_f4 = self.L <= 16 and self.W <= 16
        self.wp = _wave_stride(self.L, self.W)
        self.bd = bd
        self.has_boundary = boundary is not None
        r = self.rays = packed.device_tile(lo, hi, self.L, bd, need_polar=not first)
        self.nodes = r.nseg * len(c['u'])
        size = TileSize(r.nr, self.nodes, r.nseg)
        self.capacity = TileSize(*capacity) if capacity else size
        self.cacheable = capacity == size and self.nodes > 0
        if not r.nr:
            return
        if self.has_boundary:
            self.end_data, self.end_indices = packed.boundary_tile(lo, hi, c)
        else:
            self.end_data, self.end_indices = bd, _device([0], 'i4')
        ext = packed.ext_seg_tile(lo, hi, c['domain']) if r.nseg else None
        self.ext = ext if ext is not None else bd

    def _basis(self, *, first):
        r, L, capacity = self.rays, self.L, self.capacity
        premul = first or self.use_f4
        cos_shape = (1,) if premul else (capacity.rays, L + 1)
        ray_shape = (1,) if first else (capacity.rays, 29)
        flag = _device([int(self.has_boundary)], 'i4')
        return _launch(
            'basis',
            [r.rays, self.dc['shnorm'], r.cell_off, r.frames, self.end_data, flag],
            dict(L=L, PREMUL=premul, NEED_EXP=not first),
            (L + 1, r.nr, 1),
            (L + 1, 4, 1),
            [((capacity.rays, count(L)), mx.float32), (cos_shape, mx.float32), (ray_shape, mx.float32)],
        )

    def _panel_key(self):
        """Cache complete source-independent panels only on small reduced grids."""
        if not self.cacheable:
            return None
        rays, nodes, segments = self.capacity
        floats = (
            rays * (count(self.L) + 29 + (0 if self.use_f4 else self.L + 1))
            + nodes * (14 + int(self.strat))
            + segments * (7 + int(self.strat))
        )
        if floats * 4 > (8 << 20):
            return None
        boundary_key = _boundary_key(self.c) if self.has_boundary else None
        return self.lo, self.hi, self.L, self.use_f4, boundary_key, self.dc['bkey']

    def _panels(self, key):
        cache = self.packed._panels_cache
        if key is not None and key in cache:
            return cache[key]
        y, azimuth, expanded = self._basis(first=False)
        if not self.nodes:
            # A zero-length ray can still see the Lambert boundary.
            f, i = self.bd, self.end_indices
            return _Panels(y, azimuth, expanded, f, i, f, i, f, f)

        r, dc = self.rays, self.dc
        _, nodes, segments = self.capacity
        template = dc['templates']
        lanes = min(32, 1 << template['NQ'].bit_length())
        points, corners, sums, owners, st = _launch(
            'panels',
            [
                expanded,
                r.seg_off,
                r.intervals,
                dc['quad'],
                dc['heights'],
                dc['angles'],
                dc['profile'],
                dc['physics'],
                dc['layer'],
                self.ext,
            ],
            dict(template, P=lanes),
            (r.nseg * lanes, 1, 1),
            (128, 1, 1),
            [
                ((nodes, 12), mx.float32),
                ((nodes, 2), mx.int32),
                ((segments, 6 if self.strat else 5), mx.float32),
                ((segments,), mx.int32),
                ((nodes,) if self.strat else (1,), mx.float32),
            ],
        )
        (depth,) = _launch(
            'seg_prefix',
            [r.seg_off, sums, dc['ext_min']],
            dict(STRATO=self.strat),
            (r.nr, 1, 1),
            (min(128, r.nr), 1, 1),
            [((segments,), mx.float32)],
        )
        return _remember(cache, key, _Panels(y, azimuth, expanded, points, corners, sums, owners, st, depth))

    def _visitors(self, panels, key, cells):
        """Count and scatter the four corner visits per node into source-cell blocks."""
        dc, nodes = self.dc, self.capacity.nodes
        cache = self.packed._vp_cache
        key = (key, dc['live_key']) if key is not None else None
        if key is not None and key in cache:
            return cache[key]
        t = dc['templates']
        bins, block_size = 256, 1024
        params = dict(NLCELL=cells, NC=t['NC'], NB=bins)
        grid = dict(params, NQ=t['NQ'], EXTENDED=t['EXTENDED'])
        meta = _device([self.nodes, (self.nodes + bins - 1) // bins], 'i4')
        (counts,) = _launch(
            'vp_count',
            [panels.corners, dc['live_map'], panels.depth, meta],
            grid,
            (bins * 256, 1, 1),
            (256, 1, 1),
            [((cells, bins), mx.int32)],
        )
        flat = counts.reshape(-1)
        ends = mx.cumsum(flat)
        offsets = ends - flat
        pairs, slots = _launch(
            'vp_scatter',
            [panels.corners, panels.owners, dc['live_map'], panels.depth, offsets, meta],
            grid,
            (bins * 32, 1, 1),
            (32, 1, 1),
            [((4 * nodes, 2), mx.uint32), ((4 * nodes,), mx.int32)],
        )
        capacity = cells + (4 * nodes + block_size - 1) // block_size
        starts, blocks = _launch(
            'vp_blocks',
            [offsets, ends, dc['live_ir']],
            dict(params, BLK=block_size),
            (256, 1, 1),
            (256, 1, 1),
            [((cells + 1,), mx.int32), ((capacity, 3), mx.int32)],
        )
        return _remember(cache, key, _Visitors(pairs, slots, starts, blocks, capacity))

    def _products(self, panels, key, source):
        """Use an angular table when present, otherwise contract each live SH plane."""
        dc = self.dc
        if not self.nodes:
            return self.bd, self.end_indices
        if dc.get('angular') is not None:
            return dc['angular'], self.end_indices
        nc = dc['templates']['NC']
        cells = dc['nlive'] * nc
        if not cells:
            return self.bd, self.end_indices
        plan = self._visitors(panels, key, cells)
        params = dict(L=self.L, W=self.W, NC=nc, NLCELL=cells)
        if self.use_f4:
            kernel, threads, basis = 'vp_vprod_f4_w64', 256, self.rays.rays
            params.update(NTG=threads)
        else:
            kernel, threads, basis = 'vp_vprod', 128, panels.basis
            chunk = 16 if count(self.L) * 16 * 4 <= (28 << 10) else 8
            params.update(WP=self.wp, WCHUNK=chunk)

        def contract(plane, densities):
            (values,) = _launch(
                kernel,
                [plan.starts, plan.blocks, plan.pairs, basis, plane, densities],
                params,
                (plan.capacity * threads, 1, 1),
                (threads, 1, 1),
                [((4 * self.capacity.nodes, self.wp), mx.float32)],
            )
            return values

        values = contract(source.packed, dc['densities'])
        if self.separate:
            upper = contract(source.upper_packed, dc['densities2'])
            values = mx.concatenate([values, upper], axis=1)
        return values, plan.slots

    def _integrate(self, source, panels, products, slots):
        r, dc, W = self.rays, self.dc, self.W
        t = dc['templates']
        raw = source.plane
        if self.separate:
            raw = mx.concatenate([raw, source.upper_plane], axis=0)
        inputs = [
            panels.rays,
            r.seg_off,
            panels.points,
            panels.corners,
            panels.sums,
            source.rayleigh,
            products,
            slots,
            dc['densities'],
            dc['live_map'],
            dc['ext'],
            dc['physics'],
            self.bd,
            self.end_indices,
            r.frames,
            r.cell_off,
            dc['angles'],
            raw,
            r.intervals,
            dc['quad'],
            r.polar,
            _basis_table(self.L),
            panels.strato,
            self.ext,
        ]
        params = dict(
            W=W,
            WP=self.wp,
            NC=t['NC'],
            NQ=t['NQ'],
            L=self.L,
            NONNEG_EXT=dc['nonneg_ext'],
            BOUNDS='bounds' in dc,
            ANG=dc.get('ang_bins', 0),
            NS=t['NH'] * t['NC'],
            BD=self.has_boundary,
            STRATO=self.strat,
            STRATO_SEP=self.separate,
            EXTENDED=t['EXTENDED'],
        )
        wave_lanes = 1 << (W - 1).bit_length()
        grid = (wave_lanes, r.nr, 1)
        group = (min(128, wave_lanes), 8, 1)
        output = ((5, self.capacity.rays, W), mx.float32)
        weighted, flags = _launch(
            'integrate',
            inputs + [self.bd, self.end_indices],
            dict(params, REFINE=False),
            grid,
            group,
            [output, ((r.nr, W), mx.int32)],
        )
        refined, _ = _launch(
            'integrate',
            inputs + [weighted, flags],
            dict(params, REFINE=True),
            grid,
            group,
            [output, ((1,), mx.int32)],
        )
        return refined

    def _first_light(self):
        r, dc, W = self.rays, self.dc, self.W
        t = dc['templates']
        grid_x = ((r.nr + 1) // 2) * 32
        shadow = self.packed.shadow_tile(self.lo, self.hi, self.c['u'])
        (weighted,) = _launch(
            'first',
            [
                r.rays,
                r.frames,
                r.cell_off,
                r.seg_off,
                r.intervals,
                shadow,
                dc['quad'],
                dc['sun_h'],
                dc['sun_col'],
                dc['profile'],
                dc['physics'],
                dc['layer'],
                dc['ext'],
                dc['asca'],
                self.bd,
                self.end_data,
                self.end_indices,
                dc['heights'],
                dc['angles'],
                dc['gm'],
                dc['cell_gflag'],
                dc['g_idx'],
                dc['g_f0'],
                dc['g_f1'],
                dc['st_phase'],
                self.ext,
            ],
            dict(
                W=W,
                WG=(W + 15) // 16,
                NQ=t['NQ'],
                NSH=t['NSH'],
                NSX=t['NSX'],
                NH=t['NH'],
                NC=t['NC'],
                MASK=t['MASK'],
                LAYER=t['LAYER'],
                NT=t['NT'],
                BD=self.has_boundary,
                GROUND=dc['has_ground'],
                HG_TABLE=dc['hg_table'],
                STRATO=self.strat,
                EXTENDED=t['EXTENDED'],
            ),
            (grid_x, 1, 1),
            (min(128, grid_x), 1, 1),
            [((5, self.capacity.rays, W), mx.float32)],
        )
        return weighted

    def run(self, source, ground_only):
        nc = self.hi - self.lo
        if not self.rays.nr:
            moments = None if ground_only else np.zeros((nc, 4 + count(self.L), self.W), 'f8')
            return moments, np.zeros((nc, self.W), 'f8')
        if source is None:
            if ground_only:
                y, azimuth = self.bd, self.bd
            else:
                y, azimuth, _ = self._basis(first=True)
            weighted = self._first_light()
        else:
            if not isinstance(source, _PackedSource):
                source = _pack_source(source, self.L, self.W, self.c, self.dc)
            key = self._panel_key()
            panels = self._panels(key)
            products, slots = self._products(panels, key, source)
            weighted = self._integrate(source, panels, products, slots)
            y, azimuth = panels.basis, panels.azimuth
        return _reduce_tile(
            self.rays.cell_off,
            self.rays.rays,
            y,
            azimuth,
            weighted,
            nc,
            self.L,
            self.W,
            self.c['albedo'],
            premul=source is None or self.use_f4,
            ground_only=ground_only,
        )


def _tile(packed, lo, hi, c, source, boundary, dc, bd, capacity=None, *, ground_only=False, return_flux=False):
    tile = _CellTile(packed, lo, hi, c, dc, boundary, bd, capacity, first=source is None)
    moments, flux = tile.run(source, ground_only)
    return (moments, flux) if return_flux else moments


def _pool_limit(c, capacity, tiles, moments, first):
    """Estimate the reusable Metal pool from ray, node and segment layouts in bytes."""
    W, L = c['W'], c['L']
    ray_bytes = 4 * (9 + 29 + count(L) + L + 1 + 5 * W + 1)
    work = ray_bytes * capacity.rays
    if not first:
        planes = 2 if 'strato_ext' in c and not c.get('sh_combine', False) else 1
        node_bytes = 108 + 16 * _wave_stride(L, W) * planes
        segment_bytes = 80 if ref.support_extended(c['domain']) else 36
        work += node_bytes * capacity.nodes + segment_bytes * capacity.segments
    largest = max((hi - lo for lo, hi in tiles), default=0)
    return int(1.5 * work) + moments[:largest].nbytes


def _angular_bins(c, packed, field):
    """Precompute angles only when the ray workload can amortize the table."""
    if c['L'] > 16 or c['W'] > 16 or ('strato_ext' in c and not c.get('sh_combine', False)):
        return 0
    bins = 6 * c['L']
    points = field.shape[0] * (bins + 1) ** 2
    if points * c['W'] * 4 >= 3 * 2**30 or sum(packed.samples) < points:
        return 0
    return bins


def _prepare_source(c, field, devices, tiles):
    # For small fields the CPU can bound active layers before device packing.
    dc = None
    if field.size <= _HOST_BOUND_LIMIT:
        live = _source_bounds_live(field, None, c)
        dc = _constants(c, scheduling=live)
        devices[id(c)] = dict(dc, bounds=True)
    source = _pack_source(_device(field), c['L'], c['W'], c, dc)
    if len(tiles) > 1:
        source.materialize()
    return source


def _tile_constants(c, devices, field, source, bins):
    key = id(c)
    if key not in devices:
        if source is None:
            devices[key] = _constants(c, first=True)
        else:
            live = _source_bounds_live(field, source, c)
            devices[key] = dict(_constants(c, scheduling=live), bounds=True)
    dc = devices[key]
    if bins and 'angular' not in dc:
        table = _angular_field(source.plane, c, bins)
        mx.eval(table)
        dc.update(angular=table, ang_bins=bins)
    return dc


def evaluate(cells, constants, field, boundary, packed=None, *, first=False, ground_only=False):
    """Each completed tile returns its reduced FP32 moments and Lambert flux in float64."""
    c = constants[0]
    if not first:
        _validate_source(c, field)
    if boundary is not None and np.shape(boundary) != (len(c['chi']), c['W']):
        raise ValueError("the boundary must have one spectrum per solar angle")
    boundary = boundary if boundary is not None and np.any(boundary) else None
    bd = _device([0.0] if boundary is None else boundary)
    W, K = c['W'], count(c['L'])
    moments = np.zeros((len(cells), 4 + K, W), 'f8')
    flux = np.zeros((len(cells), W), 'f8')
    if packed is None:
        packed = CompactRays(cells, include_empty=boundary is not None, upward_only=ground_only)
    # Fixed physical capacities let the allocator reuse the preceding tile's
    # buffers. Every kernel dispatch and reduction still uses the actual counts.
    tiles = list(packed.tiles(mlx_inputs.tile_samples()))
    capacity = packed.capacity(tiles)
    pool_limit = _pool_limit(c, capacity, tiles, moments, first)
    devices = {}
    source = None if first else _prepare_source(c, field, devices, tiles)
    bins = 0 if first else _angular_bins(c, packed, field)
    for lo, hi in tiles:
        c = constants[lo]
        dc = _tile_constants(c, devices, field, source, bins)
        m_tile, f_tile = _tile(
            packed,
            lo,
            hi,
            c,
            source,
            boundary,
            dc,
            bd,
            capacity,
            ground_only=ground_only,
            return_flux=True,
        )
        if not ground_only:
            moments[lo:hi] = m_tile
        flux[lo:hi] = f_tile
        # Finish deferred Metal buffer releases and bound cached free blocks.
        if len(tiles) > 1 or mx.get_cache_memory() > max(pool_limit, 32 << 20):
            mx.synchronize()
            if hi == len(cells) or mx.get_cache_memory() > pool_limit:
                mx.clear_cache()
    return moments, flux
