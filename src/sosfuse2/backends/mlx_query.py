"""FP32 transport of unweighted observer rays on Metal."""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import mlx.core as mx
import numpy as np

from . import numpy_reference as ref
from .arithmetic import basis
from .mlx_constants import constants as _constants, optical_key
from .mlx_inputs import DEFAULT_TILE_SAMPLES, domain_key as _domain_key, validate_source as _validate_source
from .mlx_rays import (
    live_segments as _live_segments,
    segment_heights as _segment_heights,
    shadow_interval as _shadow_interval,
    shadow_rank as _shadow_rank,
)
from .mlx_runtime import DeviceCache, device as _device, compile_kernel


_NODES_CACHE = DeviceCache(max_bytes=16 << 20)
_STENCIL_CACHE = DeviceCache(max_entries=64)
_QUERY_POOL_LIMIT = 32 << 20

WAVE_LANES = 16
NODE_LANES = 8


class _Plan(NamedTuple):
    rays: np.ndarray
    basis: np.ndarray
    offsets: np.ndarray
    segments: np.ndarray
    tag: object


class _Window(NamedTuple):
    """Node range [begin, end) in a slice of rays, local to its first segment."""

    first: int
    stop: int
    begin: int
    end: int

    @property
    def rows(self):
        return slice(self.first, self.stop)

    @property
    def size(self):
        return self.stop - self.first


class _Nodes(NamedTuple):
    """Source-independent buffers for repeated multiple-scattering queries."""

    factors: mx.array
    basis: mx.array
    rays: mx.array
    offsets: mx.array
    window: mx.array
    pairs: mx.array
    slots: mx.array
    densities: mx.array


@lru_cache(maxsize=256)
def _plan(order, domain_key, nodes, p_bytes, d_bytes, dl_bytes, frame_bytes, edge_bytes, lower_bytes):
    """Pack geometry by value so regenerated observer rays share a host plan."""

    def doubles(buf, cols):
        return np.frombuffer(buf, np.float64).reshape(-1, cols)

    p, d, dl = (doubles(buf, 3) for buf in (p_bytes, d_bytes, dl_bytes))
    frames = doubles(frame_bytes, 9).reshape(-1, 3, 3).transpose(0, 2, 1)
    edges = np.frombuffer(edge_bytes, np.float64).reshape(len(d), -1)
    lower = np.frombuffer(lower_bytes, bool).reshape(len(d), -1)
    rows, e0, e1, asc = _live_segments(edges, lower)
    offsets = np.r_[0, np.cumsum(np.bincount(rows, minlength=len(d)))].astype('i4')
    base = np.where(asc, e0, e1)
    pos = p[rows] + base[:, None] * d[rows]
    r = np.linalg.norm(pos, axis=1)
    rho = np.hypot(pos[:, 0], pos[:, 1])
    width = e1 - e0
    lo, hi = _shadow_interval(p.T, d)
    u = np.frombuffer(nodes, np.float64)

    # Rank each cylinder crossing relative to the nearer quadrature endpoint.
    def rank(t, side):
        delta = (t[rows] - base) / width
        return _shadow_rank(u, asc, delta, side)

    h0 = r - 6371.0
    if domain_key[0] > domain_key[2]:
        h0, *extra = _segment_heights(p[rows], d[rows], e0, e1, h0, domain_key)
    else:
        extra = (np.zeros(len(rows)),)

    span = np.where(asc, width, -width)
    segments = np.column_stack(
        (
            pos,
            h0,
            np.sum(pos * d[rows], axis=1),
            span,
            (rho - 6371.0) * (rho + 6371.0),
            np.sum(pos[:, :2] * d[rows, :2], axis=1),
            rank(lo, 'right'),
            rank(hi, 'left'),
            *extra,
        )
    ).astype('f4')
    rays = np.column_stack((d, dl, frames.reshape(-1, 9), np.hypot(d[:, 0], d[:, 1]))).astype('f4')
    # The tag lives with this plan and cannot be reused after LRU eviction.
    return _Plan(rays, basis(d[:, 2], order), offsets, segments, object())


def _windows(offsets, nq, limit):
    """Partition rays by sample count. Carry one ray across windows if needed."""
    r = 0
    while r + 1 < len(offsets):
        stop = int(np.searchsorted(offsets, int(offsets[r]) + limit // nq, side='right')) - 1
        if stop > r:
            yield _Window(r, stop, 0, (int(offsets[stop]) - int(offsets[r])) * nq)
            r = stop
        else:
            n = (int(offsets[r + 1]) - int(offsets[r])) * nq
            for k in range(0, n, limit):
                yield _Window(r, r + 1, k, min(n, k + limit))
            r += 1


@lru_cache(maxsize=3)
def _kernel(name):
    from .mlx_query_kernel import HELPERS, KERNELS

    return compile_kernel('sos_query_' + name, KERNELS[name], HELPERS)


def _stencils(factors, offsets, nq, nc, nh):
    """Index the distinct (ray, source cell) pairs used by the four node corners."""
    nodes = np.asarray(factors)
    # A partial single-ray tile can begin in the middle of an interval.
    ray = 0 if len(offsets) == 2 else np.repeat(np.arange(len(offsets) - 1), np.diff(offsets) * nq)
    base = nodes[:, 20].view('i4') & np.int32(0x1FFFFFFF)
    corners = np.array([0, 1, nc, nc + 1], 'i4')
    keys = (ray * nc * nh + base)[:, None] + corners
    unique, slots = np.unique(keys, return_inverse=True)
    pairs = np.column_stack(np.divmod(unique, nc * nh)).astype('i4')
    return pairs, slots.reshape(len(base), 4).astype('i4')


def _flush(pending):
    """Materialize complete results together, keeping partial rays on device."""
    if pending:
        mx.eval(*(value for _, value in pending))
        for dst, value in pending:
            dst[...] = np.asarray(value)
        pending.clear()


def _stencil_buffers(c, plan, window, factors, cacheable):
    # The plan already identifies the rays, quadrature nodes and domain.
    key = None
    if cacheable:
        key = (plan.tag, *(np.ascontiguousarray(c[k], 'f4').tobytes() for k in ('h', 'chi')))
        cached = _STENCIL_CACHE.get(key)
        if cached is not None:
            return cached
    pairs, slots = _stencils(
        factors, plan.offsets[window.first : window.stop + 1], len(c['u']), len(c['chi']), len(c['h'])
    )
    result = _device(pairs, 'i4'), _device(slots, 'i4')
    if cacheable:
        _STENCIL_CACHE.put(key, result)
    return result


class _Observer:
    """Share one optical configuration and source across observer ray packs."""

    def __init__(self, c, source, limit):
        self.c, self.source = c, source
        self.first = source is None
        self.W, self.L, self.nq = c['W'], c['L'], len(c['u'])
        self.strat = 'strato_ext' in c
        self.combine = bool(self.strat and c.get('sh_combine', False))
        self.separate = self.strat and not self.combine
        self.skip_thin = bool(self.combine and c.get('sh_combine_skip', False) and len(c['h']) <= 128)
        self.record = 28 + self.L + self.W
        # Each quadrature point can touch four distinct Fourier coefficient vectors.
        self.mode_bytes = (self.L + 1) * self.W * 4 * (2 if self.separate else 1)
        self.limit = min(limit, max(1, _QUERY_POOL_LIMIT // (4 * self.record + 4 * self.mode_bytes)))
        self.zero = mx.array([0.0])
        self.zero_i = mx.array([0], dtype=mx.int32)
        self.optics = None if self.first else (optical_key(c), float(c['albedo']))
        self.dc = None

    def _prepare(self, plan, w, prefix, save):
        """Integrate direct light or prepare source-independent factors for a window."""
        if self.dc is None:
            self.dc = _constants(self.c, first=self.first)
        dc = self.dc
        t, zero = dc['templates'], dc['physics']
        seg0, seg1 = plan.offsets[[w.first, w.stop]]
        offsets = _device(plan.offsets[w.first : w.stop + 1] - seg0, 'i4')
        rays = _device(plan.rays[w.rows])
        window = _device([w.begin, w.end], 'i4')
        inputs = [
            rays,
            offsets,
            _device(plan.segments[seg0:seg1]),
            dc['quad'],
            dc['heights'],
            dc['angles'],
            dc['profile'],
            dc['physics'],
            dc['layer'],
            dc['densities'],
            dc['ext'],
            dc.get('sun_h', zero),
            dc.get('sun_col', zero),
            dc.get('asca', zero),
            window,
            prefix,
            dc.get('gm', zero),
            dc.get('g_idx', self.zero_i),
            dc.get('g_f0', zero),
            dc.get('g_f1', zero),
            dc.get('st_phase', zero),
        ]
        params = dict(
            t,
            NSH=t.get('NSH', 2),
            NSX=t.get('NSX', 2),
            FIRST=self.first,
            GROUND=dc.get('has_ground', False),
            HG_TABLE=dc.get('hg_table', False),
            CONT=bool(w.begin),
            SAVE=save,
        )
        shape = (w.size, self.W, 11 if save else 4) if self.first or save else (1,)
        prefix, factors = _kernel('prepare')(
            inputs=inputs,
            template=list(params.items()),
            grid=(self.W, w.size, 1),
            threadgroup=(min(32, self.W), 4, 1),
            output_shapes=[shape, (1,) if self.first else (w.end - w.begin, self.record)],
            output_dtypes=[mx.float32] * 2,
        )
        return prefix, factors, rays, offsets, window

    def _nodes(self, plan, w, prefix, save):
        """Cache only complete, small packs. A continuation depends on its prefix."""
        complete = w.first == w.begin == 0 and w.stop == len(plan.rays) and not save
        cacheable = complete and w.end * self.record * 4 <= 2**20
        key = plan.tag, self.optics
        if cacheable:
            cached = _NODES_CACHE.get(key)
            if cached is not None:
                return self.zero, cached
        prefix, factors, rays, offsets, window = self._prepare(plan, w, prefix, save)
        pairs, slots = _stencil_buffers(self.c, plan, w, factors, cacheable)
        nodes = _Nodes(
            factors,
            _device(plan.basis[w.rows]),
            rays,
            offsets,
            window,
            pairs,
            slots,
            self.dc.get('st_comb', self.dc['physics']),
        )
        if cacheable:
            _NODES_CACHE.put(key, nodes, nbytes=sum(x.nbytes for x in nodes))
        return prefix, nodes

    def _modes(self, nodes, plane):
        W, L, pairs = self.W, self.L, nodes.pairs.shape[0]
        params = dict(
            L=L,
            W=W,
            NC=len(self.c['chi']),
            STRATO=self.strat,
            COMBINE=self.combine,
            SKIP_THIN=self.skip_thin,
            PLANE=plane,
        )
        lanes = min(32, W)
        (modes,) = _kernel('modes')(
            inputs=[nodes.basis, self.source, nodes.pairs, nodes.densities],
            template=list(params.items()),
            grid=(W, L + 1, pairs),
            threadgroup=(lanes, min(max(1, 128 // lanes), L + 1), 1),
            output_shapes=[(pairs, L + 1, W)],
            output_dtypes=[mx.float32],
        )
        return modes

    def _multiple(self, w, nodes, carry, save):
        modes = self._modes(nodes, 0)
        upper = self._modes(nodes, 1) if self.separate else self.zero
        params = dict(
            L=self.L,
            W=self.W,
            NC=len(self.c['chi']),
            NQ=self.nq,
            WN=WAVE_LANES,
            PN=NODE_LANES,
            STRATO=self.strat,
            STRATO_SEP=self.separate,
            EXTENDED=bool(ref.support_extended(self.c['domain'])),
            CONT=bool(w.begin),
            SAVE=save,
        )
        wave_groups = (self.W + WAVE_LANES - 1) // WAVE_LANES
        (value,) = _kernel('multiple')(
            inputs=[
                nodes.rays,
                nodes.offsets,
                nodes.factors,
                modes,
                nodes.slots,
                self.source,
                nodes.window,
                carry,
                upper,
                nodes.densities,
            ],
            template=list(params.items()),
            grid=(WAVE_LANES * wave_groups, NODE_LANES, w.size),
            threadgroup=(WAVE_LANES, NODE_LANES, 1),
            output_shapes=[(w.size, self.W, 8 if save else 4)],
            output_dtypes=[mx.float32],
        )
        return value

    def run(self, plan, result, pending):
        # The prefix carries column accumulation. Multiple scattering also
        # carries its compensated radiance sum across a split ray.
        prefix = carry = self.zero
        for w in _windows(plan.offsets, self.nq, self.limit):
            segments = int(plan.offsets[w.stop]) - int(plan.offsets[w.first])
            if not segments:
                result[w.rows] = 0
                continue
            save = w.end < segments * self.nq
            if self.first:
                prefix = self._prepare(plan, w, prefix, save)[0]
                value = prefix
                tile_bytes = w.size * self.W * 44
            else:
                prefix, nodes = self._nodes(plan, w, prefix, save)
                value = self._multiple(w, nodes, carry, save)
                tile_bytes = nodes.factors.nbytes + nodes.pairs.shape[0] * self.mode_bytes
                del nodes
            if save:
                mx.eval(prefix, value)
                carry = value
            else:
                pending.append((result[w.rows], value))
                carry = prefix = self.zero
            del value
            if save or tile_bytes > _QUERY_POOL_LIMIT // 2:
                if mx.get_cache_memory() > max(_QUERY_POOL_LIMIT, 2 * tile_bytes):
                    _flush(pending)
                    mx.synchronize()
                    mx.clear_cache()


def _query_pack(g, observer, output, pending):
    c = observer.c
    nodes = np.ascontiguousarray(c['u'], 'f8').tobytes()
    domain = _domain_key(c['domain'])
    # Bound cached basis size even when one pack contains many directions.
    for start in range(0, len(output), 256):
        rows = slice(start, start + 256)
        arrays = [np.ascontiguousarray(g[k][rows], 'f8').tobytes() for k in ('p', 'd', 'dloc', 'target', 'edges')]
        lower = np.ascontiguousarray(g['lower'][rows], bool).tobytes()
        plan = _plan(c['L'], domain, nodes, *arrays, lower)
        observer.run(plan, output[rows], pending)


def query(packs, constants, field, first, *, tile_samples=DEFAULT_TILE_SAMPLES):
    if not first:
        for c in {id(c): c for c in constants}.values():
            _validate_source(c, field)
        if not np.any(field):
            return [np.zeros((len(g['d']), c['W'], 4), 'f8') for g, c in zip(packs, constants, strict=True)]

    source = None if first else _device(field)
    observers = {}
    results, pending = [], []
    for g, c in zip(packs, constants, strict=True):
        if id(c) not in observers:
            observers[id(c)] = _Observer(c, source, tile_samples)
        output = np.empty((len(g['d']), c['W'], 4), 'f8')
        _query_pack(g, observers[id(c)], output, pending)
        results.append(output)
    _flush(pending)
    del source, observers
    if mx.get_cache_memory() > _QUERY_POOL_LIMIT:
        mx.synchronize()
        mx.clear_cache()
    return results
