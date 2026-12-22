"""Pack grouped ray endpoints for host evaluation and CUDA transport.

The cache and the NumPy backend keep full precision coordinates and a single
distance per edge. Transport uses FP32 origins, shadow intervals and pairs
of (distance, signed length). Keep the original coordinates for the columns.
"""

import time
import weakref
from itertools import groupby

import numpy as np

from ..backends import vram_trace
from ..foundation.timers import stage


def _csr_loop(edges, lower):
    """Per-ray reference implementation of endpoint packing."""
    edge_counts = []
    edge_values = []
    flags_out = []
    for ray in range(len(edges)):
        keep = np.flatnonzero(np.diff(edges[ray]) > 0)
        values = np.r_[edges[ray, keep], edges[ray, keep[-1] + 1]] if len(keep) else np.array([0.0])
        edge_counts.append(len(values))
        edge_values.append(values)
        flags_out.append(sum(int(lower[ray, k]) << i for i, k in enumerate(keep)))
    return edge_counts, edge_values, flags_out


def csr_vector(edges, lower):
    """Array form of _csr_loop. Returns (counts i8[n], values f8[sum], flags u2[n]).

    A ray keeps every strictly positive interval (diff>0, even 1e-12: the kernel
    skips <=1e-8 itself).  Values are the left endpoints of kept intervals plus
    the right endpoint of the last kept one; a ray with none stores one 0.0.
    Flag bit i is the lower flag of the i-th kept interval.
    """
    edges = np.asarray(edges)
    n, m1 = edges.shape
    m = m1 - 1
    if m > 64:
        raise OverflowError('E_LOWER_BITS: more than 64 intervals per ray')
    mask = np.diff(edges, axis=1) > 0
    has = mask.any(1)
    last = m - 1 - np.argmax(mask[:, ::-1], axis=1) if m > 0 else np.zeros(n, 'i8')
    select = np.zeros((n, m1), bool)
    select[:, :m] = mask
    rows = np.flatnonzero(has)
    select[rows, last[rows] + 1] = True
    empty = np.flatnonzero(~has)
    select[empty, 0] = True
    source = edges.astype('f8', copy=True)
    source[empty, 0] = 0.0
    counts = select.sum(1).astype('i8')
    rank = np.cumsum(mask, axis=1) - 1
    bits = np.where(mask, np.asarray(lower[:, :m], 'u8') << np.maximum(rank, 0).astype('u8'), np.uint64(0))
    flags = bits.sum(1, dtype='u8')
    if (flags > 0xFFFF).any():
        # The loop builds Python ints and np.array(...,'u2') raises OverflowError.
        raise OverflowError('E_LOWER_BITS: kept-interval flags exceed uint16')
    flags = flags.astype('u2')
    return counts, source[select], flags


def _compact_segments(groups, loop):
    """Compress consecutive packs of equal edge width without reordering any rays."""
    counts, values, lower = [], [], []
    if loop:
        for group in groups:
            n, edges, flags = _csr_loop(group['edges'], group['lower'])
            counts.extend(n)
            values.extend(edges)
            lower.extend(flags)
        lower = np.asarray(lower, 'u2')
    else:
        for _, run in groupby(groups, key=lambda g: g['edges'].shape[1]):
            batch = list(run)
            n, edges, flags = csr_vector(_join(batch, 'edges'), _join(batch, 'lower'))
            counts.append(n)
            values.append(edges)
            lower.append(flags)
        counts = np.concatenate(counts)
        lower = np.concatenate(lower)

    offsets = np.r_[0, np.cumsum(counts, dtype='i8')]
    if offsets[-1] >= 2**32:
        raise RuntimeError('E_EDGE_OFFSET: compact edge count exceeds uint32')
    return offsets.astype('u4'), np.concatenate(values).astype('f8', copy=False), lower


def _join(groups, name):
    return groups[0][name] if len(groups) == 1 else np.concatenate([g[name] for g in groups])


def _destinations(groups, per_ray):
    if per_ray:
        # Stokes queries have a different meridian frame for every sightline.
        starts = np.concatenate([g['p'] for g in groups]).astype('f8', copy=False)
        targets = np.concatenate([g['target'] for g in groups]).astype('f8', copy=False)
        return np.arange(len(starts) + 1, dtype='i8'), starts, targets

    for g in groups:
        if not np.all(g['p'] == g['p'][0]):
            raise ValueError('E_START: one destination start per group')
    counts = [len(g['d']) for g in groups]
    starts = np.array([g['p'][0] for g in groups], 'f8')
    targets = np.array([g['target'][0] for g in groups], 'f8')
    return np.r_[0, np.cumsum(counts, dtype='i8')], starts, targets


def _host_arrays(groups, *, per_ray, loop):
    cell_off, starts, targets = _destinations(groups, per_ray)
    edge_off, edges, lower = _compact_segments(groups, loop)
    return dict(
        cell_off=cell_off,
        starts=starts,
        targets=targets,
        dirs=np.concatenate([g['d'] for g in groups]),
        weights=np.concatenate([g['weight'] for g in groups], dtype='f4'),
        edge_off=edge_off,
        edges=edges,
        lower=lower,
        end_j=np.concatenate([g['end_index'] for g in groups]).astype('i4', copy=False),
        end_f=np.concatenate([g['end_fraction'] for g in groups], dtype='f4'),
        end_col=np.concatenate([g['end_columns'] for g in groups], dtype='f4'),
        hits=np.concatenate([g['hits_ground'] for g in groups]).astype('u1', copy=False),
    )


def shadow_interval(p, d, cylinder_offset):
    """Open interval behind the Earth inside the solar cylinder, along each ray (km)."""
    c = cylinder_offset
    a = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
    b = p[:, 0] * d[:, 0] + p[:, 1] * d[:, 1]
    disc = b * b - a * c
    # The product of the roots is c/a. This also resolves roots very close to the origin.
    q = -b - np.copysign(np.sqrt(np.maximum(disc, 0)), b)
    first = np.divide(q, a, out=np.zeros_like(a), where=a != 0)
    second = np.divide(c, q, out=np.zeros_like(q), where=q != 0)
    lo, hi = np.minimum(first, second), np.maximum(first, second)
    axial = a == 0
    lo[axial], hi[axial] = -np.inf, np.inf
    plane = np.divide(-p[:, 2], d[:, 2], out=np.zeros_like(a), where=d[:, 2] != 0)
    lo = np.where(d[:, 2] < 0, np.maximum(lo, plane), lo)
    hi = np.where(d[:, 2] > 0, np.minimum(hi, plane), hi)
    active = np.where(axial, c < 0, disc > 0) & ((d[:, 2] != 0) | (p[:, 2] < 0)) & (lo < hi)
    # Finite bounds encompass every point in the supported atmosphere.
    bound = np.finfo(np.float32).max
    return np.where(active, np.clip(lo, -bound, bound), 0), np.where(active, np.clip(hi, -bound, bound), 0)


def device_paths(host):
    """Derive FP32 ray and interval constants from original CSR in disjoint ray batches."""
    from concurrent.futures import ThreadPoolExecutor
    from ..foundation.top import NORMALIZATION_TOP_KM
    from ..rays.shell_segments import R
    from .geometry_workers import workers

    starts = np.asarray(host['starts'], dtype='f8')
    dirs = host['dirs']
    off = host['edge_off']
    t = host['edges']
    radius = np.linalg.norm(starts, axis=1)
    h0 = radius - R
    rho = np.hypot(starts[:, 0], starts[:, 1])
    cylinder_offset = (rho - R) * (rho + R)
    shell_offset = (h0 - NORMALIZATION_TOP_KM) * (radius + R + NORMALIZATION_TOP_KM)
    edges = np.empty((len(t), 2), 'f4')
    rays = np.empty((len(dirs), 3), 'f4')
    chunk = 32768

    def fill(lo):
        hi = min(lo + chunk, len(dirs))
        cell = np.searchsorted(host['cell_off'], np.arange(lo, hi), side='right') - 1
        p, d = starts[cell], np.asarray(dirs[lo:hi], dtype='f8')
        pd = (p[:, 0] * d[:, 0] + p[:, 1] * d[:, 1]) + p[:, 2] * d[:, 2]
        rays[lo:hi, 0] = pd
        rays[lo:hi, 1], rays[lo:hi, 2] = shadow_interval(p, d, cylinder_offset[cell])
        offsets = np.asarray(off[lo : hi + 1], dtype='i8')
        counts = np.diff(offsets)
        e0, e1 = offsets[0], offsets[-1]
        start = t[e0:e1]
        length = np.diff(start, append=start[-1])
        length[offsets[1:] - e0 - 1] = 0
        mid = start + 0.5 * length
        # Every support crossing is an edge. Encode which side owns the whole
        # segment in its length sign, including both one-sided Simpson endpoints.
        above = np.repeat(shell_offset[cell], counts) + mid * (2 * np.repeat(pd, counts) + mid) > 0
        edges[e0:e1, 0] = start
        edges[e0:e1, 1] = np.where(above, -length, length)

    chunks = range(0, len(dirs), chunk)
    threads = min(len(chunks), workers()) if len(chunks) > 1 else 1
    if threads == 1:
        for lo in chunks:
            fill(lo)
    else:
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(fill, chunks))
    return dict(edges=edges, ray_geometry=rays)


def layer_paths(p, d, edges_km):
    """Compute the device's LayerWalk constants in FP64 before casting to FP32.

    The output [gap, code, first] avoids rounding a tangent height or a thin
    shell to the wrong side of a boundary. All distances are in km.

    - gap is the height difference from the tangent to the next boundary.
    - code is 256 * starting shell + index of that boundary.
    - first reaches the next crossing, or the tangent within its own shell.

    A start within 1e-9 km of a boundary belongs to the shell the ray enters.
    Horizontal rays start at their tangent. A ray that touches the ground
    ends there, so boundary index zero terminates a descending walk. Other
    descending rays pass their tangent and continue to the top.
    """
    from ..rays.shell_segments import R

    p = np.broadcast_to(np.asarray(p, 'f8'), np.shape(d))
    d = np.asarray(d, 'f8')
    edges = np.asarray(edges_km, 'f8')
    count = len(edges) - 1

    def snapped(h):
        j = np.clip(np.searchsorted(edges, h), 0, count)
        j = np.where((j > 0) & (np.abs(h - edges[np.maximum(j - 1, 0)]) < np.abs(h - edges[j])), j - 1, j)
        on = np.abs(h - edges[j]) < 1e-9
        return np.where(on, edges[j], h), on, j

    b = np.sum(p * d, -1)
    pp = np.sum(p * p, -1)
    radius = np.sqrt(pp)
    disc = b * b - pp + R * R
    ground = (disc >= 0) & (b < 0) & (-b - np.sqrt(np.maximum(disc, 0)) >= -1e-7)
    start, on_start, j_start = snapped(radius - R)
    shell = np.where(on_start, np.where(b >= 0, j_start, j_start - 1), np.searchsorted(edges, start, side='right') - 1)
    tangent = np.sqrt(np.maximum(radius * radius - b * b, 0)) - R
    tangent = np.where(np.abs(b) <= 1e-9 * radius, start, np.minimum(tangent, start))
    above = np.minimum(np.searchsorted(edges, tangent, side='right'), count)
    above = np.where(ground, 0, np.where(b < 0, np.maximum(above, 1), above))
    gap = np.maximum(edges[above] - tangent, np.finfo('f4').tiny)
    shell = np.clip(np.maximum(shell, above - 1), 0, count - 1)
    # Length to the first boundary: the difference of the squared radii over the sum of the two roots' terms, so a
    # start close to the boundary keeps its relative accuracy.
    inward = (b < 0) & (shell >= above)
    target = edges[np.where(inward, shell, shell + 1)]
    offset = np.abs(target - start) * (2 * R + target + start)
    with np.errstate(divide='ignore', invalid='ignore'):
        reach = offset / (np.abs(b) + np.sqrt(np.maximum(b * b + np.where(inward, -offset, offset), 0)))
    first = np.where((b < 0) & ~inward, -b, np.where(offset > 0, reach, 0.0))
    return np.column_stack([gap, 256 * shell + above, first]).astype('f4')


def device_geometry(host):
    """Assemble kernel inputs from raw host CSR or the prepared service payload."""
    from ..rays.shell_segments import R

    starts = np.asarray(host['starts'], dtype='f8')
    radius = np.linalg.norm(starts, axis=1)
    origins = np.column_stack((starts, radius - R, radius)).astype('f4')
    paths = {} if 'ray_geometry' in host else device_paths(host)
    return dict(
        host, starts=origins, targets=np.asarray(host['targets'], 'f4'), dirs=np.asarray(host['dirs'], 'f4'), **paths
    )


def upload_geometry(bundle, host, xp, label):
    arrays = host
    if xp is not np:
        arrays = device_geometry(host)
        bundle.host_coordinates = {k: host[k] for k in ('starts', 'targets', 'dirs', 'cell_off')}
    bundle.arrays = {}
    for name, value in arrays.items():
        with vram_trace.item(f'{label}.{name}'):
            value = np.ascontiguousarray(value)
            if xp is not np and value.nbytes >= 8 << 20:
                # Upload from the contiguous host mapping. asarray otherwise
                # stages the entire array in the process's pinned memory pool.
                device = xp.empty(value.shape, value.dtype)
                stream = xp.cuda.get_current_stream()
                device.set(value, stream=stream)
                stream.synchronize()
                bundle.arrays[name] = device
            else:
                bundle.arrays[name] = xp.asarray(value)
    bundle.bytes = sum(v.nbytes for v in bundle.arrays.values())


class Bundle:
    """CSR endpoints; sorted destination cells are the block partition.

    Compression removes duplicate zero-width intervals, preserving the retained
    interval's endpoint orientation flag. No path samples are ever generated.
    csr_vector packs consecutive groups with equal edge width in one array call.
    """

    # Sidecars are method-scoped even when an existing host Bundle is reused.
    # Properties also cover __new__ bundles and device promotion's setters.
    def _columns(self, kind):
        from ..atmosphere.slant_columns import method

        return self.__dict__.setdefault('_' + kind + '_methods', {}).setdefault(method(), {})

    @property
    def density_columns(self):
        return self._columns('density')

    @density_columns.setter
    def density_columns(self, value):
        from ..atmosphere.slant_columns import method

        self._density_methods = dict(self.__dict__.get('_density_methods', {}), **{method(): value})

    @property
    def strato_columns(self):
        return self._columns('strato')

    @strato_columns.setter
    def strato_columns(self, value):
        from ..atmosphere.slant_columns import method

        self._strato_methods = dict(self.__dict__.get('_strato_methods', {}), **{method(): value})

    def __init__(self, groups, xp=np, loop=False, *, refraction=False, per_ray=False):
        with stage('bundle_pack'):
            if groups[0].get('curved_view'):
                self.curved_view = True
            self.nq = groups[0]['nq']
            if any(g['nq'] != self.nq for g in groups):
                raise ValueError('E_QUADRATURE: mixed path orders')
            arrays = _host_arrays(groups, per_ray=per_ray, loop=loop)
            self.cells = len(arrays['starts'])
            self.rays = len(arrays['dirs'])
            if refraction:
                self.refraction_edges = arrays['edge_off'], arrays['edges']
        with stage('bundle_upload', device=xp is not np):
            upload_geometry(self, arrays, xp, 'geometry.bundle')

    @classmethod
    def from_packed(cls, host, xp, *, nq, refraction=False, replace=None):
        """Upload a packed cache, optionally replacing the height-dependent columns."""
        bundle = cls.__new__(cls)
        bundle.nq = nq
        bundle.cells = len(host['starts'])
        bundle.rays = int(host['cell_off'][-1])
        if refraction:
            bundle.refraction_edges = host['edge_off'], host['edges']
        upload_geometry(bundle, dict(host, **(replace or {})), xp, 'geometry.main')
        return bundle

    def prefix(self, kernel, offsets, rays, *, layered):
        """View of the first rays, with one new offsets array for the truncated last cell."""
        rays = min(int(rays), self.rays)
        if rays <= 0:
            raise ValueError('E_RAY_COUNT: positive count required')
        cells = int(np.searchsorted(offsets, rays, side='left'))
        cells = max(1, min(cells, len(offsets) - 1))
        cell_off = offsets[: cells + 1].copy()
        cell_off[-1] = rays
        source = self.arrays
        xp = kernel.xp
        edges = int(kernel.host(source['edge_off'][rays : rays + 1])[0])
        a = dict(
            cell_off=xp.asarray(cell_off),
            starts=source['starts'][:cells],
            targets=source['targets'][:cells],
            edge_off=source['edge_off'][: rays + 1],
            edges=source['edges'][:edges],
        )
        for name in ('dirs', 'weights', 'lower', 'end_j', 'end_f', 'end_col', 'hits'):
            a[name] = source[name][:rays]
        bundle = Bundle.__new__(Bundle)
        if hasattr(self, 'refraction_edges'):
            offsets64, values64 = self.refraction_edges
            bundle.refraction_edges = offsets64[: rays + 1], values64[:edges]
        if 'ray_geometry' in source:
            a['ray_geometry'] = source['ray_geometry'][:rays]
            original = self.host_coordinates
            bundle.host_coordinates = dict(
                starts=original['starts'][:cells],
                targets=original['targets'][:cells],
                dirs=original['dirs'][:rays],
                cell_off=cell_off,
            )
            if layered:
                # The per-ray constants are a view of the whole bundle's: layer_rays replaces both
                # together, so that this view does not keep the narrow array on the device.
                bundle.ray_source = self
                self.__dict__.setdefault('ray_prefixes', []).append(weakref.ref(bundle))
        bundle.arrays = a
        bundle.cells = cells
        bundle.rays = rays
        bundle.nq = self.nq
        bundle.bytes = sum(v.nbytes for v in a.values())
        return bundle


def packed_bundles(s, host, *, replace=None, stats=None):
    """Build the main bundle and its ground prefix without constructing a cache writer.

    The planner uses the same views on NumPy. The runner can replace the
    height-dependent column and record the upload time separately from slicing.
    """
    kernel = s.kernel
    before = time.perf_counter()
    with stage('geometry_upload', device=kernel.xp is not np):
        main = Bundle.from_packed(
            host,
            kernel.xp,
            nq=s.geo.cfg['path_n'],
            refraction=hasattr(s, 'solar_beams'),
            replace=replace,
        )
        kernel.sync()
    if stats is not None:
        stats['upload_seconds'] = time.perf_counter() - before
    offsets = np.array(host['cell_off'], 'i8')
    ground_rays = int(offsets[len(s.geo.chi)])
    layered = 'layers' in (getattr(s, 'density_optics', None) or {})
    ground = main.prefix(kernel, offsets, ground_rays, layered=layered)
    return main, ground, offsets


def layer_rays(bundle, xp, to_host, edges):
    """Widen the bundle's per-ray constants for homogeneous shells: [pd, shadow begin, shadow end] gain the
    tangent gap, the shell code and the first length of ray_bundle.layer_paths, computed from the FP64 host
    coordinates the upload kept (ray_bundle.upload_geometry), LAYER_CHUNK_RAYS rays at a time. Done once per
    bundle and set of boundaries; kernel.cu RayGeometry reads six floats per ray only under LAYERED_AIR, so
    transport_launch refuses a widened bundle for any other state."""
    from .launch_budget import LAYER_CHUNK_RAYS

    key = np.asarray(edges, 'f8').tobytes()
    a = bundle.arrays
    old = a['ray_geometry']
    if old.shape[1] == 6 and getattr(bundle, '_layer_rays', None) == key:
        return
    source = getattr(bundle, 'ray_source', None)
    if source is not None:  # a prefix of another bundle (ray_geometry prefix): one wide array serves both
        layer_rays(source, xp, to_host, edges)
        a['ray_geometry'] = source.arrays['ray_geometry'][:old.shape[0]]
        bundle._layer_rays = key
        return
    host = getattr(bundle, 'host_coordinates', None)
    if host is None:
        # FP32 starts and directions describe a line whose tangent height is off by a tenth of a metre.
        raise RuntimeError('E_LAYERS_BUNDLE: homogeneous shells need the FP64 host coordinates of the bundle')
    co = np.asarray(to_host(a['cell_off']), 'i8')
    r0, r1 = int(co[0]), int(co[-1])
    starts = np.asarray(host['starts'], 'f8')[:, :3]
    if len(starts) != len(co) - 1 or r1 > old.shape[0] or len(host['dirs']) != old.shape[0]:
        raise RuntimeError('E_LAYERS_BUNDLE: host coordinates do not match the ray constants of the bundle')
    wide = xp.zeros((old.shape[0], 6), 'f4')
    wide[:, :3] = old[:, :3]
    for lo in range(r0, r1, LAYER_CHUNK_RAYS):  # the rays of the bundle's cells, as layer_pieces
        hi = min(r1, lo + LAYER_CHUNK_RAYS)
        cell = np.searchsorted(co, np.arange(lo, hi), side='right') - 1
        wide[lo:hi, 3:] = xp.asarray(layer_paths(starts[cell], np.asarray(host['dirs'][lo:hi], 'f8'), edges))
    a['ray_geometry'] = wide
    bundle._layer_rays = key
    for prefix in (ref() for ref in getattr(bundle, 'ray_prefixes', ())):
        if prefix is not None:  # its view of the narrow array would keep that array on the device
            prefix.arrays['ray_geometry'] = wide[:prefix.arrays['ray_geometry'].shape[0]]
            prefix._layer_rays = key
    del old
    if xp is not np:
        # Return the block of the narrow array to the device; the pool would keep it for an equal request only.
        xp.get_default_memory_pool().free_all_blocks()
