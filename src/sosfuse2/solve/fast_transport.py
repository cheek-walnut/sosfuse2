"""Prepare direction tables and execute fast CUDA transport.

The launcher in transport_launch.py selects a FastPlan and checks it again
after compilation. _FastPass owns the buffers and table pages for its chunks.
test_fused_host.py exercises the direct producer and consumer on CPU threads.
"""

from dataclasses import dataclass, replace

import numpy as np

from . import launch_budget
from ..backends.flags import QUERY
from ..backends import vram_budget, vram_trace
from ..backends.sh_layout import FastTransport, count
from ..backends.vram_budget import aero_w
from .launch_budget import TABLE_WORK_RATE, _work_seconds
from .sh_sidecar import sh_quad_spline_basis, sh_spline_basis
from .transport_arguments import CellSpan, projection_arguments, slim_projection_arguments
from .transport_program import compile_entry


@dataclass(frozen=True, slots=True, eq=False)
class FastPlan:
    """One producer choice for an entire pass. Recompute the cell ranges after compilation.

    The source and optional table remain resident across chunks. The compiled
    kernels' local memory is charged separately when the final ranges are chosen.
    """

    layout: FastTransport
    chunks: list[tuple[int, int]]
    work: np.ndarray
    resident_bytes: int
    owners: np.ndarray | None = None
    zero_volume: bool = False
    kernels: dict | None = None

    @property
    def angular(self):
        return self.layout.role == 'angular'


class _FastResourceError(RuntimeError):
    """The compiled variant cannot launch on this device."""

    pass


def _transport_resource_error(exc):
    # Both CUDA APIs use 2 for allocation failure and 701 for launch resource
    # exhaustion. An invalid address, bad argument or budget error must propagate.
    return isinstance(exc, (MemoryError, _FastResourceError)) or (
        type(exc).__name__ in ('CUDADriverError', 'CUDARuntimeError') and getattr(exc, 'status', None) in (2, 701)
    )


def _fast_entries(layout, *, query, layered):
    """All entry points needed by a candidate must fit on the device."""
    angular = layout.role == 'angular'
    if query:
        projection = ('query_owners', 'sh_direction_table') if angular else ('vp_c0cp_chunk', 'sh_query_ray')
        return ('sos_fast_slim', *projection)
    if layered:
        # Homogeneous shells have no aerosol and need no point records.
        production = ('sos_vprod_y',)
    elif angular:
        production = ('sh_project', 'sh_direction_table')
    else:
        production = ('sos_vprod_y', 'vp_c0cp_chunk', 'sos_vprod_direct')
    return ('sos_fast_slim', 'sos_slim_proj', *production)


def _fast_resources(cuda, raw, attrs, threads, dynamic):
    """Ask the driver for occupancy only after the per-block requirements fit."""
    props = cuda.runtime.getDeviceProperties(cuda.runtime.getDevice())
    shared = attrs['shared_size_bytes'] + dynamic
    limit = props.get('sharedMemPerBlockOptin') or props['sharedMemPerBlock']
    active = 0
    if (
        shared <= limit
        and attrs['max_threads_per_block'] >= threads
        and attrs['num_regs'] * threads <= props['regsPerBlock']
    ):
        if shared > props['sharedMemPerBlock']:
            raw.max_dynamic_shared_size_bytes = dynamic
        active = cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(raw.kernel.ptr, threads, dynamic)
    return dict(
        attrs,
        block_size=threads,
        shared_bytes=dynamic,
        resident_blocks_per_sm=active,
        local_reserve_bytes=attrs['local_size_bytes']
        * props['maxThreadsPerMultiProcessor']
        * props['multiProcessorCount'],
    )


def _hg_fits(layout, counts, free, seconds):
    if not len(counts) or not layout.hg:
        return False
    owners = int(np.count_nonzero(counts))
    nodes = layout.hg_nodes
    peak = int(counts.max())
    channels = 2 if layout.strato else 1
    return (
        owners > 0
        and peak <= 512
        and peak * nodes**2 * layout.W * channels <= TABLE_WORK_RATE * seconds
        and owners * (nodes**2 * layout.stride * 4 * channels + 4) + 8 * len(counts) + (256 << 20) <= free
    )


def _direction_pages(xp, cells, owners, capacity, shape):
    """Map absolute cell indices to contiguous rows. Keep pages alive while the device reads their addresses."""
    pointers = np.zeros(cells, dtype='u8')
    pages = []
    for start in range(0, len(owners), capacity):
        stop = min(start + capacity, len(owners))
        page = xp.empty((stop - start, *shape), 'f4')
        address = page.ctypes.data if xp is np else page.data.ptr
        pointers[owners[start:stop]] = address + np.arange(len(page), dtype='u8') * page.strides[0]
        pages.append((start, stop, page))
    return pages, pointers


class FastExecutor:
    """Device operations shared by fast passes. Program caches are supplied at each compilation."""

    def __init__(self, xp, budget, visitor_plans, host):
        self.xp = xp
        self.budget = budget
        self.visitor_plans = visitor_plans
        self.host = host
        self._sh_spline_bases = {}

    def clear_bases(self):
        self._sh_spline_bases.clear()

    def source_is_zero(self, src):
        """Search bounded spans of source rows and stop at the first nonzero value."""
        if not src.size:
            return True
        if self.xp is np:
            return not bool(np.any(src))
        cells = len(src)
        row = int(src.size) // cells
        # Keep temporary reduction storage inside the preflight headroom. A larger
        # single source row can simply take the ordinary nonzero transport path.
        span = (16 << 20) // (row * src.itemsize)
        if not span:
            return False
        found = self.xp.zeros(1, 'i4')
        work = np.arange(cells + 1, dtype='i8') * row
        # CuPy's generic reduction can compile for multiple input shapes within
        # the timed probe. This fixed kernel has the same binary for every span.
        scan = self.visitor_plans.module().get_function('vp_source_nonzero')
        threads = 256
        name = 'transport_zero_source'
        for a, b in self.budget.table_ranges(name, 0, cells, work, max_span=span):
            n = (b - a) * row
            self.budget.timed_launch(
                name, scan, (-(-n // threads),), (threads,), (np.int32(n), src[a:b], found), 0, b - a, work, a, b
            )
            if bool(found[0]):
                return False
        return True

    def query_owners(self, launch, bundle, raw, work):
        """Return the cells that can supply an angular interpolation table for this query."""
        nh, nc = len(launch.c['h']), len(launch.c['chi'])
        words = (nh * nc + 31) // 32
        if words * 4 > (32 << 10):
            return np.ones(nh * nc, dtype=bool)
        marks = self.xp.empty(words, 'u4')
        arrays = bundle.arrays
        fixed = tuple(arrays[k] for k in ('dirs', 'edge_off', 'edges', 'lower', 'ray_geometry'))
        fixed += (
            np.int32(bundle.nq),
            launch.dc['u'],
            np.int32(nh),
            launch.dc['h'],
            np.int32(nc),
            launch.dc['chi'],
            marks,
        )
        work = work + np.arange(bundle.cells + 1) * words

        def mark(grid, block, args, shared_mem):
            (start,) = args
            if start == 0:
                marks.fill(0)
            raw(grid, block, (arrays['cell_off'][start:], arrays['starts'][start:], *fixed), shared_mem=shared_mem)

        name = 'query_owners'
        for a, b in self.budget.table_ranges(name, 0, bundle.cells, work):
            seconds = self.budget.timed_launch(
                name,
                mark,
                (b - a,),
                (128,),
                (a,),
                words * 4,
                b - a,
                work,
                a,
                b,
            )
            launch.charge_table(seconds)
        indices = np.arange(nh * nc)
        return ((self.host(marks)[indices // 32] >> (indices % 32)) & 1).astype(bool)

    def table_kernel(self, raw_cache, options_by_key, key, name):
        if key + (name,) not in raw_cache:
            code, options = options_by_key[key]
            raw_cache[key + (name,)] = self.xp.RawKernel(code, name, options=options, backend='nvrtc')
        return raw_cache[key + (name,)]

    def prepare_hg_table(self, launch, layout, entry, bundle=None, *, edges):
        """Replace repeated first-light ground sums with a cubic B-spline angular table.

        `edges` are the state's shell boundaries or None: the bundle keeps the work counted here for later launches."""
        nodes = layout.hg_nodes
        counts = np.diff(launch.c['goff'])
        domain = launch.c['domain']
        if domain.top_km > domain.lower_end:
            # Samples above lower_end have zero aerosol density and never query this table;
            # a cell at altitude index r can only be a corner of a sample <= lower_end if r == 0 or h[r - 1] <= lower_end.
            h = np.asarray(launch.c['h'], dtype='f4')
            nc = len(launch.c['chi'])
            live_h = np.ones(len(h), dtype=bool)
            live_h[1:] = h[:-1] <= np.float32(domain.lower_end)
            counts = np.where(np.repeat(live_h, nc), counts, 0)
        channels = 2 if layout.strato else 1
        if bundle is not None:
            used = self.query_owners(
                launch, bundle, entry('query_owners'),
                launch_budget.cell_work(bundle, self.xp, self.host, edges) * bundle.nq,
            )
            counts = np.where(used, counts, 0)
        if not _hg_fits(layout, counts, vram_budget.available_memory(self.xp), _work_seconds(self.budget.device()[1])):
            return
        owners = np.flatnonzero(counts).astype('i4')
        name = 'hg_strato_direction_table' if layout.strato else 'hg_direction_table'
        prefilter_name = 'hg_strato_bspline_prefilter' if layout.strato else 'hg_bspline_prefilter'
        generate = entry(name)
        prefilter = entry(prefilter_name)
        ids = self.xp.asarray(owners)
        shape = (nodes, nodes, layout.stride, 2) if layout.strato else (nodes, nodes, layout.stride)
        launch.hg_pages, pointers = _direction_pages(self.xp, len(counts), owners, layout.HG_PAGE_CELLS, shape)
        dc = launch.dc
        work = np.r_[0, np.cumsum(counts[owners], dtype='i8')] * nodes**2 * launch.W * channels
        pwork = np.arange(owners.size + 1, dtype='i8') * (2 * nodes * nodes * launch.W * channels)
        rows = layout.THREADS // layout.stride
        for start, end, page in launch.hg_pages:
            for a, b in self.budget.table_ranges(name, start, end, work):
                kargs = (
                    (ids[a:], dc['goff'], dc['gdir'], dc['gval'], dc['strato_chi'], launch.c['g'], page[a - start :])
                    if layout.strato
                    else (ids[a:], dc['goff'], dc['gdir'], dc['gval'], launch.c['g'], page[a - start :])
                )
                seconds = self.budget.timed_launch(
                    name,
                    generate,
                    (b - a, nodes, -(-nodes // rows)),
                    (layout.THREADS,),
                    kargs,
                    0,
                    b - a,
                    work,
                    a,
                    b,
                )
                if layout.strato or launch.phase == QUERY:
                    launch.charge_table(seconds)
            for a, b in self.budget.table_ranges(prefilter_name, start, end, pwork):
                seconds = self.budget.timed_launch(
                    prefilter_name,
                    prefilter,
                    (b - a,),
                    (layout.THREADS,),
                    (np.int32(b - a), page[a - start :]),
                    0,
                    b - a,
                    pwork,
                    a,
                    b,
                )
                if layout.strato or launch.phase == QUERY:
                    launch.charge_table(seconds)
        # A null offset pointer selects the table in the first-light kernel.
        launch.args['gval'] = self.xp.asarray(pointers)
        launch.args['goff'] = np.uint64(0)

    def fast_vprod_kernels(self, layout, spec, raw_cache, attributes):
        """Read the resources of each compiled entry, then check the current free memory."""
        base = spec.key()
        label = spec.attribute_name()
        names = _fast_entries(layout, query=spec.phase == QUERY, layered=spec.target.config(layout.W).layered)
        free = vram_budget.available_memory(self.xp)
        programs = {}
        out = {'local_reserve_bytes': 0}
        for name in names:
            threads = layout.ANGULAR_THREADS if name == 'sh_project' else layout.THREADS
            candidates = [layout]
            if name == 'sos_vprod_direct':
                # The fallback reads the plane from global memory, staging only the visitor tile.
                candidates.append(replace(layout, stage_plane=False))
            for candidate in candidates:
                key = base + (candidate.defines(), name)
                akey = f'{name}:{label}_{candidate.role}'
                if candidate.role == 'angular':
                    akey += f'_taps{candidate.sh_taps}'
                elif candidate.role == 'direct':
                    akey += f'_plane{int(candidate.stage_plane)}'
                dynamic = candidate.direct_shared if name == 'sos_vprod_direct' else 0
                if key not in raw_cache:
                    if candidate not in programs:
                        programs[candidate] = spec.inputs(layout=candidate)
                    raw = compile_entry(self.xp, name, programs[candidate])
                    attrs = spec.attributes(raw, programs[candidate][1])
                    attributes[akey] = _fast_resources(self.xp.cuda, raw, attrs, threads, dynamic)
                    raw_cache[key] = raw
                attrs = attributes[akey]
                if not attrs['resident_blocks_per_sm'] or attrs['local_reserve_bytes'] > free:
                    continue
                out[name] = raw_cache[key]
                out['local_reserve_bytes'] = max(out['local_reserve_bytes'], attrs['local_reserve_bytes'])
                if name == 'sos_vprod_direct':
                    out['shared_bytes'] = dynamic
                if name == 'sos_fast_slim':
                    attributes[str(layout.W)] = attrs
                break
            else:
                raise _FastResourceError(f'No resident block for {name} at L{layout.L}, FW{layout.W}')
        return out

    def sh_table_basis(self, layout):
        taps = layout.sh_taps
        if taps not in self._sh_spline_bases:
            build = sh_quad_spline_basis if taps == 3 else sh_spline_basis
            self._sh_spline_bases[taps] = tuple(self.xp.asarray(v) for v in build(layout))
        return self._sh_spline_bases[taps]

    def fast_vprod_launch(self, launch, bundle, boundary):
        """Project budgeted cell spans, evaluating the aerosol from a table or direct SH contraction."""
        if launch.fast.zero_volume and launch.flux_only and not boundary:
            self._clear_fast_flux(launch)
            return
        with vram_trace.item('fast_vprod.scratch'):
            transport = _FastPass(self, launch, bundle)
        transport.run()

    def _clear_fast_flux(self, launch):
        """Skip all transport kernels for a zero source without boundary light."""
        work = np.arange(launch.ncell + 1, dtype='i8') * launch.W
        name = launch.kind + '_zero_flux'

        def clear(grid, block, args, shared_mem):
            args[0].fill(0)

        for a, b in self.budget.table_ranges(name, 0, launch.ncell, work):
            elapsed = self.budget.timed_launch(name, clear, (), (), (launch.flux[a:b],), 0, b - a, work, a, b)
            launch.charge(elapsed)
            launch.finish_chunk(b - a)


class _FastPass:
    """Own one pass's buffers and direction-table pages across every timed chunk."""

    def __init__(self, fast, launch, bundle):
        self.fast = fast
        self.launch = launch
        self.bundle = bundle
        self.plan = launch.fast
        self.layout = self.plan.layout
        self.modes = count(self.layout.L)
        self.kernels = self.plan.kernels
        self.args = launch.args
        self.co, self.pcum = bundle._fast_vprod_meta
        self.nh, self.nc = int(self.args['nh']), int(self.args['nc'])
        self.block = (self.layout.THREADS,)
        self.warps = self.layout.THREADS // 32
        self.density = ()
        self.strato = ()
        if 'strato_ext' in launch.c and self.layout.strato:
            self.density = (self.args['st_density'],)
            self.strato = tuple(
                self.args[k] for k in ('st_ext', 'st_density', 'st_end_col', 'st_center', 'st_sigma', 'st_norm')
            )
        self._allocate()

    def _allocate(self):
        """Size point and ray buffers independently. Their maxima can occur in different chunks."""
        launch, xp = self.launch, self.fast.xp
        chunks = self.plan.chunks
        rays = max(1, max((int(self.co[b] - self.co[a]) for a, b in chunks), default=0))
        self.records = None
        if self.plan.zero_volume:
            self.aerosol = self.source = np.uint64(0)
        else:
            if 'sh_query_ray' in self.kernels:
                self.source = launch.src  # sparse queries read the original component-major rows
            else:
                self.source = xp.empty((launch.src.shape[0], self.layout.stride, 4), 'f4')
            if self.plan.angular:
                self.aerosol = self._direction_table()
            elif 'vp_c0cp_chunk' in self.kernels:
                points = max(1, max((int(self.pcum[b] - self.pcum[a]) for a, b in chunks), default=0))
                self.aerosol = xp.empty(points * 4 * aero_w(launch.W), 'f4')
                self.records = xp.empty(points * 2, 'i4')
            else:
                # Homogeneous shells have no point records. A null aerosol pointer would skip the volume integral.
                self.aerosol = xp.zeros(4 * aero_w(launch.W), 'f4')
        self.basis = xp.empty((rays, self.modes), 'f4') if 'sos_vprod_y' in self.kernels else np.uint64(0)
        self.radiance = None if launch.phase == QUERY else xp.empty(rays * 4 * launch.W, 'f4')

    def _direction_table(self):
        fast, launch, layout = self.fast, self.launch, self.layout
        owners = self.plan.owners
        if launch.phase == QUERY:
            used = fast.query_owners(launch, self.bundle, self.kernels['query_owners'], self.pcum - self.pcum[0])
            owners = owners[used[owners]]
        nodes = layout.sh_nodes
        self.pages, pointers = _direction_pages(
            fast.xp, self.nh * self.nc, owners, layout.PAGE_CELLS, (nodes, nodes, layout.stride)
        )
        if self.pages:
            basis = fast.sh_table_basis(layout)
            ids = fast.xp.asarray(owners)
            per_cell = nodes * layout.stride * (self.modes + nodes * (layout.L + 1))
            work = np.arange(len(owners) + 1, dtype='i8') * per_cell
            for start, end, page in self.pages:
                for a, b in fast.budget.table_ranges('sh_direction_table', start, end, work):
                    elapsed = fast.budget.timed_launch(
                        'sh_direction_table',
                        self.kernels['sh_direction_table'],
                        (b - a, (nodes + 1) // 2),
                        self.block,
                        (ids[a:], self.args['src_sh'], *basis, page[a - start :]),
                        0,
                        b - a,
                        work,
                        a,
                        b,
                    )
                    if launch.phase == QUERY:
                        launch.charge_table(elapsed)
                    else:
                        launch.charge(elapsed)
        return fast.xp.asarray(pointers)

    def run(self):
        """Budget before planning. The timed group includes the scan and sort kernels."""
        fast, launch = self.fast, self.launch
        group = launch.kind + ('_angular' if self.plan.angular else '_direct')
        initial = fast.budget.device()[1]['launch_cells_initial']
        work = self.plan.work
        for start, limit in self.plan.chunks:
            a = start
            while a < limit:
                b = fast.budget.budget_end(group, a, limit, launch.step, work, initial)
                seconds = fast.budget.timed_launch(group, self._execute, (), (), (a, b), 0, b - a, work, a, b)
                launch.charge(seconds)
                launch.finish_chunk(b - a)
                a = b

    def _execute(self, grid, block, args, shared_mem):
        """RawKernel-compatible callback for all stages of one cell chunk."""
        start, stop = args
        launch = self.launch
        if start == 0 and not self.plan.zero_volume and 'sh_query_ray' not in self.kernels:
            # Stage the four tensor components next to each other once per pass.
            self.source[:, : launch.W, :] = launch.src[:, :4, :].transpose(0, 2, 1)
        chunk = CellSpan.from_offsets(start, stop, self.co, self.pcum)
        if chunk.rays:
            self._produce(chunk)
            self._integrate(chunk)
        if launch.phase != QUERY:
            self._project(chunk)

    def _ray_grid(self, chunk):
        return (-(-chunk.rays // self.warps),)

    def _point_records(self, chunk):
        """Stage cell indices and interpolation weights for the direct SH producer."""
        if self.records is None:
            return None
        records = self.records[: max(2 * chunk.points, 2)]
        if chunk.points:
            a, start = self.args, chunk.start
            self.kernels['vp_c0cp_chunk'](
                self._ray_grid(chunk),
                self.block,
                (
                    np.int32(chunk.cells),
                    a['nh'],
                    a['nc'],
                    a['nq'],
                    np.int64(chunk.ray),
                    np.int32(chunk.rays),
                    np.int64(chunk.point),
                    a['cell_off'][start:],
                    a['starts'][start:],
                    a['dirs'],
                    a['edge_off'],
                    a['edges'],
                    a['lower'],
                    a['ray_geometry'],
                    a['gu'],
                    a['h'],
                    a['chi'],
                    a['hr'],
                    a['ha'],
                    records,
                    *self.density,
                ),
            )
        return records

    def _produce(self, chunk):
        """Keep the visitor plan local. The ray consumer needs only the contracted coefficients."""
        a = self.args
        records = self._point_records(chunk)
        plan = None
        if 'sh_query_ray' in self.kernels and chunk.points:
            self.kernels['sh_query_ray'](
                (chunk.rays, 4),
                self.block,
                (
                    np.int64(chunk.ray),
                    np.int64(chunk.point),
                    a['nq'],
                    a['nc'],
                    a['edge_off'],
                    a['dirs'],
                    a['aa'],
                    a['bb'],
                    a['dd'],
                    records,
                    a['src_sh'],
                    self.aerosol,
                ),
            )
        elif 'sos_vprod_direct' in self.kernels and chunk.points:
            offsets = dict(chunks=[(chunk.start, chunk.stop)], pcum=self.pcum, co=self.co)
            plan = self.fast.visitor_plans.build_plan(
                offsets,
                0,
                self.bundle,
                records,
                self.nh,
                self.nc,
                count_blocks=vram_budget.PLAN_COUNT_BLOCKS,
                measure_blocks=False,
            )
        if 'sos_vprod_y' in self.kernels:
            directions = a['dirs'].reshape(-1)[3 * chunk.ray :]
            self.kernels['sos_vprod_y'](
                self._ray_grid(chunk),
                self.block,
                (np.int32(chunk.rays), directions, a['aa'], a['bb'], a['dd'], self.basis),
            )
        if plan is not None and plan['nblk']:
            self.kernels['sos_vprod_direct'](
                (plan['nblk'],),
                self.block,
                (
                    plan['blk'],
                    plan['vis_rbeg'],
                    plan['vis_ray'],
                    plan['slot'],
                    records,
                    self.basis,
                    a['src_sh'],
                    a['hr'],
                    a['ha'],
                    a['nh'],
                    a['nc'],
                    self.aerosol,
                    *self.density,
                ),
                shared_mem=self.kernels['shared_bytes'],
            )

    def _integrate(self, chunk):
        a, start = self.args, chunk.start
        output = self.radiance
        if self.launch.phase == QUERY:
            output = a['query'][chunk.ray : chunk.ray + chunk.rays]
        self.kernels['sos_fast_slim'](
            self._ray_grid(chunk),
            self.block,
            (
                np.int32(chunk.cells),
                a['nh'],
                a['nc'],
                a['nq'],
                np.int64(chunk.ray),
                np.int32(0),
                np.int32(chunk.rays),
                np.int64(chunk.point),
                a['cell_off'][start:],
                a['starts'][start:],
                a['targets'][start:],
                a['dirs'],
                a['edge_off'],
                a['edges'],
                a['lower'],
                a['ray_geometry'],
                a['end_j'],
                a['end_f'],
                a['end_col'],
                a['hits'],
                a['gu'],
                a['gw'],
                a['h'],
                a['chi'],
                a['hr'],
                a['ha'],
                a['ext'],
                a['sun_h'],
                a['nsh'],
                a['height'],
                a['mix'],
                self.source,
                a['boundary'],
                self.aerosol,
                a['profile_table'],
                a['profile_mask'],
                a['air_surface'],
                output,
                *self.strato,
            ),
        )

    def _project(self, chunk):
        launch = self.launch
        if self.plan.angular and not launch.flux_only:
            groups = self.layout.angular_groups
            args = projection_arguments(self.args, chunk.start, chunk.stop, chunk.ray, self.radiance)
            self.kernels['sh_project']((chunk.cells * groups,), (self.layout.ANGULAR_THREADS,), args)
        else:
            tiles = 1 if launch.flux_only else -(-(5 + self.modes) // self.layout.PROJ_MOMENTS)
            args = slim_projection_arguments(
                self.args,
                chunk.start,
                chunk.stop,
                chunk.ray,
                self.radiance,
                self.basis,
                -1 if launch.flux_only else self.warps,
            )
            self.kernels['sos_slim_proj']((chunk.cells, tiles), self.block, args)
