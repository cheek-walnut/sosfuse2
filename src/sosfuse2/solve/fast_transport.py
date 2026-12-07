"""Direction tables and the fast transport launch of source_solver.Kernel.

FastTransportMixin holds the Kernel methods that replace repeated sums by tables and run the fast kernels: the
zero-source scan, the owner cells of a query, the ground direction table of first light (prepare_hg_table), the
compiled fast kernels with their resource checks (fast_vprod_kernels), the SH direction table and the chunk loop
(fast_vprod_launch). solve/transport_launch.py decides per launch whether this path is used. The mixin calls the
compile and launch members of Kernel through self (kernel_key, raw_options, timed_launch, table_ranges, budget_end,
vprod_build_plan). The launches need a CUDA device; the test below checks selection and compilation with stand-ins.
Run after editing: python -m pytest -q src/sosfuse2/tests/test_fast_transport.py
"""

from dataclasses import replace

import numpy as np

from ..backends import vram_budget, vram_trace
from ..backends.arithmetic import F
from ..backends.sh_layout import kernel_source
from ..backends.sh_layout import live_sh_cells as _live_sh_cells
from ..backends.vram_budget import aero_w
from ..foundation.timers import stage
from .launch_budget import TABLE_WORK_RATE, _work_seconds
from .sh_sidecar import sh_quad_spline_basis, sh_spline_basis


class _FastResourceError(RuntimeError):
    """The compiled variant cannot launch on this device."""


def _transport_resource_error(exc):
    # Both CUDA APIs use 2 for allocation failure and 701 for launch resource
    # exhaustion. An invalid address, bad argument or budget error must propagate.
    return isinstance(exc, (MemoryError, _FastResourceError)) or (
        type(exc).__name__ in ('CUDADriverError', 'CUDARuntimeError') and getattr(exc, 'status', None) in (2, 701)
    )


def _hg_fits(layout, counts, free, seconds):
    if not len(counts) or not layout.hg:
        return False
    owners = int(np.count_nonzero(counts))
    nodes = layout.hg_nodes
    peak = int(counts.max())
    channels = 2 if layout.strato else 1
    return (owners > 0 and peak <= 512 and peak * nodes**2 * layout.W * channels <= TABLE_WORK_RATE * seconds
            and owners * (nodes**2 * layout.stride * 4 * channels + 4) + 8 * len(counts) + (256 << 20) <= free)


class FastTransportMixin:
    """Direction table and fast launch methods of source_solver.Kernel (see the module docstring)."""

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
        scan = self.vprod_plan_module().get_function('vp_source_nonzero')
        threads = 256
        name = 'transport_zero_source'
        for a, b in self.table_ranges(name, 0, cells, work, max_span=span):
            n = (b - a) * row
            self.timed_launch(name, scan, (-(-n // threads),), (threads,), (np.int32(n), src[a:b], found),
                              0, b - a, work, a, b)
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
        fixed += (np.int32(bundle.nq), launch.dc['u'], np.int32(nh), launch.dc['h'],
                  np.int32(nc), launch.dc['chi'], marks)
        work = work + np.arange(bundle.cells + 1) * words

        def mark(grid, block, args, shared_mem):
            start, = args
            if start == 0:
                marks.fill(0)
            raw(grid, block, (arrays['cell_off'][start:], arrays['starts'][start:], *fixed), shared_mem=shared_mem)

        name = 'query_owners'
        for a, b in self.table_ranges(name, 0, bundle.cells, work):
            seconds = self.timed_launch(
                name, mark, (b - a,), (128,), (a,), words * 4, b - a, work, a, b,
            )
            launch.charge_table(seconds)
        indices = np.arange(nh * nc)
        return ((self.host(marks)[indices // 32] >> (indices % 32)) & 1).astype(bool)

    def table_kernel(self, key, name):
        if key + (name,) not in self.raw:
            code, options = self.raw_options[key]
            self.raw[key + (name,)] = self.xp.RawKernel(code, name, options=options, backend='nvrtc')
        return self.raw[key + (name,)]

    def prepare_hg_table(self, launch, layout, bundle=None):
        """Replace repeated first-light ground sums with a cubic B-spline angular table."""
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
        stride = nodes * nodes * layout.stride * 4 * channels
        key = self.kernel_key(
            self.config(layout.W).defines, layout.W, self.tile_width(layout.W, True, launch.phase), 1, launch.phase, False,
            ray_limit=launch.ray_mode, stage1=self.stage1_flags(),
        )
        if bundle is not None:
            used = self.query_owners(launch, bundle, self.table_kernel(key, 'query_owners'),
                                     self.cell_work(bundle) * bundle.nq)
            counts = np.where(used, counts, 0)
        if not _hg_fits(layout, counts, self.ksplit_memory(), _work_seconds(self.device()[1])):
            return
        owners = np.flatnonzero(counts).astype('i4')
        name = 'hg_strato_direction_table' if layout.strato else 'hg_direction_table'
        prefilter_name = 'hg_strato_bspline_prefilter' if layout.strato else 'hg_bspline_prefilter'
        generate = self.table_kernel(key, name)
        prefilter = self.table_kernel(key, prefilter_name)
        ids = self.xp.asarray(owners)
        pointers = np.zeros(len(counts), dtype='u8')
        page_tail = (nodes, nodes, layout.stride, 2) if layout.strato else (nodes, nodes, layout.stride)
        launch.hg_pages = [
            self.xp.empty((min(owners.size - start, layout.HG_PAGE_CELLS), *page_tail), 'f4')
            for start in range(0, owners.size, layout.HG_PAGE_CELLS)
        ]
        dc = launch.dc
        work = np.r_[0, np.cumsum(counts[owners], dtype='i8')] * nodes**2 * launch.W * channels
        pwork = np.arange(owners.size + 1, dtype='i8') * (2 * nodes * nodes * launch.W * channels)
        rows = layout.THREADS // layout.stride
        for i, page in enumerate(launch.hg_pages):
            start = i * layout.HG_PAGE_CELLS
            end = start + len(page)
            pointers[owners[start:end]] = page.data.ptr + np.arange(len(page), dtype='u8') * stride
            for a, b in self.table_ranges(name, start, end, work):
                kargs = (
                    (ids[a:], dc['goff'], dc['gdir'], dc['gval'], dc['strato_chi'], launch.c['g'], page[a - start:])
                    if layout.strato
                    else (ids[a:], dc['goff'], dc['gdir'], dc['gval'], launch.c['g'], page[a - start:])
                )
                seconds = self.timed_launch(
                    name, generate, (b - a, nodes, -(-nodes // rows)), (layout.THREADS,),
                    kargs, 0, b - a, work, a, b,
                )
                if layout.strato or launch.phase == 2:
                    launch.charge_table(seconds)
            for a, b in self.table_ranges(prefilter_name, start, end, pwork):
                seconds = self.timed_launch(
                    prefilter_name, prefilter, (b - a,), (layout.THREADS,),
                    (np.int32(b - a), page[a - start:]), 0, b - a, pwork, a, b,
                )
                if layout.strato or launch.phase == 2:
                    launch.charge_table(seconds)
        # A null offset pointer selects the table in the first-light kernel.
        launch.args[launch.goff_index + 2] = self.xp.asarray(pointers)
        launch.args[launch.goff_index] = np.uint64(0)

    def fast_vprod_kernels(self, layout, boundary, query=False):
        """Compile and check the actual functions before choosing coefficient staging."""
        W = layout.W
        flags = self.config(W).defines
        stage1 = self.stage1_flags()
        phase = 2 if query else 0
        base = self.kernel_key(flags, W, self.tile_width(W, False, phase), 0, phase, boundary, stage1=stage1)
        if query:
            names = ['sos_fast_slim']
            names += ['query_owners', 'sh_direction_table'] if layout.role == 'angular' else ['vp_c0cp_chunk', 'sh_query_ray']
        else:
            names = ['sos_fast_slim', 'sos_slim_proj']
            if self.config(W).layered:
                names += ['sos_vprod_y']  # no aerosol: no point records (transport_launch._prepare_fast_transport)
            else:
                names += ['sh_project', 'sh_direction_table'] if layout.role == 'angular' else [
                    'sos_vprod_y', 'vp_c0cp_chunk', 'sos_vprod_direct'
                ]
        free = self.ksplit_memory()
        out = {'local_reserve_bytes': 0}
        for name in names:
            threads = 256 if name == 'sh_project' else layout.THREADS
            candidates = [layout]
            if name == 'sos_vprod_direct':
                # The second variant reads the coefficient plane from global memory;
                # it retains only the visitor tile in shared memory.
                candidates.append(replace(layout, stage_plane=False))
            for candidate in candidates:
                options = self.transport_options(candidate, flags, stage1, False, phase, boundary)
                key = base + (candidate.defines(), name)
                akey = (f'{name}:{W}_L{layout.L}_{candidate.role}_plane{int(candidate.stage_plane)}'
                        f'_boundary{int(boundary)}_det{int(self.deterministic)}'
                        + (f'_taps{candidate.sh_taps}' if candidate.role == 'angular' else '')
                        + ('_query' if query else '') + ''.join('_' + f for f in (*flags, *stage1)) + self.attribute_suffix())
                dynamic = candidate.direct_shared if name == 'sos_vprod_direct' else 0
                if key not in self.raw:
                    with stage('raw_compile'):
                        raw = self.xp.RawKernel(
                            kernel_source(self.L, combine=self.config(W).c3_fw15), name, options=options, backend='nvrtc'
                        )
                        raw.compile()
                    props = self.xp.cuda.runtime.getDeviceProperties(self.xp.cuda.runtime.getDevice())
                    attr = raw.attributes
                    static = attr['shared_size_bytes']
                    shared_limit = props.get('sharedMemPerBlockOptin') or props['sharedMemPerBlock']
                    active = 0
                    if (static + dynamic <= shared_limit and attr['max_threads_per_block'] >= threads
                            and attr['num_regs'] * threads <= props['regsPerBlock']):
                        if static + dynamic > props['sharedMemPerBlock']:
                            raw.max_dynamic_shared_size_bytes = dynamic
                        active = self.xp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
                            raw.kernel.ptr, threads, dynamic)
                    self.attributes[akey] = dict(
                        attr, block_size=threads, shared_bytes=dynamic, resident_blocks_per_sm=active,
                        local_reserve_bytes=attr['local_size_bytes'] * props['maxThreadsPerMultiProcessor']
                                            * props['multiProcessorCount'],
                        compiler='NVRTC', stage1=list(stage1), implicit_fma='--fmad=true' in options,
                        coordinate_precision='FP32', profile_n=self.profile_n, flags=list(flags),
                    )
                    self.raw[key] = raw
                attrs = self.attributes[akey]
                if attrs['resident_blocks_per_sm'] and attrs['local_reserve_bytes'] <= free:
                    out[name] = self.raw[key]
                    out['local_reserve_bytes'] = max(out['local_reserve_bytes'], attrs['local_reserve_bytes'])
                    if name == 'sos_vprod_direct':
                        out['shared_bytes'] = dynamic
                    if name == 'sos_fast_slim':
                        self.attributes.setdefault(str(W), attrs)
                    break
            else:
                raise _FastResourceError(f'No resident block for {name} at L{layout.L}, FW{W}')
        return out

    def sh_table_basis(self, layout):
        taps = layout.sh_taps
        if taps not in self._sh_spline_bases:
            build = sh_quad_spline_basis if taps == 3 else sh_spline_basis
            self._sh_spline_bases[taps] = tuple(self.xp.asarray(v) for v in build(layout))
        return self._sh_spline_bases[taps]

    def fast_vprod_launch(self, launch, bundle, s, boundary):
        """Project each bounded cell span, evaluating aerosol from a table or direct SH contraction."""
        xp = self.xp
        kmap = launch.fv_kernels
        c0cp_kern = kmap.get('vp_c0cp_chunk')
        ykern = kmap.get('sos_vprod_y')
        vkern = kmap.get('sos_vprod_direct')
        layout = launch.fast_layout
        skim = kmap['sos_fast_slim']
        pkern = kmap.get('sos_slim_proj')
        angular_proj = kmap.get('sh_project')
        query_ray = kmap.get('sh_query_ray')
        nh, nc = len(s.geo.h), len(s.geo.chi)
        dc = launch.dc
        src_sh = launch.args[launch.sh_index]
        end_col_arr = launch.args[9 + launch.names.index('end_col')]
        profile_table = dc.get('profile_table', np.uint64(0))
        profile_mask = np.int32(launch.c.get('density_optics', {}).get('mask', 0))
        air_surface = F(launch.c.get('density_optics', {}).get('air_surface', 1.0))
        nsh = np.int32(len(launch.c['sun_h']))
        co, pcum = bundle._fast_vprod_meta
        chunks = launch.fast_chunks
        max_npt = max((int(pcum[b] - pcum[a]) for a, b in chunks), default=1)
        max_nray = max((int(co[b] - co[a]) for a, b in chunks), default=1)
        AW = aero_w(launch.W)
        t_table = table_max = 0.0
        zero_volume = launch.zero_volume
        if zero_volume and launch.flux_only and not boundary:
            work = np.arange(launch.ncell + 1, dtype='i8') * launch.W
            name = launch.kind + '_zero_flux'
            report = dict(chunks=0, gpu_seconds=0.0, max_seconds=0.0, max_cells=0)

            def clear(grid, block, args, shared_mem):
                args[0].fill(0)

            for a, b in self.table_ranges(name, 0, launch.ncell, work):
                elapsed = self.timed_launch(name, clear, (), (), (launch.flux[a:b],), 0, b - a, work, a, b)
                report['gpu_seconds'] += elapsed
                report['max_seconds'] = max(report['max_seconds'], elapsed)
                report['max_cells'] = max(report['max_cells'], b - a)
                report['chunks'] += 1
            launch.report = report
            return
        is_strato = 'strato_ext' in launch.c and self.config(launch.W).strato
        st_c0cp = (dc['strato_density'],) if is_strato else ()
        st_vprod = (dc['strato_density'],) if is_strato else ()
        st_slim = (
            (
                dc['strato_ext'],
                dc['strato_density'],
                launch.endst,
                F(launch.profile['center']),
                F(launch.profile['sigma']),
                F(launch.profile['norm']),
            )
            if is_strato
            else ()
        )
        with vram_trace.item('fast_vprod.scratch'):
            if zero_volume:
                aero = np.uint64(0)
                c0cp = None
                src_rm = np.uint64(0)
            else:
                src_rm = (launch.src if query_ray is not None
                          else xp.empty((launch.src.shape[0], layout.stride, 4), 'f4'))
                if launch.angular:
                    nodes = layout.sh_nodes
                    cells = nh * nc
                    owners = getattr(launch, 'live_cells', None)
                    if owners is None:
                        owners = _live_sh_cells(launch.c, is_strato, nh, nc, launch.W)
                    if launch.phase == 2:
                        used = self.query_owners(launch, bundle, kmap['query_owners'], pcum - pcum[0])
                        owners = owners[used[owners]]
                    sh_pairs = (nodes + 1) // 2
                    stride = nodes * nodes * layout.stride * 4
                    pages = [xp.empty((min(len(owners) - i, layout.PAGE_CELLS), nodes, nodes, layout.stride), 'f4')
                             for i in range(0, len(owners), layout.PAGE_CELLS)]
                    pointers = np.zeros(cells, dtype='u8')
                    if len(owners):
                        basis = self.sh_table_basis(layout)
                        owners_dev = xp.asarray(owners)
                        per_cell = nodes * layout.stride * (self.K + nodes * (self.L + 1))
                        work = np.arange(len(owners) + 1, dtype='i8') * per_cell
                        for i, page in enumerate(pages):
                            start = i * layout.PAGE_CELLS
                            end = start + len(page)
                            pointers[owners[start:end]] = page.data.ptr + np.arange(len(page), dtype='u8') * stride
                            for a, b in self.table_ranges('sh_direction_table', start, end, work):
                                elapsed = self.timed_launch(
                                    'sh_direction_table', kmap['sh_direction_table'], (b - a, sh_pairs), (layout.THREADS,),
                                    (owners_dev[a:], src_sh, *basis, page[a - start:]), 0, b - a, work, a, b,
                                )
                                if launch.phase == 2:
                                    launch.charge_table(elapsed)
                                else:
                                    t_table += elapsed
                                    table_max = max(table_max, elapsed)
                    aero = xp.asarray(pointers)
                    c0cp = None
                elif c0cp_kern is None:
                    # Without point records (homogeneous shells) the consumer reads none; a null pointer would
                    # mean a zero source and skip the volume integral, so it gets one zero record.
                    aero = xp.zeros(4 * AW, 'f4')
                    c0cp = None
                else:
                    aero = xp.empty(max(max_npt, 1) * 4 * AW, 'f4')
                    c0cp = xp.empty(max(max_npt, 1) * 2, 'i4')
            yb = (xp.empty((max(max_nray, 1), self.K), 'f4') if ykern is not None else np.uint64(0))
            ray_rads = None if launch.phase == 2 else xp.empty(max(max_nray, 1) * 4 * launch.W, 'f4')
        report = dict(chunks=0, gpu_seconds=t_table, max_seconds=table_max, max_cells=0)
        kind = launch.kind
        tiles = 1 if launch.flux_only else -(-(5 + self.K) // layout.PROJ_MOMENTS)
        work = launch.fast_work
        warps = layout.THREADS // 32

        def run_chunk(c0, c1):
            if c0 == 0 and not zero_volume and query_ray is None:
                # Each consumer reads four adjacent tensor components for its wavelength.
                src_rm[:, :launch.W, :] = launch.src[:, :4, :].transpose(0, 2, 1)
            base = int(pcum[c0])
            npt = int(pcum[c1]) - base
            r0, r1 = int(co[c0]), int(co[c1])
            nray = r1 - r0
            c0cp_view = None if c0cp is None else c0cp[: max(2 * npt, 2)]
            if c0cp_view is not None and nray and npt:
                nb_c = -(-nray // warps)
                c0cp_kern(
                    (nb_c,),
                    (layout.THREADS,),
                    (
                        np.int32(c1 - c0),
                        np.int32(nh),
                        np.int32(nc),
                        np.int32(bundle.nq),
                        np.int64(r0),
                        np.int32(nray),
                        np.int64(base),
                        bundle.arrays['cell_off'][c0:],
                        bundle.arrays['starts'][c0:],
                        bundle.arrays['dirs'],
                        bundle.arrays['edge_off'],
                        bundle.arrays['edges'],
                        bundle.arrays['lower'],
                        bundle.arrays['ray_geometry'],
                        dc['u'],
                        dc['h'],
                        dc['chi'],
                        dc['hr'],
                        dc['ha'],
                        c0cp_view,
                        *st_c0cp,
                    ),
                )
            plan = None
            if query_ray is not None and npt:
                query_ray((nray, 4), (layout.THREADS,),
                          (np.int64(r0), np.int64(base), np.int32(bundle.nq), np.int32(nc),
                           bundle.arrays['edge_off'], bundle.arrays['dirs'], dc['aa'], dc['bb'], dc['dd'],
                           c0cp_view, src_sh, aero))
            elif vkern is not None:
                # The enclosing timed launch includes the plan kernels and the CuPy scan/sort.
                kb = dict(chunks=[(c0, c1)], pcum=pcum, co=co)
                plan = self.vprod_build_plan(kb, 0, bundle, c0cp_view, nh, nc,
                                             count_blocks=vram_budget.PLAN_COUNT_BLOCKS, measure_blocks=False)
            if nray and ykern is not None:
                nb_y = -(-nray // warps)
                ykern(
                    (nb_y,),
                    (layout.THREADS,),
                    (
                        np.int32(nray),
                        bundle.arrays['dirs'].reshape(-1)[3 * r0 :],
                        dc['aa'],
                        dc['bb'],
                        dc['dd'],
                        yb,
                    ),
                )
            nblk = 0 if plan is None else plan['nblk']
            if nblk:
                vargs = (
                    plan['blk'],
                    plan['vis_rbeg'],
                    plan['vis_ray'],
                    plan['slot'],
                    c0cp_view,
                    yb,
                    src_sh,
                    dc['hr'],
                    dc['ha'],
                    np.int32(nh),
                    np.int32(nc),
                    aero,
                    *st_vprod,
                )
                vkern((nblk,), (layout.THREADS,), vargs, shared_mem=kmap['shared_bytes'])
            del plan
            if nray:
                nb_s = -(-nray // warps)
                sargs = (
                    np.int32(c1 - c0),
                    np.int32(nh),
                    np.int32(nc),
                    np.int32(bundle.nq),
                    np.int64(r0),
                    np.int32(0),
                    np.int32(nray),
                    np.int64(base),
                    bundle.arrays['cell_off'][c0:],
                    bundle.arrays['starts'][c0:],
                    bundle.arrays['targets'][c0:],
                    bundle.arrays['dirs'],
                    bundle.arrays['edge_off'],
                    bundle.arrays['edges'],
                    bundle.arrays['lower'],
                    bundle.arrays['ray_geometry'],
                    bundle.arrays['end_j'],
                    bundle.arrays['end_f'],
                    end_col_arr,
                    bundle.arrays['hits'],
                    dc['u'],
                    dc['wu'],
                    dc['h'],
                    dc['chi'],
                    dc['hr'],
                    dc['ha'],
                    dc['ext'],
                    dc['sun_h'],
                    nsh,
                    launch.c['height'],
                    launch.c['mix'],
                    src_rm,
                    launch.bd,
                    aero,
                    profile_table,
                    profile_mask,
                    air_surface,
                    launch.query[r0:r1] if launch.phase == 2 else ray_rads,
                    *st_slim,
                )
                skim((nb_s,), (layout.THREADS,), sargs)
            if launch.phase == 2:
                return
            if launch.angular and not launch.flux_only:
                flpargs = (
                    np.int32(c1 - c0),
                    np.int64(r0),
                    bundle.arrays['cell_off'][c0:],
                    bundle.arrays['targets'][c0:],
                    bundle.arrays['dirs'],
                    bundle.arrays['weights'],
                    dc['aa'],
                    dc['bb'],
                    dc['dd'],
                    ray_rads,
                    F(launch.c['albedo']),
                    launch.moments[c0:c1],
                    launch.flux[c0:c1],
                )
                groups = (self.K + 127) // 128 + 1
                angular_proj(((c1 - c0) * groups,), (256,), flpargs)
            else:
                pargs = (
                    np.int32(c1 - c0),
                    np.int32(-1 if launch.flux_only else 4),
                    np.int64(r0),
                    bundle.arrays['cell_off'][c0:],
                    bundle.arrays['targets'][c0:],
                    bundle.arrays['dirs'],
                    bundle.arrays['weights'],
                    bundle.arrays['edge_off'],
                    yb,
                    ray_rads,
                    F(launch.c['albedo']),
                    launch.moments if launch.flux_only else launch.moments[c0:c1],
                    launch.flux[c0:c1],
                )
                pkern((c1 - c0, tiles), (layout.THREADS,), pargs)

        # Time the whole dependency chain as one launch group. This charges the
        # scan/sort library kernels too, and splits their input *before* planning.
        group = kind + ('_angular' if launch.angular else '_direct')
        initial = self.device()[1]['launch_cells_initial']

        def execute(grid, block, args, shared_mem):
            run_chunk(*args)

        for start, limit in chunks:
            a = start
            while a < limit:
                b = self.budget_end(group, a, limit, launch.step, work, initial)
                seconds = self.timed_launch(group, execute, (), (), (a, b), 0, b - a, work, a, b)
                report['gpu_seconds'] += seconds
                report['max_seconds'] = max(report['max_seconds'], seconds)
                report['max_cells'] = max(report['max_cells'], b - a)
                report['chunks'] += 1
                a = b
        launch.report = report
