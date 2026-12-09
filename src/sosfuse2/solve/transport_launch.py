"""The steps of one transport launch, in the order source_solver.Kernel.launch calls them.

Kernel.launch creates a _TransportLaunch, which owns the arguments and scratch arrays of one launch, and passes it
through these functions: constants and split records (_prepare_transport_constants), output arrays
(_allocate_transport_outputs), the kernel argument list in the order of the kernel.cu signature
(_assemble_transport_arguments), the choice between the fast path and the per-cell order (_prepare_launch_order,
_prepare_fast_transport), the kernels of the pass (_select_transport_kernels), the chunk loops over cells or ray
ranges (_dispatch_transport and the _launch_* functions) and the section clock record (_record_transport_clocks).
Each function takes the Kernel as its first argument. Kernel.launch looks the functions up in
solve/source_solver.py, so a test that replaces one there still reaches the call; _prepare_fast_transport and
_select_transport_kernels read _transport_limits from this module.
Run after editing: python -m pytest -q src/sosfuse2/tests/test_fast_transport.py src/sosfuse2/tests/test_section_clocks_adversarial.py
"""

from dataclasses import replace
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np

from ..atmosphere.components import NCOMP, STRATO_COLUMN_SLOT
from ..backends import vram_budget, vram_trace
from ..backends.arithmetic import F
from ..backends.device_profile import first_light_split_error
from ..backends.sh_layout import FastTransport, combined_aux, combined_aux_waves
from ..backends.sh_layout import live_sh_cells as _live_sh_cells
from ..foundation.timers import stage
from .fast_transport import _FastResourceError, _transport_resource_error
from .launch_budget import (
    LAYER_FIRST_BLOCK_RATE, LAYER_FIRST_RATE, LAYER_WARM_BLOCK_RATE, LAYER_WARM_RATE, TABLE_WORK_RATE, _bounded_end,
    _budget_seconds, _first_ray_spans, _work_seconds, layer_block_cap,
)
from .sh_sidecar import sh_aux_pair, sh_aux_waves

SECTION_CLOCK_NAMES = ('point', 'ground', 'sh_basis', 'transport', 'attenuation', 'projection', 'barrier', 'total')


def section_clock_summary(counters):
    """Lossless sums of disjoint lane-0 observer intervals, never wall seconds."""
    counters = np.asarray(counters)
    if (
        counters.dtype != np.dtype('uint64')
        or counters.ndim != 4
        or counters.shape[-1] != len(SECTION_CLOCK_NAMES)
        or any(n <= 0 for n in counters.shape[:-1])
    ):
        raise ValueError('E_SECTION_CLOCK_BUFFER: uint64 [cell,tile,warp,8] required')
    rows = counters.reshape(-1, len(SECTION_CLOCK_NAMES))
    if any(sum(map(int, row[:-1])) > int(row[-1]) for row in rows):
        raise ValueError('E_SECTION_CLOCK_OVERLAP: section intervals exceed observer total')
    sums = {name: sum(map(int, rows[:, i])) for i, name in enumerate(SECTION_CLOCK_NAMES)}
    total = sums['total']
    residual = total - sum(sums[name] for name in SECTION_CLOCK_NAMES[:-1])
    return dict(
        shape=list(counters.shape),
        observer_cycles=sums,
        residual_observer_cycles=residual,
        fractions={name: sums[name] / total if total else None for name in SECTION_CLOCK_NAMES[:-1]},
        units='uint64 clock64 cycles per warp lane-0 observer',
        accounting='disjoint sections; ground includes internal warp sync; '
        'barrier is observed synchronization interval, not pure waiting; '
        'concurrent observer sums are not wall time',
    )


class _TransportLaunch:
    """Owns arguments and scratch arrays until Kernel.launch returns.

    FIELDS names its data fields, grouped by the part of a launch that first assigns them; later steps may assign
    a field again. A field does not exist before its step ran, and some are assigned on certain paths only, so a
    few readers ask with hasattr or getattr. tests/test_launch_helpers.py compares FIELDS with the fields that the
    solve package assigns.
    """

    FIELDS = (
        # table time kept across the retries of one query
        'table_seconds', 'table_max_seconds',
        # the request, the section clock directory and the timing events
        'table_query', 'section_dir', 'begin', 'end',
        # constants and split records
        'xp', 'c', 'dc', 'W', 'ncell', 'nr', 'ks', 'kb', 'e', 'se',
        # output arrays
        'src', 'moments', 'flux', 'query', 'bd',
        # the kernel argument list and positions in it
        'names', 'args', 'goff_index', 'ground_sh_l', 'sinv_index', 'sh_index', 'endst', 'profile',
        'moment_error_index',
        # the fast path
        'fast_resident_bytes', 'live_cells', 'fast_layout', 'fast_chunks', 'fast_work', 'angular', 'zero_volume',
        # the launch order
        'mode', 'step', 'lpt_index', 'split_count', 'flux_only', 'fast_vprod', 'section_buffer', 'lpt_order',
        # the kernels of the pass
        'warm_work', 'warm_rate', 'layer_work', 'phase', 'fast_first', 'ray_sync', 'ray_mode', 'ray_spans', 'co_h',
        'ray_rads', 'rs',
        'variant', 'kind', 'fv_kernels', 'raws', 'raw', 'hg_pages',
        # the chunk loops over cells or ray ranges
        'cum', 'report', 'pcum', 'fixed_args', 'ctx', 'part', 'nsplit', 'grid_y', 'block', 'shared',
        # the section clock record
        'counters',
    )  # fmt: skip

    def __init__(self):
        # Retain completed table work if a resource fallback retries the same query.
        self.table_seconds = 0.0
        self.table_max_seconds = 0.0

    def charge_table(self, seconds):
        self.table_seconds += seconds
        self.table_max_seconds = max(self.table_max_seconds, seconds)


def _section_clock_directory(kernel):
    section_dir = None
    if kernel.config().instrumented:
        text = os.environ.get('SOSFUSE2_SECTION_CLOCKS_DIR', '').strip()
        if not text:
            raise ValueError('E_SECTION_CLOCK_OUTPUT: set SOSFUSE2_SECTION_CLOCKS_DIR')
        section_dir = Path(text).resolve()
        section_dir.mkdir(parents=True, exist_ok=True)
    return section_dir


def _prepare_transport_constants(kernel, launch, bundle, s, field, first, phase, boundary, _ksplit):
    launch.xp = kernel.xp
    launch.c = kernel.setup(s, bundle.nq)
    launch.dc = kernel.constants_device(s, bundle.nq)
    launch.W = s.W
    launch.ncell = bundle.cells
    launch.nr = bundle.rays
    launch.ks = kernel.ksplit and not first and phase in (0, 1)
    if launch.ks:
        if launch.W != 15 or 'strato_ext' not in launch.c:
            raise ValueError(
                'E_KSPLIT_STATE: SOSFUSE2_KSPLIT=1 needs 15 wavelengths and an enabled stratosphere '
                '(five separable columns plus the strato profile, kernel.cu SINV)'
            )
        launch.kb = bundle.ksplit if _ksplit else kernel.ksplit_columns(bundle, s, field, phase, boundary)
        if _ksplit == 'record':
            # Each recorded wavelength integrates one unit-basis extinction column.
            launch.e = launch.xp.zeros(launch.dc['ext'].size, launch.dc['ext'].dtype)
            for k in range(NCOMP):
                launch.e[k * launch.W + k] = 1
            launch.se = launch.xp.zeros(launch.dc['strato_ext'].size, launch.dc['strato_ext'].dtype)
            launch.se[STRATO_COLUMN_SLOT] = 1
            launch.dc = dict(
                launch.dc,
                ext=launch.e.reshape(launch.dc['ext'].shape),
                strato_ext=launch.se.reshape(launch.dc['strato_ext'].shape),
            )
        else:
            launch.kb['hdr32'][0:1].fill(2)


def _allocate_transport_outputs(kernel, launch, s, field, first, phase, boundary):
    with vram_trace.item('source.contiguous'):
        launch.src = launch.xp.ascontiguousarray(field, dtype='f4')
    with vram_trace.item('moments.first' if first else 'moments.transport'):
        launch.moments = (
            launch.xp.empty((launch.ncell, 4 + kernel.K, launch.W), 'f4') if phase == 0 else launch.xp.empty(1, 'f4')
        )
    with vram_trace.item('transport.flux'):
        launch.flux = launch.xp.empty((launch.ncell, launch.W), 'f4')
    with vram_trace.item('query.radiance'):
        launch.query = (
            launch.xp.empty((launch.nr, launch.W, 4), 'f4')
            if phase == 2
            else (launch.kb['buf'] if launch.ks else launch.xp.empty(1, 'f4'))
        )
    launch.bd = (
        launch.xp.ascontiguousarray(boundary, dtype='f4')
        if boundary is not None
        else launch.xp.zeros((len(s.geo.chi), launch.W), 'f4')
    )


def _assemble_transport_arguments(kernel, launch, bundle, s, first, phase, boundary):
    if kernel.config(launch.W).layered:
        kernel.layer_rays(bundle)
    elif bundle.arrays['ray_geometry'].shape[1] != 3:
        raise RuntimeError('E_LAYERS_BUNDLE: these ray constants were widened for homogeneous shells; build a new bundle')
    launch.names = (
        'cell_off',
        'starts',
        'targets',
        'dirs',
        'weights',
        'edge_off',
        'edges',
        'lower',
        'end_j',
        'end_f',
        'end_col',
        'hits',
    )
    launch.args = [
        np.int32(v)
        for v in (
            launch.ncell,
            len(s.geo.h),
            len(s.geo.chi),
            bundle.nq,
            len(launch.c['sun_h']),
            launch.c['sun_col'].shape[1],
            int(first),
            phase,
            int(boundary is not None),
        )
    ]
    launch.args += [bundle.arrays[name] for name in launch.names]
    if 'density_optics' in launch.c:
        launch.args[9 + launch.names.index('end_col')] = kernel.density_end_columns(bundle, launch.c)
    launch.args += [
        launch.dc[name]
        for name in (
            'u',
            'wu',
            'aa',
            'bb',
            'dd',
            'h',
            'chi',
            'hr',
            'ha',
            'ext',
            'asca',
            'sun_h',
            'sun_col',
            'gm',
            'goff',
            'gdir',
            'gval',
        )
    ]
    launch.goff_index = len(launch.args) - 3
    launch.ground_sh_l = kernel.ground_sh_l if first and phase in (0, 2) and 'ground_sh' in launch.dc else 0
    if launch.ground_sh_l:
        # Only the SH specialization interprets gval as its synthesized
        # convolution table. Without it the launch uses the
        # original binary, argument arrays, and shared-memory size.
        launch.args[-1] = launch.dc['ground_sh']
    launch.args += [
        launch.c['height'],
        launch.c['g'],
        launch.c['mix'],
        F(launch.c['albedo']),
        launch.src,
        launch.bd,
        launch.moments,
        launch.flux,
        launch.query,
    ]
    launch.sinv_index = len(launch.args) if launch.ks else None
    if launch.ks:
        launch.args += kernel.ksplit_pointer_args(launch.kb)
    launch.sh_index = len(launch.args)  # the SH sidecar appended below (VPROD reads the same combined plane)
    if first:
        launch.args.append(launch.xp.empty(1, 'f4'))
    else:
        with stage('sh_aux_build', device=True), vram_trace.item('sh.sidecar'):
            cfg = kernel.config(launch.W)
            layout = FastTransport.select(kernel.L, cfg, first, phase, split=launch.ks)
            if 'strato_ext' in launch.c and cfg.strato:
                if launch.src.shape != (len(s.geo.h) * len(s.geo.chi), 10 + 2 * kernel.K, launch.W):
                    raise ValueError(f'E_STRATO_SH_SOURCE: expected [nh*nc,{10 + 2 * kernel.K},W]')
                if cfg.c3_fw15:
                    if layout.role == 'warm':
                        launch.args.append(combined_aux_waves(launch.src, launch.c, layout, launch.xp, skip_thin=True))
                    else:
                        launch.args.append(combined_aux(launch.src, launch.c, kernel.L, launch.xp, skip_thin=True))
                else:
                    from .strato_sh_aux import strato_sh_aux

                    launch.args.append(strato_sh_aux(launch.src, launch.xp, pair=True, L=kernel.L))
            else:
                if layout.role == 'warm':
                    launch.args.append(sh_aux_waves(launch.src, layout, launch.xp))
                else:
                    launch.args.append(sh_aux_pair(launch.src, launch.xp, kernel.L))
    if 'strato_ext' in launch.c:
        # No optical sidecar is persisted in legacy/common endpoint files.
        launch.endst = kernel.strato_end_columns(bundle, launch.c)
        launch.profile = launch.c['strato_profile']
        launch.args += [
            launch.dc[name] for name in ('strato_ext', 'strato_sca', 'strato_chi', 'strato_density', 'strato_sun_col')
        ]
        launch.args += [
            launch.endst,
            F(launch.profile['center']),
            F(launch.profile['sigma']),
            F(launch.profile['norm']),
        ]
    kernel.check_upload(launch.c, launch.dc, 'launch')  # N and upload identity (E_PROFILE_N_MISMATCH / E_PROFILE_STALE)
    launch.moment_error_index = len(launch.args) + 3
    launch.args += [
        launch.dc.get('profile_table', np.uint64(0)),
        np.int32(launch.c.get('density_optics', {}).get('mask', 0)),
        F(launch.c.get('density_optics', {}).get('air_surface', 1.0)),
        launch.xp.empty(1, 'f4'),  # allocated below only when the kernel uses global moment_error
        bundle.arrays['ray_geometry'],
    ]


def _use_fast_vprod(kernel, first, phase, W, ks):
    if phase == 2:
        cfg = kernel.config(W)
        return (kernel.backend == 'cupy' and not first and not ks and W == 15
                and cfg.role == 'transport' and not cfg.split_warm)
    layout = FastTransport.select(kernel.L, kernel.config(W), first, phase, split=ks)
    return kernel.backend == 'cupy' and phase in (0, 1) and layout.role == 'warm'


def _transport_geometry(kernel, bundle):
    if kernel.config().layered:
        kernel.layer_work_key(bundle)
    meta = getattr(bundle, '_fast_vprod_meta', None)
    if meta is None:
        co = np.asarray(kernel.host(bundle.arrays['cell_off']), 'i8')
        edges = np.asarray(kernel.host(bundle.arrays['edge_off'][co]), 'i8')
        pieces = edges - co
        if kernel.config().layered:
            pieces = pieces + kernel.layer_pieces(bundle)[0][co - co[0]]
        meta = bundle._fast_vprod_meta = co, pieces * int(bundle.nq)
    return meta


def _transport_limits(kernel, launch, bundle, angular, resident):
    profile = kernel.device()[1]
    return vram_budget.transport_chunks(
        *_transport_geometry(kernel, bundle), len(launch.c['h']) * len(launch.c['chi']), kernel.K, launch.W,
        not angular, launch.flux_only, launch.step if launch.mode == 'fixed' else None,
        _work_seconds(profile), kernel.ksplit_memory(), resident, budget=_budget_seconds(profile),
        records=not kernel.config(launch.W).layered,
    )


def _prepare_fast_transport(kernel, launch, bundle, phase, allow_table):
    nh, nc = len(launch.c['h']), len(launch.c['chi'])
    cells = nh * nc
    cfg = kernel.config(launch.W)
    layout = FastTransport.select(kernel.L, cfg, False, phase)
    nodes = layout.sh_nodes
    # Observer rays may be submitted alone or packed together. For sparse
    # queries choose the arithmetic by the work on each ray: a shorter panel
    # than one sample batch does not amortize staging its SH coefficients.
    if phase == 2 and (not allow_table or kernel.deterministic or not launch.nr or bundle.nq < layout.BATCH):
        return False
    _, pcum = _transport_geometry(kernel, bundle)
    profile = kernel.device()[1]
    owners = _live_sh_cells(launch.c, cfg.strato, nh, nc, launch.W)
    n_owners = len(owners)
    src_rm_bytes = launch.src.shape[0] * 4 * layout.stride * 4
    table_bytes = (
        4 * nodes * (n_owners * nodes * layout.stride + kernel.K + kernel.L + 1)
        + 8 * cells + 4 * n_owners
    )
    # Radiance tables interpolate directions. Observer monitors contract them directly.
    # The same direction can therefore differ between the two uses.
    modes = (launch.table_query,) if phase == 2 else (True, False)
    if cfg.layered:
        # Homogeneous shells divide the stored segments on the device, so the points of a ray have no number a
        # record could carry. The state has no aerosol (configuration.layer_scope), whose SH source rows are zero:
        # the warm passes run the direct kernels without point records (kernel.cu sos_fast_slim under LAYERED_AIR,
        # fast_transport.fast_vprod_launch). The samples in pcum include the shell pieces (_transport_geometry).
        if np.any(launch.c['asca']):
            raise ValueError('E_LAYERS_COMPONENTS: homogeneous shells need pure Rayleigh air (aerosol scattering found)')
        modes = (False,)
    for angular in modes:
        zero = False
        resident = 0
        if angular:
            if not allow_table or kernel.deterministic or (phase != 2 and launch.nr < cells):
                continue
            # Test the smallest workspace before launching even the zero-source reduction.
            limits = _transport_limits(kernel, launch, bundle, True, 0)
            if limits is None:
                continue
            zero = phase != 2 and kernel.source_is_zero(launch.src)
            if not zero:
                # Segments along one ray repeat its direction. With fewer rays per
                # origin cell than bins on one angular axis, contract the sampled
                # directions exactly instead of interpolating the whole sphere.
                if phase != 2 and launch.nr < (len(pcum) - 1) * layout.bins:
                    continue
                # A table covers every live cell, including cells the bundle never visits.
                dots = nodes * (kernel.K + nodes * (layout.L + 1))
                if ((phase != 2 and n_owners * dots > 4 * int(pcum[-1] - pcum[0]) * kernel.K)
                        or dots * layout.stride > TABLE_WORK_RATE * _work_seconds(profile)):
                    continue
                resident = table_bytes
        if not zero:
            # The sparse query kernel reads the tensor rows in the original source.
            if phase != 2 or angular:
                resident += src_rm_bytes
            limits = _transport_limits(kernel, launch, bundle, angular, resident)
        if limits is not None:
            launch.fast_resident_bytes = resident
            launch.live_cells = owners
            launch.fast_layout = replace(layout, role='angular' if angular else 'direct')
            launch.fast_chunks, launch.fast_work = limits
            launch.angular, launch.zero_volume = angular, zero
            return True
    return False


def _prepare_launch_order(kernel, launch, bundle, first, phase, allow_fast=True, allow_table=True):
    launch.mode, launch.step = kernel.launch_mode(launch.ncell)
    launch.lpt_index = None
    launch.split_count = None
    launch.flux_only = phase == 1
    launch.fast_vprod = False
    if allow_fast and _use_fast_vprod(kernel, first, phase, launch.W, launch.ks):
        try:
            launch.fast_vprod = _prepare_fast_transport(kernel, launch, bundle, phase, allow_table)
        except Exception as exc:
            if not _transport_resource_error(exc):
                raise
            warnings.warn(f'Transport preflight allocation failed: {exc}', RuntimeWarning)
    if launch.fast_vprod:
        launch.section_buffer = None
        return
    if not first and not (kernel.config().split_warm and phase == 0):
        # R4 LPT_ORDER: per-launch cell order by descending segment count (block work proxy).
        cfg = kernel.config(launch.W)
        S = 2 if (cfg.c3_fw15 or (launch.W == 15 and not cfg.instrumented)) else 1

        xp = launch.xp

        def lpt_order(c0, c1):
            co = bundle.arrays['cell_off'][c0 : c1 + 1]
            eo = bundle.arrays['edge_off']
            work = xp.diff(eo[co]) - xp.diff(co)
            if S > 1:  # units = cell*S+part, parts of a cell adjacent, cells by descending work
                o = xp.argsort(-work).astype('i4')
                return xp.ascontiguousarray((o[:, None] * S + xp.arange(S, dtype='i4')[None, :]).reshape(-1))
            return xp.ascontiguousarray(xp.argsort(-work).astype('i4'))

        launch.lpt_order = lpt_order
        launch.lpt_index = len(launch.args)
        launch.args.append(lpt_order(0, launch.ncell))
        if S > 1:
            with vram_trace.item('moments.split'):
                launch.args.append(
                    launch.xp.empty(
                        max(1, 2 * (S - 1) * launch.ncell * (4 + kernel.K) * launch.W) if phase == 0 else 1, 'f4'
                    )
                )
            launch.args.append(launch.xp.empty(2 * S * launch.ncell * launch.W, 'f4'))
            launch.split_count = launch.xp.zeros(launch.ncell, 'i4')
            launch.args.append(launch.split_count)
    launch.section_buffer = None
    if launch.section_dir is not None:
        launch.section_buffer = launch.xp.zeros(
            (
                launch.ncell,
                launch.W // kernel.tile_width(launch.W, first, phase),
                kernel.bs(first) // 32,
                len(SECTION_CLOCK_NAMES),
            ),
            dtype='uint64',
        )
        launch.args.append(launch.section_buffer)


def _select_transport_kernels(kernel, launch, bundle, first, phase, boundary, _ksplit):
    if launch.ks and launch.mode == 'single':
        launch.mode, launch.step = 'fixed', launch.ncell  # KSPLIT always goes through the chunk loop
    launch.warm_work = None
    launch.phase = phase
    launch.fast_first = False
    launch.ray_sync = None
    launch.ray_mode = False
    launch.ray_spans = None
    launch.layer_work = None
    if kernel.config(launch.W).layered and first:
        # The device divides every stored segment at the shell boundaries, so the stored edges understate the work.
        # First order gets a static cap per ray range or cell before anything was measured, and never one launch
        # for the whole grid.
        launch.layer_work = kernel.layer_first_work(bundle)
        if launch.mode == 'single' and phase == 0:
            launch.mode, launch.step = 'fixed', launch.ncell
    if phase == 0 and ((kernel.config().split_first and first) or (kernel.config().split_warm and not first)):
        # FL_RAYSPLIT private scratch: per-ray rad rows and [ray queue, per-cell done] counters (zeroed).
        # Cell-subset launches (split profile): the kernel reads rays cell_off[0]..cell_off[cells] and indexes ray_rads
        # and the counters chunk-locally, so the counters are re-zeroed before every chunk.
        # WARM_RAYSPLIT is not ported to cell-subset launches.
        if launch.mode != 'single' and (not first):
            raise ValueError('E_FL_RAYSPLIT_LAUNCH_CELLS: WARM_RAYSPLIT needs one launch per cell grid')
        # Split launches and, with SOSFUSE2_FL_PROJECT=1, single launches project first light after processing the
        # ray ranges.
        launch.ray_mode = launch.mode != 'single' or os.environ.get('SOSFUSE2_FL_PROJECT', '').strip() == '1'
        ray_alloc = launch.nr
        sync_cells = launch.ncell
        if launch.ray_mode and first and bundle is not None and launch.nr > 0:
            full_rads_bytes = launch.nr * 4 * launch.W * 4
            if kernel.backend == 'cupy':
                free_now = kernel.ksplit_memory()
                table_reserve = (2500 << 20) if 'strato_ext' in launch.c else (1200 << 20)
                rads_budget = max(512 << 20, free_now - table_reserve - (1 << 30))
                if full_rads_bytes > rads_budget:
                    co_h = np.asarray(kernel.host(bundle.arrays['cell_off']), 'i8')
                    n_spans = -(-full_rads_bytes // rads_budget)
                    cap = max(1, -(-launch.nr // n_spans))
                    spans = _first_ray_spans(co_h, cap=cap)
                    if len(spans) > 1:
                        launch.ray_spans = spans
                        launch.co_h = co_h
                        ray_alloc = max(int(co_h[b] - co_h[a]) for a, b in spans)
                        sync_cells = max(b - a for a, b in spans)
        launch.ray_sync = launch.xp.zeros(
            sync_cells + 2, 'i4'
        )  # [queue head, cell counters, ray-range end (LAUNCH_RAY_LIMIT)]
        with vram_trace.item('transport.ray_radiance'):
            launch.ray_rads = launch.xp.empty((max(ray_alloc, 1), 4 * launch.W), 'f4')
        launch.args += [launch.ray_rads, launch.ray_sync]
    if launch.layer_work is not None:
        work = launch.layer_work[0] if launch.ray_mode else launch.layer_work[1]
        layer_block_cap(work, LAYER_FIRST_BLOCK_RATE, kernel.device()[1], 'first order', query=phase == 2)
    if phase == 0 and not launch.fast_vprod and not launch.ray_mode and hasattr(launch, 'moment_error_index'):
        launch.args[launch.moment_error_index] = launch.xp.empty_like(launch.moments)
    launch.rs = bool(kernel.device()[1].get('requires_split'))
    if first and phase == 0 and (not launch.ray_mode):
        err = first_light_split_error(kernel.flags, 'strato_ext' in launch.c, kernel.device()[0], kernel.device()[1])
        if err:
            raise RuntimeError(err)
    launch.variant = _ksplit or ('prod' if launch.ks else None)
    launch.kind = f'first{int(first)}_phase{int(phase)}_W{launch.W}' + (
        '_record' if _ksplit else '_split' if launch.ks else ''
    )
    if launch.fast_vprod:
        if launch.angular:
            taps = 3 if launch.kind == 'first0_phase0_W15' else 4
            launch.fast_layout = replace(launch.fast_layout, sh_taps=taps)
        launch.fv_kernels = kernel.fast_vprod_kernels(launch.fast_layout, boundary is not None, phase == 2)
        # Loading a module can change free memory. Recheck the selected layout
        # with the compiled per-thread local footprint before any fast allocation.
        limits = _transport_limits(kernel, launch, bundle, launch.angular,
                                   launch.fast_resident_bytes + launch.fv_kernels['local_reserve_bytes'])
        if limits is None:
            raise _FastResourceError('Compiled transport workspace exceeds available memory')
        launch.fast_chunks, launch.fast_work = limits
        launch.raws = []
        launch.raw = None
        return
    launch.raws = (
        [
            ('_prod', kernel.raw_kernel(launch.W, first, phase, boundary is not None, variant='prod')),
            ('_slim', kernel.raw_kernel(launch.W, first, phase, boundary is not None, variant='slim')),
        ]
        if launch.ks and not _ksplit
        else [
            (
                '',
                kernel.raw_kernel(
                    launch.W,
                    first,
                    phase,
                    boundary is not None,
                    ray_limit=launch.ray_mode,
                    variant=_ksplit,
                    ground_sh_l=launch.ground_sh_l,
                ),
            )
        ]
    )
    launch.raw = launch.raws[0][1]
    cfg = kernel.config(launch.W)
    layout = FastTransport.select(
        kernel.L, cfg, first, phase, boundary is not None, launch.ray_mode, ground_sh_l=launch.ground_sh_l
    )
    launch.fast_first = layout.role == 'first'
    launch.warm_rate = vram_budget.FAST_WORK_RATE
    if layout.role == 'warm' and kernel.backend == 'cupy' and not launch.ks:
        co, pc = _transport_geometry(kernel, bundle)
        launch.warm_work = (pc - pc[0]).astype('f8') * (4 * kernel.K) + (co - co[0]) * float(kernel.K)
        if cfg.layered:
            # Samples, shell pieces included (_transport_geometry), against the rates measured for shells.
            launch.warm_work = (pc - pc[0]).astype('f8') + (co - co[0])
            launch.warm_rate = LAYER_WARM_RATE
            layer_block_cap(launch.warm_work, LAYER_WARM_BLOCK_RATE, kernel.device()[1], 'a warm pass',
                            query=phase == 2)
        if launch.mode == 'single':
            launch.mode, launch.step = 'fixed', launch.ncell
    if (layout.hg and not kernel.deterministic and abs(launch.c['g']) <= 0.8
            and (phase != 2 or (launch.table_query and bundle.nq >= layout.BATCH))):
        try:
            if phase == 2:
                kernel.prepare_hg_table(launch, layout, bundle)
            else:
                kernel.prepare_hg_table(launch, layout)
        except Exception as exc:
            if not _transport_resource_error(exc):
                raise
            launch.hg_pages = None
            warnings.warn(f'HG table fallback ({type(exc).__name__}): {exc}', RuntimeWarning)


def _layer_ray_end(work, offsets, start, end, profile):
    """Cap the work in each cell intersected by a ray launch."""
    first = np.searchsorted(offsets, start, side='right') - 1
    last = np.searchsorted(offsets, end - 1, side='right') - 1
    starts = np.maximum(offsets[first:last + 1], start)
    ends = np.minimum(offsets[first + 1:last + 2], end)
    excess = np.flatnonzero(work[ends] - work[starts] > LAYER_FIRST_BLOCK_RATE * _budget_seconds(profile))
    if excess.size:
        cell = int(excess[0])
        return _bounded_end(work, int(starts[cell]), int(ends[cell]), 1, LAYER_FIRST_BLOCK_RATE, profile)
    return end


def _launch_ray_ranges(kernel, launch, bundle, *, cell_span=None):
    if cell_span is None:
        launch.cum = kernel.ray_work(bundle)
        nrays = len(launch.cum) - 1
        launch.kind += '_rays'
        span_ncell = launch.ncell
        span_args = tuple(launch.args)
        ray_base = 0
        cum = launch.cum
        launch.report = dict(
            chunks=0,
            gpu_seconds=launch.table_seconds,
            max_seconds=launch.table_max_seconds,
            max_cells=launch.ncell,
            max_rays=0,
        )
    else:
        s0, s1 = cell_span
        span_ncell = s1 - s0
        r0 = int(launch.co_h[s0] - launch.co_h[0])
        r1 = int(launch.co_h[s1] - launch.co_h[0])
        nrays = r1 - r0
        ray_base = r0
        cum = launch.cum[r0 : r1 + 1] - launch.cum[r0]
        part = list(launch.args)
        part[0] = np.int32(span_ncell)
        for name in ('cell_off', 'starts', 'targets'):
            idx = 9 + launch.names.index(name)
            part[idx] = launch.args[idx][s0:]
        mi = next(i for i, a in enumerate(launch.args) if a is launch.moments)
        fi = next(i for i, a in enumerate(launch.args) if a is launch.flux)
        part[mi] = launch.moments[s0:s1]
        part[fi] = launch.flux[s0:s1]
        span_args = tuple(part)
    # Adaptive launches start with half the estimated rays in the initial cells.
    initial = max(
        1,
        (launch.step if launch.mode == 'fixed' else kernel.device()[1]['launch_cells_initial'] or 1)
        * max(nrays, 1)
        // max(span_ncell, 1)
        // (1 if launch.mode == 'fixed' else 2),
    )
    profile = kernel.device()[1]
    ground_cost = None
    if launch.layer_work is not None:
        layer_offsets = np.asarray(kernel.host(bundle.arrays['cell_off']), 'i8')
        layer_offsets = layer_offsets - layer_offsets[0]
    if launch.fast_first:
        owners = np.diff(launch.c['goff'])
        samples = 16 if getattr(launch, 'hg_pages', None) else 2 * int(owners.max(initial=0))
        ground_cost = bundle.nq * (1 + 4 * samples)
        if launch.mode == 'fixed':
            cell_off = kernel.host(bundle.arrays['cell_off'])
    q0 = 0
    while q0 < nrays:
        q1 = (
            nrays
            if launch.mode == 'single'
            else min(nrays, q0 + initial)
            if (launch.mode == 'fixed' and not launch.rs)
            else kernel.next_chunk_end(
                launch.kind, q0, nrays, initial if launch.mode == 'fixed' else None, cum, initial
            )
        )
        if launch.layer_work is not None:
            # Static only: the measured prediction of this kind counts stored edges, not samples.
            q1 = _bounded_end(launch.layer_work[0][ray_base:], q0, q1, 1, LAYER_FIRST_RATE, profile)
            q1 = _layer_ray_end(launch.layer_work[0], layer_offsets, ray_base + q0, ray_base + q1, profile) - ray_base
        if ground_cost is not None:
            if launch.mode == 'fixed':
                # A ray range starting inside a cell still touches at most step cells.
                first_cell = np.searchsorted(cell_off, cell_off[0] + ray_base + q0, side='right') - 1
                q1 = min(q1, int(cell_off[min(launch.ncell, first_cell + launch.step)] - cell_off[0] - ray_base))
            q1 = _bounded_end(cum, q0, q1, ground_cost, TABLE_WORK_RATE, profile,
                              kernel=kernel, kind=launch.kind)
        launch.ray_sync[0:1].fill(q0)
        launch.ray_sync[span_ncell + 1 : span_ncell + 2].fill(q1)
        seconds = kernel.timed_launch(
            launch.kind,
            launch.raw,
            (span_ncell, launch.grid_y),
            launch.block,
            span_args,
            launch.shared,
            q1 - q0,
            cum,
            q0,
            q1,
        )
        launch.report['chunks'] += 1
        launch.report['gpu_seconds'] += seconds
        launch.report['max_seconds'] = max(launch.report['max_seconds'], seconds)
        launch.report['max_rays'] = max(launch.report['max_rays'], q1 - q0)
        q0 = q1


def _project_ray_ranges(kernel, launch, bundle, boundary, first, *, cell_span=None):
    # With LAUNCH_RAY_LIMIT the ray launches only publish ray_rads; project the cells now (fl_project,
    # one block per cell, compensated FP32 ray batches).
    proj = kernel.fl_project_kernel(launch.W, boundary is not None, ground_sh_l=launch.ground_sh_l, first=first)
    pkind = launch.kind[:-5] + '_project'
    if not hasattr(launch, 'co_h'):
        launch.co_h = np.asarray(kernel.host(bundle.arrays['cell_off']), 'i8')
    if not hasattr(launch, 'pcum'):
        launch.pcum = (launch.co_h - launch.co_h[0]).astype('f8')
    ci = 9 + launch.names.index('cell_off')
    ti = 9 + launch.names.index('targets')
    launch.fixed_args = (
        launch.args[9 + launch.names.index('dirs')],
        launch.args[9 + launch.names.index('weights')],
        launch.dc['aa'],
        launch.dc['bb'],
        launch.dc['dd'],
        launch.ray_rads,
        F(launch.c['albedo']),
    )
    c0, c_end = (0, launch.ncell) if cell_span is None else cell_span
    ray_lo = int(launch.co_h[c0])
    while c0 < c_end:
        c1 = (
            c_end
            if launch.mode == 'single'
            else min(c_end, c0 + launch.step)
            if (launch.mode == 'fixed' and not launch.rs)
            else kernel.next_chunk_end(
                pkind, c0, c_end, launch.step if launch.mode == 'fixed' else None, launch.pcum
            )
        )
        if launch.fast_first:
            c1 = _bounded_end(launch.pcum, c0, c1, kernel.K, vram_budget.FAST_WORK_RATE, kernel.device()[1],
                              kernel=kernel, kind=pkind)
        seconds = kernel.timed_launch(
            pkind,
            proj,
            (c1 - c0,),
            (256,),
            (np.int32(c1 - c0), np.int64(ray_lo), launch.args[ci][c0:], launch.args[ti][c0:])
            + launch.fixed_args
            + (launch.moments[c0:c1], launch.flux[c0:c1]),
            0,
            c1 - c0,
            launch.pcum,
            c0,
            c1,
        )
        launch.report['chunks'] += 1
        launch.report['gpu_seconds'] += seconds
        launch.report['max_seconds'] = max(launch.report['max_seconds'], seconds)
        c0 = c1


def _launch_cell_ranges(kernel, launch, bundle, s, phase, boundary, _ksplit):
    launch.cum = kernel.cell_work(bundle) if (launch.mode == 'adaptive' or launch.rs) else None
    cell_index = {n: 9 + launch.names.index(n) for n in ('cell_off', 'starts', 'targets')}
    mi = next(i for i, a in enumerate(launch.args) if a is launch.moments)
    fi = next(i for i, a in enumerate(launch.args) if a is launch.flux)
    launch.report = dict(chunks=0, gpu_seconds=0.0, max_seconds=0.0, max_cells=0)
    if launch.warm_work is not None:
        launch.cum = launch.warm_work
    c0 = launch.ncell if (launch.ks and not _ksplit and kernel.ksplit_mode in (2, 3)) else 0
    if c0:

        def cell_part(a, b):
            part = list(launch.args)
            part[0] = np.int32(b - a)
            part[launch.sinv_index : launch.sinv_index + 3] = kernel.ksplit_pointer_args(launch.kb)
            for n, i in cell_index.items():
                part[i] = launch.args[i][a:]
            if phase == 0:
                part[mi] = launch.moments[a:b]
            part[fi] = launch.flux[a:b]
            if launch.lpt_index is not None:
                part[launch.lpt_index] = launch.lpt_order(a, b)
            if launch.split_count is not None:
                launch.split_count.fill(0)
            return tuple(part)

        launch.ctx = dict(
            args=launch.args,
            sinv_index=launch.sinv_index,
            lpt_index=launch.lpt_index,
            cell_index=cell_index,
            mi=mi,
            fi=fi,
            moments=launch.moments,
            flux=launch.flux,
            albedo=launch.c['albedo'],
            ray_cum=kernel.ray_work(bundle) if launch.cum is not None else None,
        )
        kernel.vprod_launch(
            launch.kb,
            bundle,
            s,
            launch.dc,
            launch.args[launch.sh_index],
            launch.W,
            phase,
            boundary is not None,
            launch.kind,
            launch.raws,
            cell_part,
            ((launch.nsplit, launch.grid_y), launch.block, launch.shared),
            launch.step,
            launch.cum,
            launch.report,
            launch.ctx,
        )
    while c0 < launch.ncell:
        c1 = kernel.next_chunk_end(launch.kind + launch.raws[0][0], c0, launch.ncell, launch.step, launch.cum)
        if launch.warm_work is not None:
            c1 = _bounded_end(launch.cum, c0, c1, 1, launch.warm_rate, kernel.device()[1],
                              kernel=kernel, kind=launch.kind)
            # One block per cell: cells that have a multiprocessor each end with the largest of them.
            c1 = kernel.side_by_side_end(launch.kind, c0, c1, launch.ncell, launch.step, launch.cum,
                                         launch.nsplit * launch.grid_y, launch.warm_rate)
        if launch.layer_work is not None:
            c1 = _bounded_end(launch.layer_work[1], c0, c1, 1, LAYER_FIRST_RATE, kernel.device()[1])
        if launch.ks and not _ksplit:
            c1 = kernel.ksplit_chunk(launch.kb, c0, c1)
        launch.part = list(launch.args)
        launch.part[0] = np.int32(c1 - c0)
        if launch.ks:
            launch.part[launch.sinv_index : launch.sinv_index + 3] = kernel.ksplit_pointer_args(launch.kb)
        for n, i in cell_index.items():
            launch.part[i] = launch.args[i][c0:]
        if phase == 0:
            launch.part[mi] = launch.moments[c0:c1]
        launch.part[fi] = launch.flux[c0:c1]
        if launch.section_buffer is not None:
            launch.part[-1] = launch.section_buffer[c0:c1]
        if launch.lpt_index is not None:
            launch.part[launch.lpt_index] = launch.lpt_order(c0, c1)
        if launch.ray_sync is not None and c0 > 0:
            launch.ray_sync.fill(0)
        if launch.split_count is not None and c0 > 0:
            launch.split_count.fill(0)
        for suffix, r in launch.raws:  # KSPLIT: producer then consumer on the same chunk (one stream, in order)
            seconds = kernel.timed_launch(
                launch.kind + suffix,
                r,
                ((c1 - c0) * launch.nsplit, launch.grid_y),
                launch.block,
                tuple(launch.part),
                launch.shared,
                c1 - c0,
                launch.cum,
                c0,
                c1,
            )
            launch.report['gpu_seconds'] += seconds
            launch.report['max_seconds'] = max(launch.report['max_seconds'], seconds)
        launch.report['chunks'] += 1
        launch.report['max_cells'] = max(launch.report['max_cells'], c1 - c0)
        c0 = c1


def _dispatch_transport(kernel, launch, bundle, s, first, phase, boundary, _ksplit):
    name = (
        'launch_first'
        if first
        else ('launch_query' if phase == 2 else 'launch_ground' if phase == 1 else 'launch_warm')
    )
    with stage(name, device=True):
        # Cell-subset launches (split profile thermal/watchdog cap, device_profile.py): blocks are
        # independent, so only the cell-indexed pointers move: cell_off/starts/targets (inputs) and
        # moments/flux (outputs); per-chunk counters (FL_RAYSPLIT ray_sync, CELL_SPLIT split_count) are
        # re-zeroed. Numerically equivalent to one launch within the reference tolerance. 'adaptive' sizes each chunk from the last
        # measured seconds per unit of work of the same kernel kind; 'fixed' is SOSFUSE2_LAUNCH_CELLS.
        cfg = kernel.config(launch.W)
        launch.nsplit = (
            (2 if (cfg.c3_fw15 or (launch.W == 15 and not cfg.instrumented)) else 1)
            if launch.lpt_index is not None
            else 1
        )
        launch.grid_y = launch.W // kernel.tile_width(launch.W, first, phase)
        launch.block = (kernel.bs(first, launch.variant),)
        launch.shared = kernel.shared_bytes(launch.W, phase, first=first, variant=launch.variant,
                                            boundary=boundary is not None, ray_limit=launch.ray_mode,
                                            ground_sh_l=launch.ground_sh_l)
        launch.report = None
        if launch.fast_vprod:
            kernel.fast_vprod_launch(launch, bundle, s, boundary is not None)
        elif launch.mode == 'single' and not launch.ray_mode and launch.layer_work is None:
            seconds = kernel.timed_launch(
                launch.kind,
                launch.raw,
                (launch.ncell * launch.nsplit, launch.grid_y),
                launch.block,
                tuple(launch.args),
                launch.shared,
                launch.ncell,
            )
            launch.report = dict(chunks=1, gpu_seconds=seconds, max_seconds=seconds, max_cells=launch.ncell)
        elif launch.ray_mode:
            if launch.ray_spans:
                launch.cum = kernel.ray_work(bundle)
                launch.kind += '_rays'
                launch.report = dict(
                    chunks=0,
                    gpu_seconds=launch.table_seconds,
                    max_seconds=launch.table_max_seconds,
                    max_cells=launch.ncell,
                    max_rays=0,
                )
                for span in launch.ray_spans:
                    _launch_ray_ranges(kernel, launch, bundle, cell_span=span)
                    _project_ray_ranges(kernel, launch, bundle, boundary, first, cell_span=span)
            else:
                _launch_ray_ranges(kernel, launch, bundle)
                _project_ray_ranges(kernel, launch, bundle, boundary, first)
        else:
            _launch_cell_ranges(kernel, launch, bundle, s, phase, boundary, _ksplit)
        if phase == 2 and launch.table_seconds:
            launch.report['gpu_seconds'] += launch.table_seconds
            launch.report['max_seconds'] = max(launch.report['max_seconds'], launch.table_max_seconds)
        if launch.report is not None:
            launch.report.update(
                kind=launch.kind,
                mode=launch.mode,
                cells=launch.ncell,
                profile=kernel.launch_log['profile'],
                budget_seconds=kernel.launch_log['budget_seconds'],
            )
            print('LAUNCH_REPORT ' + json.dumps(launch.report, allow_nan=False), flush=True)


def _record_transport_clocks(kernel, launch, first, phase, timed):
    if timed or launch.section_buffer is not None:
        launch.end.record()
        launch.end.synchronize()
        cuda_seconds = float(launch.xp.cuda.get_elapsed_time(launch.begin, launch.end) / 1000)
        if timed:
            kernel.cuda_events.append(cuda_seconds)
    if launch.section_buffer is not None:
        launch.counters = kernel.host(launch.section_buffer)
        launch.report = section_clock_summary(launch.counters)
        path = launch.section_dir / f'clock_{os.getpid()}_{time.time_ns()}_{kernel.metrics["launches"]}.npz'
        with path.open('xb') as stream:
            np.savez_compressed(stream, cycles=launch.counters)
        launch.report.update(
            schema='sosfuse2-section-clocks-v1',
            flags=list(kernel.flags),
            gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
            pid=os.getpid(),
            launch=kernel.metrics['launches'],
            first=bool(first),
            phase=int(phase),
            wavelengths=launch.W,
            block_size=kernel.block_size,
            grid=[launch.ncell, launch.W // kernel.tile_width(launch.W, first, phase)],
            launch_cells=kernel.launch_cells(),
            cuda_event_seconds=cuda_seconds,
            raw_path=str(path),
        )
        print('SECTION_CLOCKS ' + json.dumps(launch.report, allow_nan=False), flush=True)
