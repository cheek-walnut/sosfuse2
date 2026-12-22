"""One CUDA transport launch.

Kernel.launch calls _prepare_launch() once to bind inputs and allocate outputs.
execute() selects a layout, compiles its kernels and dispatches a complete
pass. A resource fallback repeats only that second step. Ray queues, fast
transport and split passes use ray_launch, fast_transport and ksplit_execution.
"""

import json
import os
import time
import warnings
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from .kernel_context import _TransportLaunch as _TransportLaunch
from . import launch_budget
from .ksplit_execution import VisitorPass, VPROD_VERIFY_WINDOW
from ..backends.flags import GROUND_FLUX, MOMENTS, QUERY
from ..atmosphere.components import NCOMP, STRATO_COLUMN_SLOT
from ..backends import vram_budget, vram_trace
from ..backends.device_profile import first_light_split_error
from ..backends.sh_layout import FastTransport
from ..backends.sh_layout import live_sh_cells as _live_sh_cells
from ..foundation.timers import stage
from .fast_transport import FastPlan, _FastResourceError, _transport_resource_error
from .launch_budget import (
    LAYER_FIRST_BLOCK_RATE,
    LAYER_FIRST_RATE,
    LAYER_WARM_BLOCK_RATE,
    LAYER_WARM_RATE,
    TABLE_WORK_RATE,
    _bounded_end,
    _budget_seconds,
    _work_seconds,
    layer_block_cap,
)
from .ray_launch import RayQueue, _launch_ray_ranges, _project_ray_ranges, prepare_ray_buffers
from .transport_arguments import assemble_transport_arguments as assemble_transport_arguments, cell_arguments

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


def execute(context, launch, bundle, *, timed):
    """Run from cell zero on each attempt. Only completed passes publish outputs.

    If an angular producer runs out of resources, try direct sums where
    permitted, then fall back to the general kernel. A general failure escapes.
    """
    allow_table = allow_fast = True
    while True:
        _prepare_launch_order(context, launch, bundle, allow_fast, allow_table)
        try:
            _select_transport_kernels(context, launch, bundle)
            if timed or launch.section_buffer is not None:
                launch.begin = launch.xp.cuda.Event()
                launch.end = launch.xp.cuda.Event()
                launch.begin.record()
            _dispatch_transport(context, launch, bundle)
            break
        except Exception as exc:
            if launch.fast is None or not _transport_resource_error(exc):
                raise
            allow_fast, allow_table = launch.fast.angular, False
            warnings.warn(f'Transport fallback ({type(exc).__name__}): {exc}', RuntimeWarning)
    _record_transport_clocks(context, launch, timed)


def _section_clock_directory(context):
    section_dir = None
    if context.config().instrumented:
        text = os.environ.get('SOSFUSE2_SECTION_CLOCKS_DIR', '').strip()
        if not text:
            raise ValueError('E_SECTION_CLOCK_OUTPUT: set SOSFUSE2_SECTION_CLOCKS_DIR')
        section_dir = Path(text).resolve()
        section_dir.mkdir(parents=True, exist_ok=True)
    return section_dir


def _recording_constants(xp, constants, width):
    """Select each optical component at a distinct wavelength for a KSPLIT recording."""
    ext = xp.zeros(constants['ext'].size, constants['ext'].dtype)
    for k in range(NCOMP):
        ext[k * width + k] = 1
    strato = xp.zeros(constants['strato_ext'].size, constants['strato_ext'].dtype)
    strato[STRATO_COLUMN_SLOT] = 1
    return dict(
        constants, ext=ext.reshape(constants['ext'].shape), strato_ext=strato.reshape(constants['strato_ext'].shape)
    )


def _allocate_transport_outputs(context, launch, s, field, boundary):
    first, phase = launch.first, launch.phase
    with vram_trace.item('source.contiguous'):
        launch.src = launch.xp.ascontiguousarray(field, dtype='f4')
    with vram_trace.item('moments.first' if first else 'moments.transport'):
        launch.moments = (
            launch.xp.empty((launch.ncell, 4 + context.K, launch.W), 'f4') if phase == MOMENTS else launch.xp.empty(1, 'f4')
        )
    with vram_trace.item('transport.flux'):
        launch.flux = launch.xp.empty((launch.ncell, launch.W), 'f4')
    with vram_trace.item('query.radiance'):
        launch.query = (
            launch.xp.empty((launch.nr, launch.W, 4), 'f4')
            if phase == QUERY
            else (launch.kb['buf'] if launch.ks else launch.xp.empty(1, 'f4'))
        )
    launch.bd = (
        launch.xp.ascontiguousarray(boundary, dtype='f4')
        if boundary is not None
        else launch.xp.zeros((len(s.geo.chi), launch.W), 'f4')
    )


def _use_fast_vprod(context, first, phase, W, ks):
    if phase == QUERY:
        cfg = context.config(W)
        return (
            context.backend == 'cupy'
            and not first
            and not ks
            and W == 15
            and cfg.role == 'transport'
            and not cfg.split_warm
        )
    layout = FastTransport.select(context.L, context.config(W), first, phase, split=ks)
    return context.backend == 'cupy' and phase in (MOMENTS, GROUND_FLUX) and layout.role == 'warm'


def _transport_geometry(context, bundle):
    if context.config().layered:
        launch_budget.layer_work_key(bundle, context.layer_edges_km)
    meta = getattr(bundle, '_fast_vprod_meta', None)
    if meta is None:
        co = np.asarray(context.host(bundle.arrays['cell_off']), 'i8')
        edges = np.asarray(context.host(bundle.arrays['edge_off'][co]), 'i8')
        pieces = edges - co
        if context.config().layered:
            pieces = pieces + launch_budget.layer_pieces(bundle, context.xp, context.host, context.layer_edges_km)[0][co - co[0]]
        meta = bundle._fast_vprod_meta = co, pieces * int(bundle.nq)
    return meta


def _transport_limits(context, launch, bundle, angular, resident):
    profile = context.budget.device()[1]
    return vram_budget.transport_chunks(
        *_transport_geometry(context, bundle),
        len(launch.c['h']) * len(launch.c['chi']),
        context.K,
        launch.W,
        not angular,
        launch.flux_only,
        launch.step if launch.mode == 'fixed' else None,
        _work_seconds(profile),
        vram_budget.available_memory(context.xp),
        resident,
        budget=_budget_seconds(profile),
        records=not context.config(launch.W).layered,
    )


def _angular_plan(context, launch, bundle, phase, layout, source_bytes):
    """Consider a table only if its smallest working set fits before the zero-source scan."""
    nh, nc = len(launch.c['h']), len(launch.c['chi'])
    cells = nh * nc
    if phase != QUERY and launch.nr < cells:
        return None
    limits = _transport_limits(context, launch, bundle, True, 0)
    if limits is None:
        return None
    layout = layout.producer(angular=True, phase=phase)
    if phase != QUERY and launch.executor.source_is_zero(launch.src):
        return FastPlan(layout, *limits, resident_bytes=0, zero_volume=True)

    owners = _live_sh_cells(launch.c, layout.strato, nh, nc, launch.W)
    nodes = layout.sh_nodes
    dots = nodes * (context.K + nodes * (layout.L + 1))
    if phase != QUERY:
        # Reuse directions on a dense bundle. The full table covers all live
        # cells, including those never visited by the rays in this bundle.
        _, points = _transport_geometry(context, bundle)
        if launch.nr < (len(points) - 1) * layout.bins:
            return None
        if len(owners) * dots > 4 * int(points[-1] - points[0]) * context.K:
            return None
    if dots * layout.stride > TABLE_WORK_RATE * _work_seconds(context.budget.device()[1]):
        return None

    # FP32 values and basis, one pointer per cell and one ID per live cell.
    table_bytes = 4 * nodes * (len(owners) * nodes * layout.stride + context.K + context.L + 1)
    resident = source_bytes + table_bytes + 8 * cells + 4 * len(owners)
    limits = _transport_limits(context, launch, bundle, True, resident)
    if limits is None:
        return None
    return FastPlan(layout, *limits, resident_bytes=resident, owners=owners)


def _prepare_fast_transport(context, launch, bundle, phase, allow_table):
    """Return a feasible fast plan, or None for the general cell kernel.

    Tables and monitors have different arithmetic. A query must keep its
    requested method even if the same rays are packed into another bundle.
    Warm iteration may fall back from angular interpolation to direct sums.
    """
    cfg = context.config(launch.W)
    layout = FastTransport.select(context.L, cfg, False, phase)
    tables = allow_table and not context.deterministic
    if phase == QUERY and (not tables or not launch.nr or bundle.nq < layout.BATCH):
        return None

    source_bytes = launch.src.shape[0] * 4 * layout.stride * 4
    if cfg.layered:
        # Shell crossings subdivide segments on the device. Only pure
        # Rayleigh air can run without point records for aerosol samples.
        if np.any(launch.c['asca']):
            raise ValueError(
                'E_LAYERS_COMPONENTS: homogeneous shells need pure Rayleigh air (aerosol scattering found)'
            )
    elif tables and (phase != QUERY or launch.table_query):
        plan = _angular_plan(context, launch, bundle, phase, layout, source_bytes)
        if plan is not None or phase == QUERY:
            return plan

    # A sparse query reads the original component-major tensor directly.
    resident = 0 if phase == QUERY else source_bytes
    limits = _transport_limits(context, launch, bundle, False, resident)
    if limits is None:
        return None
    return FastPlan(layout.producer(angular=False, phase=phase), *limits, resident_bytes=resident)


def _prepare_launch_order(context, launch, bundle, allow_fast=True, allow_table=True):
    first, phase = launch.first, launch.phase
    launch.mode, launch.step = context.budget.launch_mode(launch.ncell)
    launch.nsplit = 1
    launch.split_count = None
    launch.flux_only = phase == GROUND_FLUX
    launch.fast = None
    if allow_fast and _use_fast_vprod(context, first, phase, launch.W, launch.ks):
        try:
            launch.fast = _prepare_fast_transport(context, launch, bundle, phase, allow_table)
        except Exception as exc:
            if not _transport_resource_error(exc):
                raise
            warnings.warn(f'Transport preflight allocation failed: {exc}', RuntimeWarning)
    if launch.fast is not None:
        launch.section_buffer = None
        return
    cfg = context.config(launch.W)
    launch.order_cells = not first and not (cfg.split_warm and phase == MOMENTS)
    if launch.order_cells and (cfg.c3_fw15 or (launch.W == 15 and not cfg.instrumented)):
        _allocate_cell_split(context, launch)
    launch.section_buffer = None
    if launch.section_dir is not None:
        launch.section_buffer = launch.xp.zeros(
            (
                launch.ncell,
                launch.W // context.tile_width(launch.W, first, phase),
                context.bs(first) // 32,
                len(SECTION_CLOCK_NAMES),
            ),
            dtype='uint64',
        )


def _allocate_cell_split(context, launch):
    """Two blocks share a cell. The final block merges the partial sums."""
    parts = launch.nsplit = 2
    xp = launch.xp
    with vram_trace.item('moments.split'):
        words = 2 * (parts - 1) * launch.ncell * (4 + context.K) * launch.W
        launch.split_scratch = xp.empty(max(1, words) if launch.phase == MOMENTS else 1, 'f4')
    launch.split_flux = xp.empty(2 * parts * launch.ncell * launch.W, 'f4')
    launch.split_count = xp.zeros(launch.ncell, 'i4')


def _prepare_work_ranges(context, launch, bundle):
    """Select whole-grid, cell or ray traversal before compiling a matching entry point."""
    first, phase = launch.first, launch.phase
    layer_first = first and context.config(launch.W).layered
    if launch.mode == 'single' and (launch.ks or (layer_first and phase == MOMENTS)):
        # The split producer and shell work caps both rely on the chunk loop.
        launch.mode, launch.step = 'fixed', launch.ncell
    launch.layer_work = launch_budget.layer_first_work(bundle, context.xp, context.host, context.layer_edges_km) if layer_first else None
    launch.ray_sync = None
    launch.ray_mode = False
    launch.ray_spans = None
    if phase == MOMENTS:
        cfg = context.config()
        split_rays = cfg.split_first if first else cfg.split_warm
        if split_rays:
            prepare_ray_buffers(launch, bundle, context.backend, context.host)

    device, profile = context.budget.device()[:2]
    if layer_first:
        # Shell boundaries subdivide stored segments. Check the actual sample count per block.
        rays, cells = launch.layer_work
        work = rays if launch.ray_mode else cells
        layer_block_cap(work, LAYER_FIRST_BLOCK_RATE, profile, 'first order', query=phase == QUERY)
    launch.requires_split = bool(profile.get('requires_split'))
    if phase == MOMENTS and not launch.ray_mode:
        if launch.fast is None:
            launch.args['moment_error'] = launch.xp.empty_like(launch.moments)
        if first:
            error = first_light_split_error(context.flags, 'strato_ext' in launch.c, device, profile)
            if error:
                raise RuntimeError(error)


def _compile_fast_pass(context, launch, bundle):
    """Charge the compiled per-thread local footprint before any fast allocation."""
    plan = launch.fast
    phase = QUERY if launch.phase == QUERY else MOMENTS
    spec = context.transport_spec(plan.layout.W, False, phase, launch.has_boundary)
    kernels = launch.executor.fast_vprod_kernels(plan.layout, spec, context.raw, context.attributes)
    resident = plan.resident_bytes + kernels['local_reserve_bytes']
    limits = _transport_limits(context, launch, bundle, plan.angular, resident)
    if limits is None:
        raise _FastResourceError('Compiled transport workspace exceeds available memory')
    chunks, work = limits
    launch.fast = replace(plan, chunks=chunks, work=work, kernels=kernels)


def _cell_kernels(context, launch):
    """A split pass runs a producer and consumer. Recording uses a single kernel."""
    args = launch.W, launch.first, launch.phase, launch.has_boundary
    if launch.ks and not launch.record:
        return [(f'_{variant}', context.raw_kernel(*args, variant=variant)) for variant in ('prod', 'slim')]
    raw = context.raw_kernel(*args, ray_limit=launch.ray_mode, variant=launch.record, ground_sh_l=launch.ground_sh_l)
    return [('', raw)]


def _prepare_warm_work(context, launch, bundle, layered):
    """Measure cumulative work in shell samples or in harmonic mode evaluations."""
    offsets, points = _transport_geometry(context, bundle)
    samples = (points - points[0]).astype('f8')
    rays = offsets - offsets[0]
    if layered:
        launch.warm_work = samples + rays
        launch.warm_rate = LAYER_WARM_RATE
        layer_block_cap(launch.warm_work, LAYER_WARM_BLOCK_RATE, context.budget.device()[1], 'a warm pass', query=launch.phase == QUERY)
    else:
        launch.warm_work = samples * (4 * context.K) + rays * float(context.K)
        launch.warm_rate = vram_budget.FAST_WORK_RATE
    if launch.mode == 'single':
        launch.mode, launch.step = 'fixed', launch.ncell


def _prepare_phase_table(context, launch, bundle, layout):
    if not (layout.hg and not context.deterministic and abs(launch.c['g']) <= 0.8):
        return
    if launch.phase == QUERY and not (launch.table_query and bundle.nq >= layout.BATCH):
        return
    try:
        spec = context.transport_spec(layout.W, True, launch.phase, ray_limit=launch.ray_mode)
        entry = partial(launch.executor.table_kernel, context.raw, getattr(context, 'raw_options', None), spec.key())
        table_bundle = bundle if launch.phase == QUERY else None
        launch.executor.prepare_hg_table(launch, layout, entry, table_bundle, edges=context.work_edges)
    except Exception as exc:
        if not _transport_resource_error(exc):
            raise
        launch.hg_pages = None
        warnings.warn(f'HG table fallback ({type(exc).__name__}): {exc}', RuntimeWarning)


def _select_transport_kernels(context, launch, bundle):
    first, phase = launch.first, launch.phase
    launch.fast_first = False
    launch.warm_work = None
    _prepare_work_ranges(context, launch, bundle)
    launch.variant = launch.record or ('prod' if launch.ks else None)
    suffix = '_record' if launch.record else '_split' if launch.ks else ''
    launch.kind = f'first{int(first)}_phase{int(phase)}_W{launch.W}{suffix}'
    if launch.fast is not None:
        _compile_fast_pass(context, launch, bundle)
        return

    launch.raws = _cell_kernels(context, launch)
    launch.raw = launch.raws[0][1]
    cfg = context.config(launch.W)
    layout = FastTransport.select(
        context.L,
        cfg,
        first,
        phase,
        launch.has_boundary,
        launch.ray_mode,
        ground_sh_l=launch.ground_sh_l,
    )
    launch.fast_first = layout.role == 'first'
    if layout.role == 'warm' and context.backend == 'cupy' and not launch.ks:
        _prepare_warm_work(context, launch, bundle, cfg.layered)
    _prepare_phase_table(context, launch, bundle, layout)


def _cell_chunk_end(context, launch, start):
    """Fit one chunk to the timing model, then to shell and split-workspace limits."""
    kind = launch.kind + launch.raws[0][0]
    end = context.budget.next_chunk_end(kind, start, launch.ncell, launch.step, launch.cum)
    if launch.warm_work is not None:
        end = _bounded_end(
            launch.cum, start, end, 1, launch.warm_rate, context.budget.device()[1], budget=context.budget, kind=launch.kind
        )
        end = context.budget.side_by_side_end(
            launch.kind,
            start,
            end,
            launch.ncell,
            launch.step,
            launch.cum,
            launch.nsplit * launch.grid_y,
            launch.warm_rate,
        )
    if launch.layer_work is not None:
        end = _bounded_end(launch.layer_work[1], start, end, 1, LAYER_FIRST_RATE, context.budget.device()[1])
    if launch.ks and not launch.record:
        end = launch.split.ksplit_chunk(launch.kb, start, end)
    return end


def _launch_cell_ranges(context, launch, bundle):
    """Launch whole cells. The same argument binding serves a single grid and a series of chunks."""
    launch.cum = launch.warm_work
    whole_grid = launch.mode == 'single' and launch.layer_work is None
    if not whole_grid and launch.cum is None and (launch.mode == 'adaptive' or launch.requires_split):
        launch.cum = launch_budget.cell_work(bundle, context.xp, context.host, context.work_edges)
    if launch.ks and not launch.record and context.ksplit_mode in (2, 3):
        VisitorPass(launch.split, launch, bundle, launch.has_boundary).run(VPROD_VERIFY_WINDOW)
        return

    start = 0
    while start < launch.ncell:
        stop = launch.ncell if whole_grid else _cell_chunk_end(context, launch, start)
        args = tuple(cell_arguments(launch, start, stop).values())
        if start:
            for counter in (launch.split_count, launch.ray_sync):
                if counter is not None:
                    counter.fill(0)
        cells = stop - start
        grid = (cells * launch.nsplit, launch.grid_y)
        # KSPLIT runs the producer and consumer on the same stream and cell span.
        for suffix, raw in launch.raws:
            seconds = context.budget.timed_launch(
                launch.kind + suffix,
                raw,
                grid,
                launch.block,
                args,
                launch.shared,
                cells,
                launch.cum,
                start,
                stop,
            )
            launch.charge(seconds)
        launch.finish_chunk(cells)
        start = stop


def _dispatch_fused(context, launch, bundle):
    """A fused pass can project in the cell kernel or queue rays and project after they finish."""
    first, phase = launch.first, launch.phase
    launch.grid_y = launch.W // context.tile_width(launch.W, first, phase)
    launch.block = (context.bs(first, launch.variant),)
    launch.shared = context.shared_bytes(
        launch.W,
        phase,
        first=first,
        variant=launch.variant,
        boundary=launch.has_boundary,
        ray_limit=launch.ray_mode,
        ground_sh_l=launch.ground_sh_l,
    )
    if not launch.ray_mode:
        _launch_cell_ranges(context, launch, bundle)
        return

    launch.cum = launch_budget.ray_work(bundle, context.xp, context.host, context.work_edges)
    launch.kind += '_rays'
    launch.report.update(
        gpu_seconds=launch.table_seconds,
        max_seconds=launch.table_max_seconds,
        max_cells=launch.ncell,
        max_rays=0,
    )
    queue = RayQueue(launch, bundle, context.budget, context.K)
    for span in launch.ray_spans or (None,):
        _launch_ray_ranges(queue, context.host, cell_span=span)
        _project_ray_ranges(queue, context.host, context.fl_project_kernel, cell_span=span)


def _dispatch_transport(context, launch, bundle):
    first, phase = launch.first, launch.phase
    name = 'launch_first' if first else ('launch_warm', 'launch_ground', 'launch_query')[phase]
    with stage(name, device=True):
        launch.report = dict(chunks=0, gpu_seconds=0.0, max_seconds=0.0, max_cells=0)
        if launch.fast is not None:
            launch.executor.fast_vprod_launch(launch, bundle, launch.has_boundary)
        else:
            _dispatch_fused(context, launch, bundle)
        if phase == QUERY and launch.table_seconds:
            launch.report['gpu_seconds'] += launch.table_seconds
            launch.report['max_seconds'] = max(launch.report['max_seconds'], launch.table_max_seconds)
        launch.report.update(
            kind=launch.kind,
            mode=launch.mode,
            cells=launch.ncell,
            profile=context.budget.launch_log['profile'],
            budget_seconds=context.budget.launch_log['budget_seconds'],
        )
        print('LAUNCH_REPORT ' + json.dumps(launch.report, allow_nan=False), flush=True)


def _record_transport_clocks(context, launch, timed):
    if timed or launch.section_buffer is not None:
        launch.end.record()
        launch.end.synchronize()
        cuda_seconds = float(launch.xp.cuda.get_elapsed_time(launch.begin, launch.end) / 1000)
        if timed:
            context.cuda_events.append(cuda_seconds)
    if launch.section_buffer is not None:
        counters = context.host(launch.section_buffer)
        report = section_clock_summary(counters)
        path = launch.section_dir / f'clock_{os.getpid()}_{time.time_ns()}_{context.metrics["launches"]}.npz'
        with path.open('xb') as stream:
            np.savez_compressed(stream, cycles=counters)
        report.update(
            schema='sosfuse2-section-clocks-v1',
            flags=list(context.flags),
            gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
            pid=os.getpid(),
            launch=context.metrics['launches'],
            first=bool(launch.first),
            phase=int(launch.phase),
            wavelengths=launch.W,
            block_size=context.block_size,
            grid=[launch.ncell, launch.grid_y],
            launch_cells=context.budget.launch_cells(),
            cuda_event_seconds=cuda_seconds,
            raw_path=str(path),
        )
        print('SECTION_CLOCKS ' + json.dumps(report, allow_nan=False), flush=True)
