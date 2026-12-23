"""One CUDA transport launch.

Kernel.launch calls Kernel._prepare_launch() once to bind inputs and allocate outputs.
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

import numpy as np

from .launch_state import (
    Dispatch,
    FastPlan,
    LaunchConstants,
    LaunchInputs,
    LaunchOrder,
    LaunchOutputs,
    LaunchPlan,
    SelectedKernels,
    WorkRanges,
)
from . import launch_budget
from .ksplit_execution import VisitorPass, VPROD_VERIFY_WINDOW
from ..backends.flags import GROUND_FLUX, MOMENTS, QUERY
from ..atmosphere.components import NCOMP, STRATO_COLUMN_SLOT
from ..backends import vram_budget, vram_trace
from ..backends.device_profile import first_light_split_error
from ..backends.sh_layout import FastTransport
from ..backends.sh_layout import live_sh_cells as _live_sh_cells
from ..foundation.harmonics import polarized_modes
from ..foundation.timers import stage
from .fast_transport import FastResourceError, transport_resource_error
from .launch_budget import (
    LAYER_FIRST_BLOCK_RATE,
    LAYER_FIRST_RATE,
    LAYER_WARM_BLOCK_RATE,
    LAYER_WARM_RATE,
    TABLE_WORK_RATE,
    bounded_end,
    budget_seconds,
    work_seconds,
    layer_block_cap,
)
from .ray_launch import RayBuffers, RayQueue, launch_ray_ranges, project_ray_ranges, prepare_ray_buffers
from .transport_arguments import cell_arguments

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


def execute(context, launch: LaunchInputs, bundle, *, timed) -> SelectedKernels:
    """Run from cell zero on each attempt. Only completed passes publish outputs.

    If an angular producer runs out of resources, try direct sums where
    permitted, then fall back to the general kernel. A general failure escapes.
    """
    allow_table = allow_fast = True
    while True:
        attempt = _prepare_launch_order(context, launch, bundle, allow_fast, allow_table)
        begin = end = None
        try:
            attempt = _select_transport_kernels(context, attempt, bundle)
            if timed or attempt.section_buffer is not None:
                begin = attempt.xp.cuda.Event()
                end = attempt.xp.cuda.Event()
                begin.record()
            attempt = _dispatch_transport(context, attempt, bundle)
            break
        except Exception as exc:
            if attempt.fast is None or not transport_resource_error(exc):
                raise
            allow_fast, allow_table = attempt.fast.angular, False
            del attempt, begin, end
            warnings.warn(f'Transport fallback ({type(exc).__name__}): {exc}', RuntimeWarning)
    _record_transport_clocks(context, attempt, timed, begin, end)
    return attempt


def section_clock_directory(context):
    """Resolve the output directory only for instrumented kernels."""
    section_dir = None
    if context.config().instrumented:
        directory = context.diagnostics.section_clocks
        if directory is None:
            raise ValueError('E_SECTION_CLOCK_OUTPUT: set SOSFUSE2_SECTION_CLOCKS_DIR')
        section_dir = directory.resolve()
        section_dir.mkdir(parents=True, exist_ok=True)
    return section_dir


def recording_constants(xp, constants, width):
    """Select each optical component at a distinct wavelength for a KSPLIT recording."""
    ext = xp.zeros(constants['ext'].size, constants['ext'].dtype)
    for k in range(NCOMP):
        ext[k * width + k] = 1
    strato = xp.zeros(constants['strato_ext'].size, constants['strato_ext'].dtype)
    strato[STRATO_COLUMN_SLOT] = 1
    return dict(
        constants, ext=ext.reshape(constants['ext'].shape), strato_ext=strato.reshape(constants['strato_ext'].shape)
    )


def allocate_transport_outputs(
    context, launch: LaunchConstants, s, field, boundary, *, executor, split
) -> LaunchOutputs:
    """Allocate one set of outputs shared by all attempts."""
    first, phase = launch.first, launch.phase
    with vram_trace.item('source.contiguous'):
        src = launch.xp.ascontiguousarray(field, dtype='f4')
    with vram_trace.item('moments.first' if first else 'moments.transport'):
        moments = (
            launch.xp.empty((launch.ncell, 4 + context.K + polarized_modes(s), launch.W), 'f4')
            if phase == MOMENTS
            else launch.xp.empty(1, 'f4')
        )
    with vram_trace.item('transport.flux'):
        flux = launch.xp.empty((launch.ncell, launch.W), 'f4')
    with vram_trace.item('query.radiance'):
        query = (
            launch.xp.empty((launch.nr, launch.W, 4), 'f4')
            if phase == QUERY
            else (launch.kb['buf'] if launch.ks else launch.xp.empty(1, 'f4'))
        )
    bd = (
        launch.xp.ascontiguousarray(boundary, dtype='f4')
        if boundary is not None
        else launch.xp.zeros((len(s.geo.chi), launch.W), 'f4')
    )

    return LaunchOutputs(
        **vars(launch),
        src=src,
        moments=moments,
        flux=flux,
        query=query,
        bd=bd,
        executor=executor,
        split=split,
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
            and not cfg.general_only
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
            pieces = (
                pieces
                + launch_budget.layer_pieces(bundle, context.xp, context.host, context.layer_edges_km)[0][co - co[0]]
            )
        meta = bundle._fast_vprod_meta = co, pieces * int(bundle.nq)
    return meta


def _transport_limits(context, launch, bundle, angular, resident):
    profile = context.budget.device_profile()[1]
    return vram_budget.transport_chunks(
        *_transport_geometry(context, bundle),
        len(launch.c['h']) * len(launch.c['chi']),
        context.K,
        launch.W,
        not angular,
        launch.flux_only,
        launch.step if launch.mode == 'fixed' else None,
        work_seconds(profile),
        vram_budget.available_memory(context.xp),
        resident,
        budget=budget_seconds(profile),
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
    if dots * layout.stride > TABLE_WORK_RATE * work_seconds(context.budget.device_profile()[1]):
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


def _prepare_launch_order(context, launch: LaunchInputs, bundle, allow_fast=True, allow_table=True) -> LaunchPlan:
    first, phase = launch.first, launch.phase
    mode, step = context.budget.launch_mode(launch.ncell)
    order = LaunchOrder(**vars(launch), mode=mode, step=step, flux_only=phase == GROUND_FLUX)
    fast = None
    if allow_fast and _use_fast_vprod(context, first, phase, launch.W, launch.ks):
        try:
            fast = _prepare_fast_transport(context, order, bundle, phase, allow_table)
        except Exception as exc:
            if not transport_resource_error(exc):
                raise
            warnings.warn(f'Transport preflight allocation failed: {exc}', RuntimeWarning)
    order_cells = False
    parts, scratch, flux, count = 1, None, None, None
    section = None
    if fast is None:
        cfg = context.config(launch.W)
        order_cells = not first and not (cfg.split_warm and phase == MOMENTS)
        if order_cells and (cfg.c3_fw15 or (launch.W == 15 and not cfg.instrumented)):
            parts, scratch, flux, count = _allocate_cell_split(context, launch)
    if fast is None and launch.section_dir is not None:
        section = launch.xp.zeros(
            (
                launch.ncell,
                launch.W // context.tile_width(launch.W, first, phase),
                context.bs(first) // 32,
                len(SECTION_CLOCK_NAMES),
            ),
            dtype='uint64',
        )
    return LaunchPlan(
        **vars(order),
        fast=fast,
        order_cells=order_cells,
        nsplit=parts,
        split_scratch=scratch,
        split_flux=flux,
        split_count=count,
        section_buffer=section,
    )


def _allocate_cell_split(context, launch):
    """Two blocks share a cell. The final block merges the partial sums."""
    parts = 2
    xp = launch.xp
    with vram_trace.item('moments.split'):
        words = 2 * (parts - 1) * launch.moments.size
        scratch = xp.empty(max(1, words) if launch.phase == MOMENTS else 1, 'f4')
    flux = xp.empty(2 * parts * launch.ncell * launch.W, 'f4')
    return parts, scratch, flux, xp.zeros(launch.ncell, 'i4')


def _prepare_work_ranges(context, launch: LaunchPlan, bundle) -> WorkRanges:
    """Select whole-grid, cell or ray traversal before compiling a matching entry point."""
    first, phase = launch.first, launch.phase
    layer_first = first and context.config(launch.W).layered
    if launch.mode == 'single' and (launch.ks or (layer_first and phase == MOMENTS)):
        # The split producer and shell work caps both rely on the chunk loop.
        launch = replace(launch, mode='fixed', step=launch.ncell)
    layer_work = (
        launch_budget.layer_first_work(bundle, context.xp, context.host, context.layer_edges_km)
        if layer_first
        else None
    )
    buffers = RayBuffers()
    if phase == MOMENTS:
        cfg = context.config()
        split_rays = cfg.split_first if first else cfg.split_warm
        if split_rays:
            buffers = prepare_ray_buffers(
                launch, bundle, context.backend, context.host, context.transport_settings.fl_project
            )

    device, profile = context.budget.device_profile()[:2]
    if layer_first:
        # Shell boundaries subdivide stored segments. Check the actual sample count per block.
        rays, cells = layer_work
        work = rays if buffers.ray_mode else cells
        layer_block_cap(work, LAYER_FIRST_BLOCK_RATE, profile, 'first order', query=phase == QUERY)
    requires_split = bool(profile.get('requires_split'))
    if phase == MOMENTS and not buffers.ray_mode:
        if launch.fast is None:
            launch.args['moment_error'] = launch.xp.empty_like(launch.moments)
        if first:
            error = first_light_split_error(context.flags, 'strato_ext' in launch.c, device, profile)
            if error:
                raise RuntimeError(error)
    return WorkRanges(**vars(launch), **vars(buffers), layer_work=layer_work, requires_split=requires_split)


def _compile_fast_pass(context, launch: WorkRanges, bundle) -> FastPlan:
    """Charge the compiled per-thread local footprint before any fast allocation."""
    plan = launch.fast
    phase = QUERY if launch.phase == QUERY else MOMENTS
    spec = context.transport_spec(plan.layout.W, False, phase, launch.has_boundary)
    kernels = launch.executor.fast_vprod_kernels(plan.layout, spec, context.raw, context.attributes)
    resident = plan.resident_bytes + kernels['local_reserve_bytes']
    limits = _transport_limits(context, launch, bundle, plan.angular, resident)
    if limits is None:
        raise FastResourceError('Compiled transport workspace exceeds available memory')
    chunks, work = limits
    return replace(plan, chunks=chunks, work=work, kernels=kernels)


def _cell_kernels(context, launch, hg_table):
    """A split pass runs a producer and consumer. Recording uses a single kernel."""
    args = launch.W, launch.first, launch.phase, launch.has_boundary
    if launch.ks and not launch.record:
        return [(f'_{variant}', context.raw_kernel(*args, variant=variant)) for variant in ('prod', 'slim')]
    raw = context.raw_kernel(*args, ray_limit=launch.ray_mode, variant=launch.record, ground_sh_l=launch.ground_sh_l,
                             hg_table=hg_table)
    return [('', raw)]


def _prepare_warm_work(context, launch, bundle, layered):
    """Measure cumulative work in shell samples or in harmonic mode evaluations."""
    offsets, points = _transport_geometry(context, bundle)
    samples = (points - points[0]).astype('f8')
    rays = offsets - offsets[0]
    if layered:
        work = samples + rays
        rate = LAYER_WARM_RATE
        layer_block_cap(
            work, LAYER_WARM_BLOCK_RATE, context.budget.device_profile()[1], 'a warm pass', query=launch.phase == QUERY
        )
    else:
        work = samples * (4 * context.K) + rays * float(context.K)
        rate = vram_budget.FAST_WORK_RATE
    return work, rate


def _prepare_phase_table(context, launch, bundle, layout):
    """Build the angular table before choosing between the first-light kernels with and without it."""
    if not (layout.hg and not context.deterministic and abs(launch.c['g']) <= 0.8):
        return
    if launch.phase == QUERY and not (launch.table_query and bundle.nq >= layout.BATCH):
        return
    try:
        spec = context.transport_spec(layout.W, True, launch.phase, ray_limit=launch.ray_mode, hg_table=True)
        entry = partial(launch.executor.table_kernel, context.raw, spec.key(), context.program_inputs(spec))
        table_bundle = bundle if launch.phase == QUERY else None
        return launch.executor.prepare_hg_table(launch, layout, entry, table_bundle, edges=context.work_edges)
    except Exception as exc:
        if not transport_resource_error(exc):
            raise
        warnings.warn(f'HG table fallback ({type(exc).__name__}): {exc}', RuntimeWarning)


def _select_transport_kernels(context, launch: LaunchPlan, bundle) -> SelectedKernels:
    first, phase = launch.first, launch.phase
    launch = _prepare_work_ranges(context, launch, bundle)
    variant = launch.record or ('prod' if launch.ks else None)
    suffix = '_record' if launch.record else '_split' if launch.ks else ''
    kind = f'first{int(first)}_phase{int(phase)}_W{launch.W}{suffix}'
    if launch.fast is not None:
        fast = _compile_fast_pass(context, launch, bundle)
        return SelectedKernels(
            **(vars(launch) | dict(fast=fast)),
            variant=variant,
            kind=kind,
            raws=None,
            raw=None,
            fast_first=False,
            warm_work=None,
            warm_rate=None,
            hg_pages=None,
        )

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
    work = rate = pages = None
    if layout.role == 'warm' and context.backend == 'cupy' and not launch.ks:
        work, rate = _prepare_warm_work(context, launch, bundle, cfg.layered)
        if launch.mode == 'single':
            launch = replace(launch, mode='fixed', step=launch.ncell)
    table = _prepare_phase_table(context, launch, bundle, layout)
    if table is not None:
        pages, pointers = table
        launch.args.update(gval=pointers)
    raws = _cell_kernels(context, launch, hg_table=table is not None)
    return SelectedKernels(
        **vars(launch),
        variant=variant,
        kind=kind,
        raws=raws,
        raw=raws[0][1],
        fast_first=layout.role == 'first',
        warm_work=work,
        warm_rate=rate,
        hg_pages=pages,
    )


def _cell_chunk_end(context, launch, start):
    """Fit one chunk to the timing model, then to shell and split-workspace limits."""
    kind = launch.kind + launch.raws[0][0]
    end = context.budget.next_chunk_end(kind, start, launch.ncell, launch.step, launch.cum)
    if launch.warm_work is not None:
        end = bounded_end(
            launch.cum,
            start,
            end,
            1,
            launch.warm_rate,
            context.budget.device_profile()[1],
            budget=context.budget,
            kind=launch.kind,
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
        end = bounded_end(launch.layer_work[1], start, end, 1, LAYER_FIRST_RATE, context.budget.device_profile()[1])
    if launch.ks and not launch.record:
        end = launch.split.ksplit_chunk(launch.kb, start, end)
    return end


def _launch_cell_ranges(context, launch, bundle):
    """Launch whole cells. The same argument binding serves a single grid and a series of chunks."""
    whole_grid = launch.mode == 'single' and launch.layer_work is None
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
            launch.metrics.charge(seconds)
        launch.metrics.finish_chunk(cells)
        start = stop


def _dispatch_fused(context, launch: SelectedKernels, bundle) -> Dispatch:
    """A fused pass can project in the cell kernel or queue rays and project after they finish."""
    first, phase = launch.first, launch.phase
    grid_y = launch.W // context.tile_width(launch.W, first, phase)
    block = (context.bs(first, launch.variant),)
    shared = context.shared_bytes(
        launch.W,
        phase,
        first=first,
        variant=launch.variant,
        boundary=launch.has_boundary,
        ray_limit=launch.ray_mode,
        ground_sh_l=launch.ground_sh_l,
    )
    cum = launch.warm_work
    kind = launch.kind
    if launch.ray_mode:
        cum = launch_budget.ray_work(bundle, context.xp, context.host, context.work_edges)
        kind += '_rays'
    elif cum is None and (launch.mode != 'single' or launch.layer_work is not None):
        if launch.mode == 'adaptive' or launch.requires_split:
            cum = launch_budget.cell_work(bundle, context.xp, context.host, context.work_edges)
    launch = Dispatch(**(vars(launch) | dict(kind=kind)), grid_y=grid_y, block=block, shared=shared, cum=cum)
    if not launch.ray_mode:
        _launch_cell_ranges(context, launch, bundle)
        return launch

    launch.metrics.report.update(
        gpu_seconds=launch.metrics.table_seconds,
        max_seconds=launch.metrics.table_max_seconds,
        max_cells=launch.ncell,
        max_rays=0,
    )
    queue = RayQueue(launch, bundle, context.budget, context.K, context.host)
    for span in launch.ray_spans or (None,):
        launch_ray_ranges(queue, cell_span=span)
        project_ray_ranges(queue, context.fl_project_kernel, cell_span=span)
    return launch


def _dispatch_transport(context, launch: SelectedKernels, bundle) -> SelectedKernels:
    first, phase = launch.first, launch.phase
    name = 'launch_first' if first else ('launch_warm', 'launch_ground', 'launch_query')[phase]
    with stage(name, device=True):
        launch.metrics.report = dict(chunks=0, gpu_seconds=0.0, max_seconds=0.0, max_cells=0)
        if launch.fast is not None:
            launch.executor.fast_vprod_launch(launch, bundle, launch.has_boundary)
        else:
            launch = _dispatch_fused(context, launch, bundle)
        if phase == QUERY and launch.metrics.table_seconds:
            launch.metrics.report['gpu_seconds'] += launch.metrics.table_seconds
            launch.metrics.report['max_seconds'] = max(
                launch.metrics.report['max_seconds'], launch.metrics.table_max_seconds
            )
        launch.metrics.report.update(
            kind=launch.kind,
            mode=launch.mode,
            cells=launch.ncell,
            profile=context.budget.launch_log['profile'],
            budget_seconds=context.budget.launch_log['budget_seconds'],
        )
        print('LAUNCH_REPORT ' + json.dumps(launch.metrics.report, allow_nan=False), flush=True)
    return launch


def _record_transport_clocks(context, launch, timed, begin, end):
    if timed or launch.section_buffer is not None:
        end.record()
        end.synchronize()
        cuda_seconds = float(launch.xp.cuda.get_elapsed_time(begin, end) / 1000)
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
