"""Solve a run's wavelengths in chunks and collect each chunk's source and radiance table.

A chunk goes through one of three paths. A standalone run solves and queries it in this process. A queued run
prepares it on the CPU first, then either holds the GPU token for the solve and the query, or sends it to the
persistent service. Queued tables are replayed on the CPU after the last chunk, without the GPU.
"""

import contextlib
import sys
import time
from collections import deque
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from ..atmosphere.components import check_external_optics, optics_table_hashes
from ..backends import vram_trace
from ..solve import configuration
from .geometry_lease import register_geometry
from .run_inputs import RunInputs, create_configured, create_cached
from .run_session import RunResources, configure_compile_cache
from .solve_worker import chunk_summary, phase, solve_chunk

if TYPE_CHECKING:
    from ..solve.engine_core import Solver


@dataclass(frozen=True)
class TableGrid:
    """Physical wavelengths (nm) and the observer axes (degrees) of the run's table."""

    wl: np.ndarray
    hs: np.ndarray
    el: np.ndarray
    az: np.ndarray


@dataclass(frozen=True)
class ChunkJob:
    """What stays the same for every wavelength chunk of a run."""

    args: object
    inputs: RunInputs
    grid: TableGrid
    waves: list[np.ndarray]  # physical wavelengths of each chunk
    held: RunResources
    persistent: bool
    trace: object

    @property
    def name(self):
        return self.inputs.name

    @property
    def queued(self):
        return bool(getattr(self.args, 'gpu_lock', None))


@dataclass(frozen=True)
class Chunk:
    """One chunk's solver, built on the CPU. `prepared` is its query plan when that was built ahead."""

    index: int
    waves: np.ndarray
    s: "Solver"
    scope: object
    prepared: dict | None = None

    @property
    def count(self):
        return len(self.waves)


@dataclass(frozen=True)
class ChunkSource:
    """Converged host source of one chunk. The last axis of `field` can include padded wavelengths."""

    index: int
    count: int
    field: np.ndarray
    stats: dict
    timings: dict
    seconds: float
    moment: np.ndarray | None = None
    trace: dict | None = None  # allocation summary of the persistent service


@dataclass(frozen=True)
class ChunkTable:
    values: np.ndarray
    first_order: np.ndarray | None


@dataclass(frozen=True)
class SolvedRun:
    """All chunks, with the last solver and the geometry they share.

    `tables` holds a ChunkTable per chunk, or for a queued run a DeferredTable that finish_tables replays.
    """

    s: "Solver"
    geometry: object
    sources: list
    tables: deque
    table_density: dict
    ksplit_decision: dict | None
    queued: bool
    persistent: bool  # solved by the queue's resident service
    query_seconds: float

    @property
    def fields(self):
        return [source.field[..., : source.count] for source in self.sources]

    @property
    def moments(self):
        return [source.moment for source in self.sources if source.moment is not None]


@dataclass(frozen=True)
class RunTables:
    """The joined radiance table and, when exported, its first-order chunks."""

    table: np.ndarray
    first_order: list[np.ndarray] | None
    query_seconds: float


def _build_chunk(job, index, *, prepare_table=False):
    """Build an independent solver, scope and query bundle using only fixed run inputs."""
    a, inputs, waves = job.args, job.inputs, job.waves[index]
    padded = configuration.kernel_wavelengths(waves, single_chunk=len(job.waves) == 1)
    if job.queued:
        phase(job.name, 'cpu_prepare_start', chunk=index)
    create = partial(
        create_configured,
        inputs.prepare / f'prepare_{index}',
        inputs.cfg,
        padded,
        'numpy' if job.queued else a.backend,
        inputs.state,
        a.block_size,
        geometry_cache=a.geometry_cache,
    )
    report = partial(phase, job.name, 'attach_cache', chunk=index)
    s, scope = create_cached(inputs.state, create, inputs.settings, report=report)
    check_external_optics(inputs.external_optics, optics_table_hashes(inputs.state, external_only=True, solver=s))
    return Chunk(index, waves, s, scope, _query_plan(job, s) if prepare_table else None)


def _query_plan(job, s):
    from .pipeline_tables import prepare_tables

    return prepare_tables(s, job.grid.hs, job.grid.el, job.grid.az, job.args.group, job.args.batch)


def _apply_device_limit(kernel):
    xp = kernel.xp
    if xp is not np:
        from ..backends.device_profile import apply_pool_limit

        apply_pool_limit(xp, kernel.device_settings)


def _ready_chunk(job, index, ahead, density, ksplit_decision):
    """Take the chunk prepared ahead, or build it now. Returns it with the density record of all chunks so far.

    The solver starts from the split decision of the previous chunk.
    """
    from ..atmosphere.density import chunk_metadata, evidence as profile_evidence

    if job.trace is not None:
        job.trace.chunk, job.trace.stage, job.trace.iteration = index, 'setup', None
    chunk = _build_chunk(job, index) if ahead is None else ahead.result()
    s, name = chunk.s, job.name
    density = chunk_metadata(s, chunk.waves, density)
    if ksplit_decision is not None:
        s.ksplit_decision = ksplit_decision

    def ksplit_fallback(decision):
        from ..foundation.host_limits import ksplit_fallback_warning

        phase(name, 'KSPLIT_FALLBACK', **decision)
        print(ksplit_fallback_warning(decision, name), file=sys.stderr, flush=True)

    s.kernel.split.ksplit_emit = ksplit_fallback

    phase(
        name,
        'profile',
        chunk=index,
        where='host',
        **profile_evidence(getattr(s, 'density_optics', None), s.kernel.profile_n),
    )
    _apply_device_limit(s.kernel)
    return chunk, density


def _chunk_geometry(job, chunk, geometry, started):
    """Lease and build the endpoints for the first chunk. Later chunks bind their solver to the same geometry."""
    from ..solve import ray_geometry as gm
    from ..solve.ray_geometry_cpu import prepare_cache

    if geometry is not None:
        geometry.s = chunk.s
        geometry.scope = chunk.scope
        return geometry

    a = job.args
    leased = register_geometry(chunk.s, chunk.scope, a.geometry_cache, a.geometry_layers)
    job.held.lease(leased)
    status = prepare_cache(leased, a.geometry_cache)
    if a.reduced:
        geometry = gm.filled_transient(chunk.s, chunk.scope)
    else:
        # host_geometry uses a shallow CPU view. Bind the actual CUDA solver.
        geometry = leased
        geometry.s = chunk.s
        geometry.prepare()
    phase(
        job.name,
        'geometry_done',
        cache=status.cache,
        seconds=time.monotonic() - started,
        signature=leased.stats['signature'],
        layers=a.geometry_layers,
        common=status.common,
        column=status.column,
        column_load=leased.stats.get('aerosol_column') if not a.reduced else None,
    )
    return geometry


def _report_source(job, index, stats, timings, seconds):
    phase(
        job.name,
        'source_done',
        chunk=index,
        evals=stats['evaluations'],
        seconds=seconds,
        **chunk_summary(stats, timings['solve_worker']),
    )


def _solve_source(job, chunk, geometry):
    """Solve in this process. The device field stays with the run's resources for the table query."""
    from ..solve.source_iteration import Solver

    s, held = chunk.s, job.held
    phase(job.name, 'source_start', chunk=chunk.index, wavelengths=chunk.count)
    if job.trace is not None:
        job.trace.stage = 'source'
    t = time.monotonic()
    solver = Solver(s, geometry, fixed_boxes=job.args.fixed_boxes)
    field, stats = solve_chunk(solver, job.args.max_eval, job.inputs.cfg['anderson_tol'])
    timings = solver.timings
    held.hold_source(solver, field)
    del solver, field
    s.kernel.sync()
    seconds = time.monotonic() - t
    _report_source(job, chunk.index, stats, timings, seconds)
    host = s.kernel.host(held.field)
    moment = None
    if held.solver.export_moment:
        # One extra apply() on the converged source: its radiance moments (4 coherency + K scalar SH) are consistent with
        # the source that table.npz is made from (the loop's last apply saw the pre-mixing iterate). Enabled by SOSFUSE2_EXPORT_MOMENT.
        held.solver.apply(held.field)
        moment = s.kernel.host(held.solver.last_moment)[..., : chunk.count].astype('f4')
    return ChunkSource(chunk.index, chunk.count, host, stats, timings, seconds, moment)


def _solve_standalone(job, chunk, geometry):
    """Solve and query one chunk. Only the endpoints are kept when a later chunk follows."""
    from ..outputs.radiance_table import interleaved_source, make_table
    from .pipeline_execution import release_device

    a, grid, s = job.args, job.grid, chunk.s
    source = _solve_source(job, chunk, geometry)
    s.ms = interleaved_source(source.field)
    if job.trace is not None:
        job.trace.stage, job.trace.iteration = 'table_transport', None
    t = time.monotonic()
    values, _ = make_table(s, source.field, grid.hs, grid.el, grid.az, a.group, a.batch)
    seconds = time.monotonic() - t
    first_order = s.first_order_table[..., : chunk.count] if job.inputs.cfg.get('export_first_order') else None
    phase(job.name, 'table_done', chunk=chunk.index, seconds=seconds)

    job.held.drop_source()
    if s.kernel.xp is np:
        s.kernel.constants.clear()
        s.kernel.device_constants.clear()
    else:
        release_device(s, geometry, reuse_endpoints=chunk.index + 1 < len(job.waves))
    return source, ChunkTable(values[..., : chunk.count], first_order), seconds


def _solve_queued(job, chunk, geometry, buffers, on_sent):
    """Finish the CPU preparation, then use the GPU through the queue's service or under its token."""
    from .pipeline_payload import prepare_geometry

    prepare_geometry(chunk.s, geometry, job.args.reduced)
    prepared = chunk.prepared if chunk.prepared is not None else _query_plan(job, chunk.s)
    if job.persistent:
        return _solve_in_service(job, chunk, geometry, prepared, buffers, on_sent)
    return _solve_with_token(job, chunk, geometry, prepared)


def _solve_in_service(job, chunk, geometry, prepared, buffers, on_sent):
    from .pipeline_execution import persistent_chunk
    from .pipeline_tables import DeferredTable

    def emit(name, event, **kwargs):
        # Benchmarks join events by chunk index, even when preparation and execution overlap.
        phase(name, event, **{'chunk': chunk.index, **kwargs})

    host, stats, timings, collected, seconds, query_seconds = persistent_chunk(
        chunk.s,
        geometry,
        prepared,
        job.args,
        job.name,
        emit,
        tol=job.inputs.cfg['anderson_tol'],
        shared=buffers,
        chunk=chunk.index,
        on_sent=on_sent,
        anderson_history=job.inputs.settings.anderson_history,
        root=job.inputs.service_root,
        key=job.inputs.service_key,
    )
    trace = timings.pop('vram_trace', None)
    deferred = DeferredTable.capture(chunk.index, chunk.count, chunk.s, prepared, collected)
    chunk.s.kernel.constants.clear()
    _report_source(job, chunk.index, stats, timings, seconds)
    phase(job.name, 'table_transport_done', chunk=chunk.index, seconds=query_seconds)
    source = ChunkSource(chunk.index, chunk.count, host, stats, timings, seconds, trace=trace)
    return source, deferred, query_seconds


def _solve_with_token(job, chunk, geometry, prepared):
    from .pipeline_execution import GpuToken
    from .pipeline_payload import promote_solver
    from .pipeline_tables import DeferredTable, evaluate_tables

    a, s, held = job.args, chunk.s, job.held
    phase(job.name, 'cpu_prepare_done', chunk=chunk.index, cuda_imported='cupy' in sys.modules)
    held.take_gpu(GpuToken(a.gpu_lock, job.name, phase), s, geometry)
    configure_compile_cache(a, job.inputs.settings)
    promote_solver(s, geometry, a.backend, a.block_size, a.threads)
    _apply_device_limit(s.kernel)

    source = _solve_source(job, chunk, geometry)
    if job.trace is not None:
        job.trace.stage, job.trace.iteration = 'table_transport', None
    t = time.monotonic()
    collected = evaluate_tables(s, held.field, prepared)
    seconds = time.monotonic() - t
    deferred = DeferredTable.capture(chunk.index, chunk.count, s, prepared, collected)
    phase(job.name, 'table_transport_done', chunk=chunk.index, seconds=seconds)
    held.release_gpu()
    return source, deferred, seconds


def solve_wavelength_chunks(a, inputs, grid, held):
    """Solve every chunk in order. The persistent service lets the next chunk be prepared during the current solve."""
    from concurrent.futures import ThreadPoolExecutor
    from .pipeline_ipc import geometry_buffers

    job = ChunkJob(
        args=a,
        inputs=inputs,
        grid=grid,
        waves=configuration.wavelength_chunks(grid.wl),
        held=held,
        persistent=inputs.service_root is not None,
        trace=vram_trace.current.get(),
    )
    phase(job.name, 'geometry_start')
    started = time.monotonic()
    geometry = density = decision = None
    sources, tables, query_seconds = [], deque(), 0.0

    share = job.persistent and a.backend == 'cupy' and not a.reduced and len(job.waves) > 1
    with contextlib.ExitStack() as stack:
        buffers = stack.enter_context(geometry_buffers(inputs.service_root)) if share else None
        pool = ThreadPoolExecutor(max_workers=1) if share else None
        if pool is not None:
            stack.callback(pool.shutdown, wait=True, cancel_futures=True)
        ahead = None

        def prepare_next():
            nonlocal ahead
            if index + 1 < len(job.waves):
                ahead = pool.submit(_build_chunk, job, index + 1, prepare_table=True)

        for index in range(len(job.waves)):
            chunk, density = _ready_chunk(job, index, ahead, density, decision)
            ahead = None
            geometry = _chunk_geometry(job, chunk, geometry, started)
            if job.queued:
                on_sent = prepare_next if pool is not None else None
                source, table, seconds = _solve_queued(job, chunk, geometry, buffers, on_sent)
            else:
                source, table, seconds = _solve_standalone(job, chunk, geometry)
            chunk = replace(chunk, prepared=None)  # free the query plan before the next chunk is taken
            decision = source.timings.get('ksplit', decision)
            sources.append(source)
            tables.append(table)
            query_seconds += seconds
    return SolvedRun(
        s=chunk.s,
        geometry=geometry,
        sources=sources,
        tables=tables,
        table_density=density,
        ksplit_decision=decision,
        queued=job.queued,
        persistent=job.persistent and job.queued,
        query_seconds=query_seconds,
    )


def _replay_table(name, batch, export_first_order):
    t = time.monotonic()
    table = batch.replay()
    seconds = time.monotonic() - t
    first_order = batch.observer.first_order_table[..., : batch.count] if export_first_order else None
    phase(name, 'table_done', chunk=batch.index, seconds=seconds, deferred_replay=True)
    return ChunkTable(table[..., : batch.count], first_order), seconds


def finish_tables(name, solved, *, export_first_order):
    """Join the chunk tables, replaying the deferred ones of a queued run. Empties `solved.tables`."""
    if solved.ksplit_decision is not None:
        phase(name, 'ksplit', decision=solved.ksplit_decision)
    parts, query_seconds = [], solved.query_seconds
    if solved.queued:
        phase(name, 'cpu_finalize_start')
    while solved.tables:
        part = solved.tables.popleft()
        if solved.queued:
            part, seconds = _replay_table(name, part, export_first_order)
            query_seconds += seconds
        parts.append(part)
    table = np.concatenate([part.values for part in parts], axis=-1)
    if not np.isfinite(table).all():
        raise RuntimeError('E_TABLE_FINITE')
    return RunTables(table, [part.first_order for part in parts] if export_first_order else None, query_seconds)
