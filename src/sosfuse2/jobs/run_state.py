#!/usr/bin/env python3
"""Solve one atmospheric state and write its radiance table.

The state named by --id (default clear_34) is read from --states and solved under the work root (default ./work).
There the table and its record are out/<name>/table.npz and out/<name>/meta.json, and the source field is
tmp/<name>/source.npz; <name> is the state id unless --out-name gives another. The default backend, auto, is CuPy
on a machine with a visible CUDA device and NumPy elsewhere; the NumPy backend always solves the reduced grid. Every
argument is optional. docs/ENVIRONMENT.md describes the options shared with the queue and the environment variables.
"""

# Internals: v2 numerical path with v3 identities, cooperative cache leases and phase events.

from collections import deque
import contextlib
import fcntl
import hashlib
import os
import re
import shutil
import sys
import threading
import time
from functools import partial, wraps

from sosfuse2.backends import vram_trace

from . import run_options
from .run_options import (
    DEFAULT_ID as DEFAULT_ID,
    DEFAULT_WORK_ROOT as DEFAULT_WORK_ROOT,
    POOL_WORKER_ENV as POOL_WORKER_ENV,
    THREAD_ENV as _THREAD_ENV,
    bound_pool_workers as _bound_pool_workers,  # noqa: F401 - kept for callers of the original module
    pool_limit as _pool_limit,
    thread_env_before_numpy as _thread_env_before_numpy,
)


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    _thread_env_before_numpy(sys.argv[1:], os.environ)


# Keep imports that can load NumPy below the BLAS preflight.
from ..atmosphere.components import (
    physics,
    optics_state,
    canonical_state,
    optics_table_hashes,
    check_external_optics,
    external_optics_manifest,
)
from ..foundation.content_identity import (
    ACCEPTED_SOURCES as ACCEPTED_SOURCES,
    HOST_MODULES as HOST_MODULES,
    DATA_ASSETS as DATA_ASSETS,
    package_hashes as package_hashes,
    package_info as package_info,
)
from ..precompute import attach_cache
from ..precompute.attach_cache import attach_lock_name as attach_lock_name
from sosfuse2.solve import build, configuration
from sosfuse2.solve.build import SUN_SCALE

# Names that moved to solve/configuration.py stay importable from run_state for existing callers.
from sosfuse2.solve.configuration import (  # noqa: F401
    RECORD_FORMAT,
    ANDERSON_TOLERANCE,
    AUTO_FLAGS,
    CHI_STEPS_DEG,
    H_REFINE_ALIASES,
    SH_L,
    _H_RULE,
    _chi_window,
    effective_state,
    effective_tol,
    execution_domain,
    extra_record,
    grid_metadata,
    height_rule,
    kernel_settings,
    parse_elevations,
    read_states,
    refined_chi,
    refined_heights,
    refraction_metadata,
    resolve_settings,
    settings_for,
)
from . import run_metadata, run_storage as storage
from .run_metadata import signed_record as signed_record
from .solve_worker import chunk_summary, phase, solve_chunk

# Names that moved to jobs/run_storage.py stay importable from run_state for existing callers.
from .run_storage import FirstOrderConflict, atomic_json, enable_spectral_previews, output_identity_message, verify_pack  # noqa: F401


def create_configured(
    output, cfg, wavelengths, backend, state, block_size=128, geometry_cache=None, *, share_sun_geometry=True
):
    """Build a state solver using the runner's current solar column resolution."""
    return build.create_configured(
        output,
        cfg,
        wavelengths,
        backend,
        state,
        block_size,
        geometry_cache,
        share_sun_geometry=share_sun_geometry,
        sun_scale=SUN_SCALE,
    )


@contextlib.contextmanager
def lease_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.v3-leases.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (ValueError, OverflowError):
        return False


def register_geometry(s, scope, root, layers=1):
    from sosfuse2.solve.ray_geometry_cpu import host_geometry

    # A stable parent lock protects constructor mkdir, marker registration and deletion.
    with lease_lock(root):
        g = host_geometry(s, scope, root, layers)
        users = g.cache / 'users'
        users.mkdir(exist_ok=True)
        (users / str(os.getpid())).write_text('v3\n')
    return g


def release_geometry(root, cache, success, keep=False):
    with lease_lock(root):
        # Only the exact registered endpoint directory may be removed.
        if (
            cache.parent.resolve() != root.resolve()
            or not re.fullmatch('endpoints_[0-9a-f]{20}', cache.name)
            or cache.is_symlink()
        ):
            raise RuntimeError('E_CACHE_TARGET: refusing unowned cache path')
        if not cache.exists():
            return dict(geometry_cache_removed=False, reason='already_absent')
        users = cache / 'users'
        (users / str(os.getpid())).unlink(missing_ok=True)
        live = []
        for marker in users.iterdir():
            if marker.name.isdecimal() and alive(marker.name):
                live.append(marker.name)
            elif marker.name.isdecimal():
                marker.unlink()
            else:
                live.append(marker.name)  # unknown marker: fail closed
        reason = 'failed_attempt' if not success else 'keep_geometry' if keep else 'active_users' if live else 'removed'
        if reason == 'removed':
            try:
                shutil.rmtree(cache)
            except OSError:
                return dict(geometry_cache_removed=False, reason='E_CACHE_REMOVE_FAILED')
        return dict(geometry_cache_removed=reason == 'removed', reason=reason)


def geometry_only(a):
    # This entry point never selects a CUDA backend or constructs a fused Solver.
    _set_run_threads(a)

    if a.polarization_model != 'depolarizing':
        raise RuntimeError(
            'E_UNSUPPORTED_POL_MODEL: sosfuse2 solve/source_solver.py and backends/kernel/ have no preserving aerosol tensor transport'
        )
    if a.lease_pid is not None and (a.lease_pid < 1 or a.lease_pid == os.getpid() or not alive(str(a.lease_pid))):
        raise RuntimeError('E_PREFETCH_LEASE_PID')
    state, cfg = configuration.state_settings(a, geometry_only=True, resolve=resolve_settings)
    name = a.out_name or a.id
    output = a.work_root / 'prefetch' / name
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.geometry-only.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('E_PREFETCH_BUSY') from exc
        _prefetch_geometry(a, output, name, state, cfg)


def _prefetch_geometry(a, output, name, state, cfg):
    """Publish the ready record and transfer the temporary lease while holding the prefetch lock."""
    import numpy as np
    from ..foundation.host_limits import monitor
    from ..solve.ray_geometry_cpu import prepare_cache

    ready = output / 'geometry_ready.json'
    ready.unlink(missing_ok=True)
    stop = threading.Event()
    threading.Thread(target=monitor, args=(stop, a.rss_gb * 1e9), daemon=True).start()
    leased = None
    transferred = False
    started = time.monotonic()
    try:
        phase(name, 'geometry_start', geometry_only=True)
        # The endpoint columns need this grid and quadrature, but only one wavelength.
        create = partial(
            create_configured,
            output / 'prepare',
            cfg,
            np.array([cfg['wavelengths_nm'][0]]),
            'numpy',
            state,
            geometry_cache=a.geometry_cache,
        )
        s, scope = attach_cache.cached(state, create)
        leased = register_geometry(s, scope, a.geometry_cache, a.geometry_layers)
        status = prepare_cache(leased, a.geometry_cache)
        if 'cupy' in sys.modules:
            raise RuntimeError('E_PREFETCH_CUDA_IMPORTED')
        with lease_lock(a.geometry_cache):
            if a.lease_pid is not None:
                if not alive(str(a.lease_pid)):
                    raise RuntimeError('E_PREFETCH_PARENT_GONE')
                (leased.cache / 'users' / str(a.lease_pid)).write_text('v3-prefetch\n')
            try:
                atomic_json(
                    ready,
                    dict(
                        id=a.id,
                        out_name=name,
                        cache=str(leased.cache),
                        signature=leased.stats['signature'],
                        lease_pid=a.lease_pid,
                        cuda_imported=False,
                        settings=cfg,
                        seconds=time.monotonic() - started,
                        layers=a.geometry_layers,
                        common=status.common,
                        column=status.column,
                        column_path=str(leased.column_path(leased.s.kernel.height)) if status.column else None,
                    ),
                )
            except BaseException:
                if a.lease_pid is not None:
                    (leased.cache / 'users' / str(a.lease_pid)).unlink(missing_ok=True)
                raise
            (leased.cache / 'users' / str(os.getpid())).unlink(missing_ok=True)
            transferred = True
        phase(
            name,
            'geometry_done',
            geometry_only=True,
            cache=status.cache,
            seconds=time.monotonic() - started,
            signature=leased.stats['signature'],
            layers=a.geometry_layers,
            common=status.common,
            column=status.column,
        )
    finally:
        try:
            if leased is not None and not transferred:
                release_geometry(a.geometry_cache, leased.cache, False, True)
        finally:
            stop.set()


def trace_state(func):
    @wraps(func)
    def wrapped(a):
        if not vram_trace.enabled(a.backend):
            return func(a)
        with vram_trace.session(a.out_name or a.id, phase):
            return func(a)

    return wrapped


class _StateRun:
    """Resolve a job once, before taking the output lock or starting any work."""

    def __init__(self, a, *, reuse_source):
        self.state, self.cfg = configuration.state_settings(a, resolve=resolve_settings)
        self.name = a.out_name or a.id
        self.derived = extra_record(self.cfg, a.extra_elevations, a.source_out_name) if reuse_source else None
        self.numerical_environment = configuration.numerical_environment('query' if reuse_source else 'solve-and-query')
        if not reuse_source and a.backend == 'cupy':
            _preflight_device(self.state)
        self.signature, self.hashes = signed_record(
            self.state, self.cfg, a.backend, a.reduced, a.polarization_model, self.derived
        )
        self.external_optics = external_optics_manifest(self.hashes)
        self.out = a.work_root / 'out' / self.name
        self.prepare = a.work_root / 'tmp' / self.name
        self.meta_path = self.out / 'meta.json'
        if reuse_source:
            if self.name == a.source_out_name:
                raise ValueError('E_EXTRA_SOURCE: output must differ from source')
            self.src_out = a.work_root / 'out' / a.source_out_name
            self.src = a.work_root / 'tmp' / a.source_out_name / 'source.npz'

        # The cleanup path must also work before the first chunk is ready.
        self.token = None
        self.geometry = None
        self.leased = None
        self.released = False


def _check_run_options(a):
    from ..atmosphere.components import production_only

    production_only()
    if a.polarization_model == 'preserving':
        raise RuntimeError(
            'E_UNSUPPORTED_POL_MODEL: fused depolarizing HG only; sosfuse2 solve/source_solver.py and backends/kernel/ need a preserving tensor transport'
        )
    if not shutil.which('zstd'):
        raise RuntimeError('E_ZSTD_MISSING: install zstd (required by pack and verify)')
    if (
        os.environ.get('SOS_PERSISTENT_ROOT')
        and getattr(a, 'gpu_lock', None)
        and os.environ.get('SOSFUSE2_EXPORT_MOMENT') == '1'
    ):
        # persistent_chunk() never reaches the moment export further down: refuse instead of silently writing no moment.npz
        raise RuntimeError(
            'E_EXPORT_MOMENT_PERSISTENT: SOSFUSE2_EXPORT_MOMENT=1 is not supported by the persistent queue; run without --persistent'
        )


def _set_run_threads(a):
    for k in _THREAD_ENV:
        os.environ[k] = str(a.threads)


def _preflight_device(state):
    # Refuse a first light the device profile cannot split, before any geometry or CPU preparation (split profile, C2 8.6 s).
    from sosfuse2.backends.device_profile import select, smi_device_name, first_light_split_error
    from sosfuse2.backends.flags import default_flags
    from sosfuse2.atmosphere.stratosphere import tau_of

    pname, profile, _ = select(smi_device_name())
    err = first_light_split_error(default_flags(), tau_of(state) > 0, pname, profile)
    if err:
        raise RuntimeError(err)


@contextlib.contextmanager
def _locked_run(a, *, reuse_source=False):
    """Validate under the exclusive output lock and unwind all resources before unlocking."""
    from ..foundation.host_limits import monitor

    job = _StateRun(a, reuse_source=reuse_source)
    job.out.mkdir(parents=True, exist_ok=True)
    with storage.output_lock(job.out):
        job.prepare.mkdir(parents=True, exist_ok=True)
        optics = optics_state(job.state)
        storage.check_output(job.out, job.signature, optics)
        job.started = time.monotonic()
        job.stop = threading.Event()
        threading.Thread(target=monitor, args=(job.stop, a.rss_gb * 1e9), daemon=True).start()
        try:
            yield job, optics
        finally:
            _release_run_resources(job, a)


def _configure_cache(a):
    from ..backends.compile_cache import configure, default_root

    configure(default_root(a.work_root), a.backend, a.block_size)


def _prepare_run_grid(job, a):
    from ..outputs.radiance_table import restored_axes

    job.pipeline_lock = getattr(a, 'gpu_lock', None)
    job.pending_tables = deque()
    job.solver = job.field = None
    job.persistent = bool(os.environ.get('SOS_PERSISTENT_ROOT'))
    if not job.pipeline_lock:
        _configure_cache(a)
    os.environ['CUDA_CACHE_PATH'] = str(job.prepare / 'cuda_driver_cache')
    job.wl, job.hs, job.el, job.az = restored_axes(job.cfg)
    job.tables = []
    job.first_tables = []
    job.fields = []
    job.moments = []
    job.stats_all = []
    job.timings = []
    job.trace = vram_trace.current.get()
    job.service_traces = []
    job.source_seconds = job.query_seconds = 0.0
    job.ksplit_decision = None


def _build_chunk_inputs(job, a, index, chunk, *, prepare_table=False):
    """Build an independent solver, scope and query bundle using only fixed run inputs."""
    padded = configuration.kernel_wavelengths(chunk, single_chunk=len(job.chunks) == 1)
    if job.pipeline_lock:
        phase(job.name, 'cpu_prepare_start', chunk=index)
    create = partial(
        create_configured,
        job.prepare / f'prepare_{index}',
        job.cfg,
        padded,
        'numpy' if job.pipeline_lock else a.backend,
        job.state,
        a.block_size,
        geometry_cache=a.geometry_cache,
    )
    report = partial(phase, job.name, 'attach_cache', chunk=index)
    s, scope = attach_cache.cached(job.state, create, report=report)
    check_external_optics(job.external_optics, optics_table_hashes(job.state, external_only=True, solver=s))
    table = None
    if prepare_table:
        from .pipeline_tables import prepare_tables

        table = prepare_tables(s, job.hs, job.el, job.az, a.group, a.batch)
    return s, scope, table


def _apply_device_limit(xp):
    import numpy as np

    if xp is not np:
        from ..backends.device_profile import apply_pool_limit

        apply_pool_limit(xp)


def _prepare_wavelength_chunk(job, a, inputs=None):
    from ..atmosphere.density import chunk_metadata, evidence as profile_evidence

    if job.trace is not None:
        job.trace.chunk, job.trace.stage, job.trace.iteration = job.index, 'setup', None
    job.s, job.scope, job.prepared_table = (
        _build_chunk_inputs(job, a, job.index, job.chunk) if inputs is None else inputs.result()
    )
    job.table_density = chunk_metadata(job.s, job.chunk, job.table_density)
    if job.ksplit_decision is not None:
        job.s.ksplit_decision = job.ksplit_decision

    name = job.name

    def ksplit_fallback(decision):
        from sosfuse2.foundation.host_limits import ksplit_fallback_warning

        phase(name, 'KSPLIT_FALLBACK', **decision)
        print(ksplit_fallback_warning(decision, name), file=sys.stderr, flush=True)

    job.s.kernel.split.ksplit_emit = ksplit_fallback

    phase(
        job.name,
        'profile',
        chunk=job.index,
        where='host',
        **profile_evidence(getattr(job.s, 'density_optics', None), job.s.kernel.profile_n),
    )
    _apply_device_limit(job.s.kernel.xp)
    return len(job.chunk)


def _prepare_chunk_geometry(job, a):
    from ..solve import ray_geometry as gm
    from ..solve.ray_geometry_cpu import prepare_cache

    if job.geometry is None:
        job.leased = register_geometry(job.s, job.scope, a.geometry_cache, a.geometry_layers)
        status = prepare_cache(job.leased, a.geometry_cache)
        if a.reduced:
            job.geometry = gm.filled_transient(job.s, job.scope)
        else:
            # host_geometry uses a shallow CPU view. Bind the actual CUDA solver.
            job.geometry = job.leased
            job.geometry.s = job.s
            job.geometry.prepare()
        phase(
            job.name,
            'geometry_done',
            cache=status.cache,
            seconds=time.monotonic() - job.geometry_start,
            signature=job.leased.stats['signature'],
            layers=a.geometry_layers,
            common=status.common,
            column=status.column,
            column_load=job.leased.stats.get('aerosol_column') if not a.reduced else None,
        )
    else:
        job.geometry.s = job.s
        job.geometry.scope = job.scope


def _record_chunk_stats(job, stats, timings, seconds):
    """Carry a split decision into the next chunk, including a prefetched one."""
    job.ksplit_decision = timings.get('ksplit', job.ksplit_decision)
    job.source_seconds += seconds
    job.stats_all.append(stats)
    job.timings.append(timings)
    phase(
        job.name,
        'source_done',
        chunk=job.index,
        evals=stats['evaluations'],
        seconds=seconds,
        **chunk_summary(stats, timings['solve_worker']),
    )


def _solve_chunk_source(job, a, count):
    from ..solve.source_iteration import Solver
    from ..outputs.radiance_table import interleaved_source

    phase(job.name, 'source_start', chunk=job.index, wavelengths=count)
    if job.trace is not None:
        job.trace.stage = 'source'
    t = time.monotonic()
    job.solver = Solver(job.s, job.geometry, fixed_boxes=a.fixed_boxes)
    job.field, stats = solve_chunk(job.solver, a.max_eval, job.cfg['anderson_tol'])
    job.s.kernel.sync()
    sec = time.monotonic() - t
    _record_chunk_stats(job, stats, job.solver.timings, sec)
    job.host = job.s.kernel.host(job.field)
    job.fields.append(job.host[..., :count])
    if os.environ.get('SOSFUSE2_EXPORT_MOMENT') == '1':
        # One extra apply() on the converged source: its radiance moments (4 coherency + K scalar SH) are consistent with
        # the source that table.npz is made from (the loop's last apply saw the pre-mixing iterate). Enabled by SOSFUSE2_EXPORT_MOMENT.
        job.solver.apply(job.field)
        job.moments.append(job.s.kernel.host(job.solver.last_moment)[..., :count].astype('f4'))
    if not job.pipeline_lock:
        job.s.ms = interleaved_source(job.host)


def _release_chunk_buffers(job):
    """Standalone solves reuse only the endpoints when a later chunk follows."""
    import numpy as np
    from .pipeline_execution import release_device

    job.solver = job.field = job.host = None
    kernel = job.s.kernel
    if kernel.xp is np:
        kernel.constants.clear()
        kernel.device_constants.clear()
    else:
        release_device(job.s, job.geometry, reuse_endpoints=job.index + 1 < len(job.chunks))


def _release_gpu_token(job):
    """Wait for CUDA work and drop state buffers before unlocking, also on a failed solve."""
    from .pipeline_execution import release_device

    token = job.token
    if token is None:
        return
    job.solver = job.field = job.host = None
    try:
        release_device(job.s, job.geometry)
    finally:
        job.token = None
        token.release()


def _defer_table(job, collected, count):
    from .pipeline_tables import DeferredTable

    pending = DeferredTable.capture(job.index, count, job.s, job.prepared_table, collected)
    job.pending_tables.append(pending)
    job.prepared_table = None


def _collect_chunk_table(job, a, count):
    from ..outputs.radiance_table import make_table
    from .pipeline_tables import evaluate_tables

    if job.trace is not None:
        job.trace.stage, job.trace.iteration = 'table_transport', None
    t = time.monotonic()
    if job.pipeline_lock:
        collected = evaluate_tables(job.s, job.field, job.prepared_table)
        sec = time.monotonic() - t
        job.query_seconds += sec
        _defer_table(job, collected, count)
        phase(job.name, 'table_transport_done', chunk=job.index, seconds=sec)
        _release_gpu_token(job)
        return

    table, _ = make_table(job.s, job.host, job.hs, job.el, job.az, a.group, a.batch)
    sec = time.monotonic() - t
    job.query_seconds += sec
    job.tables.append(table[..., :count])
    if job.cfg.get('export_first_order'):
        job.first_tables.append(job.s.first_order_table[..., :count])
    phase(job.name, 'table_done', chunk=job.index, seconds=sec)
    _release_chunk_buffers(job)


def _send_persistent_chunk(job, a, count, on_sent):
    from .pipeline_execution import persistent_chunk

    def emit(name, event, **kwargs):
        # Benchmarks join events by chunk index, even when preparation and execution overlap.
        phase(name, event, **{'chunk': job.index, **kwargs})

    host, stats, timing, collected, sec, qsec = persistent_chunk(
        job.s,
        job.geometry,
        job.prepared_table,
        a,
        job.name,
        emit,
        tol=job.cfg['anderson_tol'],
        shared=job.geometry_buffers,
        on_sent=on_sent,
    )
    if job.trace is not None:
        job.service_traces.append(timing.pop('vram_trace'))
    job.fields.append(host[..., :count])
    job.query_seconds += qsec
    _defer_table(job, collected, count)
    job.s.kernel.constants.clear()
    _record_chunk_stats(job, stats, timing, sec)
    phase(job.name, 'table_transport_done', chunk=job.index, seconds=qsec)


def _prepare_pipeline_chunk(job, a, count, on_sent=None):
    """Return true when the persistent service has already solved and queried this chunk."""
    from .pipeline_execution import GpuToken
    from .pipeline_payload import prepare_geometry, promote_solver
    from .pipeline_tables import prepare_tables

    prepare_geometry(job.s, job.geometry, a.reduced)
    if job.prepared_table is None:
        job.prepared_table = prepare_tables(job.s, job.hs, job.el, job.az, a.group, a.batch)
    if job.persistent:
        _send_persistent_chunk(job, a, count, on_sent)
        return True

    phase(job.name, 'cpu_prepare_done', chunk=job.index, cuda_imported='cupy' in sys.modules)
    job.token = GpuToken(job.pipeline_lock, job.name, phase)
    job.token.acquire()
    _configure_cache(a)
    promote_solver(job.s, job.geometry, a.backend, a.block_size, a.threads)
    _apply_device_limit(job.s.kernel.xp)
    return False


def _solve_wavelength_chunks(job, a):
    from concurrent.futures import ThreadPoolExecutor
    from .pipeline_ipc import geometry_buffers

    phase(job.name, 'geometry_start')
    job.geometry_start = time.monotonic()
    job.chunks = configuration.wavelength_chunks(job.wl)
    job.table_density = None

    share = job.persistent and a.backend == 'cupy' and not a.reduced and len(job.chunks) > 1
    with contextlib.ExitStack() as stack:
        job.geometry_buffers = stack.enter_context(geometry_buffers()) if share else None
        pool = ThreadPoolExecutor(max_workers=1) if share else None
        if pool is not None:
            stack.callback(pool.shutdown, wait=True, cancel_futures=True)
        pending = None

        def prepare_next():
            nonlocal pending
            index = job.index + 1
            if index < len(job.chunks):
                pending = pool.submit(_build_chunk_inputs, job, a, index, job.chunks[index], prepare_table=True)

        for job.index, job.chunk in enumerate(job.chunks):
            count = _prepare_wavelength_chunk(job, a, pending)
            pending = None
            _prepare_chunk_geometry(job, a)
            if job.pipeline_lock and _prepare_pipeline_chunk(
                job, a, count, on_sent=prepare_next if pool is not None else None
            ):
                continue
            _solve_chunk_source(job, a, count)
            _collect_chunk_table(job, a, count)


def _finish_chunk_tables(job):
    import numpy as np

    if job.ksplit_decision is not None:
        phase(job.name, 'ksplit', decision=job.ksplit_decision)
    if job.pipeline_lock:
        phase(job.name, 'cpu_finalize_start')
        while job.pending_tables:
            batch = job.pending_tables.popleft()
            t = time.monotonic()
            table = batch.replay()
            sec = time.monotonic() - t
            job.query_seconds += sec
            job.tables.append(table[..., : batch.count])
            if job.cfg.get('export_first_order'):
                job.first_tables.append(batch.observer.first_order_table[..., : batch.count])
            phase(job.name, 'table_done', chunk=batch.index, seconds=sec, deferred_replay=True)
            del batch
    job.table = np.concatenate(job.tables, axis=-1)
    job.tables.clear()
    if not np.isfinite(job.table).all():
        raise RuntimeError('E_TABLE_FINITE')


def _pack_verified_output(job, a):
    storage.pack_output(job.out, a.work_root / 'pack', job.started, job.signature, verify=verify_pack)
    # layers=2: the common layer is shared by every state; never removed by a worker.
    result = release_geometry(a.geometry_cache, job.leased.cache, True, a.keep_geometry or a.geometry_layers == 2)
    job.released = True
    storage.update_metadata(job.meta_path, result)
    phase(job.name, 'geometry_cleanup', **result)
    # Repack once so archived meta records the actual post-verification deletion result.
    # This attempt's first pack and verification completed; its previews are ready.
    pack = storage.pack_output(
        job.out, a.work_root / 'pack', job.started, job.signature, verify=verify_pack, reuse_previews=True
    )
    phase(job.name, 'pack_done', bytes=pack.stat().st_size, **run_metadata.table_mode(a), **result)
    if job.pipeline_lock:
        phase(job.name, 'cpu_finalize_done')


def _release_run_resources(job, a):
    # Unwind in reverse order. Even a driver error must end the lease and watchdog.
    with contextlib.ExitStack() as resources:
        resources.callback(job.stop.set)
        if job.leased is not None and not job.released:
            resources.callback(release_geometry, a.geometry_cache, job.leased.cache, False, a.keep_geometry)
        if job.token is not None:
            resources.callback(_release_gpu_token, job)


@trace_state
def run(a):
    """Solve all chunks and publish the source and tables under one output lock."""
    _check_run_options(a)
    _set_run_threads(a)
    with _locked_run(a) as (job, optics):
        _prepare_run_grid(job, a)
        _solve_wavelength_chunks(job, a)
        _finish_chunk_tables(job)
        record = dict(
            state=canonical_state(job.state),
            anderson_tol=job.stats_all[0]['tolerance'],
            external_optics_sha256=job.external_optics,
            settings=job.cfg,
            backend=a.backend,
            polarization_model=a.polarization_model,
        )
        first_meta = storage.write_run_arrays(
            job.out,
            job.prepare,
            job.table,
            job.wl,
            job.hs,
            job.el,
            job.az,
            h=job.s.geo.h,
            chi=job.s.geo.chi,
            fields=job.fields,
            moments=job.moments,
            order=job.s.kernel.L,
            physical=physics(),
            optics=optics,
            record=record,
            first_tables=job.first_tables if job.cfg.get('export_first_order') else None,
        )
        atomic_json(job.meta_path, run_metadata.solved(job, a, first_meta, optics))
        _pack_verified_output(job, a)


def _create_extra_solver(job, a, index):
    waves = configuration.kernel_wavelengths(job.chunks[index], single_chunk=len(job.chunks) == 1)
    start = time.monotonic()
    job.s, job.scope = create_configured(
        job.prepare / f'prepare_{index}',
        job.cfg,
        waves,
        a.backend,
        job.state,
        a.block_size,
        geometry_cache=a.geometry_cache,
    )
    job.create_seconds += time.monotonic() - start


def _load_extra_source(job, a, optics):
    """Check the original run under its shared lock before querying any new rows."""
    import numpy as np
    from ..atmosphere.stratosphere import computed_metadata
    from ..outputs import radiance_table

    phase(job.name, 'source_reuse_start', source_out_name=a.source_out_name)
    expected = dict(
        complete=True,
        record_format=RECORD_FORMAT,
        physics=physics(),
        id=a.id,
        settings=job.cfg,
        backend=a.backend,
        polarization_model=a.polarization_model,
        mode='reduced-validation' if a.reduced else 'full',
        code_hashes=job.hashes,
    )
    job.source_meta = storage.read_source_metadata(job.src_out, job.src, optics, expected)
    job.wl = np.asarray(job.cfg['wavelengths_nm'])
    job.hs = np.asarray(job.derived['table_elevations'])
    job.el, job.az = radiance_table.view_axes(job.cfg['view_shape'])
    job.chunks = configuration.wavelength_chunks(job.wl)
    job.create_seconds = 0.0
    _create_extra_solver(job, a, 0)
    job.optical_meta = computed_metadata(job.state, getattr(job.s, 'strato', None))
    keys = ('parameters_requested', 'parameters_computed', 'stratosphere')
    if any(job.source_meta.get(k) != job.optical_meta[k] for k in keys):
        raise RuntimeError('E_EXTRA_SOURCE: requested/computed optical state differs')

    # Read and fingerprint the same snapshot without a second archive-sized allocation.
    with job.src.open('rb') as snapshot:
        full = radiance_table.load_source(
            snapshot, job.s, job.wl, settings=job.cfg, backend=a.backend, full_settings=True
        )
        snapshot.seek(0)
        job.source_sha = hashlib.file_digest(snapshot, 'sha256').hexdigest()
    phase(job.name, 'source_reuse_done', seconds=time.monotonic() - job.started, source_sha256=job.source_sha)
    return full


def _query_extra_table(job, a, optics):
    """Reuse the first solver from the source check and validate each remaining chunk."""
    import numpy as np
    from ..atmosphere.density import chunk_metadata
    from ..outputs import radiance_table

    full = _load_extra_source(job, a, optics)
    tables = []
    job.first_tables = []
    job.query_seconds = 0.0
    job.table_density = None
    start = 0
    for index, chunk in enumerate(job.chunks):
        trace = vram_trace.current.get()
        if trace is not None:
            trace.chunk, trace.stage = index, 'table_transport'
        if index:
            _create_extra_solver(job, a, index)
        s = job.s
        check_external_optics(job.external_optics, optics_table_hashes(job.state, external_only=True, solver=s))
        job.table_density = chunk_metadata(s, chunk, job.table_density)
        if index == len(job.chunks) - 1 and job.source_meta.get('density') != job.table_density:
            raise RuntimeError('E_EXTRA_SOURCE: density profile differs')

        count = len(chunk)
        field = radiance_table.source_field(full, start, count, s.W)
        start += count
        s.ms = radiance_table.interleaved_source(field)
        t = time.monotonic()
        part, _ = radiance_table.make_table(s, field, job.hs, job.el, job.az, a.group, a.batch)
        seconds = time.monotonic() - t
        job.query_seconds += seconds
        tables.append(part[..., :count])
        if job.cfg.get('export_first_order'):
            job.first_tables.append(s.first_order_table[..., :count])
        phase(job.name, 'table_done', chunk=index, seconds=seconds, rows=len(job.hs))
        if len(job.chunks) > 1:
            s.kernel.constants.clear()
            s.kernel.device_constants.clear()

    job.table = np.concatenate(tables, axis=-1)
    if not np.isfinite(job.table).all():
        raise RuntimeError('E_TABLE_FINITE')


@trace_state
def run_extra(a):
    """Build rows at extra solar elevations from a stored source, without a new solve."""
    from ..atmosphere.components import production_only

    production_only()
    if not shutil.which('zstd'):
        raise RuntimeError('E_ZSTD_MISSING: install zstd (required by pack and verify)')
    _set_run_threads(a)
    if a.polarization_model != 'depolarizing':
        raise RuntimeError('E_UNSUPPORTED_POL_MODEL')
    with _locked_run(a, reuse_source=True) as (job, optics):
        _configure_cache(a)
        os.environ['CUDA_CACHE_PATH'] = str(job.prepare / 'cuda_driver_cache')
        with storage.source_lock(job.src_out):
            _write_extra_table(job, a, optics)


def _write_extra_table(job, a, optics):
    _query_extra_table(job, a, optics)
    anchors = storage.check_anchor_rows(job.src_out, job.table, job.hs)
    # Keep an earlier completion until write_table replaces the previous table.
    first_meta = storage.write_table(
        job.out,
        job.table,
        job.wl,
        job.hs,
        job.el,
        job.az,
        first_tables=job.first_tables if job.cfg.get('export_first_order') else None,
    )
    atomic_json(job.meta_path, run_metadata.derived(job, a, first_meta, optics, anchors))
    pack = storage.pack_output(job.out, a.work_root / 'pack', job.started, job.signature, verify=verify_pack)
    phase(
        job.name,
        'pack_done',
        bytes=pack.stat().st_size,
        **run_metadata.table_mode(a),
        geometry_cache_removed=False,
        reason='no_geometry',
    )


def build_parser():
    return run_options.build_parser(description=__doc__)


def main():
    parser = build_parser()
    a = parser.parse_args()
    run_options.prepare(a, parser)
    run_options.validate(a, parser)
    # An explicit limit holds in every mode (geometry only, extra elevations, solve) for this call only; without one the
    # pool variables are left as they are.
    with _pool_limit(a.threads, os.environ) if a.threads_explicit else contextlib.nullcontext():
        if a.geometry_only:
            geometry_only(a)
        elif a.extra_elevations:
            run_extra(a)
        else:
            run(a)


if __name__ == '__main__':
    main()
