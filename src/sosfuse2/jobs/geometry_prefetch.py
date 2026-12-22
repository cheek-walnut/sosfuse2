"""Prepare the endpoint geometry of one state on the CPU and hand its lease to the process that will solve it."""

import fcntl
import os
import sys
import threading
import time
from functools import partial

from ..solve.solver_settings import SolverSettings
from ..solve import configuration
from . import run_options
from .geometry_lease import alive, lease_lock, register_geometry, release_geometry
from .run_inputs import create_configured, create_cached
from .run_storage import atomic_json
from .solve_worker import phase


def geometry_only(a, environ):
    # This entry point never selects a CUDA backend or constructs a fused Solver.
    run_options.set_thread_env(a.threads, os.environ)

    if a.polarization_model != 'depolarizing':
        raise RuntimeError(
            'E_UNSUPPORTED_POL_MODEL: sosfuse2 solve/source_solver.py and backends/kernel/ have no preserving aerosol tensor transport'
        )
    if a.lease_pid is not None and (a.lease_pid < 1 or a.lease_pid == os.getpid() or not alive(str(a.lease_pid))):
        raise RuntimeError('E_PREFETCH_LEASE_PID')
    settings = SolverSettings.from_environment(environ)
    state, cfg = configuration.state_settings(a, geometry_only=True, settings=settings, environ=environ)
    name = a.out_name or a.id
    output = a.work_root / 'prefetch' / name
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.geometry-only.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('E_PREFETCH_BUSY') from exc
        _prefetch_geometry(a, output, name, state, cfg, settings)


def _prefetch_geometry(a, output, name, state, cfg, settings):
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
        s, scope = create_cached(state, create, settings)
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
