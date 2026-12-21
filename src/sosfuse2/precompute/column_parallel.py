"""Integrate endpoint columns in bounded batches.

The solver, host cache and spawned workers use the same ray ranges and the same
24-node quadrature in column_chunks. Each task writes a disjoint set of rows.
Worker processes verify the parent's source hashes before their first task.
Only gl24 uses processes. The default table-v1 method can instead split large
stratospheric bundles across threads sharing one read-only table.

SOSFUSE2_COLUMN_WORKERS selects the worker count (default all available CPUs).
The pipeline derives a per-state budget when the variable is unset. The count
does not enter the cache key. See test_column_parallel.py for the checks.
"""

import hashlib
import os
import pickle
import time
import types
from pathlib import Path

import numpy as np

# Moved to host_limits (stdlib only, so pipeline.py can use it); re-exported for sun/ground/ray_geometry_parallel.
from ..foundation.events import worker_phase
from ..foundation.host_limits import _quota_limits, default_workers  # noqa: F401
from ..foundation import dependencies, paths

GL_ORDER = 24
CHUNK = 2048
TASK_CHUNKS = 32  # chunks per task (65,536 rays)
MIN_RAYS = 4 * TASK_CHUNKS * CHUNK  # smaller bundles (tables: tens of rays) stay serial; spawning costs ~0.5 s
ENV = 'SOSFUSE2_COLUMN_WORKERS'


def workers():
    text = os.environ.get(ENV, '').strip()
    if not text:
        return default_workers()
    try:
        count = int(text)
    except ValueError:
        raise ValueError('E_COLUMN_WORKERS: %s must be a positive integer' % ENV) from None
    if count < 1:
        raise ValueError('E_COLUMN_WORKERS: %s must be a positive integer' % ENV)
    return count


def freeze(namespace, names):
    """Serialize only the selected bindings, without the engine context."""
    try:
        if hasattr(namespace, 'domain') and 'domain' not in names:
            names = [*names, 'domain']
        return pickle.dumps(types.SimpleNamespace(**{name: getattr(namespace, name) for name in names}))
    except Exception as exc:
        raise TypeError('E_COLUMN_PARALLEL_FREEZE: ' + str(exc)) from exc


def thaw(frozen):
    return pickle.loads(frozen)


def source_hashes():
    """Raw hashes detect any source drift between the parent and spawned workers."""
    here = paths.PKG
    return {
        name: hashlib.sha256((here / name).read_bytes()).hexdigest()
        for name in dependencies.files('worker')
    }


SOURCE_HASHES = source_hashes()


def source_drift(expected):
    """Return a diagnostic instead of raising inside a pool initializer."""
    try:
        actual = source_hashes()
    except OSError as exc:
        return Path(exc.filename).name if exc.filename else type(exc).__name__
    return next((name for name, digest in expected.items() if actual.get(name) != digest), None)


def check_source(drift):
    if drift is not None:
        raise RuntimeError('E_COLUMN_WORKER_SOURCE_DRIFT: ' + drift)


def column_chunks(kind, starts, cell_off, dirs, base, old, parameter, *, start=0):
    """Yield local slices and integrated values for one contiguous range of rays.

    starts and cell_off describe all cells. Only dirs and the optional density
    base are local to the task, so offset the cell lookup by its global start.
    """
    from ..atmosphere.density import correct_columns
    from ..atmosphere.stratosphere import columns

    for lo in range(0, len(dirs), CHUNK):
        hi = min(lo + CHUNK, len(dirs))
        rows = slice(lo, hi)
        cells = np.searchsorted(cell_off, np.arange(start + lo, start + hi), side='right') - 1
        if kind == 'strato':
            value = columns(starts[cells], dirs[rows], old, parameter, GL_ORDER)
        else:
            value = correct_columns(starts[cells], dirs[rows], base[rows], old, parameter, GL_ORDER)
        yield rows, value


def fill_columns(out, kind, coordinates, old, parameter):
    """Try the configured table or process pool, falling back to the serial quadrature."""
    starts, offsets, dirs = (coordinates[key] for key in ('starts', 'cell_off', 'dirs'))
    if not parallel_columns(out, kind, starts, offsets, dirs, old, parameter):
        for rows, value in column_chunks(kind, starts, offsets, dirs, out, old, parameter):
            out[rows] = value
    return out


# Worker state contains only the bindings and cell data common to every task.
_WORKER = {}


def _init(frozen, kind, starts, cell_off, parameter, sources):
    _WORKER["source_drift"] = source_drift(sources)
    if _WORKER["source_drift"] is not None:
        return
    _WORKER.update(old=thaw(frozen), kind=kind, starts=starts, cell_off=cell_off, parameter=parameter)


def _run(task):
    check_source(_WORKER["source_drift"])
    start, dirs, base = task
    chunks = column_chunks(
        _WORKER['kind'], _WORKER['starts'], _WORKER['cell_off'], dirs, base,
        _WORKER['old'], _WORKER['parameter'], start=start,
    )
    return start, [values for _, values in chunks]


def _event(kind, count, rays, tasks, result, reason, started):
    worker_phase(
        'column_parallel', kind=kind, workers=count, rays=rays, tasks=tasks, result=result, reason=reason,
        seconds=time.monotonic() - started,
    )


def _strato_table_columns(out, starts, cell_off, dirs, old, profile, count):
    """Apply the same interpolant on disjoint cell ranges with one shared table."""
    from concurrent.futures import ThreadPoolExecutor
    from ..atmosphere import slant_columns

    # Build once before worker threads enter the lookup. The tables are read-only.
    slant_columns.tables(slant_columns.strato(profile))
    span = CHUNK * TASK_CHUNKS
    cuts = np.unique(np.r_[0, np.searchsorted(cell_off, np.arange(span, len(dirs), span)), len(starts)])

    def fill(pair):
        first, last = pair
        lo, hi = cell_off[first], cell_off[last]
        return slant_columns.fill(
            out[lo:hi], 'strato', starts[first:last], cell_off[first:last + 1] - lo,
            dirs[lo:hi], old, profile,
        )

    with ThreadPoolExecutor(min(count, len(cuts) - 1)) as pool:
        list(pool.map(fill, zip(cuts[:-1], cuts[1:])))
    return True


def parallel_columns(out, kind, starts, cell_off, dirs, old, parameter, count=None):
    """Fill `out` in place like the serial loop and return True, or return False to let the caller run that loop.

    kind 'strato': out[a:b] = columns(...) (f8 -> f4 on assignment, as serially); parameter = strato profile.
    kind 'density': out = end_col copy; out[a:b] = correct_columns(..., out[a:b], ...); parameter = density optics.
    False: one worker, a bundle below MIN_RAYS, or a failure of the parallel machinery (reason printed;
    a numerical error then recurs in the serial loop and is raised there)."""
    from ..atmosphere import slant_columns

    method = slant_columns.method()
    if method != 'gl24':
        if method == 'table-v1' and kind == 'strato' and dirs is not None and len(dirs) >= MIN_RAYS:
            try:
                count = workers() if count is None else int(count)
            except ValueError:  # the table path does not depend on the worker setting
                count = 1
            if count > 1 and len(starts) > 1:
                return _strato_table_columns(out, starts, cell_off, dirs, old, parameter, count)
        return slant_columns.fill(out, kind, starts, cell_off, dirs, old, parameter)
    count = workers() if count is None else int(count)
    rays = len(dirs)
    if count <= 1 or rays < MIN_RAYS:
        return False
    started = time.monotonic()
    span = CHUNK * TASK_CHUNKS
    tasks = (rays + span - 1) // span
    try:
        import multiprocessing
        from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

        frozen = freeze(old, ['geometry_segments', 'probe'] if kind == 'density' else ['geometry_segments'])
        if kind == 'density':
            parameter = {k: v for k, v in parameter.items() if k != 'old'}
        starts = np.ascontiguousarray(starts)
        cell_off = np.ascontiguousarray(cell_off)
        # One snapshot of the inputs: density bases are the unmodified end_col rows of each task.
        bases = None if kind == 'strato' else out
        with ProcessPoolExecutor(
            min(count, tasks),
            mp_context=multiprocessing.get_context('spawn'),
            initializer=_init,
            initargs=(frozen, kind, starts, cell_off, parameter, SOURCE_HASHES),
        ) as pool:
            queue = iter(range(0, rays, span))
            pending = set()

            def submit():
                for lo in queue:
                    hi = min(lo + span, rays)
                    base = None if bases is None else np.array(bases[lo:hi])
                    pending.add(pool.submit(_run, (lo, np.ascontiguousarray(dirs[lo:hi]), base)))
                    return True
                return False

            for _ in range(2 * count):
                submit()
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    pending.discard(future)
                    lo, parts = future.result()
                    for value in parts:
                        out[lo : lo + len(value)] = value
                        lo += len(value)
                    submit()
    except Exception as exc:  # noqa: BLE001 - Retry the rows serially after any pool or worker failure.
        # The serial loop follows and rewrites every row.  Density rows written by completed tasks keep the
        # unselected end_col columns unchanged and the selected ones equal to what the loop recomputes.
        reason = str(exc).split(':')[0] if str(exc).startswith('E_') else type(exc).__name__
        _event(kind, count, rays, tasks, 'fallback', reason, started)
        return False
    _event(kind, count, rays, tasks, 'parallel', None, started)
    return True
