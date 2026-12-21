"""Run one wavelength chunk and record the solver that produced it."""

import os
import time

from ..foundation import paths
from ..foundation.events import emit_phase
from ..foundation.version import __version__


def phase(identifier, name, **data):
    emit_phase(identifier, name, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **data)


def solve_chunk(solver, max_eval, tol, *, identifier=None, emit=phase):
    """Run the same convergence check in the state process and the resident service."""
    engine_file = str(paths.PKG / '__init__.py')
    try:
        field, stats = solver.solve(max_eval, tol)
        if stats['tolerance'] != tol:
            raise RuntimeError('E_SOLVE_TOL: solver returned a different tolerance')
    except Exception as exc:
        if identifier is None:
            identifier = os.environ.get('SOSFUSE2_STATE_ID', 'GPU_SERVICE')
        emit(
            identifier,
            'solve_failed',
            tolerance=tol,
            max_eval=max_eval,
            termination=str(exc),
            engine_file=engine_file,
            engine_version=__version__,
        )
        raise

    stats.update(max_eval=max_eval, termination='converged')
    solver.timings['solve_worker'] = dict(
        pid=os.getpid(),
        file=engine_file,
        version=__version__,
        L=solver.kernel.L,
        top_km=solver.kernel.domain.top_km,
    )
    return field, stats


def chunk_summary(stats, worker):
    final = stats['history'][-1]
    return dict(
        worker=worker,
        tolerance=stats['tolerance'],
        evaluations=stats['evaluations'],
        max_eval=stats['max_eval'],
        final_relative=max(max(final['observer_relative']), max(final['source_relative'])),
        converged=all(stats['converged']),
        termination=stats['termination'],
        cache='fresh_solve',
    )
