"""Phase record of endpoint preparation."""

import time

from ..foundation.events import worker_phase

ENV = 'SOSFUSE2_GEOMETRY_WORKERS'


def worker_event(result, count, completed, reason, started):
    """Report the completed cell count and any reason for serial fallback."""
    worker_phase(
        'geometry_parallel', result=result, workers=count, completed=completed, reason=reason,
        seconds=time.perf_counter() - started,
    )
