"""Worker count and phase record of endpoint preparation, shared by the cell pool and the ray packing threads."""

import os
import time

from ..foundation.events import worker_phase
from ..foundation.host_limits import default_workers
from ..precompute.preparation_settings import positive_workers

ENV = 'SOSFUSE2_GEOMETRY_WORKERS'


def worker_setting():
    """Capture the setting now. Only a parallelizable build needs to validate it."""
    return os.environ.get(ENV, '').strip() or default_workers()


def workers(setting=None):
    value = worker_setting() if setting is None else setting
    return positive_workers('GEOMETRY', value)


def worker_event(result, count, completed, reason, started):
    """Report the completed cell count and any reason for serial fallback."""
    worker_phase(
        'geometry_parallel', result=result, workers=count, completed=completed, reason=reason,
        seconds=time.perf_counter() - started,
    )
