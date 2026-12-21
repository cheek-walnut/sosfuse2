"""Process and clock fields shared by queue, solver and preparation logs.

This module is safe to import before the runner sets BLAS thread limits.
A service process multiplexes states, so its events take an explicit identifier.
"""

import json
import os
import time


def clocks():
    """Wall time for correlating logs and a monotonic clock for elapsed time."""
    return dict(timestamp_ns=time.time_ns(), monotonic_ns=time.monotonic_ns())


def emit_phase(identifier, name, /, **data):
    """Write a single JSON line. Reject non-finite numbers at the producer."""
    record = dict(event='PHASE', id=identifier, phase=name, pid=os.getpid(), **clocks(), **data)
    print(json.dumps(record, allow_nan=False), flush=True)


def worker_phase(name, **data):
    """The CPU preparation process belongs to one state for its whole lifetime."""
    emit_phase(os.environ.get('SOSFUSE2_STATE_ID', 'COLUMN_CACHE'), name, **data)
