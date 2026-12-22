#!/usr/bin/env python3
"""Print the CPU budget, ignoring OMP_NUM_THREADS. Add --explain to show each limit."""

import os
import subprocess
import sys
import warnings
from typing import Any

if __name__ == '__main__' and __spec__ is None:  # Direct invocation by filename.
    from host_limits import cpu_limits
else:
    from .host_limits import cpu_limits


def omp_threads():
    """Use the first OpenMP nesting level for a single thread budget."""
    first = os.environ.get('OMP_NUM_THREADS', '').partition(',')[0].strip()
    count = int(first) if first.isdecimal() else 0
    return count or os.cpu_count() or 1


def cores() -> tuple[int, dict[str, int | str]]:
    """Apply the optional nproc limit on top of the worker pool's OS limits."""
    seen: dict[str, Any] = cpu_limits()
    env = dict(os.environ)
    omp = env.pop('OMP_NUM_THREADS', None)
    try:
        count = int(subprocess.check_output(['nproc'], env=env, text=True, timeout=5))
        if count < 1:
            raise ValueError('nonpositive CPU count')
        seen['nproc_without_omp'] = count
    except FileNotFoundError:  # Optional, e.g. on macOS.
        pass
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        warnings.warn(f'W_CPU_PROBE: ignored nproc ({type(exc).__name__})', RuntimeWarning, stacklevel=2)
    budget = min(seen.values())
    if omp is not None:
        seen['note_OMP_NUM_THREADS_set_to'] = omp
    return budget, seen


if __name__ == '__main__':
    n, seen = cores()
    print(n)
    if '--explain' in sys.argv:
        print(seen, file=sys.stderr)
