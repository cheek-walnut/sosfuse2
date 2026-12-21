"""Share stratospheric ground geometry between state workers and prefetches.

A worker assembles one solver at a time. Only the completed solver's own
geometry is a hit or miss. The group lock reduces duplicate work while
the private directory keeps incomplete writes out of other workers' reads.
"""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time

from ..atmosphere import strato_options, stratosphere

_GEOMETRY = re.compile(r'attach_geometry_[0-9a-f]{24}\.npz')


def attach_lock_name(state):
    """A coarser key than stratosphere._geometry_key, available before building a solver.

    The group omits the grid, density and sun columns. The two keys use the
    same profile parameters and state values so equal files share a lock.
    """
    if stratosphere.tau_of(state) == 0:
        return None
    inputs = dict(profile=strato_options.profile_parameters(state), params=stratosphere.geometry_parameters(state))
    text = json.dumps(inputs, sort_keys=True, default=str)
    return 'attach_' + hashlib.sha256(text.encode()).hexdigest()[:16]


def _published(folder):
    return {name for name in os.listdir(folder) if _GEOMETRY.fullmatch(name)}


@contextmanager
def _first_writer(ready):
    """Wait for the first publication. Leave the lock before sharing a warm cache."""
    if not ready.exists():
        with ready.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not ready.exists():
                yield True
                return
    yield False


def _assemble(create, folder, setting, before):
    """Link published inputs, run the builder in isolation, then publish new geometry."""
    with TemporaryDirectory(prefix='overlay-', dir=folder) as root:
        private = Path(root)
        for name in before:
            os.link(folder / name, private / name)
        os.environ['STRATO_ATTACH_CACHE'] = root
        try:
            solver, scope = create()
        finally:
            os.environ['STRATO_ATTACH_CACHE'] = setting
        for name in _published(private) - before:
            os.replace(private / name, folder / name)
    return solver, scope


def cached(state, create, *, report=None):
    """Call create() exactly once and return its (solver, scope) pair.

    The geometry-only prefetch uses the same publication path without a phase
    record. A following worker can count that publication as a cache hit.
    """
    start = time.monotonic()
    setting = os.environ.get('STRATO_ATTACH_CACHE', '')
    if not setting.strip():
        pair = create()
        if report is not None:
            report(result='disabled', seconds=time.monotonic() - start)
        return pair

    folder = Path(setting.strip())
    folder.mkdir(parents=True, exist_ok=True)
    group = attach_lock_name(state)
    result = 'unused'
    details = dict(lock=group, lock_wait_seconds=0.0)
    if group is None:
        pair = create()
    else:
        ready = folder / f'{group}.done'
        with _first_writer(ready) as locked:
            details.update(locked=locked, lock_wait_seconds=time.monotonic() - start)
            before = _published(folder)
            pair = _assemble(create, folder, setting, before)
            solver, scope = pair
            optics = getattr(solver, 'strato', None)
            if optics is not None:
                key = stratosphere._geometry_key(solver, scope, optics['profile'])
                own = f'attach_geometry_{key}.npz'
                result = 'hit' if own in before else 'miss'
                if (folder / own).exists():
                    ready.touch()
    if report is not None:
        report(result=result, files=len(_published(folder)), seconds=time.monotonic() - start, **details)
    return pair
