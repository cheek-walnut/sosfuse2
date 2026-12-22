"""A run while it owns its output folder: the lock, the memory watchdog, and what must be given back at the end."""

import contextlib
import threading
import time
from functools import wraps

from ..backends import vram_trace
from . import run_storage as storage
from .geometry_lease import release_geometry
from .solve_worker import phase


def trace_state(func):
    @wraps(func)
    def wrapped(a):
        if not vram_trace.enabled(a.backend):
            return func(a)
        with vram_trace.session(a.out_name or a.id, phase):
            return func(a)

    return wrapped


def configure_compile_cache(a):
    from ..backends.compile_cache import configure, default_root

    configure(default_root(a.work_root), a.backend, a.block_size)


class RunResources:
    """The watchdog, geometry lease, GPU token and device source of one run.

    Each is taken through a method here, so `release` can give back whatever a failed run still holds.
    """

    def __init__(self, a):
        self.args = a
        self.started = time.monotonic()
        self.stop = threading.Event()
        self.leased = None  # the geometry whose endpoint folder this process is registered in
        self.token = None
        self.solver = self.field = None  # device source of the current chunk
        self._on_gpu = None  # the solver state and geometry whose buffers go before the token does

    def lease(self, leased):
        self.leased = leased

    def end_lease(self, keep):
        """Release the geometry of a finished run and return the record of its cleanup."""
        result = release_geometry(self.args.geometry_cache, self.leased.cache, True, keep)
        self.leased = None
        return result

    def take_gpu(self, token, s, geometry):
        self.token, self._on_gpu = token, (s, geometry)
        token.acquire()

    def hold_source(self, solver, field):
        """The caller keeps no other reference, so that drop_source frees their device memory."""
        self.solver, self.field = solver, field

    def drop_source(self):
        self.solver = self.field = None

    def release_gpu(self):
        """Wait for CUDA work and drop state buffers before unlocking, also on a failed solve."""
        from .pipeline_execution import release_device

        token, buffers = self.token, self._on_gpu
        if token is None:
            return
        self.drop_source()
        try:
            release_device(*buffers)
        finally:
            self.token = self._on_gpu = None
            token.release()

    def release(self):
        # Unwind in reverse order. Even a driver error must end the lease and watchdog.
        with contextlib.ExitStack() as resources:
            resources.callback(self.stop.set)
            if self.leased is not None:
                a = self.args
                resources.callback(release_geometry, a.geometry_cache, self.leased.cache, False, a.keep_geometry)
            if self.token is not None:
                resources.callback(self.release_gpu)


@contextlib.contextmanager
def locked_run(a, inputs):
    """Validate under the exclusive output lock and unwind all resources before unlocking."""
    from ..foundation.host_limits import monitor

    inputs.out.mkdir(parents=True, exist_ok=True)
    with storage.output_lock(inputs.out):
        inputs.prepare.mkdir(parents=True, exist_ok=True)
        storage.check_output(inputs.out, inputs.signature, inputs.optics)
        held = RunResources(a)
        threading.Thread(target=monitor, args=(held.stop, a.rss_gb * 1e9), daemon=True).start()
        try:
            yield held
        finally:
            held.release()
