"""CPU-only preparation and an opt-in exclusive GPU execution boundary.

Ephemeral objects stay in their state process. Existing persistent geometry and
output formats are untouched; CuPy is imported only after acquiring the token.
"""

import contextlib
import fcntl
import os
import time
import traceback
from pathlib import Path

from ..foundation.events import emit_phase
from ..solve.bundle_columns import prepare_bundle
from ..solve.bundle_queries import query_bundle
from ..backends import vram_trace
from ..backends.transport_settings import Device
from ..backends.vram_budget import admission_field_bytes, admission_items
from .pipeline_ipc import payload_bytes as _payload_bytes, receive_result, wire_recv, wire_send
from .pipeline_payload import (
    kernel_from_payload,
    persistent_payload,
    profile_service_event,
    promote_bundle,
    restore_geometry,
)
from .pipeline_tables import evaluate_tables


class GpuToken:
    def __init__(self, path, identifier, emit):
        self.path = Path(path)
        self.identifier = identifier
        self.emit = emit
        self.file = None

    def acquire(self):
        self.emit(self.identifier, 'gpu_wait', lock=str(self.path))
        try:
            self.file = self.path.open('a')
            fcntl.flock(self.file, fcntl.LOCK_EX)
        except OSError as exc:
            self.release(emit=False)
            raise RuntimeError('E_PIPELINE_LOCK: cannot acquire GPU token') from exc
        self.emit(self.identifier, 'gpu_acquired', lock=str(self.path))

    def release(self, emit=True):
        if self.file is not None:
            fcntl.flock(self.file, fcntl.LOCK_UN)
            self.file.close()
            self.file = None
            if emit:
                self.emit(self.identifier, 'gpu_released', lock=str(self.path))

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *_):
        self.release()


def release_device(s, geometry, retain_pool=False, *, reuse_endpoints=False):
    """After the last query, release private buffers before handing the device to another chunk.

    A standalone solve can keep the same endpoints across wavelengths. Queue
    workers release the bundles too. The resident service keeps the allocator's
    pool for other states but drops this state's references in either case.
    """
    import numpy as np
    from ..solve.transport_constants import clear_transport_buffers

    kernel = s.kernel
    if kernel.xp is np:
        return
    kernel.sync()
    if geometry is not None:
        if reuse_endpoints:
            for bundle in (geometry.bundle, geometry.ground_bundle):
                if bundle is not None:
                    bundle.ksplit = None
        else:
            geometry.bundle = geometry.ground_bundle = None
    clear_transport_buffers(kernel, kernel.split)
    kernel.sync()
    if not retain_pool:
        kernel.xp.get_default_memory_pool().free_all_blocks()


@contextlib.contextmanager
def _persistent_connection(root):
    from multiprocessing.connection import Client

    # macOS refuses a Unix-socket connect at once when the accept backlog is full (Linux blocks), which
    # can refuse a worker while the service authenticates another. Retry for a bounded time;
    # the service also listens with a deeper backlog.
    deadline = time.monotonic() + 30
    while True:
        try:
            conn = Client(str(root / 'socket'), authkey=bytes.fromhex(os.environ['SOS_PERSISTENT_KEY']))
            break
        except ConnectionRefusedError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)
    try:
        yield conn
    except (EOFError, ConnectionError, OSError) as exc:
        raise RuntimeError(f'E_PERSISTENT_SERVICE_LOST: {type(exc).__name__}: {exc}') from exc
    finally:
        conn.close()


def _prepare_observer(s, geometry, options, anderson_history):
    """Capture the fixed observer bundle once and return its CPU replay function."""
    import numpy as np
    from ..solve.source_iteration import Solver

    prepared = {}

    def capture(_s, raws, _field, _first, _group, _bundle):
        bundle = query_bundle(raws, 32 if options.fixed_boxes else 64, np)
        prepare_bundle(s.kernel, s.kernel.setup(s, bundle.nq), bundle)
        prepared.update(raws=raws, bundle=bundle)
        return [np.zeros((len(g['d']), s.W, 4), 'f4') for g in raws]

    observer = Solver(
        s, geometry, prepared=True, box_evaluate=capture, anderson_history=anderson_history, export_moment=False
    )
    observer.boxes_fixed(np.empty(0, 'f4'))

    def observe(values):
        observer.box_evaluate = lambda *_: values
        try:
            delay = float(os.environ.get('SOS_PERSISTENT_TEST_OBSERVER_DELAY', '0'))
            if delay:
                time.sleep(delay)
            return observer.boxes_fixed(np.empty(0, 'f4'))
        finally:
            # The mapped ray rows are needed for this replay only.
            observer.box_evaluate = None

    return prepared, observe


def persistent_chunk(
    s, geometry, tables, a, name, emit, *, tol=None, shared=None, on_sent=None, chunk=0, anderson_history=None
):
    """The CPU worker owns preparation and replays the observer between evaluations."""
    import sys

    root = Path(os.environ['SOS_PERSISTENT_ROOT'])
    with _persistent_connection(root) as conn:
        if os.environ.get('SOS_PERSISTENT_TEST_PREP_FAIL') == name:
            raise RuntimeError('E_PERSISTENT_PREPARE_INJECTED')
        if anderson_history is None:
            # Until callers pass settings.
            from ..solve.solver_settings import parse_history

            anderson_history = parse_history(os.environ.get('SOSFUSE2_ANDERSON_HISTORY', 'device'))
        prepared, observe = _prepare_observer(s, geometry, a, anderson_history)
        payload = persistent_payload(
            s, geometry, tables, prepared, a.backend, shared, chunk=chunk, anderson_history=anderson_history
        )
        emit(name, 'cpu_prepare_done', cuda_imported='cupy' in sys.modules)
        emit(name, 'gpu_wait')
        if tol is None:
            from ..solve.configuration import effective_tol

            tol = effective_tol({})
        conn.send((name, a.max_eval, a.block_size, a.threads, tol))
        with wire_send(conn, payload, root, emit, name, shared):
            if on_sent is not None:
                on_sent()
            return receive_result(conn, name, emit, observe)


def _admission_items(state, payload_bytes, ksplit, requested):
    from ..backends.device_profile import reserved_field_bytes

    items = admission_items(state, payload_bytes, ksplit)
    items['source_fields'] = reserved_field_bytes(admission_field_bytes(state), requested)
    return items


def _admission_reservation(payload_bytes, field_bytes, requested, minimum, available, floor, *, alone):
    """Return a reservation and event fields, or None for the fields to wait.

    CPU runs have no VRAM ceiling (available=None) and still obey the active-state limit.
    """
    from ..backends.device_profile import reserved_field_bytes

    base = payload_bytes + reserved_field_bytes(field_bytes, requested)
    effective = requested
    reason = 'requested_fits'
    # A lone state can use the exact KSPLIT preflight even when its nominal floor does not fit.
    if available is not None and base + (0 if alone else floor) > available:
        if not alone:
            return base, None
        if minimum is None:
            raise RuntimeError('E_PERSISTENT_VRAM_ADMISSION')
        minimum_bytes = payload_bytes + reserved_field_bytes(field_bytes, minimum)
        if minimum_bytes > available:
            raise RuntimeError(
                f'E_PERSISTENT_VRAM_ADMISSION: minimum_exceeds_capacity requested={requested} minimum={minimum} '
                f'minimum_bytes={minimum_bytes} available_bytes={available}'
            )
        # Reserve the whole byte budget. The ratio expresses those bytes in units of one field.
        effective = max(minimum, (available - payload_bytes) / field_bytes)
        base = available
        reason = 'reduced_to_fit'
    if minimum is None:
        return base, {}
    return base, {
        'field_reserve': {
            'requested': requested,
            'minimum': minimum,
            'effective': effective,
            'reason': reason,
            'available_bytes': available,
            'payload_bytes': payload_bytes,
            'field_bytes': field_bytes,
            'ksplit_floor_bytes': floor,
            'reserved_bytes': base + floor,
        }
    }


def _thread_local_timers():
    """Give every thread of this process its own timers.

    Call this before importing any module that binds `timers.TIMERS` or `timers.stage` by value.
    """
    import threading
    from ..foundation import timers

    class LocalTimers:
        def __init__(self):
            self.local = threading.local()

        def __getattr__(self, key):
            if not hasattr(self.local, 'value'):
                self.local.value = timers.Timers()
            return getattr(self.local.value, key)

    timers.TIMERS = LocalTimers()
    timers.stage = lambda *a, **kw: timers.TIMERS.stage(*a, **kw)


class GpuPieces:
    """The timed GPU pieces of one state: `begin` opens a numbered piece, `end` synchronizes the device and reports it."""

    def __init__(self, name, kernel, emit, trace):
        self.name, self.kernel, self.emit, self.trace = name, kernel, emit, trace
        self.sequence = 0
        self.current = None

    def begin(self, kind):
        self.sequence += 1
        if self.trace is not None:
            self.trace.stage, self.trace.piece = kind, self.sequence
        self.current = (self.sequence, kind, time.monotonic(), time.thread_time())
        self.emit(self.name, 'gpu_piece_start', piece=self.sequence, kind=kind)

    def switch(self, kind):
        self.end()
        self.begin(kind)

    def end(self):
        if self.current:
            self.kernel.sync()
            seq, kind, wall, cpu = self.current
            self.emit(
                self.name,
                'gpu_piece_done',
                piece=seq,
                kind=kind,
                seconds=time.monotonic() - wall,
                cpu_seconds=time.thread_time() - cpu,
            )
            self.current = None


class ResidentService:
    """What the state threads of the persistent service share.

    `compute_lock` serializes GPU arithmetic: a state thread holds it from admission to release and yields it only while it
    waits for room or for its client. `reservations` (bytes admitted per resident state), `allocations` (live pool
    bytes per resident state, measured at each compute lock handoff), `compiled`, `xp` and `pool_limit` change only under it.
    `lib` holds the solver names the state threads call. `persistent_service` imports them once, after it installed
    the per-thread timers and before the service reports ready.
    """

    def __init__(self, root, backend, lock, active_limit, lib, device: Device, *, limit_text=None):
        import threading

        self.root, self.backend, self.active_limit, self.lib = root, backend, active_limit, lib
        self.device = device
        self.limit_text = limit_text  # Keep the original spelling for errors below one byte.
        self.output_lock = threading.Lock()
        self.compute_lock = threading.Condition(threading.RLock())
        self.reservations = {}
        self.allocations = {}  # actual live pool bytes per resident state, at each compute lock handoff
        self.compiled = {}
        self.token = GpuToken(lock, 'GPU_SERVICE', self.emit)
        self.xp = None
        self.pool_limit = None
        self.ksplit_waiting = set()  # states whose KSPLIT allocation waits for room (solve/ksplit.py vprod_columns)
        self.ledger = vram_trace.Ledger() if vram_trace.enabled(backend, device) else None

    def emit(self, name, phase, **data):
        with self.output_lock:
            emit_phase(name, phase, **data)

    def kernel(self, payload, threads, block_size):
        return kernel_from_payload(payload, self.backend, threads, block_size, device=self.device)

    def start_device(self, payload, threads, block_size):
        """Before the first admission: set the compile cache, load the array module and apply the pool limit."""
        self.lib.configure(
            self.root / 'nvrtc_cache', self.backend, block_size, device=self.device, transport=payload['transport']
        )
        prototype = self.kernel(payload, threads, block_size)
        self.xp = prototype.xp
        if self.backend == 'cupy':
            from sosfuse2.backends.device_profile import apply_pool_limit

            self.pool_limit, _ = apply_pool_limit(self.xp, self.device, limit_text=self.limit_text)

    def capacity(self):
        """Bytes the device pool can reach: its limit, or the free device memory plus what the pool holds less 1 GiB."""
        pool = self.xp.get_default_memory_pool()
        free, _ = self.xp.cuda.runtime.memGetInfo()
        return min(self.pool_limit, int(free) + pool.total_bytes() - 1024**3)

    def admit(self, name, kernel_inputs, payload_bytes, field_bytes, reserve, items):
        """Wait, holding the compute lock, until the state fits beside the resident ones.

        Returns the base reservation in bytes and the fields of the admission event. `reserve` is the requested and
        the minimum field reserve factor, and `kernel_inputs` builds the first kernel when no state came before.
        """
        requested, minimum = reserve
        floor = items['ksplit_floor']
        while True:
            if not self.reservations and self.token.file is None:
                self.token.acquire()
            if self.xp is None:
                self.start_device(*kernel_inputs)
            available = None
            if self.backend == 'cupy':
                available = self.capacity() - sum(self.reservations.values())
            try:
                required, admission = _admission_reservation(
                    payload_bytes, field_bytes, requested, minimum, available, floor, alone=not self.reservations
                )
            except RuntimeError:
                self.emit(
                    name,
                    'vram_rejected',
                    base_bytes=items.total() - floor,
                    reserved_bytes=items.total(),
                    available_bytes=available,
                    items=items,
                )
                raise
            if len(self.reservations) < self.active_limit and admission is not None:
                return required, admission
            self.emit(name, 'vram_wait', required_bytes=required + floor, available_bytes=available, items=items)
            self.compute_lock.wait(0.1)

    def account(self, name):
        """Record the live pool bytes of a state: what the pool uses now less what the other states were found to use."""
        if self.backend == 'cupy':
            self.allocations[name] = max(
                0,
                int(self.xp.get_default_memory_pool().used_bytes())
                - sum(v for k, v in self.allocations.items() if k != name),
            )

    def ksplit_hooks(self, kernel, name, base, floor, ksplit):
        """Give the kernel of a state the callbacks through which KSPLIT sizes itself beside the other states.

        KSPLIT (default on CuPy, backends.flags.ksplit_setting) sizes its columns, plans and aerosol buffer from free
        VRAM. With several resident states it stays out of the other states' reservations (ksplit_room) and adds what
        it holds to its own (ksplit_hold), so a later state is admitted only into memory nobody claims.
        """
        import weakref

        kernel.split.ksplit_other_bytes = lambda: sum(v for k, v in self.allocations.items() if k != name)
        kernel.split.ksplit_emit = lambda decision: self.emit(name, 'KSPLIT_FALLBACK', **decision)
        if not ksplit:
            return
        # The callbacks become attributes of the split executor. A strong reference from them would keep the kernel and the
        # device buffers it owns alive until the cyclic collector runs.
        kernel_ref = weakref.ref(kernel)

        def ksplit_room():
            # None alone (size from free VRAM as before); else the pool not reserved by the other states
            others = sum(v for k, v in self.reservations.items() if k != name)
            if not others:
                return None
            return self.capacity() - others - base

        def ksplit_hold(held):
            kernel = kernel_ref()
            self.reservations[name] = base + (
                max(int(held), floor, getattr(kernel.split, 'ksplit_planned_bytes', 0)) if kernel.ksplit else 0
            )
            self.emit(name, 'ksplit_reserved', reserved_bytes=self.reservations[name], ksplit_bytes=int(held))

        def ksplit_wait():
            # too little room for KSPLIT beside the others: wait for a release unless every other state waits too
            others = [k for k in self.reservations if k != name]
            if not others or all(k in self.ksplit_waiting for k in others):
                return False
            self.account(name)
            self.ksplit_waiting.add(name)
            self.emit(name, 'ksplit_wait', waiting_for=others)
            try:
                self.compute_lock.wait(0.5)
            finally:
                self.ksplit_waiting.discard(name)
            return True

        kernel.split.ksplit_room, kernel.split.ksplit_hold, kernel.split.ksplit_wait = ksplit_room, ksplit_hold, ksplit_wait

    def handle(self, conn):
        if self.ledger is None:
            return self.serve(conn, None)
        with vram_trace.session('UNKNOWN', self.emit, self.ledger) as trace:
            return self.serve(conn, trace)

    def serve(self, conn, trace):
        """Run one chunk. Report a failure before giving back the reservation."""
        chunk = _ResidentChunk(self, conn, trace)
        try:
            chunk.receive()
            with self.compute_lock:
                chunk.admit()
                chunk.prepare()
                chunk.solve_and_send()
        except BaseException as exc:  # Report any state-thread exit, including a failed setup.
            chunk.report_error(exc)
        finally:
            try:
                with self.compute_lock:
                    chunk.release()
            finally:
                conn.close()


class _ResidentChunk:
    """State private to one connection. Only the service owns the shared GPU token.

    The solver and its field stay local to solve_and_send. The solver holds
    our bound observer method, so keeping it here would create a cycle that
    retains device arrays after the reservation is returned.
    """

    def __init__(self, service, conn, trace):
        self.service, self.conn, self.trace = service, conn, trace
        self.emit = service.emit
        self.name = 'UNKNOWN'
        self.cpu_start = time.thread_time()
        self.acquired = None
        self.wait_seconds = 0.0
        self.state = self.geometry = self.observer_bundle = self.pieces = None

    def receive(self):
        """Map the client arrays and estimate space outside the compute lock."""
        from ..backends.device_profile import field_reserve_factors

        self.name, self.max_eval, self.block_size, self.threads, self.tolerance = self.conn.recv()
        payload = self.payload = wire_recv(self.conn, self.emit, self.name)
        if self.trace is not None:
            self.trace.name, self.trace.chunk = self.name, payload['vram_chunk']

        service, state = self.service, payload['solver']
        self.payload_bytes = _payload_bytes(payload, service.backend)
        self.reserve = field_reserve_factors(service.device)
        # One resident state sizes KSPLIT directly from free device memory.
        self.ksplit = (
            service.active_limit > 1
            and service.backend == 'cupy'
            and service.lib.ksplit_setting(
                service.backend, payload['flags'], payload['L'], W=state.W, transport=payload['transport']
            )
            in ('1', '2', '3')
        )
        self.items = _admission_items(state, self.payload_bytes, self.ksplit, self.reserve[0])

    def admit(self):
        """Wait for space and publish the effective reserve before any allocation."""
        service = self.service
        inputs = self.payload, self.threads, self.block_size
        field_bytes = admission_field_bytes(self.payload['solver'])
        self.required, self.admission = service.admit(
            self.name, inputs, self.payload_bytes, field_bytes, self.reserve, self.items
        )
        # A lone state may have been admitted with a reduced source reserve.
        self.items['source_fields'] = self.required - self.payload_bytes
        self.reserved = self.required + self.items['ksplit_floor']
        service.reservations[self.name] = self.reserved
        self.acquired = time.monotonic()
        self.emit(self.name, 'gpu_acquired', reserved_bytes=self.reserved, items=self.items, **self.admission)

    def prepare(self):
        """Attach the kernel and promote the three geometry bundles under the lock."""
        service, payload = self.service, self.payload
        kernel = service.kernel(payload, self.threads, self.block_size)
        service.ksplit_hooks(kernel, self.name, self.required, self.items['ksplit_floor'], self.ksplit)
        # The inner RawKernel and attribute keys include the PROFILE grid.
        key = self.block_size, payload['L']
        kernel.raw, kernel.attributes = service.compiled.setdefault(key, ({}, {}))
        self.state = payload['solver']
        self.geometry = restore_geometry(payload, kernel)
        with vram_trace.item('query.observer_geometry'):
            self.observer_bundle = promote_bundle(payload['observer']['bundle'], service.xp)
        self.emit(
            self.name,
            'service_setup_done',
            seconds=time.monotonic() - self.acquired,
            cpu_seconds=time.thread_time() - self.cpu_start,
        )
        self.pieces = GpuPieces(self.name, kernel, self.emit, self.trace)

    def observe(self, field):
        """Yield the device while the CPU client replays the observer quadrature."""
        service = self.service
        self.pieces.switch('observer_transport')
        values = service.lib.evaluate(
            self.state,
            self.payload['observer']['raws'],
            field,
            False,
            32,
            self.observer_bundle,
            table_query=False,
        )
        self.pieces.end()
        self.conn.send('observer')
        before = time.monotonic()
        service.account(self.name)
        service.compute_lock.release()
        try:
            with wire_send(self.conn, values, service.root, self.emit, self.name):
                result = self.conn.recv()
        finally:
            service.compute_lock.acquire()
            self.wait_seconds += time.monotonic() - before
        self.pieces.begin('sos_iteration')
        return result

    def solve_and_send(self):
        """Keep the result buffers alive through the client's acknowledgement."""
        service, pieces = self.service, self.pieces
        kernel = self.state.kernel
        solver = service.lib.Solver(
            self.state, self.geometry, prepared=True, observer=self.observe,
            anderson_history=self.payload['anderson_history'], export_moment=kernel.diagnostics.export_moment,
        )
        solver.pieces = pieces
        solver.timings.update(self.admission)
        solver.timings['vram_admission'] = dict(reserved_bytes=self.reserved, items=dict(self.items))
        start = time.monotonic()
        field, stats = service.lib.solve_chunk(
            solver,
            self.max_eval,
            self.tolerance,
            identifier=self.name,
            emit=self.emit,
        )
        pieces.end()
        self.emit(self.name, 'profile', **profile_service_event(kernel))
        solve_seconds = time.monotonic() - start

        pieces.begin('table_transport')
        start = time.monotonic()
        tables = evaluate_tables(self.state, field, self.payload['tables'], paired=service.backend == 'cupy')
        table_seconds = time.monotonic() - start
        result = kernel.host(field), stats, solver.timings, tables, solve_seconds, table_seconds
        pieces.end()
        if self.trace is not None:
            solver.timings['vram_trace'] = self.trace.summary()
        self.conn.send('done')
        with wire_send(self.conn, result, service.root, self.emit, self.name):
            self.conn.recv()

    def report_error(self, exc):
        if self.trace is not None:
            self.trace.report_oom(exc)
        # The traceback names the failing call. Send only the reason to the client.
        detail = f'{type(exc).__name__}: {exc}'
        self.emit(
            self.name,
            'persistent_error',
            reason='E_PERSISTENT_STATE',
            detail=detail,
            traceback=traceback.format_exc(limit=15),
        )
        try:
            self.conn.send(f'E_PERSISTENT_STATE: {detail}')
        except (OSError, EOFError):
            # A disconnected client cannot receive the report. The service log has it.
            return

    def release(self):
        """Drop private buffers before waking waiters, including on a partial setup."""
        try:
            if self.state is not None:
                release_device(self.state, self.geometry, retain_pool=True)
        except Exception as exc:
            self.emit(
                self.name,
                'persistent_cleanup_error',
                reason='E_PERSISTENT_CLEANUP',
                detail=f'{type(exc).__name__}: {exc}',
            )
        finally:
            self.state = self.geometry = self.pieces = self.observer_bundle = self.payload = None
            self._return_reservation()

    def _return_reservation(self):
        service = self.service
        try:
            if self.acquired is not None:
                service.reservations.pop(self.name, None)
                service.allocations.pop(self.name, None)
                self.emit(
                    self.name,
                    'gpu_released',
                    seconds=time.monotonic() - self.acquired,
                    roundtrip_seconds=self.wait_seconds,
                    cpu_seconds=time.thread_time() - self.cpu_start,
                )
        finally:
            try:
                if not service.reservations:
                    service.token.release()
            finally:
                service.compute_lock.notify_all()


def persistent_service(root, backend, lock, active_limit, rss_gb):
    """One process/context; threads yield the compute lock only for CPU replay.

    GPU arithmetic is serialized between callbacks, avoiding concurrent scratch
    peaks and RawKernel compilation races. Live states remain device-resident.
    """
    import threading
    from multiprocessing import AuthenticationError
    from multiprocessing.connection import Listener
    from types import SimpleNamespace

    # Install before importing any module that binds TIMERS/stage by value.
    _thread_local_timers()
    from ..solve.source_iteration import Solver
    from ..backends.flags import ksplit_setting
    from ..solve.bundle_queries import evaluate_query
    from ..foundation.host_limits import monitor, rss_cap_gb
    from ..backends.compile_cache import configure
    from .solve_worker import solve_chunk

    if not 0 < rss_gb <= rss_cap_gb():
        raise RuntimeError('E_PIPELINE_RSS_BUDGET')
    stop = threading.Event()
    threading.Thread(target=monitor, args=(stop, rss_gb * 1e9), daemon=True).start()
    root = Path(root)

    # Define the subclass once, after installing the per-thread timers.
    # The current piece belongs to the solver instance, never to a class closure.
    class ServiceSolver(Solver):
        def initialize(self):
            if self.first_moments is None:
                self.pieces.switch('first_light')
                super().initialize()
                self.pieces.switch('sos_iteration')

    lib = SimpleNamespace(
        Solver=ServiceSolver,
        ksplit_setting=ksplit_setting,
        evaluate=evaluate_query,
        configure=configure,
        solve_chunk=solve_chunk,
    )
    environ = dict(os.environ)
    service = ResidentService(
        root, backend, lock, active_limit, lib, Device.from_environment(environ),
        limit_text=environ.get('SOSFUSE2_POOL_LIMIT_GIB', '').strip(),
    )
    del environ
    listener = Listener(str(root / 'socket'), backlog=64, authkey=bytes.fromhex(os.environ['SOS_PERSISTENT_KEY']))
    (root / 'ready').write_text(str(os.getpid()))
    service.emit('GPU_SERVICE', 'gpu_service_ready')
    while True:
        try:
            conn = listener.accept()
        except (OSError, EOFError, AuthenticationError) as exc:
            # A worker that dies inside the handshake must not take the service (and every live state) down.
            service.emit(
                'GPU_SERVICE', 'accept_failed', reason='E_PERSISTENT_ACCEPT', detail=f'{type(exc).__name__}: {exc}'
            )
            continue
        threading.Thread(target=service.handle, args=(conn,), daemon=True).start()


if __name__ == '__main__':
    import sys

    persistent_service(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]))
