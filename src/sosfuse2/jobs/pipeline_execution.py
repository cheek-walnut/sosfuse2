"""CPU-only preparation and an opt-in exclusive GPU execution boundary.

Ephemeral objects stay in their state process. Existing persistent geometry and
output formats are untouched; CuPy is imported only after acquiring the token.
"""

import contextlib
import copy
import fcntl
import os
import time
import tempfile
import traceback
from pathlib import Path
from ..solve.bundle_queries import prepare_bundle
from ..backends import vram_trace
from ..backends.vram_budget import admission_items
from ..foundation import content_identity, dependencies, paths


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


def prepare_geometry(s, geometry, reduced):
    from ..solve.ray_geometry import Bundle
    import numpy as np

    if reduced:
        geometry.bundle = Bundle([geometry.cell(i) for i in range(s.geo.ns)], np)
        geometry.ground_bundle = Bundle([geometry.cell(i) for i in range(len(s.geo.chi))], np)
        geometry.stats['compact_bytes'] = geometry.bundle.bytes
    else:
        geometry.prepare()
    for bundle in (geometry.bundle, geometry.ground_bundle):
        prepare_bundle(s.kernel, s, bundle)


def promote_bundle(bundle, xp):
    """Upload the transport representation and this state's prepared optical columns."""
    from ..solve.ray_geometry import upload_geometry

    result = copy.copy(bundle)
    trace = vram_trace.current.get()
    label = (trace.item_name if trace else None) or 'geometry.main'
    upload_geometry(result, bundle.arrays, xp, label)
    for attr in ('density_columns', 'strato_columns'):
        if hasattr(bundle, attr):
            with vram_trace.item(f'{label}.{attr}'):
                columns = {
                    k: result.arrays['end_col'] if v is bundle.arrays['end_col'] else xp.asarray(v)
                    for k, v in getattr(bundle, attr).items()
                }
                setattr(result, attr, columns)
    return result


def _transport_payload(bundle):
    """Reuse immutable ray constants across spectral groups, keeping optical sidecars per group."""
    from ..solve.ray_geometry import device_paths

    if not hasattr(bundle, '_device_paths'):
        bundle._device_paths = device_paths(bundle.arrays)
    result = copy.copy(bundle)
    result.arrays = dict(bundle.arrays, **bundle._device_paths)
    del result._device_paths
    return result


def promote_solver(s, geometry, backend, block_size, threads):
    if backend == 'numpy':
        return
    from ..solve.source_solver import Kernel

    old = s.kernel
    if 'layers' in (getattr(s, 'density_optics', None) or {}):
        raise ValueError('E_LAYERS_BACKEND: homogeneous shells are not promoted from a CPU-prepared solver; '
                         'create the solver on the CUDA backend')
    from ..atmosphere.density import kernel_kwargs

    kernel = Kernel(
        threads,
        old.height,
        old.g,
        backend,
        block_size,
        flags=old.flags,
        L=old.L,
        domain=old.domain,
        **kernel_kwargs(getattr(old, 'profile_step_km', 0.5)),
    )  # ②b: same PROFILE_N as the CPU kernel
    # setup() holds NumPy constants only; the state identity is unchanged.
    kernel.constants = old.constants
    s.kernel = kernel
    geometry.s = s
    geometry.bundle = promote_bundle(geometry.bundle, kernel.xp)
    with vram_trace.item('geometry.ground'):
        geometry.ground_bundle = promote_bundle(geometry.ground_bundle, kernel.xp)
    kernel.sync()


def captured_queries(s, hs, part, ee, aa, dummy):
    """radiance_table._capture raws for the sun elevations hs[part], through host_cache.

    The query packs are pure geometry (observer, sun elevation, view grid, endpoint geometry;
    pack(ground=False) writes no columns), so one copy serves every state of a grid. Replay still
    checks every chunk's directions against these raws (E_REPLAY_DRIFT).
    """
    from ..outputs.radiance_table import _capture
    from ..precompute import host_cache
    import numpy as np

    capture = lambda: [_capture(s, hs[j], ee, aa, dummy) for j in part]
    root = getattr(s, 'host_cache_root', None)
    if root is None or not host_cache.enabled() or getattr(s, 'observer_refraction', False):
        return capture()
    from ..precompute.endpoint_identity import identity as geometry_identity

    common, signature = geometry_identity(s)
    b = s.ctx.b
    key = dict(
        kind='query01',
        common=common,
        observer_km=float(b.sh.OBS),
        radius_km=float(b.R),
        query_n=getattr(s.geo, 'query_n', 24),
        sun_elevation_deg=[float(hs[j]) for j in part],
        view=host_cache.array_hash(np.stack([ee, aa])),
        sources={
            'sosfuse2/' + name: content_identity.file_sha(paths.PKG / name)
            for name in dependencies.files('query')
        },
    )
    computed = []
    started = time.monotonic()

    def event(result):
        import json
        from ..precompute.column_parallel import event_fields

        print(
            json.dumps(
                dict(
                    event='PHASE',
                    phase='host_cache',
                    **event_fields(),
                    kind='query',
                    result=result,
                    seconds=time.monotonic() - started,
                )
            ),
            flush=True,
        )

    def build():
        captured = capture()
        computed.append(captured)
        flat = [g for raws in captured for g in raws]
        names = [k for k in flat[0] if k != 'nq']
        if any(list(g) != names + ['nq'] or g['nq'] != flat[0]['nq'] for g in flat) or any(
            g[k].shape[1:] != flat[0][k].shape[1:] for g in flat for k in names
        ):
            raise RuntimeError('E_QUERY_CACHE_LAYOUT: packs differ in fields or trailing shapes')
        return dict(
            {k: np.concatenate([g[k] for g in flat]) for k in names},
            query_rays=np.array([len(g['d']) for g in flat], 'i8'),
            query_packs=np.array([len(raws) for raws in captured], 'i8'),
            query_nq=np.array([flat[0]['nq']], 'i8'),
        )

    try:
        z = host_cache.cached(Path(root) / ('endpoints_' + signature) / 'query_cache', key, build)
    except host_cache.CacheUnavailable:
        out = computed[0] if computed else capture()
        event('unavailable')
        return out
    except RuntimeError as exc:
        if computed and str(exc).startswith('E_QUERY_CACHE_LAYOUT'):
            event('layout')
            return computed[0]
        raise
    event('miss' if computed else 'hit')
    if computed:
        return computed[0]
    names = [k for k in z if not k.startswith('query_')]
    cut = np.cumsum(z['query_rays'])[:-1]
    nq = int(z['query_nq'][0])
    parts = {k: np.split(z[k], cut) for k in names}
    flat = [dict({k: parts[k][i] for k in names}, nq=nq) for i in range(len(z['query_rays']))]
    edges = np.r_[0, np.cumsum(z['query_packs'])]
    return [flat[lo:hi] for lo, hi in zip(edges[:-1], edges[1:])]


def prepare_tables(s, hs, el, az, group, batch):
    from ..outputs.radiance_table import _groups
    from ..solve.ray_geometry import Bundle
    import numpy as np

    ee, aa = np.meshgrid(el, az, indexing='ij')
    dummy = np.empty(0, 'f4')
    prepared = []
    for b0 in range(0, len(hs), batch):
        part = list(range(b0, min(b0 + batch, len(hs))))
        captured = captured_queries(s, hs, part, ee, aa, dummy)
        flat = [g for raws in captured for g in raws]
        groups, sizes = _groups(flat, group)
        bundle = Bundle(groups, np)
        bundle.sizes = sizes
        prepare_bundle(s.kernel, s, bundle)
        prepared.append(dict(part=part, captured=captured, flat=flat, bundle=bundle))
    return dict(batches=prepared, ee=ee, aa=aa, hs=hs, group=group,
                curved_view=getattr(s, 'observer_refraction', False), shape=(len(hs), len(el), len(az), s.W))


def evaluate_tables(s, field, prepared, *, paired=False):
    """GPU transport + completed host collection; replay is deferred to CPU."""
    from ..outputs.radiance_table import _evaluate

    xp = s.kernel.xp
    import numpy as np

    if prepared.get('curved_view', False) != getattr(s, 'observer_refraction', False):
        raise ValueError('E_REFRACTION_VIEW: prepared table uses a different observer path')
    device_field = np.ascontiguousarray(field, 'f4') if xp is np else field
    results = []
    for b in prepared['batches']:
        with vram_trace.item('query.table_geometry'):
            bundle = None if xp is np else promote_bundle(b['bundle'], xp)
        if paired:
            # Only the sum of the three intensity components reaches either table.
            # Keep each order separate until after the FP64 solar multiplication.
            pair = np.empty((bundle.rays, s.W, 2), dtype='f8')
            for lane, first in enumerate((True, False)):
                _evaluate(s, b['flat'], device_field, first, prepared['group'], bundle,
                          table_query=True, intensity_out=pair[..., lane])
            results.append(pair)
        else:
            one = _evaluate(s, b['flat'], device_field, True, prepared['group'], bundle, table_query=True)
            multiple = _evaluate(s, b['flat'], device_field, False, prepared['group'], bundle, table_query=True)
            results.append((one, multiple))
        s.kernel.sync()
        del bundle
    return results


def replay_tables(s, prepared, results):
    from ..outputs.radiance_table import _replay, first_order_buffer
    import numpy as np

    table = np.empty(prepared['shape'], 'f4')
    first_table = first_order_buffer(s, table.shape)
    dummy = np.empty(0, 'f4')
    for b, values in zip(prepared['batches'], results):
        offset = 0
        for j, raws in zip(b['part'], b['captured']):
            args = (s, prepared['hs'][j], prepared['ee'], prepared['aa'], dummy, raws)
            if isinstance(values, np.ndarray):
                n = prepared['ee'].size
                pair = _replay(*args, values[offset : offset + n], True, paired=True)
                one, multiple = pair[..., 0], pair[..., 1]
            else:
                n = len(raws)
                one = _replay(*args, values[0][offset : offset + n], True)[..., 0]
                multiple = _replay(*args, values[1][offset : offset + n], False)[..., 0]
            offset += n
            spec = (one + multiple).astype('f4')
            if not np.isfinite(spec).all() or (spec < 0).any():
                raise RuntimeError('E_RADIANCE_INVALID: nonfinite/negative')
            table[j] = spec
            if first_table is not None:
                first_table[j] = one
    return table


def release_device(s, geometry, retain_pool=False):
    """Caller drops Solver/field references first, then frees state allocations."""
    import numpy as np

    kernel = s.kernel
    if kernel.xp is np:
        return
    kernel.sync()
    if geometry is not None:
        geometry.bundle = None
        geometry.ground_bundle = None
    kernel.device_constants.clear()
    kernel.constants.clear()
    # Diagnostic Event objects contain no state arrays. Synchronize before the
    # pool release so no queued operation still refers to the buffers.
    kernel.sync()
    if not retain_pool:
        kernel.xp.get_default_memory_pool().free_all_blocks()


def device_payload(s, geometry):
    """Transient array transport for a prepared GPU apply, not a cache schema.

    Accepted solver closures and CPU quadrature modules stay with the producer.
    Only the fields consumed by the prepared Solver.apply path cross the queue.
    All optical sidecars must already exist, so GPU consumers never run CPU
    column integration using the omitted module references.
    """
    from types import SimpleNamespace

    if hasattr(s, 'solar_beams'):
        raise ValueError('E_REFRACTION_BACKEND: resident transport cannot restore refracted beams')
    constants = {}
    for (_, nq), original in s.kernel.constants.items():
        c = {k: v for k, v in original.items() if k != 'strato_old'}
        if 'density_optics' in c:
            c['density_optics'] = {k: v for k, v in c['density_optics'].items() if k != 'old'}
        for bundle in (geometry.bundle, geometry.ground_bundle):
            if 'strato_ext' in c:
                key = tuple(c['strato_profile'][k] for k in ('center', 'sigma', 'norm'))
                if key not in getattr(bundle, 'strato_columns', {}):
                    raise RuntimeError('E_PREPARED_STRATO_COLUMNS')
            if 'density_optics' in c:
                from ..atmosphere.density import profile_identity

                optics = c['density_optics']
                s.kernel.check_profile(optics, 'payload')
                key = profile_identity(optics)['sha256']  # source_solver.density_end_columns key
                if key not in getattr(bundle, 'density_columns', {}):
                    raise RuntimeError('E_PREPARED_DENSITY_COLUMNS')
        constants[nq] = c
    fields = {k: getattr(s, k) for k in ('W', 'ext', 'rf', 'af', 'asca')}
    if hasattr(s, 'ksplit_decision'):
        fields['ksplit_decision'] = s.ksplit_decision
    fields['geo'] = SimpleNamespace(ns=s.geo.ns, h=s.geo.h, chi=s.geo.chi)
    fields['strato'] = None if getattr(s, 'strato', None) is None else {k: v for k, v in s.strato.items() if k != 'old'}
    if getattr(s, 'tropo', None) is not None:
        fields['tropo'] = s.tropo
    return dict(
        solver=SimpleNamespace(**fields),
        constants=constants,
        bundle=geometry.bundle,
        ground_bundle=geometry.ground_bundle,
        flags=s.kernel.flags,
        height=s.kernel.height,
        g=s.kernel.g,
        block_size=s.kernel.block_size,
        L=s.kernel.L,
        profile_step_km=getattr(s.kernel, 'profile_step_km', 0.5),
        domain=s.kernel.domain,
    )


def install_constants(kernel, s, constants):
    """Prepared constants installed without setup() (payload restore, persistent service): each PROFILE table is checked
    against the kernel's PROFILE_N first; setup() checks again on every later read."""
    for c in constants.values():
        if 'solar_beams' in c:
            raise ValueError('E_REFRACTION_BACKEND: resident transport cannot restore refracted beams')
        if c.get('domain', kernel.domain) != kernel.domain:
            raise RuntimeError('E_PROFILE_N_MISMATCH: installed execution domain differs from kernel')
        if 'density_optics' in c:
            kernel.check_profile(c['density_optics'], 'install')
    kernel.constants = {(id(s), nq): c for nq, c in constants.items()}


def profile_service_event(kernel):
    """Fields of the service 'profile' PHASE. CuPy: the upload record of source_solver.constants_device. NumPy (no
    upload, uploaded_n None): consumed mask, identity and N from the host table the reference transport reads."""
    from ..atmosphere.density import evidence

    consumed = getattr(kernel, 'profile_consumed', None)
    if consumed is None:
        optics = next((c['density_optics'] for c in kernel.constants.values() if 'density_optics' in c), None)
        consumed = evidence(optics, kernel.profile_n)
        if optics is not None:
            kernel.check_profile(optics, 'service')
            consumed.update(uploaded_n=None, consumed_via='host table (NumPy reference transport, FP32 view)')
    return dict(
        where='service', compiled_n=kernel.profile_n, **{k: v for k, v in consumed.items() if k != 'compiled_n'}
    )


def restore_device_payload(payload, compiled):
    """Fresh state arrays/constants; process-local compiled code is shared."""
    from ..solve.source_solver import Kernel
    from ..solve.ray_geometry import TransientGeometry

    s = payload['solver']
    from ..atmosphere.density import kernel_kwargs

    kernel = Kernel(
        2,
        payload['height'],
        payload['g'],
        'cupy',
        payload['block_size'],
        flags=payload['flags'],
        L=payload['L'],
        domain=payload.get('domain'),
        **kernel_kwargs(payload.get('profile_step_km', 0.5)),
    )  # consumers re-check N (source_solver.check_profile)
    kernel.raw, kernel.attributes = compiled
    install_constants(kernel, s, payload['constants'])
    s.kernel = kernel
    geometry = TransientGeometry(s, None)
    geometry.bundle = promote_bundle(payload['bundle'], kernel.xp)
    with vram_trace.item('geometry.ground'):
        geometry.ground_bundle = promote_bundle(payload['ground_bundle'], kernel.xp)
    return s, geometry


class GeometryBuffers:
    """Wire locations for immutable arrays of this state's leased geometry."""

    def __init__(self, file):
        self.file = file
        self.locations = {}
        self.paths = {}

    def select(self, bundle):
        import numpy as np

        for value in bundle.arrays.values():
            if id(value) in self.locations or value.flags.writeable or not value.flags.c_contiguous:
                continue
            # The lease protects the packed files for the whole chunk loop.
            base = value
            while isinstance(base.base, np.ndarray):
                base = base.base
            if isinstance(base, np.memmap) and base.mode == 'r':
                offset = base.offset + value.ctypes.data - base.ctypes.data
                self.locations[id(value)] = (value, (str(base.filename), offset, value.nbytes))
        for value in bundle._device_paths.values():
            # These derived CSR records are computed once by _transport_payload.
            value.setflags(write=False)
            self.paths[id(value)] = value

    def location(self, view):
        key = id(view.obj)
        saved = self.locations.get(key)
        if saved is not None:
            return saved[1]
        if key in self.paths:
            location = (self.file.name, self.file.tell(), view.nbytes)
            self.file.write(view)
            self.locations[key] = (view.obj, location)
            return location
        return None


@contextlib.contextmanager
def geometry_buffers():
    with tempfile.NamedTemporaryFile(dir=os.environ['SOS_PERSISTENT_ROOT']) as file:
        buffers = GeometryBuffers(file)
        try:
            yield buffers
        finally:
            buffers.locations.clear()
            buffers.paths.clear()


# Production IPC uses protocol-5 out-of-band buffers in anonymous session files.
# Only small descriptors cross the socket; consumers mmap arrays without pickle
# array copies. The sender retains ownership until the matching reply arrives.
@contextlib.contextmanager
def wire_send(conn, value, root, emit, name, shared=None):
    import pickle

    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=root) as directory:
        offsets = []
        path = Path(directory) / 'arrays'
        shared_start = shared.file.tell() if shared is not None else 0
        with path.open('wb') as f:

            def buffer(b):
                view = b.raw()
                location = shared.location(view) if shared is not None else None
                if location is None:
                    location = (str(path), f.tell(), view.nbytes)
                    f.write(view)
                offsets.append(location)

            data = pickle.dumps(value, protocol=5, buffer_callback=buffer)
            size = f.tell() + len(data)
        if shared is not None:
            shared.file.flush()
            size += shared.file.tell() - shared_start
        (Path(directory) / 'object').write_bytes(data)
        conn.send((directory, offsets, size))
        emit(name, 'ipc_send', bytes=size, seconds=time.monotonic() - start)
        yield


def wire_recv(conn, emit, name):
    import mmap
    import pickle

    start = time.monotonic()
    message = conn.recv()
    # The service reports a failure as one 'E_PERSISTENT_STATE: <type>: <detail>' string in place of the descriptor;
    # unpacking it as (directory, offsets, size) would hide the reason (e.g. ENOSPC would become a ValueError).
    if isinstance(message, str):
        raise RuntimeError(message if message.startswith('E_') else 'E_PERSISTENT_STATE: ' + message)
    directory, offsets, size = message
    path = Path(directory)
    # ndarray bases retain the mmap until every loaded array is dropped.
    mappings = {}
    buffers = []
    for filename, offset, length in offsets:
        if not length:
            buffers.append(memoryview(bytearray()))
            continue
        if filename not in mappings:
            with open(filename, 'rb') as f:
                mappings[filename] = memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY))
        buffers.append(mappings[filename][offset : offset + length])
    value = pickle.loads((path / 'object').read_bytes(), buffers=buffers)
    emit(name, 'ipc_receive', bytes=size, seconds=time.monotonic() - start)
    return value


class PreparedSegments:
    """NumPy reference boundary quadrature, generated by its CPU state owner."""

    def __init__(self, old, groups):
        from ..foundation.top import Domain

        self.domain = getattr(old, 'domain', Domain())  # rays/column_table.integrate reads the top of the calculation
        self.rows = {
            self.key(g['p'], g['d'], 24): list(old.geometry_segments(g['p'], g['d'], 24)) for g in groups.values()
        }

    @staticmethod
    def key(p, d, n):
        import hashlib

        return (n, hashlib.sha256(p.tobytes() + d.tobytes()).digest())

    def geometry_segments(self, p, d, n):
        return iter(self.rows[self.key(p, d, n)])


def persistent_chunk(s, geometry, tables, a, name, emit, *, tol=None, shared=None, on_sent=None):
    """CPU closure owner. Service calls back once for every observer evaluation."""
    import numpy as np
    from multiprocessing.connection import Client
    from ..solve.source_solver import Solver
    from ..solve.ray_geometry import Bundle
    from ..outputs.radiance_table import _groups

    root = Path(os.environ['SOS_PERSISTENT_ROOT'])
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
        if os.environ.get('SOS_PERSISTENT_TEST_PREP_FAIL') == name:
            raise RuntimeError('E_PERSISTENT_PREPARE_INJECTED')
        prepared = {}

        def capture(_s, raws, _field, _first, _group, _bundle):
            groups, sizes = _groups(raws, 32 if a.fixed_boxes else 64)
            bundle = Bundle(groups, np)
            bundle.sizes = sizes
            prepare_bundle(s.kernel, s, bundle)
            prepared.update(raws=raws, bundle=bundle)
            return [np.zeros((len(g['d']), s.W, 4), 'f4') for g in raws]

        observer = Solver(s, geometry, prepared=True, box_evaluate=capture)
        observer.boxes_fixed(np.empty(0, 'f4'))
        payload = device_payload(s, geometry)
        if a.backend != 'numpy':
            for key in ('bundle', 'ground_bundle'):
                payload[key] = _transport_payload(payload[key])
                if shared is not None:
                    shared.select(getattr(geometry, key))
            # The device kernel reads the compact ground rows. Dense rows are
            # used only by the reference transport. Replay stays on the producer.
            for c in payload['constants'].values():
                c.pop('gd', None)
                c.pop('gv', None)
            tables = dict(
                group=tables['group'], batches=[dict(flat=None, bundle=b['bundle']) for b in tables['batches']]
            )
            prepared['raws'] = None
        trace = vram_trace.current.get()
        if trace is not None:
            payload['vram_chunk'] = trace.chunk
        if a.backend == 'numpy':
            for (_, nq), original in s.kernel.constants.items():
                target = payload['constants'][nq]
                if 'strato_old' in original:
                    target['strato_old'] = PreparedSegments(original['strato_old'], geometry.groups)
                if 'density_optics' in original:
                    target['density_optics']['old'] = PreparedSegments(
                        original['density_optics']['old'], geometry.groups
                    )
        payload.update(groups=geometry.groups if a.backend == 'numpy' else {}, tables=tables, observer=prepared)
        emit(name, 'cpu_prepare_done', cuda_imported='cupy' in __import__('sys').modules)
        emit(name, 'gpu_wait')
        if tol is None:
            from .run_state import effective_tol
            tol = effective_tol({})
        conn.send((name, a.max_eval, a.block_size, a.threads, tol))
        with wire_send(conn, payload, root, emit, name, shared):
            if on_sent is not None:
                on_sent()
            while True:
                message = conn.recv()
                if message == 'observer':
                    values = wire_recv(conn, emit, name)
                    observer.box_evaluate = lambda *_: values
                    delay = float(os.environ.get('SOS_PERSISTENT_TEST_OBSERVER_DELAY', '0'))
                    if delay:
                        time.sleep(delay)
                    result = observer.boxes_fixed(np.empty(0, 'f4'))
                    conn.send(result)
                elif message == 'done':
                    result = wire_recv(conn, emit, name)
                    conn.send('ack')
                    return result
                else:
                    raise RuntimeError(
                        message
                        if isinstance(message, str) and message.startswith('E_')
                        else 'E_PERSISTENT_STATE: ' + str(message)
                    )
    except (EOFError, ConnectionError, OSError) as exc:
        raise RuntimeError(f'E_PERSISTENT_SERVICE_LOST: {type(exc).__name__}: {exc}') from exc
    finally:
        conn.close()


def _admission_reservation(payload_bytes, field_bytes, requested, minimum, available, floor, *, alone):
    """Return the base reservation and event fields. None for the fields means wait for another resident."""
    from ..backends.device_profile import reserved_field_bytes

    base = payload_bytes + reserved_field_bytes(field_bytes, requested)
    effective = requested
    reason = 'requested_fits'
    # A lone state can use the exact KSPLIT preflight even when its nominal floor does not fit.
    if base + (0 if alone else floor) > available:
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
            'available_bytes': None if available == float('inf') else available,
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


def _payload_bytes(payload, backend):
    """Bytes of the arrays a state brings to the device, counted from the buffers of its pickled payload."""
    import pickle

    arrays = []
    pickle.dumps(payload, protocol=5, buffer_callback=lambda b: arrays.append(b.raw().nbytes))
    payload_bytes = sum(arrays)
    # Prepared paths include the three device floats per ray. Original
    # directions still cross the wire for host column reconstruction.
    if backend == 'cupy':
        directions = {}
        for key in ('bundle', 'ground_bundle'):
            host = payload[key].arrays
            if 'ray_geometry' in host:
                d = host['dirs']
                directions[id(d)] = d.nbytes - 4 * d.size
        payload_bytes -= sum(directions.values())
    return payload_bytes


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

    def __init__(self, root, backend, lock, active_limit, lib):
        import threading

        self.root, self.backend, self.active_limit, self.lib = root, backend, active_limit, lib
        self.output_lock = threading.Lock()
        self.compute_lock = threading.Condition(threading.RLock())
        self.reservations = {}
        self.allocations = {}  # actual live pool bytes per resident state, at each compute lock handoff
        self.compiled = {}
        self.token = GpuToken(lock, 'GPU_SERVICE', self.emit)
        self.xp = None
        self.pool_limit = None
        self.ksplit_waiting = set()  # states whose KSPLIT allocation waits for room (solve/ksplit.py vprod_columns)
        self.ledger = vram_trace.Ledger() if vram_trace.enabled(backend) else None

    def emit(self, name, phase, **data):
        import json

        with self.output_lock:
            print(
                json.dumps(
                    dict(
                        event='PHASE',
                        id=name,
                        phase=phase,
                        timestamp_ns=time.time_ns(),
                        monotonic_ns=time.monotonic_ns(),
                        pid=os.getpid(),
                        **data,
                    )
                ),
                flush=True,
            )

    def kernel(self, payload, threads, block_size):
        return self.lib.Kernel(
            threads,
            payload['height'],
            payload['g'],
            self.backend,
            block_size,
            flags=payload['flags'],
            L=payload['L'],
            domain=payload.get('domain'),
            **self.lib.kernel_kwargs(payload.get('profile_step_km', 0.5)),
        )

    def start_device(self, payload, threads, block_size):
        """Before the first admission: set the compile cache, load the array module and apply the pool limit."""
        self.lib.configure(self.root / 'nvrtc_cache', self.backend, block_size)
        prototype = self.kernel(payload, threads, block_size)
        self.xp = prototype.xp
        if self.backend == 'cupy':
            from sosfuse2.backends.device_profile import apply_pool_limit

            self.pool_limit, _ = apply_pool_limit(self.xp)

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
            available = float('inf')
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

        KSPLIT (default on CuPy, source_solver.ksplit_setting) sizes its columns, plans and aerosol buffer from free
        VRAM. With several resident states it stays out of the other states' reservations (ksplit_room) and adds what
        it holds to its own (ksplit_hold), so a later state is admitted only into memory nobody claims.
        """
        import weakref

        kernel.ksplit_other_bytes = lambda: sum(v for k, v in self.allocations.items() if k != name)
        kernel.ksplit_emit = lambda decision: self.emit(name, 'KSPLIT_FALLBACK', **decision)
        if not ksplit:
            return
        # The callbacks become attributes of the kernel. A strong reference from them would keep the kernel and the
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
                max(int(held), floor, getattr(kernel, 'ksplit_planned_bytes', 0)) if kernel.ksplit else 0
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

        kernel.ksplit_room, kernel.ksplit_hold, kernel.ksplit_wait = ksplit_room, ksplit_hold, ksplit_wait

    def handle(self, conn):
        if self.ledger is None:
            return self.serve(conn, None)
        with vram_trace.session('UNKNOWN', self.emit, self.ledger) as trace:
            return self.serve(conn, trace)

    def serve(self, conn, trace):
        """Serve one state on its own thread: receive it, admit it, solve it, send the tables and release it.

        The thread holds the compute lock from admission to the result. `observer` yields it while the client replays on the
        CPU. Whatever ends the thread is reported to the client before the reservation is released.
        """
        lib, root, backend, compute_lock, emit = self.lib, self.root, self.backend, self.compute_lock, self.emit
        name = 'UNKNOWN'
        admitted = False
        s = geometry = solver = field = None
        observer_bundle = kernel = pieces = None
        start = time.monotonic()
        cpu_start = time.thread_time()
        wait_seconds = 0.0
        try:
            name, max_eval, block_size, threads, tol = conn.recv()
            payload = wire_recv(conn, emit, name)
            if trace is not None:
                trace.name, trace.chunk = name, payload['vram_chunk']
            # Reservation is deliberately conservative; no active state is evicted.
            # Includes resident geometry/constants plus Anderson vectors and scratch.
            payload_bytes = _payload_bytes(payload, backend)
            state = payload['solver']
            field_bytes = state.geo.ns * (1132 if state.strato is not None else 571) * state.W * 4
            from ..backends.device_profile import field_reserve_factors

            reserve = field_reserve_factors()
            ksplit = (
                self.active_limit > 1
                and backend == 'cupy'  # one resident state keeps sizing from free VRAM as before
                and lib.ksplit_setting(backend, payload['flags'], payload['L'], W=state.W) in ('1', '2', '3')
            )
            # Items at the requested reserve. A lone state admitted with a reduced reserve records its own field bytes below.
            items = admission_items(state, payload_bytes, ksplit)
            floor = items['ksplit_floor']
            with compute_lock:
                required, admission = self.admit(
                    name, (payload, threads, block_size), payload_bytes, field_bytes, reserve, items
                )
                items['source_fields'] = required - payload_bytes
                reserved = required + floor
                self.reservations[name] = reserved
                admitted = True
                start = time.monotonic()
                emit(name, 'gpu_acquired', reserved_bytes=reserved, items=items, **admission)
                kernel = self.kernel(payload, threads, block_size)
                self.ksplit_hooks(kernel, name, required, floor, ksplit)
                # RawKernel and attribute keys include the PROFILE grid; block size is per Kernel.
                # Consumers re-check compiled/optics/table N.
                kernel.raw, kernel.attributes = self.compiled.setdefault((block_size, payload['L']), ({}, {}))
                s = payload['solver']
                s.kernel = kernel
                install_constants(kernel, s, payload['constants'])
                geometry = lib.TransientGeometry(s, None)
                geometry.groups = payload['groups']
                geometry.bundle = promote_bundle(payload['bundle'], self.xp)
                with vram_trace.item('geometry.ground'):
                    geometry.ground_bundle = promote_bundle(payload['ground_bundle'], self.xp)
                rays = payload['observer']['raws']
                with vram_trace.item('query.observer_geometry'):
                    observer_bundle = promote_bundle(payload['observer']['bundle'], self.xp)
                emit(
                    name,
                    'service_setup_done',
                    seconds=time.monotonic() - start,
                    cpu_seconds=time.thread_time() - cpu_start,
                )
                pieces = GpuPieces(name, kernel, emit, trace)

                def observer(field):
                    nonlocal wait_seconds
                    pieces.end()
                    pieces.begin('observer_transport')
                    values = lib.evaluate(s, rays, field, False, 32, observer_bundle, table_query=False)
                    pieces.end()
                    conn.send('observer')
                    # Other state threads can perform first-light/apply/table here.
                    before = time.monotonic()
                    self.account(name)
                    compute_lock.release()
                    try:
                        with wire_send(conn, values, root, emit, name):
                            result = conn.recv()
                    finally:
                        compute_lock.acquire()
                        wait_seconds += time.monotonic() - before
                    pieces.begin('sos_iteration')
                    return result

                class ServiceSolver(lib.Solver):
                    def initialize(self):
                        if self.first_moments is not None:
                            return
                        pieces.end()
                        pieces.begin('first_light')
                        super().initialize()
                        pieces.end()
                        pieces.begin('sos_iteration')

                solver = ServiceSolver(s, geometry, prepared=True, observer=observer)
                solver.timings.update(admission)
                solver.timings['vram_admission'] = dict(reserved_bytes=reserved, items=dict(items))
                solve_start = time.monotonic()
                field, stats = lib.solve_chunk(solver, max_eval, tol)
                pieces.end()
                # ②b: what this service kernel compiled and consumed (pipeline.py collects it into pipeline_summary).
                emit(name, 'profile', **profile_service_event(kernel))
                solve_seconds = time.monotonic() - solve_start
                pieces.begin('table_transport')
                table_start = time.monotonic()
                collected = evaluate_tables(s, field, payload['tables'], paired=backend == 'cupy')
                table_seconds = time.monotonic() - table_start
                result = (kernel.host(field), stats, solver.timings, collected, solve_seconds, table_seconds)
                pieces.end()
                if trace is not None:
                    solver.timings['vram_trace'] = trace.summary()
                conn.send('done')
                with wire_send(conn, result, root, emit, name):
                    conn.recv()
                del observer_bundle, result
        except BaseException as exc:  # noqa: BLE001 - Report any state-thread exit to its client before cleanup.
            if trace is not None:
                trace.report_oom(exc)
            # The traceback names the failing call (str(exc) alone hid the KSPLIT=3 default CUDA profile c0+None).
            emit(
                name,
                'persistent_error',
                reason='E_PERSISTENT_STATE',
                detail=f'{type(exc).__name__}: {exc}',
                traceback=traceback.format_exc(limit=15),
            )
            try:
                conn.send(f'E_PERSISTENT_STATE: {type(exc).__name__}: {exc}')
            except (OSError, EOFError):
                pass
        finally:
            try:
                with compute_lock:
                    try:
                        solver = field = None
                        if s is not None:
                            release_device(s, geometry, retain_pool=True)
                            # First-light caches also own state-private device arrays.
                            s.kernel.__dict__.pop('_fl_gtab', None)
                            s.kernel.__dict__.pop('_fl_segoff', None)
                    except Exception as exc:  # noqa: BLE001 - Record device cleanup failures and release reservations.
                        emit(
                            name, 'persistent_cleanup_error', reason='E_PERSISTENT_CLEANUP',
                            detail=f'{type(exc).__name__}: {exc}',
                        )
                    finally:
                        observer_bundle = kernel = pieces = None
                        s = geometry = None
                        if admitted:
                            self.reservations.pop(name, None)
                            self.allocations.pop(name, None)
                            emit(
                                name,
                                'gpu_released',
                                seconds=time.monotonic() - start,
                                roundtrip_seconds=wait_seconds,
                                cpu_seconds=time.thread_time() - cpu_start,
                            )
                        if not self.reservations:
                            self.token.release()
                        compute_lock.notify_all()
            finally:
                conn.close()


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
    from ..solve.source_solver import Kernel, Solver, ksplit_setting
    from ..atmosphere.density import kernel_kwargs
    from ..solve.ray_geometry import TransientGeometry
    from ..outputs.radiance_table import _evaluate
    from ..foundation.host_limits import monitor, rss_cap_gb
    from ..backends.compile_cache import configure
    from .run_state import solve_chunk

    if not 0 < rss_gb <= rss_cap_gb():
        raise RuntimeError('E_PIPELINE_RSS_BUDGET')
    stop = threading.Event()
    threading.Thread(target=monitor, args=(stop, rss_gb * 1e9), daemon=True).start()
    root = Path(root)
    lib = SimpleNamespace(
        Kernel=Kernel,
        Solver=Solver,
        ksplit_setting=ksplit_setting,
        kernel_kwargs=kernel_kwargs,
        TransientGeometry=TransientGeometry,
        evaluate=_evaluate,
        configure=configure,
        solve_chunk=solve_chunk,
    )
    service = ResidentService(root, backend, lock, active_limit, lib)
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
