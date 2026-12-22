"""Test one service thread and its CPU peer over a real pipe, without a GPU."""

import json
from multiprocessing import Pipe
import threading
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from sosfuse2.backends.transport_settings import Device, Diagnostics, Mlx, Transport
from sosfuse2.foundation.top import Domain
from sosfuse2.jobs import pipeline_execution as execution
from sosfuse2.jobs.solve_worker import solve_chunk
from sosfuse2.jobs.pipeline_ipc import wire_recv, wire_send
from sosfuse2.solve.source_iteration import Solver


class Kernel:
    def __init__(self):
        self.split = SimpleNamespace()

    diagnostics = Diagnostics()
    xp = np
    L = 16
    domain = Domain()
    profile_n = 2
    profile_consumed = {}
    sync = memory = staticmethod(lambda: None)
    host = staticmethod(np.asarray)


def solve_constant(solver, limit, tolerance, **kwargs):
    solver.apply = lambda field: np.ones_like(field)
    return solve_chunk(solver, limit, tolerance, **kwargs)


def payload():
    bundle = SimpleNamespace(arrays={'directions': np.ones((2, 3), 'f4')})
    return dict(
        solver=SimpleNamespace(geo=SimpleNamespace(ns=1), W=1, strato=None),
        L=16,
        transport=Transport(),
        anderson_history='device',
        constants={},
        groups={},
        bundle=bundle,
        ground_bundle=bundle,
        observer=dict(raws=[], bundle=bundle),
        tables=dict(batches=[], group=32),
    )


def open_service(tmp_path):
    lib = SimpleNamespace(
        Solver=Solver,
        evaluate=lambda s, rays, field, *args, **kwargs: field[0, 0].copy(),
        solve_chunk=solve_constant,
    )
    service = execution.ResidentService(tmp_path, 'numpy', tmp_path / 'device.lock', 2, lib, Device(cells=3))
    service.xp = np
    events, kernels = [], []

    def emit(name, phase, **data):
        events.append((phase, dict(identifier=name, **data)))

    def kernel(*args):
        value = Kernel()
        kernels.append(weakref.ref(value))
        return value

    service.emit = emit
    service.kernel = kernel
    return service, events, kernels


def test_cpu_wait_logs_an_unbounded_budget(tmp_path, monkeypatch, capsys):
    service = execution.ResidentService(tmp_path, 'numpy', tmp_path / 'device.lock', 1, None, Device())
    service.xp = np
    service.reservations['busy'] = 123
    # Simulate the other thread returning its slot just after this one waits.
    monkeypatch.setattr(service.compute_lock, 'wait', lambda timeout: service.reservations.pop('busy'))
    with service.compute_lock:
        reserved, fields = service.admit('next', (), 100, 8, (18, 1), dict(ksplit_floor=0))
    service.token.release()
    assert reserved == 244 and fields['field_reserve']['available_bytes'] is None
    [wait] = [row for row in map(json.loads, capsys.readouterr().out.splitlines()) if row['phase'] == 'vram_wait']
    assert wait['id'] == 'next' and wait['required_bytes'] == reserved and wait['available_bytes'] is None


def reply_to_observer(service, client, disconnect):
    values = wire_recv(client, service.emit, 'S')
    # While the service thread waits for the CPU result, a second thread can
    # take the lock. The first state's reservation must remain in force.
    assert service.compute_lock.acquire(timeout=5)
    try:
        assert service.reservations['S'] > 0
        assert service.token.file is not None
    finally:
        service.compute_lock.release()
    if disconnect:
        client.close()
    else:
        client.send(np.broadcast_to(values, (5, 7, 1)).copy())


@pytest.mark.parametrize('failure', [None, 'setup', 'upload', 'solve', 'observer', 'cleanup'])
def test_service_releases_state_and_token(tmp_path, monkeypatch, failure):
    service, events, kernels = open_service(tmp_path)
    state = payload()
    if failure == 'setup':
        state['constants'] = {2: dict(solar_beams={})}  # a rejected resident geometry
    if failure == 'upload':
        from sosfuse2.jobs import pipeline_payload

        promoted = []

        def fail_on_ground(bundle, xp):
            if promoted:
                raise MemoryError('ground allocation failed')
            uploaded = np.empty(1)
            promoted.append(weakref.ref(uploaded))
            return uploaded

        monkeypatch.setattr(pipeline_payload, 'promote_bundle', fail_on_ground)
    if failure == 'solve':

        def fail_to_converge(self, *args):
            raise RuntimeError('E_TEST_CONVERGENCE')

        monkeypatch.setenv('SOSFUSE2_STATE_ID', 'unrelated')
        monkeypatch.setattr(Solver, 'solve', fail_to_converge)
    if failure == 'cleanup':

        def raise_cleanup_error(*args, **kwargs):
            raise RuntimeError('test cleanup failed')

        monkeypatch.setattr(execution, 'release_device', raise_cleanup_error)

    client, server = Pipe()
    worker = threading.Thread(target=service.serve, args=(server, None), daemon=True)
    worker.start()
    try:
        client.send(('S', 4, 32, 1, 1e-3))
        with wire_send(client, state, tmp_path, service.emit, 'S'):
            for _ in range(9):  # at most two observer calls per iteration, then a result
                assert client.poll(5)
                message = client.recv()
                if failure == 'setup':
                    assert message.startswith('E_PERSISTENT_STATE: ValueError: E_REFRACTION_BACKEND')
                    break
                if failure == 'upload':
                    assert message == 'E_PERSISTENT_STATE: MemoryError: ground allocation failed'
                    break
                if failure == 'solve':
                    assert message == 'E_PERSISTENT_STATE: RuntimeError: E_TEST_CONVERGENCE'
                    break
                if message == 'observer':
                    reply_to_observer(service, client, failure == 'observer')
                    if failure == 'observer':
                        break
                    continue
                assert message == 'done'
                field, stats, timings, tables, *_ = wire_recv(client, service.emit, 'S')
                client.send('ack')
                np.testing.assert_array_equal(field, np.ones((1, 163, 1), dtype='f4'))
                assert stats['evaluations'] == 2 and tables == []
                assert timings['vram_admission']['reserved_bytes'] > 0
                break
            else:
                pytest.fail('service exceeded the evaluation limit')
    finally:
        client.close()
        worker.join(timeout=5)
    assert not worker.is_alive() and server.closed
    assert service.reservations == service.allocations == {}
    assert service.token.file is None
    assert len(kernels) == 1 and kernels[0]() is None
    if failure == 'upload':
        assert len(promoted) == 1 and promoted[0]() is None
    phases = [phase for phase, _ in events]
    assert phases.count('gpu_acquired') == phases.count('gpu_released') == 1
    assert ('persistent_error' in phases) == (failure in ('observer', 'setup', 'upload', 'solve'))
    assert ('persistent_cleanup_error' in phases) == (failure == 'cleanup')
    if failure == 'solve':
        [failed] = [data for phase, data in events if phase == 'solve_failed']
        assert failed['identifier'] == 'S' and failed['termination'] == 'E_TEST_CONVERGENCE'
        assert failed['tolerance'] == 1e-3 and failed['max_eval'] == 4
        assert phases.index('solve_failed') < phases.index('persistent_error')
    if failure:
        error = 'persistent_cleanup_error' if failure == 'cleanup' else 'persistent_error'
        assert phases.index(error) < phases.index('gpu_released')
    assert sorted(p.name for p in tmp_path.iterdir()) == ['device.lock']


@pytest.mark.parametrize('retain_pool,reuse_endpoints', [(False, False), (True, False), (False, True)])
def test_transport_buffers_die_before_releasing_the_pool(retain_pool, reuse_endpoints):
    """Retaining a solver for deferred replay must not pin its private device arrays."""
    from sosfuse2.solve.source_solver import Kernel as TransportKernel

    events, references = [], []

    def private_array():
        array = np.empty(1)
        references.append(weakref.ref(array))
        return array

    def free():
        assert not any(ref() is not None for ref in references)
        events.append('free')

    k = TransportKernel(transport=Transport(), device=Device(), mlx=Mlx(), diagnostics=Diagnostics())
    k.xp = SimpleNamespace(get_default_memory_pool=lambda: SimpleNamespace(free_all_blocks=free))
    k.sync = lambda: events.append('sync')
    k.split.ksplit_aero = private_array()
    k.ground_sh_tables['state'] = private_array()
    k.fast._sh_spline_bases[4] = (private_array(),)
    k.device_constants['state'] = dict(profile_table=private_array())
    k.device_profile_identity = {1: 'profile'}
    k.device_layer_sha256 = {2: 'layers'}
    k.raw['compiled'] = object()
    k.attributes['compiled'] = {'num_regs': 12}
    geometry = SimpleNamespace(
        bundle=SimpleNamespace(ksplit={'columns': private_array()}),
        ground_bundle=SimpleNamespace(ksplit={'columns': private_array()}),
    )
    execution.release_device(SimpleNamespace(kernel=k), geometry, retain_pool, reuse_endpoints=reuse_endpoints)
    assert events[0] == 'sync' and events.count('free') == int(not retain_pool)
    assert not any(ref() is not None for ref in references)
    assert not k.device_profile_identity and not k.device_layer_sha256
    assert 'compiled' in k.raw and k.attributes['compiled']['num_regs'] == 12
    if reuse_endpoints:
        assert geometry.bundle.ksplit is None and geometry.ground_bundle.ksplit is None
    else:
        assert geometry.bundle is geometry.ground_bundle is None


@pytest.mark.parametrize('tracing', ['neither', 'worker', 'service'])
def test_request_settings_and_independent_tracing(tmp_path, monkeypatch, tracing):
    from contextlib import nullcontext
    from sosfuse2.solve.solver_settings import SolverSettings
    from sosfuse2.backends import vram_trace
    from sosfuse2.jobs import run_chunks, pipeline_tables
    from sosfuse2.solve.source_solver import Kernel as TransportKernel

    service, _, _ = open_service(tmp_path)
    del service.kernel  # use the real NumPy kernel
    seen = []

    def solve(solver, *args, **kwargs):
        seen.append(solver.kernel)
        return solve_constant(solver, *args, **kwargs)

    service.lib.solve_chunk = solve
    state = payload()

    kernel = TransportKernel(
        L=16, transport=Transport(deterministic=True, ksplit=0, fmad=True, fastmath=False, ground_sh=16),
        device=Device(cells=12), mlx=Mlx(tile_samples=128), diagnostics=Diagnostics(nvtx=True),
    )
    s = SimpleNamespace(kernel=kernel, W=1, ext=0, rf=0, af=0, asca=0, geo=SimpleNamespace(ns=1, h=0, chi=0))
    geometry = SimpleNamespace(bundle=state['bundle'], ground_bundle=state['ground_bundle'], groups={})
    chunk = SimpleNamespace(index=7, count=1, s=s)
    args = SimpleNamespace(backend='numpy', max_eval=4, block_size=128, threads=1)
    inputs = SimpleNamespace(service_root=tmp_path, service_key='00', cfg={'anderson_tol': 1e-3}, settings=SolverSettings(anderson_history='host'))
    job = SimpleNamespace(args=args, name='S', inputs=inputs, trace=None)
    client, server = Pipe()
    monkeypatch.setattr(execution, '_persistent_connection', lambda root, key: client)

    def observe(values):
        return np.broadcast_to(values, (5, 7, 1)).copy()

    monkeypatch.setattr(execution, '_prepare_observer', lambda *a: (state['observer'], observe))
    monkeypatch.setattr(pipeline_tables.DeferredTable, 'capture', lambda *a: None)
    trace = vram_trace.Trace('S', service.emit, vram_trace.Ledger()) if tracing == 'service' else None
    worker = threading.Thread(target=service.serve, args=(server, trace), daemon=True)
    worker.start()
    try:
        with vram_trace.session('S', service.emit) if tracing == 'worker' else nullcontext() as job.trace:
            source, _, _ = run_chunks._solve_in_service(job, chunk, geometry, state['tables'], None, None)
    finally:
        client.close()
        worker.join(timeout=5)
    assert seen[0].deterministic == kernel.deterministic
    assert seen[0].transport_settings == kernel.transport_settings
    assert seen[0].ground_sh_l == 16 and seen[0].stage1_flags() == ('FMAD',)
    assert seen[0].mlx == kernel.mlx and seen[0].diagnostics == kernel.diagnostics
    assert seen[0].budget.launch_cells() == 3
    assert source.timings['anderson_history'] == 'host'
    if trace:
        assert trace.chunk == chunk.index
    assert 'vram_trace' not in source.timings
    assert (source.trace is not None) == (tracing == 'service')


def test_cupy_service_settings(tmp_path, monkeypatch):
    from unittest.mock import Mock

    device = Device(pool_limit_gib=5, field_reserve=7)
    request = payload()
    transport = request['transport'] = Transport(flags=('STRATO',), ksplit=0)
    lib = SimpleNamespace(configure=Mock(), ksplit_setting=Mock(return_value='0'))
    service = execution.ResidentService(tmp_path, 'cupy', tmp_path / 'lock', 2, lib, device)
    pool = Mock()
    pool.free_bytes.return_value = pool.used_bytes.return_value = 0
    xp = Mock()
    xp.get_default_memory_pool.return_value = pool
    xp.cuda.runtime.memGetInfo.return_value = (9 << 30, 10 << 30)
    monkeypatch.setattr(service, 'kernel', lambda *args: SimpleNamespace(xp=xp))
    monkeypatch.setattr(execution, 'wire_recv', lambda *args: request)
    conn = SimpleNamespace(recv=lambda: ('S', 4, 128, 1, 1e-3))
    chunk = execution._ResidentChunk(service, conn, None)
    chunk.receive()
    service.start_device(request, 1, 128)
    lib.configure.assert_called_once_with(tmp_path / 'nvrtc_cache', 'cupy', 128, device=device, transport=transport)
    lib.ksplit_setting.assert_called_once_with('cupy', transport.flags, 16, W=1, transport=transport)
    pool.set_limit.assert_called_once_with(size=5 << 30)
    assert chunk.items['source_fields'] == 7 * execution.admission_field_bytes(request['solver'])
