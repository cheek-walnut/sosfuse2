"""Array lifetimes, observer replay and error propagation through the persistent service."""

import multiprocessing as mp

import numpy as np
import pytest

from sosfuse2.jobs.pipeline_ipc import geometry_buffers, receive_result, wire_recv, wire_send


def _quiet(*_, **__):
    pass


def test_service_error_string_raises_with_its_reason():
    a, b = mp.Pipe()
    a.send('E_PERSISTENT_STATE: OSError: [Errno 28] No space left on device')
    with pytest.raises(RuntimeError, match=r'^E_PERSISTENT_STATE: OSError: \[Errno 28\]'):
        wire_recv(b, _quiet, 'S')
    a.send('unexpected text')
    with pytest.raises(RuntimeError, match='^E_PERSISTENT_STATE: unexpected text$'):
        wire_recv(b, _quiet, 'S')


@pytest.mark.parametrize('reference', [True, False])
def test_only_the_active_solver_contributes_quadrature_constants(tmp_path, reference):
    """A second state may use the same order, or a different spectral chunk."""
    from types import SimpleNamespace

    from sosfuse2.jobs import pipeline_payload as transfer
    from sosfuse2.solve.source_solver import Kernel

    kernel = Kernel(backend='numpy', L=16)
    state = SimpleNamespace(
        kernel=kernel,
        W=1,
        ext=0,
        rf=0,
        af=0,
        asca=0,
        geo=SimpleNamespace(ns=1, h=0, chi=0),
    )
    other = SimpleNamespace()
    kernel.constants = {
        (id(state), 4): dict(W=1, ext=np.array([3.0])),
        (id(other), 4): dict(W=15, ext=np.array([6.0])),
        (id(other), 8): dict(W=15, ext=np.array([9.0])),
    }
    bundle = SimpleNamespace(arrays={'directions': np.ones((2, 3), 'f4')})
    geometry = SimpleNamespace(bundle=bundle, ground_bundle=bundle, groups={})
    payload = transfer.device_payload(state, geometry, reference=reference)
    sender, receiver = mp.Pipe()
    with sender, receiver, wire_send(sender, payload, tmp_path, _quiet, 'S'):
        received = wire_recv(receiver, _quiet, 'S')
        assert set(received['constants']) == {4}
        service_kernel = transfer.kernel_from_payload(received, 'numpy', threads=1)
        restored = transfer.restore_geometry(received, service_kernel)
        assert set(service_kernel.constants) == {(id(restored.s), 4)}
        values = service_kernel.setup(restored.s, 4)
        assert values['W'] == 1
        np.testing.assert_array_equal(values['ext'], [3.0])
    assert len(kernel.constants) == 3


def test_descriptor_round_trip_still_works(tmp_path):
    a, b = mp.Pipe()
    value = dict(x=np.arange(5.0), n=3)
    with wire_send(a, value, tmp_path, _quiet, 'S'):
        got = wire_recv(b, _quiet, 'S')
    assert got['n'] == 3 and np.array_equal(got['x'], value['x'])


def test_observer_replies_precede_ack_and_result_outlives_sender(tmp_path):
    from contextlib import ExitStack

    service, client = mp.Pipe()
    values = np.arange(10, dtype='f4')
    with ExitStack() as stack:
        for sample in (values, values + 1):
            service.send('observer')
            stack.enter_context(wire_send(service, sample, tmp_path, _quiet, 'S'))
        service.send('done')
        stack.enter_context(wire_send(service, dict(table=values), tmp_path, _quiet, 'S'))
        result = receive_result(client, 'S', _quiet, lambda v: float(v.sum()))
        assert [service.recv() for _ in range(3)] == [45.0, 55.0, 'ack']
    assert not any(tmp_path.iterdir())
    np.testing.assert_array_equal(result['table'], values)


@pytest.mark.parametrize('prefix', [None, 'observer', 'done'])
def test_service_error_replaces_control_or_buffer_descriptor(prefix):
    service, client = mp.Pipe()
    if prefix is not None:
        service.send(prefix)
    service.send('E_PERSISTENT_STATE: RuntimeError: E_TEST_FAILURE')
    with pytest.raises(RuntimeError, match='^E_PERSISTENT_STATE: RuntimeError: E_TEST_FAILURE$'):
        receive_result(client, 'S', _quiet, lambda _: pytest.fail('unexpected replay'))
    assert not service.poll()


def test_state_geometry_views_and_dynamic_columns(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv('SOS_PERSISTENT_ROOT', str(tmp_path))
    packed = tmp_path / 'packed.bin'
    np.arange(16, dtype='u4').tofile(packed)
    mapped = np.asarray(np.memmap(packed, 'u4', mode='r', offset=4))[2:9]
    paths = np.arange(32, dtype='f4')
    column = np.ones(7, dtype='f4')
    bundle = SimpleNamespace(arrays=dict(mapped=mapped, end_col=column), _device_paths=dict(edges=paths))
    events = []

    def emit(name, phase, **fields):
        events.append((phase, fields['bytes']))

    a, b = mp.Pipe()
    with geometry_buffers() as shared:
        for value in (2, 3):
            column[:] = value
            shared.select(bundle)
            with wire_send(a, (mapped, paths, column), tmp_path, emit, 'S', shared):
                restored = wire_recv(b, emit, 'S')
                for actual, expected in zip(restored, (mapped, paths, column)):
                    np.testing.assert_array_equal(actual, expected)
        assert shared.file.tell() == paths.nbytes
        assert events[0][1] - events[2][1] == paths.nbytes
    assert list(tmp_path.iterdir()) == [packed]


def test_paired_replay_preserves_both_orders_and_checks_directions(monkeypatch):
    from types import SimpleNamespace
    from sosfuse2.jobs import pipeline_tables
    from sosfuse2.outputs.radiance_table import _capture
    from sosfuse2.rays.shell_segments import frame
    from sosfuse2.solve.engine_core import Solver

    s = object.__new__(Solver)
    s.W = 3
    s.solar = np.array([0.7, 1.1, 1.3])
    active = s.active = np.array([1, 0] * s.W, 'i4')
    s.export_first_order = True
    s.ctx = SimpleNamespace(
        b=SimpleNamespace(R=6371, sh=SimpleNamespace(OBS=0, old=SimpleNamespace(probe=SimpleNamespace(frame=frame))))
    )
    original = object()
    s.kernel = SimpleNamespace(xp=object(), host=np.asarray, sync=lambda: None, transport=original)
    s.geo = SimpleNamespace(pack=lambda p, d, n: {'d': d.copy()})
    pack = s.geo.pack
    ee, aa = np.meshgrid(np.arange(5), np.arange(17), indexing='ij')
    hs = [1.0, -6.0]
    dummy = np.empty(0)
    captured = [_capture(s, h, ee, aa, dummy) for h in hs]
    sizes = [len(raw['d']) for raws in captured for raw in raws]
    bundle = SimpleNamespace(sizes=sizes, rays=sum(sizes))
    rng = np.random.default_rng(21)
    rays = rng.random((2, bundle.rays, s.W, 4), dtype='f4')

    def launch(bundle, s, field, first, phase, *, table_query):
        assert phase == 2 and table_query
        return None, None, rays[int(first)]

    s.kernel.launch = launch
    monkeypatch.setattr(pipeline_tables, 'promote_bundle', lambda host, xp: host)
    prepared = dict(
        group=32,
        shape=(len(hs), *ee.shape, s.W),
        hs=hs,
        ee=ee,
        aa=aa,
        batches=[dict(bundle=bundle, flat=None, part=range(len(hs)), captured=captured)],
    )
    full = pipeline_tables.evaluate_tables(s, dummy, prepared)
    reference = pipeline_tables.replay_tables(s, prepared, full)
    first = s.first_order_table.copy()
    paired = pipeline_tables.evaluate_tables(s, dummy, prepared, paired=True)
    np.testing.assert_array_equal(pipeline_tables.replay_tables(s, prepared, paired), reference)
    for results in (paired, full):
        deferred = pipeline_tables.DeferredTable.capture(0, s.W, s, prepared, results)
        assert set(deferred.prepared['batches'][0]) == {'part', 'captured'}
        for packs in deferred.prepared['batches'][0]['captured']:
            assert all(set(ray) == {'d'} for ray in packs)
        np.testing.assert_array_equal(deferred.replay(), reference)
        np.testing.assert_array_equal(deferred.observer.first_order_table, first)
    np.testing.assert_array_equal(s.first_order_table, first)
    assert s.kernel.transport is original and s.geo.pack is pack
    assert s.active is active
    np.testing.assert_array_equal(active, [1, 0] * s.W)
    for incomplete in ([], [paired[0][:-1]], [(full[0][0][:-1], full[0][1])]):
        with pytest.raises(RuntimeError, match='^E_REPLAY_COUNT'):
            pipeline_tables.replay_tables(s, prepared, incomplete)
    # Missing entire batches and duplicate indices can leave valid-looking but unwritten rows.
    for batches, values in (
        ([], []),
        ([dict(part=[0, 0], captured=[captured[0], captured[0]])], paired),
        ([dict(part=[-1, 1], captured=captured)], full),
        (prepared['batches'], [(full[0][0],)]),
    ):
        with pytest.raises(RuntimeError, match='^E_REPLAY_COUNT'):
            pipeline_tables.replay_tables(s, dict(prepared, batches=batches), values)
    # Each singleton axis below would silently broadcast without a shape check.
    short_packs = [pack[..., :1] for pack in full[0][0]]
    for values in ([paired[0][:, :1]], [paired[0][..., :1]], [(short_packs, full[0][1])]):
        with pytest.raises(RuntimeError, match='^E_REPLAY_SHAPE'):
            pipeline_tables.replay_tables(s, prepared, values)
    captured[1][-1]['d'][0] = 0
    with pytest.raises(RuntimeError, match='E_REPLAY_DRIFT'):
        pipeline_tables.replay_tables(s, prepared, paired)
    assert s.kernel.transport is original and s.geo.pack is pack
    assert s.active is active


def test_deferred_table_replays_after_releasing_the_solver():
    import gc
    import weakref
    from types import SimpleNamespace

    from sosfuse2.jobs.pipeline_tables import DeferredTable
    from sosfuse2.outputs.radiance_table import _capture
    from sosfuse2.rays.shell_segments import frame
    from sosfuse2.solve.engine_core import Solver

    solver = object.__new__(Solver)
    solver.W = 1
    solver.solar = np.array([0.25])
    solver.active = np.ones(2)
    probe = SimpleNamespace(frame=frame)
    shell = SimpleNamespace(OBS=0.0, old=SimpleNamespace(probe=probe))
    solver.ctx = SimpleNamespace(b=SimpleNamespace(R=6371.0, sh=shell))
    solver.geo = SimpleNamespace(pack=lambda p, d, n: dict(d=d.copy()))
    solver.kernel = SimpleNamespace(constants=np.ones(2))
    ee = aa = np.zeros((1, 2))
    captured = [_capture(solver, 0.0, ee, aa, np.empty(0))]
    prepared = dict(hs=[0.0], ee=ee, aa=aa, batches=[dict(part=[0], captured=captured)])
    pending = DeferredTable.capture(0, 1, solver, prepared, [np.ones((2, 1, 2))])

    state, constants = weakref.ref(solver), weakref.ref(solver.kernel.constants)
    del solver
    gc.collect()
    assert state() is None and constants() is None
    np.testing.assert_array_equal(pending.replay(), np.full((1, 1, 2, 1), 0.5, 'f4'))


def test_paired_results_require_device_transport():
    from types import SimpleNamespace
    from sosfuse2.jobs.pipeline_tables import evaluate_tables

    solver = SimpleNamespace(kernel=SimpleNamespace(xp=np))
    with pytest.raises(ValueError, match='^E_EVALUATE_INTENSITY_OUT'):
        evaluate_tables(solver, np.empty(0), dict(batches=[{}]), paired=True)


@pytest.mark.parametrize('fail', [False, True])
def test_one_chunk_ahead_joins_worker_and_consumes_previous_decision(tmp_path, monkeypatch, fail):
    from threading import Event
    from types import SimpleNamespace
    from sosfuse2.jobs import run_state
    from sosfuse2.atmosphere import density

    monkeypatch.setenv('SOS_PERSISTENT_ROOT', str(tmp_path))
    monkeypatch.setattr(run_state, 'phase', lambda *args, **kw: None)
    monkeypatch.setattr(density, 'chunk_metadata', lambda *args: {})
    monkeypatch.setattr(density, 'evidence', lambda *args: {})
    started, release, finished = Event(), Event(), Event()
    seen = []
    job = SimpleNamespace(
        wl=np.arange(31), persistent=True, pipeline_lock=True, name='state', trace=None, ksplit_decision=None
    )
    args = SimpleNamespace(backend='cupy', reduced=False)

    def build(job, a, index, chunk, *, prepare_table=False):
        np.testing.assert_array_equal(chunk, job.wl[15 * index : 15 * (index + 1)])
        assert prepare_table == (index > 0)
        solver = SimpleNamespace(kernel=SimpleNamespace(xp=np, profile_n=161))
        if index == 1:
            started.set()
            assert release.wait(5)
            finished.set()
        return solver, object(), [] if prepare_table else None

    def execute(job, a, count, on_sent):
        assert count == (15, 15, 1)[job.index]
        index = job.index
        assert getattr(job.s, 'ksplit_decision', None) == (index or None)
        seen.append(job.s)
        on_sent()
        if not index:
            try:
                assert started.wait(5)
                assert job.s is seen[0]
                if fail:
                    raise RuntimeError('service failed')
            finally:
                release.set()
        job.ksplit_decision = index + 1
        return True

    monkeypatch.setattr(run_state, '_build_chunk_inputs', build)
    monkeypatch.setattr(run_state, '_prepare_chunk_geometry', lambda *args: None)
    monkeypatch.setattr(run_state, '_prepare_pipeline_chunk', execute)

    def run():
        run_state._solve_wavelength_chunks(job, args)

    if fail:
        with pytest.raises(RuntimeError, match='service failed'):
            run()
        assert len(seen) == 1
    else:
        run()
        assert len({id(s) for s in seen}) == 3
    assert finished.is_set() and not list(tmp_path.iterdir())
