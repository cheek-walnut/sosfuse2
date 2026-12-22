"""Exercise the split producer, consumer, verification and timing paths with host arrays."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from sosfuse2.backends.transport_settings import Device, Diagnostics, Mlx, Transport
from sosfuse2.backends.vram_budget import aero_w, available_memory
from sosfuse2.solve import transport_launch
from sosfuse2.solve.source_solver import Kernel
from sosfuse2.solve.transport_arguments import ksplit_pointer_args
from sosfuse2.solve.ksplit_plan import VisitorPlans
from sosfuse2.solve.ksplit_execution import verification_windows
from sosfuse2.tests.test_transport_arguments import prepare, signature


def test_visitor_sort_and_source_metrics_on_host(tmp_path):
    from sosfuse2.foundation import paths
    from sosfuse2.tests.cuda_host import run_host_driver

    run_host_driver(tmp_path, 'cuda_auxiliary', '-I', str(paths.PKG / 'backends'))


def test_host_copy_has_private_visitor_plans(monkeypatch):
    from sosfuse2.atmosphere import stratosphere
    from sosfuse2.solve import ray_geometry_cpu
    from sosfuse2.solve.source_solver import Kernel

    monkeypatch.setattr(stratosphere, 'attach', lambda *args: None)
    monkeypatch.setattr(ray_geometry_cpu, 'geometry_class', lambda layers: lambda host, *a, **kw: host)
    kernel = Kernel(L=16, transport=Transport(), device=Device(), mlx=Mlx(), diagnostics=Diagnostics())
    builds = []
    kernel.xp = SimpleNamespace(RawModule=lambda **kw: builds.append(kw) or object())
    split = kernel.split
    fast = kernel.fast
    budget = kernel.budget
    budget.launch_log = dict(launches=1)
    plans = kernel.visitor_plans
    assert not builds
    module = plans.module()
    host = ray_geometry_cpu.host_geometry(SimpleNamespace(kernel=kernel), None, None)
    assert 'visitor_plans' not in vars(host.kernel)
    assert host.kernel.split is not split and host.kernel.split.context.xp is np
    assert host.kernel.fast is not fast and host.kernel.fast.xp is np
    assert host.kernel.budget.xp is np
    assert not hasattr(host.kernel.budget, 'launch_log')
    assert kernel.budget.launch_log == dict(launches=1)
    assert host.kernel.visitor_plans is not plans
    assert host.kernel.visitor_plans.xp is np
    assert kernel.visitor_plans.module() is module
    assert len(builds) == 1


def test_visitor_indices_are_checked_before_a_device_allocation():
    plans = VisitorPlans(np, False, lambda xp, array: xp.asarray(array))
    offsets = dict(chunks=[(0, 1)], co=[0, 1], pcum=[0, 1 << 29])
    with pytest.raises(ValueError, match='^E_VPROD_INDEX_RANGE'):
        plans.build_plan(offsets, 0, None, None, 2, 2)


class DeviceArray(np.ndarray):
    def get(self, out):
        out[:] = self

    def set(self, values):
        self[:] = values


class _PointerArray(DeviceArray):
    @property
    def ptr(self):
        return self.ctypes.data

    @property
    def data(self):
        return SimpleNamespace(ptr=self.ctypes.data)


def _record_fixture(monkeypatch, mode):
    # 4 points per cell, 8 in total. Limit mode 1's otherwise large allocation.
    from sosfuse2.backends.transport_settings import Transport

    kernel = Kernel(
        transport=Transport(ksplit_aero_mb=8 * 4 * aero_w(15) * 4 / 2**20),
        device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
    )
    kernel.K, kernel.ksplit_mode, kernel.ksplit_verify = 153, mode, False
    kernel.host = np.asarray
    kernel.config = lambda: SimpleNamespace(c3_fw15=True)
    pool = SimpleNamespace(free_bytes=lambda: 1 << 30, get_limit=lambda: 3 << 30, used_bytes=lambda: 1 << 30)
    runtime = SimpleNamespace(memGetInfo=lambda: (4 << 30, 8 << 30), hostAllocMapped=2)
    kernel.xp = SimpleNamespace(
        get_default_memory_pool=lambda: pool,
        empty=lambda *args, **kwargs: np.empty(*args, **kwargs).view(_PointerArray),
        full=lambda *args: np.full(*args).view(_PointerArray),
        cuda=SimpleNamespace(
            runtime=runtime, PinnedMemory=lambda size, flags: np.empty(size, 'u1').view(_PointerArray),
            PinnedMemoryPointer=lambda memory, offset: memory[offset:],
        ),
    )
    kernel.visitor_plans = VisitorPlans(kernel.xp, False, lambda xp, array: np.asarray(array))
    kernel.sync = lambda: None
    state = SimpleNamespace(W=15, geo=SimpleNamespace(h=range(2), chi=range(3)))
    offsets = dict(cell_off=np.arange(3), edge_off=np.array([0, 2, 4]))
    bundle = SimpleNamespace(nq=4, cells=2, rays=2, arrays=offsets)
    return kernel, state, bundle


@pytest.mark.parametrize('mode,resident', [(1, None), (2, 'device'), (3, 'host')])
def test_record_then_reuse_and_repartition(monkeypatch, mode, resident):
    kernel, state, bundle = _record_fixture(monkeypatch, mode)
    assert available_memory(kernel.xp) == 2 << 30
    holds = []
    kernel.split.ksplit_hold, kernel.split.ksplit_room = holds.append, lambda: None
    kernel.split.ksplit_preflight(state, [(bundle, 0)])
    if resident == 'host':
        # Force the pin-and-stage option without allocating a large device field.
        bundle._ksplit_plan[1]['resident'] = 'host'
    calls = []

    def record(target, s, field, first, phase, boundary, *, _ksplit):
        kb = target.ksplit
        assert kb['hdr32'][0] == 1
        calls.append((_ksplit, phase))
        if resident is not None:
            records = kb['c0cp_host'] if resident == 'host' else kb['c0cp_dev']
            assert ksplit_pointer_args(kb, kernel.split.ksplit_aero)['vp_records'] == records.ctypes.data
            np.testing.assert_array_equal(records, -1)
            records[:] = np.arange(16)

    def plan(kb, index, target, records, nh, nc):
        begin = int(kb['pcum'][kb['chunks'][index][0]]) * 2
        np.testing.assert_array_equal(records, np.arange(begin, begin + records.size))
        return dict(bytes=100)

    kernel.launch = record
    kernel.visitor_plans.build_plan = plan
    kb = kernel.split.ksplit_columns(kernel.launch, bundle, state, None, 0, False)
    assert kernel.split.ksplit_columns(kernel.launch, bundle, state, None, 0, False) is kb
    assert calls == [('record', 0)]
    assert kernel.split.ksplit_aero.size == 8 * 4 * aero_w(15)
    if resident is not None:
        assert kb['store'] and kb['stored_bytes'] == 100 and len(kb['plans']) == 1
        assert holds[-1] == kb['buf'].nbytes + 8 * 8 + 100 + kernel.split.ksplit_aero.nbytes
        # The two smaller plans together would exceed the original reservation.
        kernel.split.vprod_fit(kb, bundle, 4, 0, 2, 3)
        assert kb['chunks'] == [(0, 1), (1, 2)]
        assert not kb['store'] and kb['stored_bytes'] == 0 and not kb['plans']
        with pytest.raises(MemoryError, match='E_KSPLIT_MEMORY: cell 0 has 4 points'):
            kernel.split.vprod_fit(kb, bundle, 3, 0, 2, 3)


@pytest.mark.parametrize('mode', [1, 2])
def test_failed_record_pass_is_not_reused(monkeypatch, mode):
    kernel, state, bundle = _record_fixture(monkeypatch, mode)
    kernel.split.ksplit_preflight(state, [(bundle, 0)])

    def fail(*args, **kwargs):
        raise RuntimeError('record failed')

    kernel.launch = fail
    with pytest.raises(RuntimeError, match='record failed'):
        kernel.split.ksplit_columns(kernel.launch, bundle, state, None, 0, False)
    assert bundle.ksplit is None
    kernel.launch = lambda *args, **kwargs: None
    kernel.visitor_plans.build_plan = lambda *args: dict(bytes=1000)
    kb = kernel.split.ksplit_columns(kernel.launch, bundle, state, None, 0, False)
    assert bundle.ksplit is kb
    if mode == 2:
        assert not kb['store'] and not kb['plans'] and kb['stored_bytes'] == 0


def test_snapshot_windows_keep_cells_whole():
    points = np.array([0, 2, 2, 8, 9, 10, 10])
    windows = verification_windows(points, [(0, 3), (3, 6)], 2)
    assert windows == [[(0, 2), (2, 3)], [(3, 6)]]


def split_fixture(monkeypatch, mode, verify, phase, fail=False):
    kernel, launch, bundle = prepare(monkeypatch, 15, ('STRATO',), False, phase, split=True)
    words = 4 * aero_w(launch.W)
    monkeypatch.setattr(transport_launch, 'VPROD_VERIFY_WINDOW', words * 4)
    slim_params = [name for name, _ in signature(kernel, 15, False, phase, 'slim', False)]
    kernel.ksplit_mode = mode
    kernel.ksplit_verify = verify
    kernel.split.ksplit_aero = np.empty(2 * words, 'f4').view(DeviceArray)
    kernel.split._vprod_snap = np.empty(words, 'f4')
    kernel.host = np.copy
    kernel.xp = SimpleNamespace(
        empty=np.empty, empty_like=np.empty_like, zeros=np.zeros, uint32=np.uint32,
        get_default_memory_pool=lambda: SimpleNamespace(total_bytes=lambda: 64),
        cuda=SimpleNamespace(
            runtime=SimpleNamespace(memGetInfo=lambda: (64, 256)),
            Event=lambda: SimpleNamespace(record=lambda: None, synchronize=lambda: None),
            get_elapsed_time=lambda *args: 1.,
        ),
    )
    launch.kb.update(
        iteration=0, chunks=[(0, 2), (2, 4)], pcum=np.arange(5), pmax=2, hdr64=np.zeros(6, 'i8'),
        plans={}, store=False, resident=True, stored_bytes=0,
    )
    launch.metrics.report = dict(chunks=0, gpu_seconds=0., max_seconds=0., max_cells=0)
    launch.raws = [('_prod', 'prod'), ('_slim', 'slim')]
    launch.block, launch.grid_y, launch.shared, launch.cum = (128,), 1, 0, np.arange(5)
    kernel.split.vprod_kernels = lambda *args: (lambda *args: None, 'vprod')
    kernel.visitor_plans.c0cp = lambda kb, start, count: np.zeros((count, 2), 'i4')
    kernel.visitor_plans.plan = lambda *args: (dict(
        nblk=1, nray=2, nrec=2, nvis=2, blk=[0], bcum=np.arange(2), vis_rbeg=[0], vis_ray=[0], slot=[0],
    ), False)
    kernel.raw_kernel = lambda *args, variant, **kw: variant
    kernel.split.slim_proj_kernel = lambda *args: 'project'
    bundle.ray_work_cum = np.arange(5)
    kernel.budget.budget_end = lambda kind, start, limit, *args, **kw: limit
    events = []
    value = np.float32(1.0000001)

    def timed(kind, raw, grid, block, args, shared, units, work, start, stop):
        events.append(raw)
        if raw == 'vprod':
            args[-1].fill(value)
        elif raw == 'prod':
            # Simulate a tolerated one-ULP difference. The consumer must get the production value back.
            i = start - int(launch.kb['hdr64'][2])
            kernel.split.ksplit_aero[i * words:(i + 1) * words].fill(1.)
        else:
            np.testing.assert_array_equal(kernel.split.ksplit_aero, value)
            if raw in ('slim', 'slimdump'):
                inputs = dict(zip(slim_params, args, strict=True))
                inputs['moments'].fill(2.)
                inputs['flux'].fill(3.)
                if raw == 'slimdump':
                    inputs['slim_dump'].fill(4.)
            elif raw == 'slimray':
                args[-2].fill(5. if fail else 4.)
            elif raw == 'project':
                args[-2].fill(2.)
                args[-1].fill(3.)
            else:
                pytest.fail(f'unexpected kernel {raw}')
        return .25

    kernel.budget.timed_launch = timed
    return kernel, launch, bundle, events


@pytest.mark.parametrize(('mode', 'phase', 'verify'), [(2, 0, False), (2, 0, True), (3, 0, True), (3, 1, False)])
def test_visitor_pass_replays_then_restores(monkeypatch, capsys, mode, phase, verify):
    kernel, launch, bundle, events = split_fixture(monkeypatch, mode, verify, phase)
    transport_launch.VisitorPass(kernel.split, launch, bundle, True).run(transport_launch.VPROD_VERIFY_WINDOW)
    stages = ['vprod'] + (['prod', 'prod'] if verify else [])
    split_rays = mode == 3 and phase == 0
    stages += ['slimdump', 'slimray', 'project'] if split_rays else ['slim']
    assert events == stages * 2 and 'dump' not in launch.kb
    assert launch.metrics.report == dict(chunks=2, gpu_seconds=.25 * len(events), max_seconds=.25, max_cells=2)
    np.testing.assert_array_equal(launch.flux, 3.)
    if phase == 0:
        np.testing.assert_array_equal(launch.moments, 2.)
    logs = [json.loads(line.removeprefix('KSPLIT ')) for line in capsys.readouterr().out.splitlines()]
    assert [r['chunk'] for r in logs if r['event'] == 'vprod_chunk'] == [0, 1]
    assert logs[-1]['event'] == 'vprod_launch' and logs[-1]['chunks'] == 2
    assert logs[-1]['prod_ms'] == (4 if verify else 0)
    assert logs[-1]['slim_ms'] == (4 if split_rays else 2)


def test_bad_ray_stops_projection_and_releases_dump(monkeypatch):
    kernel, launch, bundle, events = split_fixture(monkeypatch, 3, True, 0, fail=True)
    with pytest.raises(RuntimeError, match='E_KSPLIT_VERIFY: verify_rays'):
        transport_launch.VisitorPass(kernel.split, launch, bundle, True).run(transport_launch.VPROD_VERIFY_WINDOW)
    assert events[-1] == 'slimray' and 'dump' not in launch.kb
