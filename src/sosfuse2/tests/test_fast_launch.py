"""Run the warm host dispatcher with observable NumPy buffers and the real CUDA declarations."""

from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from sosfuse2.backends.sh_layout import FastTransport
from sosfuse2.backends.vram_budget import aero_w
from sosfuse2.solve.launch_state import FastPlan
from sosfuse2.solve.fast_transport import _direction_pages
from sosfuse2.tests.test_transport_arguments import parameters, prepare, preprocess


class DeviceArray(np.ndarray):
    @property
    def data(self):
        return SimpleNamespace(ptr=self.ctypes.data)


def empty(shape, dtype):
    return np.empty(shape, dtype).view(DeviceArray)


def test_pages_cover_only_owners_with_one_or_two_channels():
    xp = SimpleNamespace(empty=empty)
    for tail in ((3, 5, 16), (3, 5, 16, 2)):
        pages, pointers = _direction_pages(xp, 5, np.array([2, 4, 1]), 2, tail)
        assert [(a, b) for a, b, _ in pages] == [(0, 2), (2, 3)]
        first, second = (page for _, _, page in pages)
        assert list(pointers) == [0, second.ctypes.data, first.ctypes.data, 0, first[1].ctypes.data]


@pytest.mark.parametrize(('role', 'phase', 'zero', 'strato'), [
    ('direct', 0, False, True),
    ('direct', 2, False, False),
    ('angular', 0, False, False),
    ('angular', 1, False, True),
    ('angular', 2, False, True),
    ('angular', 0, True, False),
    ('shell', 0, False, False),
])
def test_warm_stages_use_matching_views(monkeypatch, role, phase, zero, strato):
    width = 1 if role == 'shell' else 15
    kernel, launch, bundle = prepare(monkeypatch, width, ('STRATO',) if strato else (), False, phase)
    angular = role == 'angular'
    cfg = kernel.config(width)
    layout = FastTransport.select(kernel.L, cfg, False, phase).producer(angular=angular, phase=phase)
    flags = ('LAYERED_AIR',) if role == 'shell' else cfg.defines
    source = preprocess(*kernel.transport_program(layout, flags, (), False, 2 if phase == 2 else 0, True))
    # Most rays are in the first chunk and most point records in the second.
    co = np.array([0, 2, 3, 3, 4])
    points = np.array([0, 2, 6, 6, 18])
    launch.args['cell_off'] = bundle.arrays['cell_off'] = co
    launch.args['dirs'] = bundle.arrays['dirs'] = np.arange(12, dtype='f4')
    bundle._fast_vprod_meta = co, points
    chunks = [(0, 2), (2, 4)]
    launch.metrics.report = dict(chunks=0, gpu_seconds=0., max_seconds=0., max_cells=0)
    launch.src[:] = np.arange(launch.src.size).reshape(launch.src.shape)
    kernel.xp = SimpleNamespace(empty=empty, zeros=np.zeros, asarray=np.asarray)
    kernel.budget.budget_end = lambda name, start, limit, *rest: limit
    kernel.budget.table_ranges = lambda name, start, end, work: [(start, end)]
    kernel.fast.sh_table_basis = lambda layout: (np.zeros(1), np.zeros(1))
    kernel.fast.query_owners = lambda *args: np.array([False, True, False, True])
    kernel.visitor_plans.build_plan = lambda *args, **kw: dict(nblk=1, blk=[0], vis_rbeg=[0], vis_ray=[0], slot=[0])
    events, pages = [], []

    def timed(name, function, grid, block, args, shared, *rest):
        function(grid, block, args, shared_mem=shared)
        return .125

    kernel.budget.timed_launch = timed

    def record(name):
        names = [key for key, _ in parameters(source, name)]

        def call(grid, block, values, shared_mem=0):
            args = dict(zip(names, values, strict=True))
            if name == 'sh_direction_table':
                pages.append(weakref.ref(args['table'].base))
            if name == 'sos_fast_slim':
                start, stop = chunks[events.count(name)]
                assert (args['cells'], args['r0'], args['slim_base']) == (stop - start, co[start], points[start])
                assert args['q1'] == co[stop] - co[start]
                assert args['starts'].ctypes.data == bundle.arrays['starts'][start:].ctypes.data
                assert args['end_col'] is launch.args['end_col']
                if phase == 2:
                    assert args['ray_rads'].ctypes.data == launch.query[co[start]:].ctypes.data
                else:
                    assert args['ray_rads'].size == 3 * 4 * width
                if strato:
                    assert args['st_end_col'] is launch.args['st_end_col']
                if zero:
                    assert args['src'] == args['slim_aero'] == 0
                elif phase == 2 and not angular:
                    assert args['src'] is launch.src
                else:
                    np.testing.assert_array_equal(args['src'][:, :width], launch.src[:, :4].transpose(0, 2, 1))
                if pages:
                    assert all(page() is not None for page in pages)
                    assert np.count_nonzero(args['slim_aero']) == (2 if phase == 2 else 4)
                elif not zero:
                    assert args['slim_aero'].size == 4 * aero_w(width) * (1 if role == 'shell' else 12)
            if name in ('sos_slim_proj', 'sh_project'):
                start, stop = chunks[events.count(name)]
                assert args['flux'].ctypes.data == launch.flux[start:].ctypes.data
                if name == 'sh_project':
                    assert grid == ((stop - start) * ((kernel.K + 127) // 128 + 1),) and block == (256,)
                if phase == 1:
                    assert args['nw'] == -1 and args['moments'] is launch.moments
            events.append(name)

        return call

    per_chunk = []
    if role == 'direct':
        per_chunk += ['vp_c0cp_chunk']
    if role == 'direct' and phase == 2:
        per_chunk += ['sh_query_ray']
    elif role == 'direct':
        per_chunk += ['sos_vprod_y', 'sos_vprod_direct']
    elif role == 'shell':
        per_chunk += ['sos_vprod_y']
    per_chunk += ['sos_fast_slim']
    if phase != 2:
        per_chunk += ['sh_project' if angular and phase == 0 else 'sos_slim_proj']
    table = ['sh_direction_table'] if angular and not zero else []
    kernels = {name: record(name) for name in (*table, *per_chunk)}
    kernels.update(shared_bytes=256, query_owners=None)
    launch.fast = FastPlan(layout, chunks, points, resident_bytes=0, owners=np.arange(4, dtype='i4'),
                           zero_volume=zero, kernels=kernels)
    kernel.fast.fast_vprod_launch(launch, bundle, True)
    assert events == table + 2 * per_chunk
    assert launch.metrics.report['chunks'] == launch.metrics.report['max_cells'] == 2
    assert launch.metrics.report['gpu_seconds'] + launch.metrics.table_seconds == .125 * len(table) + .25
    assert launch.metrics.table_seconds == (.125 if phase == 2 and table else 0.)
