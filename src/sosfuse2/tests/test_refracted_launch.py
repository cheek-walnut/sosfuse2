"""Exercise refracted dispatch with NumPy buffers and the production CUDA parameter lists."""

import numpy as np
import pytest

from sosfuse2.backends.transport_settings import Transport
from sosfuse2.solve import refracted_transport as rt, source_solver
from sosfuse2.tests.test_section_clocks_adversarial import launch_fixture
from sosfuse2.tests.test_transport_arguments import parameters, preprocess


def fixture(monkeypatch, width, first, curved, *, cells=7):
    flags = ('STRATO', 'AEROSOL_2L') if width == 15 else ()
    kernel, _, _, state, bundle, field = launch_fixture(transport=Transport(flags=flags), W=width, cells=cells)
    kernel.xp = np
    kernel.budget.device_profile = lambda: ('test', {}, None)
    c = kernel.setup()
    dc = kernel.constants_device()
    c.update(h=dc['h'], chi=dc['chi'], solar_beams=('beam',) * width)
    if width == 15:
        c.update(
            aer2=True, strato_profile=dict(center=20., sigma=3., norm=4.),
            density_optics=dict(mask=3, air_surface=1.2), sh_combine=True, sh_combine_skip=True,
        )
        for key in ('strato_ext', 'strato_sca', 'strato_chi', 'strato_density', 'strato_sun_col', 'profile_table'):
            dc[key] = np.ones(3, 'f4')
    data = dict(
        height=np.ones(3, 'f4'), root=np.ones(3, 'f4'), shift=np.ones(3, 'f4'),
        nh=np.int32(3), nx=np.int32(4), bias=np.int32(-1), inverse_step=np.float32(2),
    )
    fields = np.ones(12, 'f4') if first else None
    lanes = np.zeros(width, 'i4')
    knots = dict(classes=2, width=3, count=np.array([3, 3], 'i4'), first_row=np.zeros(2, 'i4'))
    view = dict(label=np.arange(cells, dtype='i4') % 2, axis=np.zeros((cells, 3), 'f4'), knots=knots)
    monkeypatch.setattr(rt, 'device_tables', lambda *a: (data, fields, lanes))
    monkeypatch.setattr(rt, 'view_tables', lambda *a: view)
    monkeypatch.setattr(rt, '_combined_table', lambda *a: field[:, 1:])
    monkeypatch.setattr(rt, 'ray_program', lambda *a: 'rays')
    bundle.curved_view = curved
    bundle.host_coordinates = {}
    state.geo.ns = cells
    source = preprocess(rt.ray_source(kernel.L), rt.compile_options(kernel, width, first))
    return kernel, bundle, state, field, source


@pytest.mark.parametrize('width', [1, 15])
@pytest.mark.parametrize('first,curved', [(True, False), (True, True), (False, True)])
def test_refracted_arguments(monkeypatch, width, first, curved):
    kernel, bundle, state, field, source = fixture(monkeypatch, width, first, curved)
    rays = rt.Rays(kernel, kernel.setup(), kernel.constants_device(), bundle, state, field, first, curved, not curved)
    table = np.empty(15, 'f4')
    group = (1, 1, table) if curved else None
    out = np.empty((3, width, 4), 'f4')
    args = rays.arguments(2, 5, out, group)
    signature = list(parameters(source, 'refracted_rays'))
    assert list(args) == [name for name, dtype in signature]
    for name, dtype in signature:
        if dtype.endswith('*'):
            assert isinstance(args[name], (np.ndarray, np.uint64)), name
        else:
            assert type(args[name]) is {'float': np.float32, 'int': np.int32, 'long long': np.int64}[dtype], name
    assert args['out'] is out and args['ray_lo'] == 2 and args['nr'] == 3
    assert args['mode'] == (1 if curved else 2) + (4 if width == 15 and not first else 0)
    if curved:
        assert args['knots'] is table
    else:
        assert args['knots'] == 0
    assert args['class_lo'] == int(curved)
    assert isinstance(args['fields'], np.ndarray) == first
    if width == 15:
        assert args['st_ext'] is rays.dc['strato_ext'] and args['mask'] == 3
        np.testing.assert_array_equal(args['aer2'], rays.dc['sun_h'][len(rays.c['sun_h']):])
        if not first:
            assert np.shares_memory(args['combined'], field)
    else:
        assert args['aer2'] == args['st_ext'] == args['combined'] == 0


def test_knot_groups_and_ray_windows_write_disjoint_rows(monkeypatch):
    monkeypatch.setattr(rt, 'KNOT_BYTES', 1)
    monkeypatch.setattr(rt, 'FIRST_WINDOW', 3)
    kernel, bundle, state, field, source = fixture(monkeypatch, 15, True, True)
    names = [name for name, _ in parameters(source, 'refracted_rays')]
    builds, ranges = [], []

    def knots(info, beams, lo, count):
        builds.append((lo, count))
        return np.full(15, lo, 'f4')

    def launch(kind, raw, grid, block, args, shared, count, cum):
        a = dict(zip(names, args, strict=True))
        begin, group = a['ray_lo'], a['class_lo']
        assert raw == 'rays' and a['knots'][0] == group
        assert grid == ((count * 16 + 127) // 128,) and block == (128,)
        ranges.append((group, begin, count))
        rows = np.arange(begin, begin + count)
        active = a['ray_class'][rows] == group
        a['out'][active] = rows[active, None, None] + 1
        if isinstance(a['crossings'], np.ndarray):
            a['crossings'][active] = rows[active, None] + 2
        return 2.

    kernel.budget.timed_launch = launch
    monkeypatch.setattr(rt, 'knot_table', knots)
    values = source_solver.launch_refracted(kernel, kernel.launch, bundle, state, field, True, 2, None)[2]
    crossings = source_solver.limb_crossings(kernel, bundle, state)
    assert builds == [(0, 1), (1, 1)] * 2
    assert ranges == [(group, lo, n) for group in range(2) for lo, n in ((0, 3), (3, 3), (6, 1))] * 2
    rows = np.arange(bundle.rays)
    np.testing.assert_array_equal(values, np.broadcast_to(rows[:, None, None] + 1, values.shape))
    np.testing.assert_array_equal(crossings, np.broadcast_to(rows[:, None] + 2, crossings.shape))


@pytest.mark.parametrize('phase', [0, 1, 2])
def test_direct_beam_adds_to_existing_light(monkeypatch, phase):
    monkeypatch.setattr(rt, 'FIRST_WINDOW', 33)
    kernel, bundle, state, field, source = fixture(monkeypatch, 1, True, False, cells=71)
    kernel.fl_project_kernel = lambda *a, **kw: 'project'
    from sosfuse2.backends.cuda_source import kernel_source

    ray_names = [name for name, _ in parameters(source, 'refracted_rays')]
    proj_source = preprocess(
        kernel_source(kernel.L, entries=('backends/kernel/projection.cu',)),
        rt.compile_options(kernel, 1, True),
    )
    project_names = [name for name, _ in parameters(proj_source, 'fl_project')]
    batches = []

    def launch(kind, raw, grid, block, args, shared, count, **kw):
        if raw == 'rays':
            a = dict(zip(ray_names, args, strict=True))
            assert a['mode'] == 2
            a['out'][:count] = np.arange(count)[:, None, None] + a['ray_lo']
        else:
            a = dict(zip(project_names, args, strict=True))
            first = a['cell_off'][0]
            local = first - a['ray_lo']
            batches.append((first, count))
            rows = a['ray_rads'][local:local + count, 0, 0]
            a['moments'][:] = rows[:, None, None]
            a['flux'][:] = rows[:, None]
        return 2.

    kernel.budget.timed_launch = launch
    m = np.full((bundle.cells, 4 + kernel.K, 1), 10., 'f4')
    f = np.full((bundle.cells, 1), 20., 'f4')
    q = np.full((bundle.rays, 1, 4), 30., 'f4')
    kernel.launch = lambda *args, **kwargs: (m, f, q)
    source_solver.launch_refracted(kernel, kernel.launch, bundle, state, field, True, phase, None)
    assert batches == ([] if phase == 2 else [(0, 32), (32, 1), (33, 32), (65, 1), (66, 5)])
    rows = np.arange(bundle.cells)
    np.testing.assert_array_equal(m[:, 0, 0], 10 + rows * (phase == 0))
    np.testing.assert_array_equal(f[:, 0], 20 + rows * (phase != 2))
    np.testing.assert_array_equal(q[:, 0, 0], 30 + rows * (phase == 2))
