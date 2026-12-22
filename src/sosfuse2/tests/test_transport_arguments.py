"""Cross-check the host launch against the preprocessed CUDA signature without a GPU."""

import re
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from sosfuse2.backends.flags import KSPLIT_VARIANTS
from sosfuse2.backends.sh_layout import FastTransport
from sosfuse2.checks import testkit
from sosfuse2.solve import transport_launch
from sosfuse2.solve.launch_budget import LaunchBudget
from sosfuse2.solve.transport_arguments import cell_arguments


def signature(kernel, width, first, phase, variant, ray_limit):
    cfg = kernel.config(width)
    flags = (*cfg.defines, *KSPLIT_VARIANTS.get(variant, ()))
    layout = FastTransport.select(kernel.L, cfg, first, phase, True, ray_limit, split=bool(variant))
    source, options = kernel.transport_program(layout, flags, (), first, phase, True, ray_limit=ray_limit)
    return parameters(preprocess(source, options), 'sos_fused')


def preprocess(source, options):
    compiler = testkit.require_tool('clang++')
    result = subprocess.run(
        [compiler, '-E', '-P', '-x', 'c++', *(s for s in options if s.startswith('-D')), '-'],
        input=source, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def parameters(source, name):
    declaration = re.search(r'\b' + name + r'\s*\(([^()]*)\)\s*\{', source)
    assert declaration, name
    for parameter in declaration[1].split(','):
        match = re.fullmatch(r'(.+?)(\w+)', ' '.join(parameter.split()))
        assert match, parameter
        yield match[2], match[1].strip()


def prepare(monkeypatch, width, flags, first, phase, split=False):
    from sosfuse2.tests.test_section_clocks_adversarial import launch_fixture
    from sosfuse2.backends.transport_settings import Device, Diagnostics, Transport

    kernel, _, _, state, bundle, _ = launch_fixture(
        L=16, W=width, cells=4, transport=Transport(flags=flags, ksplit=0),
        device=Device(profile='mac'), diagnostics=Diagnostics(),
    )
    kernel.xp = np
    kernel.ksplit = split
    kernel.split.ksplit_columns = lambda *a: dict(
        buf=np.zeros(1, 'f4'), hdr32=np.zeros(1, 'i4'), co=bundle.arrays['cell_off']
    )
    constants = kernel.setup()
    dc = kernel.constants_device()
    rows = 10 + kernel.K
    if 'STRATO' in flags:
        rows += kernel.K
        fields = ('strato_ext', 'strato_sca', 'strato_chi', 'strato_density', 'strato_sun_col')
        dc.update({name: np.ones(2, 'f4') for name in fields})
        constants.update({name: dc[name] for name in fields}, ha=np.ones(2), hr=np.ones(2), chi=np.ones(2),
                         strato_profile=dict(center=20., sigma=2., norm=1.))
        from sosfuse2.atmosphere.column_settings import ColumnSettings
        from sosfuse2.solve.bundle_columns import strato_key

        constants['columns'] = ColumnSettings()
        bundle.strato_columns = {strato_key(constants['strato_profile'], constants['columns']): np.full(4, .25, 'f4')}
    field = np.ones((4, rows, width), 'f4')
    boundary = np.full((2, width), 2., 'f4')
    monkeypatch.setattr(transport_launch, 'section_clock_directory', lambda k: 'clocks' if k.config(width).instrumented else None)
    launch = kernel._prepare_launch(
        bundle, state, field, first=first, phase=phase, boundary=boundary, record=None,
        table_query=False, direct_sun=True,
    )
    launch = transport_launch._prepare_launch_order(kernel, launch, bundle)
    launch = transport_launch._select_transport_kernels(kernel, launch, bundle)
    return kernel, SimpleNamespace(**vars(launch)), bundle


@pytest.mark.parametrize(('width', 'flags', 'first', 'phase', 'variant'), [
    (1, (), True, 0, None),
    (15, ('STRATO',), True, 2, None),
    (1, ('STRATO',), False, 1, None),
    (15, (), False, 0, None),
    (1, (), False, 2, None),
    (15, ('WARM_RAYSPLIT',), False, 0, None),
    (15, ('EXP_SECTION_CLOCKS',), True, 0, None),
    (15, ('STRATO', 'EXP_SECTION_CLOCKS'), False, 0, None),
    *((15, ('STRATO',), False, 0, name) for name in KSPLIT_VARIANTS),
])
def test_fused_parameters(monkeypatch, width, flags, first, phase, variant):
    k, launch, bundle = prepare(monkeypatch, width, flags, first, phase, bool(variant))
    slim = variant == 'slimray'
    args = cell_arguments(launch, 1, 3, slim_rays=slim)
    if slim:
        args.update(ray_rads=np.empty(8 * width, 'f4'), ray_sync=np.zeros(4, 'i4'))
    params = list(signature(k, width, first, phase, variant, launch.ray_mode or slim))
    assert list(args) == [name for name, _ in params]
    for name, dtype in params:
        if dtype.endswith('*'):
            assert isinstance(args[name], (np.ndarray, np.uint64)), name
        else:
            assert type(args[name]) is {'float': np.float32, 'int': np.int32}[dtype], name

    assert args['cells'] == 2 and launch.args['cells'] == 4
    assert args['first_arg'] == first and args['phase_arg'] == phase and args['boundary_arg'] == 1
    # The numeric selectors also appear in K_PHASE guards in the CUDA source.
    assert launch.moments.shape == ((4, 4 + k.K, width) if phase == 0 else (1,))
    assert launch.flux_only == (phase == 1)
    assert launch.query.shape == ((bundle.rays, width, 4) if phase == 2 else (1,))
    assert args['gu'] is launch.dc['u'] and args['gw'] is launch.dc['wu']
    for name in ('cell_off', 'starts', 'targets'):
        assert args[name].ctypes.data == bundle.arrays[name][1:].ctypes.data
    for name in ('edge_off', 'dirs', 'end_col', 'ray_geometry'):
        assert args[name] is bundle.arrays[name]
    assert args['flux'].ctypes.data == launch.flux[1:].ctypes.data
    if phase == 0:
        assert args['moments'].ctypes.data == launch.moments[1:].ctypes.data
    else:
        assert args['moments'] is launch.moments
    if 'section_clocks' in args:
        assert args['section_clocks'].ctypes.data == launch.section_buffer[1:].ctypes.data


@pytest.mark.parametrize('width,parts', [(1, 1), (15, 2)])
def test_cell_order_sorts_only_the_launched_cells(monkeypatch, width, parts):
    sizes = []
    argsort = np.argsort

    def record(values):
        sizes.append(len(values))
        return argsort(values)

    monkeypatch.setattr(np, 'argsort', record)
    monkeypatch.setattr(LaunchBudget, 'launch_mode', lambda self, n: ('fixed', 2))
    kernel, launch, _ = prepare(monkeypatch, width, ('STRATO',), False, 0)
    # Segment totals by cell are 1, 6, 4 and 0, starting at absolute ray 1.
    launch.args['cell_off'] = np.array([1, 2, 4, 5, 5], 'i8')
    launch.args['edge_off'] = np.array([0, 3, 5, 9, 13, 18], 'u4')
    assert not sizes
    for start, expected in ((0, [1, 0]), (2, [0, 1])):
        bound = cell_arguments(launch, start, start + 2)
        want = np.array([cell * parts + p for cell in expected for p in range(parts)], 'i4')
        np.testing.assert_array_equal(bound['cell_order'], want, strict=True)
    assert sizes == [2, 2]


def test_slim_rays_bind_the_latest_buffers_and_omit_cell_scheduling(monkeypatch):
    kernel, launch, _ = prepare(monkeypatch, 15, ('STRATO',), False, 0, split=True)
    assert 'cell_order' in cell_arguments(launch, 1, 3)
    kernel.split.ksplit_aero = np.zeros(12, 'f4')
    launch.kb.update(c0cp_ptr=np.uint64(8192), dump=np.empty(9, 'f4'))
    launch.metrics.report = dict(gpu_seconds=0., max_seconds=0.)
    calls = []
    kernel.budget.timed_launch = lambda kind, raw, grid, block, args, *rest: calls.append(args) or .25
    rays = np.empty(120, 'f4')
    kernel.split.slim_rays(launch, True, 1, 3, rays, None)
    names = [name for name, _ in signature(kernel, 15, False, 0, 'slimray', True)]
    args = dict(zip(names, calls[0], strict=True))
    assert args['cells'] == 2 and args['ray_rads'] is rays
    np.testing.assert_array_equal(args['ray_sync'], [0, 0, 0, 2])
    assert args['slim_aero'] is kernel.split.ksplit_aero
    assert args['vp_records'] == 8192 and args['slim_dump'] is launch.kb['dump']
    assert 'cell_order' not in args and 'cell_order' in cell_arguments(launch, 1, 3)
    assert launch.args['slim_dump'] == 0


@pytest.mark.parametrize('mode,requires_split', [('fixed', False), ('fixed', True), ('adaptive', True)])
def test_first_ray_spans_keep_queue_local_and_projection_absolute(monkeypatch, mode, requires_split):
    """One radiance buffer serves three spans, including an empty cell and an offset first ray."""
    from sosfuse2.solve import ray_launch

    kernel, launch, bundle = prepare(monkeypatch, 15, (), True, 0)
    names = [name for name, _ in signature(kernel, 15, True, 0, None, True)]
    offsets = np.array([11, 13, 13, 16, 18], 'i8')
    bundle.arrays['cell_off'] = launch.args['cell_off'] = offsets
    launch.nr = int(offsets[-1] - offsets[0])
    launch.grid_y, launch.block, launch.shared = 1, (128,), 0
    launch.mode, launch.step, launch.requires_split = mode, 1 if mode == 'fixed' else None, requires_split
    launch.fast_first = False
    launch.cum = np.arange(launch.nr + 1, dtype='f8')
    launch.kind = 'first1_phase0_W15_rays'
    launch.metrics.report = dict(gpu_seconds=0., max_seconds=0., chunks=0, max_cells=0, max_rays=0)
    kernel.backend = 'cupy'
    copies = []
    kernel.host = lambda value: copies.append(value) or value.copy()
    kernel.budget.device_profile = lambda: ('test', dict(launch_cells_initial=2))
    kernel.fl_project_kernel = lambda *args, **kw: 'project'
    kernel.budget.next_chunk_end = lambda kind, start, stop, step, work, initial: min(stop, start + 1)
    monkeypatch.setattr(ray_launch, '_radiance_budget', lambda launch: 4 * 4 * 15 * 4)
    buffers = ray_launch.prepare_ray_buffers(launch, bundle, kernel.backend, kernel.host, kernel.transport_settings.fl_project)
    vars(launch).update(vars(buffers))
    assert launch.ray_spans == [(0, 2), (2, 3), (3, 4)]
    assert launch.ray_rads.shape == (3, 4 * 15)
    rays, cells = [], []

    def timed(kind, raw, grid, block, args, shared, units, work, start, stop):
        assert units == stop - start
        if raw == 'project':
            assert kind == 'first1_phase0_W15_project'
            count, base, cell_off = args[:3]
            assert count == units
            for i in range(units):
                a, b = cell_off[i:i + 2]
                cells.append(start + i)
                # The projection base is the first ray of the whole span, even for a subrange.
                np.testing.assert_array_equal(args[9][a - base:b - base, 0], np.arange(a, b))
        else:
            bound = dict(zip(names, args, strict=True))
            sync = bound['ray_sync']
            assert (sync[0], sync[grid[0] + 1]) == (start, stop)
            base = bound['cell_off'][0]
            bound['ray_rads'][start:stop, 0] = np.arange(start, stop) + base
            rays.extend(range(base + start, base + stop))
        return 0.

    kernel.budget.timed_launch = timed
    queue = ray_launch.RayQueue(launch, bundle, kernel.budget, kernel.K, kernel.host)
    for span in launch.ray_spans:
        launch.ray_rads.fill(np.nan)
        ray_launch.launch_ray_ranges(queue, cell_span=span)
        ray_launch.project_ray_ranges(queue, kernel.fl_project_kernel, cell_span=span)
    assert rays == list(range(11, 18)) and cells == list(range(4))
    assert len(copies) == 1 and copies[0] is offsets
