"""Integrated checks for geometric-Sun lookup and the ground-grazing limit."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from sosfuse2.atmosphere.components import canonical_state, optics_state, physics
from sosfuse2.jobs.run_storage import write_source
from sosfuse2.outputs import radiance_table
from sosfuse2.foundation.paths import ASSETS
from sosfuse2.rays import solar_refraction
from sosfuse2.solve.build import create_configured
from sosfuse2.solve.configuration import settings_for


@pytest.mark.parametrize('width', [1, 15])
@pytest.mark.parametrize('first', [True, False])
def test_refracted_ray_matches_constant_air_solution(tmp_path, width, first):
    from sosfuse2.solve.refracted_transport import compile_options
    from sosfuse2.solve.source_solver import Kernel
    from sosfuse2.tests.cuda_host import run_host_kernel

    kernel = Kernel(L=16, flags=('STRATO',) if width == 15 else ())
    run_host_kernel(tmp_path, 'refracted_ray', kernel, compile_options(kernel, width, first))


def molecular_solver(root):
    state = next(s for s in json.loads((ASSETS / 'states_v2.json').read_text())['states'] if s['id'] == 'clear_89')
    state.pop('stratosphere', None)
    state['parameters'].update(ozone_du=0.0, aod550=0.0, albedo=0.0, stratosphere_tau550=0.0)
    state['density'] = {'density_profile': 'usstd76', 'ozone_profile': 'usstd76', 'rayleigh_column': 'usstd'}
    cfg = settings_for(SimpleNamespace(settings_json=None, reduced=True))
    cfg['solar_refraction'] = True
    s, _ = create_configured(root, cfg, [550.0], 'numpy', state, geometry_cache=root / 'shared', sun_scale=1)
    # Remove minor-absorber coefficients for the molecular control before the first kernel setup.
    s.ext[1:] = 0.0
    return s


@pytest.fixture(scope='module')
def molecular(tmp_path_factory):
    return molecular_solver(tmp_path_factory.mktemp('refracted-sun'))


def first(s, beams, path_n, sun=-8.0, el=1.35, az=0.5):
    s.geo.query_n = path_n
    if beams is None:
        if hasattr(s, 'solar_beams'):
            del s.solar_beams
    else:
        s.solar_beams = beams
    s.kernel.constants.clear()
    return s.query(sun, np.atleast_1d(el), np.atleast_1d(az), s.dummy, True)[:, 0, 0] / s.solar[0]


def test_molecular_first_and_vacuum_limit(molecular):
    s = molecular
    physical = s.solar_beams
    nearly_vacuum = solar_refraction.build(s, strength=1e-8)
    try:
        straight = first(s, None, 48)
        weak = first(s, nearly_vacuum, 48)
        curved = first(s, physical, 48)
        for count in (12, 24, 48, 96):
            a = first(s, None, count)[0]
            b = first(s, physical, count)[0]
            print(f'molecular nq={count} vacuum={a:.12g} refracted={b:.12g} change_pct={100 * (b / a - 1):.7f}')
        print(f'vacuum limit rel={float((weak / straight - 1)[0]):.6g}')
        np.testing.assert_allclose(weak, straight, rtol=1e-3, atol=0)
        # Independent 200 km molecular calculation, same 550 nm / 0.1 km observer.
        np.testing.assert_allclose(curved / straight, 1.049652391073699, rtol=1e-3)
    finally:
        s.solar_beams = physical
        s.kernel.constants.clear()


def test_curved_observer_and_vacuum_limit(molecular):
    s = molecular
    physical = s.solar_beams
    try:
        straight = first(s, None, 48)
        s.observer_refraction = True
        weak = first(s, solar_refraction.build(s, strength=1e-8), 48)
        curved = first(s, physical, 48)
        print('both change_pct', 100 * (curved / straight - 1), 'vacuum limit rel', weak / straight - 1)
        np.testing.assert_allclose(weak, straight, rtol=1e-3, atol=0)
        np.testing.assert_allclose(curved / straight, 1.1219460833647528, rtol=1e-3)
    finally:
        s.observer_refraction = False
        s.solar_beams = physical
        s.kernel.constants.clear()


def test_direct_ground_grazing_limit(molecular):
    beam = molecular.solar_beams[0]
    edge = np.arccos(beam.limb(0.0))
    angles = edge + np.array([-1e-4, -1e-6, -1e-8, 0.0, 1e-8, 1e-6])
    incident = beam.ground(np.cos(angles), np.zeros(6))
    print('ground edge_deg', np.degrees(edge), 'irradiance', incident)
    assert 90.4 < np.degrees(edge) < 90.8
    assert 0 < incident[2] < incident[1] < incident[0]
    assert incident[2] < 2e-8 and incident[3] < 1e-12
    np.testing.assert_allclose(incident[4:], 0, atol=1e-12)


def _view_bundle(start, directions):
    return SimpleNamespace(host_coordinates=dict(starts=start[None], dirs=directions, cell_off=np.array([0, len(directions)])))


def _assert_own_knots(view, start, directions, beam):
    """Every ray reads the knots of its own ObserverPath from the table of its class."""
    from sosfuse2.rays.observer_refraction import ObserverPath
    from sosfuse2.solve.refracted_transport import knot_table

    knots = view['knots']
    table = knot_table(knots, [beam], 0, knots['classes'])
    for i, direction in enumerate(directions):
        path = ObserverPath(start, direction, None, beam)
        k = view['label'][i]
        count = int(knots['count'][k])
        assert count == len(path.t)
        expected = np.column_stack((path.t, path.arc_shift, path.turn, path.stretch, path.n))
        np.testing.assert_allclose(table[0, k, :count], expected, rtol=1e-6, atol=1e-10)
        # The kernel divides by the gap between neighbouring knots in single precision.
        assert np.all(np.diff(table[0, k, :count, 0]) > 0)
        np.testing.assert_allclose(view['axis'][i], path.axis, atol=1e-6)
        # Above the start ladder, knot j sits on the height row first_row + j of the beam table.
        row = int(knots['first_row'][k])
        j = max(np.flatnonzero(~np.isin(path.h, beam.height)), default=0) + 1
        np.testing.assert_array_equal(path.h[j:], beam.height[row + j : row + count])


def test_knot_table_bounds_its_work_arrays(molecular, monkeypatch):
    """Directions of one start height are worked on in parts: the table stays, the host memory beside it is bounded."""
    import tracemalloc

    from sosfuse2.solve import refracted_transport

    beam = molecular.solar_beams[0]
    start = np.array([0., 0., 6371. + 2.635])
    elevation = np.deg2rad(np.linspace(.5, 89.5, 300))
    d = np.column_stack((np.cos(elevation), 0*elevation, np.sin(elevation)))
    view = refracted_transport.view_tables(SimpleNamespace(xp=np), _view_bundle(start, d), dict(key='work'), [beam])
    knots = view['knots']

    def table():
        tracemalloc.start()
        try:
            value = refracted_transport.knot_table(knots, [beam], 0, knots['classes'])
            return value, tracemalloc.get_traced_memory()[1] - value.nbytes
        finally:
            tracemalloc.stop()

    whole, _ = table()
    limit = 16 * 8 * knots['width'] * 7  # 300 directions leave a last part of 6
    monkeypatch.setattr(refracted_transport, 'KNOT_WORK_BYTES', limit)
    parts, beside = table()
    np.testing.assert_allclose(parts, whole, rtol=1e-6, atol=0)
    assert beside < limit + (1 << 20)


def test_view_classes_share_the_knots_of_each_ray(molecular):
    """One start radius and elevation is one view path at any azimuth; other elevations and the zenith stay apart."""
    from sosfuse2.solve.refracted_transport import view_tables

    beam = molecular.solar_beams[0]
    start = np.array([0., 0., 6371. + 2.635])
    elevation = np.deg2rad([.45, .45, .45, 1.35, 89.55, 90.])
    azimuth = np.deg2rad([0., 77., 180., 77., 77., 77.])
    d = np.column_stack((np.cos(elevation)*np.cos(azimuth), np.cos(elevation)*np.sin(azimuth), np.sin(elevation)))
    view = view_tables(SimpleNamespace(xp=np), _view_bundle(start, d), dict(key='one table'), [beam])
    assert view['knots']['classes'] == 4 and len(set(view['label'][:3])) == 1 and len(set(view['label'])) == 4
    _assert_own_knots(view, start, d, beam)


def test_tangent_view_keeps_its_own_knots(molecular):
    """A horizontal start takes the tangent limit of the path formulas and a start 5e-12 above it in zenith
    cosine does not: in either order, in one bundle or in successive bundles, each ray reads its own knots."""
    from sosfuse2.rays.observer_refraction import ObserverPath
    from sosfuse2.solve.refracted_transport import view_tables

    beam = molecular.solar_beams[0]
    start = np.array([0., 0., 6371. + 2.635])
    flat, above = (np.array([np.sqrt(1 - c*c), 0., c]) for c in (0., 5e-12))
    stretch = [ObserverPath(start, d, None, beam).stretch[0] for d in (flat, above)]
    assert abs(stretch[0] - stretch[1]) > .05
    tables = dict(key='tangent views')
    for rays in ([flat, above], [above, flat], [flat], [above], [flat]):
        d = np.array(rays)
        view = view_tables(SimpleNamespace(xp=np), _view_bundle(start, d), tables, [beam])
        assert view['knots']['classes'] == len(rays)
        _assert_own_knots(view, start, d, beam)


def test_refracted_ground_keeps_the_per_cell_values(tmp_path):
    """Layer geometry and one beam call for many cells give the ground values of the per-cell calculation,
    including rays below the geometric horizon."""
    from sosfuse2.precompute.ground_parallel import cells

    cfg = settings_for(SimpleNamespace(settings_json=None, reduced=True))
    cfg['solar_refraction'] = True
    state = next(s for s in json.loads((ASSETS / 'states_v2.json').read_text())['states'] if s['id'] == 'clear_89')
    state['density'] = {'density_profile': 'usstd76', 'ozone_profile': 'usstd76', 'rayleigh_column': 'usstd'}
    s, scope = create_configured(tmp_path / 'on', cfg, [450.0, *([700.0] * 14)], 'numpy', state,
                                 geometry_cache=tmp_path / 'shared', sun_scale=1)
    layer = s.strato
    ext = np.vstack((s.ext, layer['ext']))
    albedo = s.fuse_state['parameters']['albedo']
    lit_below_horizon = 0
    for cell, (loc, w, col, st, mu, hit) in enumerate(cells(s, scope, 'refracted', s.density_optics, layer['profile'])):
        beams = [beam.sample(0.0, mu, ext[:, j]) for j, beam in enumerate(s.solar_beams)]
        direct = np.column_stack([light * np.maximum(0, local) for light, _, local in beams])
        value = albedo / np.pi * direct * np.exp(-(col @ s.ext + st[:, None] * layer['ext'])) * (w * hit)[:, None]
        take = np.any(value > 0, axis=1)
        lit_below_horizon += int(np.sum(take & (mu < 0)))
        a, b = s.goff[cell : cell + 2]
        assert b - a == take.sum()
        np.testing.assert_allclose(s.gdir[a:b], loc[take], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(s.gval[a:b], value[take], rtol=1e-5, atol=0)
    assert lit_below_horizon > 0


@pytest.fixture(scope='module')
def cuda15(tmp_path_factory):
    """A reduced CuPy solver of fifteen distinct wavelengths with both refractions, its first-order
    moments and flux, and NumPy solvers of single wavelengths on the same geometry."""
    pytest.importorskip('cupy')
    from sosfuse2.foundation.harmonics import source_size
    from sosfuse2.solve.ray_geometry import TransientGeometry

    root = tmp_path_factory.mktemp('refracted-cuda')
    cfg = settings_for(SimpleNamespace(settings_json=None, reduced=True))
    cfg.update(solar_refraction=True, observer_refraction=True)
    state = next(s for s in json.loads((ASSETS / 'states_v2.json').read_text())['states'] if s['id'] == 'clear_89')
    state['density'] = {'density_profile': 'usstd76', 'ozone_profile': 'usstd76', 'rayleigh_column': 'usstd'}
    waves = list(360 + (np.arange(15) + 0.5) * 470 / 15)
    gpu, scope = create_configured(root / 'cupy', cfg, waves, 'cupy', state, geometry_cache=root / 'shared', sun_scale=1)
    geometry = TransientGeometry(gpu, scope)
    zero = gpu.kernel.xp.zeros((gpu.geo.ns, source_size(gpu), gpu.W), 'f4')
    whole = [np.asarray(gpu.kernel.host(a), 'f8') for a in geometry.evaluate(gpu, zero, first=True, phase=0)]
    lanes = {}

    def numpy_lane(lane):
        if lane not in lanes:
            lanes[lane] = create_configured(root / f'numpy{lane}', cfg, [waves[lane]], 'numpy', state,
                                            geometry_cache=root / 'shared', sun_scale=1)
        return lanes[lane]

    return SimpleNamespace(gpu=gpu, geometry=geometry, zero=zero, whole=whole, numpy_lane=numpy_lane)


def test_cuda_lanes_windows_and_curved_source_match_numpy(cuda15, monkeypatch):
    """Fifteen distinct wavelengths in one launch against the NumPy transport run one wavelength at a time
    (rtol 1e-3): first-order light on straight and curved view paths and a converged source on curved
    paths. Ray windows that start past ray zero, and view classes sent one per launch, give the values
    of one window."""
    from sosfuse2.solve import refracted_transport
    from sosfuse2.solve.source_iteration import Solver

    gpu, geometry, whole = cuda15.gpu, cuda15.geometry, cuda15.whole
    host = gpu.kernel.host
    # Eight rays per launch from here on: complete cells and view rays in windows past ray zero.
    monkeypatch.setattr(refracted_transport, 'FIRST_WINDOW', 8)
    monkeypatch.setattr(refracted_transport, 'LARGEST_WINDOW', 8)
    monkeypatch.setitem(gpu.kernel.__dict__, '_refracted_windows', {})
    parts = [np.asarray(host(a), 'f8') for a in geometry.evaluate(gpu, cuda15.zero, first=True, phase=0)]
    for one, many in zip(whole, parts):
        peak = np.abs(one).max(axis=tuple(range(one.ndim - 1)))
        assert np.all(peak > 0) and np.all(np.abs(many - one).max(axis=tuple(range(one.ndim - 1))) <= 1e-5 * peak)
    field, info = Solver(gpu, geometry, fixed_boxes=True).solve(max_eval=48, tolerance=1e-3)
    assert all(info['converged'])
    source = np.asarray(host(field), 'f4')
    el = np.array([0.9, 1.35, 3.0, 10.0, 30.0, 45.0, 60.0, 75.0, 89.0, 90.0])
    az = np.array([0.5, 120.0, 60.0, 0.5, 179.5, 90.0, 30.0, 150.0, 0.5, 0.5])
    monkeypatch.setattr(gpu, 'ms', np.zeros((*source.shape[:2], 2 * gpu.W), 'f4'), raising=False)
    gpu.ms[..., ::2] = source

    def query(curved, term):
        monkeypatch.setattr(gpu, 'observer_refraction', curved)
        return gpu.query(-6.0, el, az, gpu.dummy if term == 'first' else gpu.ms, term == 'first')[..., 0]

    cuda = {key: query(*key) for key in ((False, 'first'), (True, 'first'), (True, 'source'))}
    pick = [0, 9]  # one ray of each window
    for lane in (0, 7, 14):
        cpu, _ = cuda15.numpy_lane(lane)
        monkeypatch.setattr(cpu, 'ms', np.zeros((*source.shape[:2], 2), 'f4'), raising=False)
        cpu.ms[..., 0] = source[..., lane]
        for (curved, term), values in cuda.items():
            monkeypatch.setattr(cpu, 'observer_refraction', curved)
            expected = cpu.query(-6.0, el[pick], az[pick], cpu.dummy if term == 'first' else cpu.ms, term == 'first')[:, 0, 0]
            assert np.all(expected > 0)
            np.testing.assert_allclose(values[pick, lane], expected, rtol=1e-3, atol=0, err_msg=f'{lane} {curved} {term}')
    assert gpu.kernel.metrics['refracted_view_rays'] > 0 and gpu.kernel.metrics['refracted_largest_window'] >= 8
    # The ten elevations are ten view classes. With room for one class per launch every class makes its own
    # knot table and the values stay those of the single table.
    built = []
    make = refracted_transport.knot_table
    monkeypatch.setattr(refracted_transport, 'KNOT_BYTES', 1)
    monkeypatch.setattr(refracted_transport, 'knot_table',
                        lambda knots, beams, lo, count: built.append((lo, count)) or make(knots, beams, lo, count))
    for term in ('first', 'source'):
        del built[:]
        np.testing.assert_allclose(query(True, term), cuda[True, term], rtol=1e-6, atol=0)
        assert sorted(built) == [(k, 1) for k in range(10)]


def test_cuda_first_order_ground_flux_and_boundary_light(cuda15):
    """The flux-only first-order pass over the ground cells against NumPy, and boundary light counted once:
    the change of the first-order moments and flux of one cell when a boundary flux is given equals the
    NumPy change (rtol 1e-3)."""
    from sosfuse2.backends import numpy_reference
    from sosfuse2.solve.ray_geometry import TransientGeometry

    gpu, geometry, zero = cuda15.gpu, cuda15.geometry, cuda15.zero
    xp, host = gpu.kernel.xp, gpu.kernel.host
    moments, flux = cuda15.whole
    ground = len(gpu.geo.chi)
    alone = np.asarray(host(geometry.evaluate(gpu, zero, first=True, phase=1, ground_only=True)[1]), 'f8')
    np.testing.assert_allclose(alone, flux[:ground], rtol=1e-4, atol=1e-7 * flux.max())
    lane = 7
    cell = int(np.argmax(flux[:ground, lane]))
    boundary = np.ones((ground, gpu.W), 'f4')
    lit = [np.asarray(host(a), 'f8') for a in geometry.evaluate(gpu, zero, first=True, phase=0, boundary=xp.asarray(boundary))]
    cpu, scope = cuda15.numpy_lane(lane)
    g = TransientGeometry(cpu, scope).cell(cell)
    c = cpu.kernel.setup(cpu, g['nq'])
    field = np.zeros((cpu.geo.ns, zero.shape[1], 1), 'f4')
    expected = []
    for light in (None, boundary[:, :1]):
        value, basis = numpy_reference.transport(g, c, field, True, light, cpu.kernel.metrics, return_basis=True)
        expected.append(numpy_reference.project(g, value, c, basis))
    (dark_m, dark_f), (lit_m, lit_f) = expected
    assert dark_f[0] > 0
    np.testing.assert_allclose(alone[cell, lane], dark_f[0], rtol=1e-3)
    np.testing.assert_allclose(flux[cell, lane], dark_f[0], rtol=1e-3)
    # Boundary light reaches a cell along its downward rays only: the ground flux stays, and the l = 0
    # moment (index 4, the direction integral of the intensity) grows by the NumPy amount.
    np.testing.assert_allclose(lit[1], flux, rtol=1e-5, atol=1e-7 * flux.max())
    assert lit_m[4, 0] > 2 * dark_m[4, 0]
    np.testing.assert_allclose(lit[0][cell, 4, lane] - moments[cell, 4, lane], lit_m[4, 0] - dark_m[4, 0], rtol=1e-3)


def _grazing_rays(beam, height, offset):
    """Eight rays from one start whose solar cosine is `offset` above the refracted limb of `beam`: near the
    local horizontal, along the shadow edge, half of them dipping."""
    mu = float(beam.limb(height)) + offset
    sine = np.sqrt(1 - mu * mu)
    up, away = np.array([sine, 0., mu]), np.array([mu, 0., -sine])
    along = np.cross(up, away)
    turn, dip = np.repeat([-.5, -.2, .1, .4], 2)[:, None], np.tile([-1.5e-3, 1e-3], 4)[:, None]
    d = np.cos(dip) * (np.sin(turn) * away + np.cos(turn) * along) + np.sin(dip) * up
    return np.broadcast_to((6371. + height) * up, d.shape).copy(), d


def _probe_crossings(raw, beam, curved=False):
    """Per ray: sign changes of (solar cosine - refracted limb) at sixteen probes per path interval, as the
    transport looks for them, and the smallest |difference| at a probe."""
    from sosfuse2.rays.observer_refraction import ObserverPath

    count, margin = [], []
    for p, d, target, edges in zip(raw['p'], raw['d'], raw['target'], raw['edges']):
        t = np.r_[(edges[:-1, None] + np.diff(edges)[:, None] * np.arange(16) / 16).ravel(), edges[-1]]
        q = ObserverPath(p, d, target, beam).point(t) if curved else p + t[:, None] * d
        r = np.linalg.norm(q, axis=1)
        gap = q[:, 2] / r - beam.limb(r - 6371.)
        count.append(np.count_nonzero(np.diff(gap >= 0)))
        margin.append(np.abs(gap).min())
    return np.array(count), np.array(margin)


def test_cuda_limb_crossings_and_radiance_of_grazing_rays(cuda15, monkeypatch):
    """Straight rays that leave and re-enter the direct beam (one crossing next to a path edge), then curved view
    rays, on wavelength lanes 0, 7 and 14. Straight rays: the device finds the crossings of the host search on the
    rays whose probes stay more than 1e-6 from the limb, and the first-order radiance of every ray matches NumPy
    (rtol 1e-3). Curved rays: only the crossing counts are compared, with the same margin."""
    from sosfuse2.solve.ray_geometry import Bundle
    from sosfuse2.solve.refracted_transport import limb_crossings

    gpu = cuda15.gpu
    kernel, nq = gpu.kernel, gpu.geo.query_n
    lanes = (0, 7, 14)
    # The second start puts the first crossing of ray 4 at the middle wavelength 0.2 km past a path edge.
    starts = [_grazing_rays(gpu.solar_beams[7], 8., 1e-4), _grazing_rays(gpu.solar_beams[7], 25., 1.6499052e-4)]
    monkeypatch.setattr(gpu, 'observer_refraction', False)
    seen = set()
    for index, (p, d) in enumerate(starts):
        raw = gpu.geo.pack(p, d, nq)
        found = limb_crossings(kernel, Bundle([raw], kernel.xp, refraction=True), gpu)
        radiance = kernel.transport(raw, gpu, gpu.dummy, True)[:, :, 0, :3].sum(-1)
        for lane in lanes:
            beam = gpu.solar_beams[lane]
            count, margin = _probe_crossings(raw, beam)
            sure = margin > 1e-6  # a probe this close to the limb can fall on either side in single precision
            np.testing.assert_array_equal(found[sure, lane], count[sure], err_msg=f'{index} {lane}')
            seen.update(count[sure].tolist())
            if (index, lane) == (1, 7):
                one = {k: raw[k][4:5] for k in ('p', 'd', 'edges')}
                split = solar_refraction.split_shadow(one, [beam])['edges'][0]
                first = np.setdiff1d(split, raw['edges'][4])[0]
                assert sure[4] and count[4] == 2 and .1 < first - raw['edges'][4][raw['edges'][4] < first].max() < .3
            cpu, _ = cuda15.numpy_lane(lane)
            monkeypatch.setattr(cpu, 'observer_refraction', False)
            expected = cpu.kernel.transport(cpu.geo.pack(p, d, nq), cpu, cpu.dummy, True)[:, 0, 0, :3].sum(-1)
            assert np.all(expected > 0)
            np.testing.assert_allclose(radiance[:, lane], expected, rtol=1e-3, atol=0, err_msg=f'{index} {lane}')
    assert seen == {0, 1, 2}
    # Curved view rays from the observer at a twilight sun: one crossing, out of the shadow.
    monkeypatch.setattr(gpu, 'observer_refraction', True)
    raws = []
    monkeypatch.setattr(kernel, 'transport', lambda raw, s, field, first=False: raws.append(raw) or np.zeros((len(raw['d']), s.W, 2, 4)),
                        raising=False)
    gpu.query(-6.0, np.array([0.9, 3.0, 30.0]), np.array([0.5, 120.0, 60.0]), gpu.dummy, True)
    found = limb_crossings(kernel, Bundle(raws, kernel.xp, refraction=True), gpu)
    for lane in lanes:
        count, margin = _probe_crossings(raws[0], gpu.solar_beams[lane], curved=True)
        assert count.max() == 1
        np.testing.assert_array_equal(found[margin > 1e-6, lane], count[margin > 1e-6])


def test_two_channel_ground_source_and_view_in_weak_index_limit(tmp_path, monkeypatch):
    cfg = settings_for(SimpleNamespace(settings_json=None, reduced=True))
    state = next(s for s in json.loads((ASSETS / 'states_v2.json').read_text())['states'] if s['id'] == 'clear_89')
    state['density'] = {'density_profile': 'usstd76', 'ozone_profile': 'usstd76', 'rayleigh_column': 'usstd'}
    waves = [450.0, *([700.0] * 14)]  # supported FW15 tail padding
    shared = tmp_path / 'shared'
    straight, _ = create_configured(tmp_path / 'off', cfg, waves, 'numpy', state, geometry_cache=shared, sun_scale=1)
    build = solar_refraction.build
    monkeypatch.setattr(solar_refraction, 'build', lambda s: build(s, strength=1e-8))
    cfg.update(solar_refraction=True, observer_refraction=True)
    bent, _ = create_configured(tmp_path / 'on', cfg, waves, 'numpy', state, geometry_cache=shared, sun_scale=1)

    def direct(s):
        return np.stack([s.query(sun, [1.35, 90.0], [0.5, 0.5], s.dummy, True)[..., 0] for sun in (5.0, -8.0)])

    a, b = direct(straight), direct(bent)
    print('two-band weak index max radiance relative', np.max(abs(b / a - 1)))
    np.testing.assert_allclose(b, a, rtol=1e-3, atol=0)
    # The geometric horizon is exactly dark in vacuum and acquires O(n-1) irradiance.
    # Compare the ground angular moments to the peak in each spectral lane.
    peak = np.max(abs(straight.gm), axis=(0, 1))
    assert np.all(np.max(abs(bent.gm - straight.gm), axis=(0, 1)) <= 1e-3 * peak)


def test_refraction_backend_and_settings(tmp_path, monkeypatch):
    path = tmp_path / 'settings.json'
    args = SimpleNamespace(settings_json=path, reduced=True)
    path.write_text('{"observer_refraction": true}')
    with pytest.raises(ValueError, match='E_REFRACTION_VIEW'):
        settings_for(args)
    path.write_text('{"solar_refraction": "false"}')
    with pytest.raises(ValueError, match='E_SETTINGS_VALUE'):
        settings_for(args)
    path.write_text('{"solar_refraction": false, "observer_refraction": false}')
    assert settings_for(args) == settings_for(SimpleNamespace(settings_json=None, reduced=True))
    cfg = {'solar_refraction': True}
    from sosfuse2.solve.configuration import check_refraction_backend

    monkeypatch.setenv('SOSFUSE2_MLX', '0')
    check_refraction_backend(cfg, 'cupy')
    monkeypatch.setenv('SOSFUSE2_MLX', '1')
    with pytest.raises(ValueError, match='E_REFRACTION_BACKEND'):
        create_configured(tmp_path, cfg, [550.0], 'numpy', {})

    monkeypatch.setenv('SOSFUSE2_MLX', '0')
    for name, value in [('SOSFUSE2_KSPLIT', '1'), ('SOSFUSE2_KERNEL_FLAGS', 'WARM_RAYSPLIT'),
                        ('SOS_PERSISTENT_ROOT', str(tmp_path))]:
        with monkeypatch.context() as env:
            env.setenv(name, value)
            with pytest.raises(ValueError, match='E_REFRACTION_BACKEND'):
                check_refraction_backend(cfg, 'cupy')


def stored_source(root, s, **options):
    cfg = settings_for(SimpleNamespace(settings_json=None, reduced=True))
    cfg.update(view_shape=[1, 1], **options)
    state = s.fuse_state
    record = dict(settings=cfg, anderson_tol=cfg['anderson_tol'], state=canonical_state(state),
                    backend='numpy', polarization_model='depolarizing')
    field = np.zeros((s.geo.ns, 10 + s.kernel.K, s.W), 'f4')
    write_source(root, [field], s.geo.h, s.geo.chi, s.wl, physical=physics(), optics=optics_state(state),
                 record=record)
    return root / 'source.npz', cfg


def test_legacy_source_needs_complete_records(tmp_path, molecular):
    path, cfg = stored_source(tmp_path, molecular)
    s = molecular
    def load():
        return radiance_table.load_source(path, s, s.wl, settings=cfg, backend='numpy', full_settings=True)
    assert load().shape == (s.geo.ns, 10 + s.kernel.K, 1)
    with np.load(path) as data:
        original = dict(data)
    for key in ('anderson_tol', 'settings', 'state', 'backend', 'polarization_model'):
        record = json.loads(str(original['source_record']))
        del record[key]
        np.savez(path, **dict(original, source_record=json.dumps(record)))
        with pytest.raises(ValueError, match='E_SOURCE_'):
            load()
    for key in ('physics', 'optics_state'):
        np.savez(path, **{k: v for k, v in original.items() if k != key})
        with pytest.raises(ValueError, match='E_(PHYSICS|OPTICS)'):
            load()


def test_source_rejects_different_solar_setting(tmp_path, molecular):
    for enabled in (False, True):
        path, cfg = stored_source(tmp_path, molecular, **({'solar_refraction': True} if enabled else {}))
        request = dict(cfg, solar_refraction=not enabled)
        for full in (False, True):
            with pytest.raises(ValueError, match='E_SOURCE_RECORD: .*solar refraction differs'):
                radiance_table.load_source(path, molecular, molecular.wl, settings=request, backend='numpy',
                                           full_settings=full)


def test_view_override_requeries_one_source(tmp_path, molecular, monkeypatch):
    path, _ = stored_source(tmp_path, molecular, solar_refraction=True)
    states = tmp_path / 'states.json'
    states.write_text(json.dumps(dict(states=[molecular.fuse_state])))
    from sosfuse2.rays import observer_refraction

    signatures, tables, curved = [], [], []
    create = observer_refraction.ObserverPath.__init__

    def counted(self, *args):
        curved[-1] += 1
        create(self, *args)

    monkeypatch.setattr(observer_refraction.ObserverPath, '__init__', counted)
    for option, mode in [('--observer-refraction', 'solar_view'), ('--no-observer-refraction', 'solar')]:
        out = tmp_path / (mode + '.npz')
        curved.append(0)
        monkeypatch.setattr(sys, 'argv', ['table', '--backend', 'numpy', '--reduced', '--id', 'clear_89',
                            '--states', str(states), '--source', str(path), '--prepare', str(tmp_path / 'prepare'),
                            '--out', str(out), option])
        radiance_table.main()
        meta = json.loads(radiance_table.table_meta_path(out).read_text())
        assert meta['refraction']['mode'] == mode
        signatures.append(meta['signature'])
        with np.load(out) as data:
            tables.append(data['radiance'])
    assert signatures[0] != signatures[1]
    assert curved[0] > 0 and curved[1] == 0  # the selected view reaches the transport, not only the record
    assert np.all(np.isfinite(tables)) and np.all(np.array(tables) >= 0)


def test_partial_path_record(tmp_path, molecular):
    path, cfg = stored_source(tmp_path, molecular, solar_refraction=True, observer_refraction=True)
    with np.load(path) as data:
        saved = dict(data)
    record = json.loads(str(saved['source_record']))
    block = record.pop('refraction')
    assert block['mode'] == 'solar_view'
    assert block['bent_paths'] == ['sun_to_scatter', 'sun_to_ground', 'observer_view']
    assert block['straight_paths'] == ['scatter_to_scatter', 'ground_to_scatter']
    assert 'US76' in block['density'] and 'Ciddor' in block['dispersion']
    assert 'geometric' in block['solar_elevation'] and 'apparent' in block['view_elevation']
    for bad in (record, dict(record, refraction=dict(block, mode='off'))):
        np.savez(path, **dict(saved, source_record=json.dumps(bad)))
        with pytest.raises(ValueError, match='E_SOURCE_RECORD'):
            radiance_table.load_source(path, molecular, molecular.wl, settings=cfg, backend='numpy')


def test_unsupported_refraction_density(tmp_path, molecular):
    state = molecular.fuse_state
    cfg = dict(solar_refraction=True)
    for override in (dict(density_profile='exp8'), dict(external_profile={})):
        other = dict(state, density=dict(state['density'], **override))
        with pytest.raises(ValueError, match='E_REFRACTION_DENSITY'):
            create_configured(tmp_path, cfg, [550.], 'numpy', other)


def test_unset_refraction_solution(tmp_path):
    from sosfuse2.solve.ray_geometry import TransientGeometry
    from sosfuse2.solve.source_iteration import Solver

    state = next(s for s in json.loads((ASSETS / 'states_v2.json').read_text())['states'] if s['id'] == 'clear_89')
    cfg = settings_for(SimpleNamespace(settings_json=None, reduced=True))
    cfg.update(L=16, path_n=2)
    s, scope = create_configured(tmp_path, cfg, [550.], 'numpy', state, sun_scale=1)
    # Monitor the first source coefficient at two cells in the reduced iteration.
    def monitor(field):
        return field[[11, 24], 0:1, :]
    field, _ = Solver(s, TransientGeometry(s, scope), observer=monitor).solve(max_eval=16, tolerance=.001)
    s.ms = np.zeros((*field.shape[:2], 2*s.W), 'f4')
    s.ms[..., ::2] = field
    values = sum(s.query(-6., [3., 80.], [.5, 45.], f, first)[:, 0, 0]
                 for f, first in ((s.dummy, True), (s.ms, False)))
    np.testing.assert_allclose(values, [0.0009810916028800876, 7.6470169249248e-06], rtol=1e-5, atol=0)


def test_vacuum_cache_key_and_reuse(monkeypatch):
    """Changing any single vacuum-table input changes its key; identical inputs reuse one cached table."""
    h = np.array([0.0, 0.05, 1.0, 10.0, 50.0, 100.0])
    zeros = np.zeros_like(h)
    shapes = np.column_stack([np.exp(-h / 8.0), np.exp(-h / 1.2), zeros, zeros, zeros, zeros])
    x = np.linspace(0.0, 1.0, 17)
    ends = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    base = solar_refraction._vacuum_key(h, shapes, x, ends)
    h_mod = h.copy()
    h_mod[2] += 1e-4
    shapes_mod = shapes.copy()
    shapes_mod[1, 0] += 1e-4
    x_mod = x.copy()
    x_mod[4] += 1e-4
    ends_mod = list(ends)
    ends_mod[0] = 80.0
    for variant in (
        solar_refraction._vacuum_key(h_mod, shapes, x, ends),
        solar_refraction._vacuum_key(h, shapes_mod, x, ends),
        solar_refraction._vacuum_key(h, shapes, x_mod, ends),
        solar_refraction._vacuum_key(h, shapes, x, ends_mod),
        solar_refraction._vacuum_key(h, shapes, x, ends, radius=solar_refraction.R + 1.0),
    ):
        assert variant != base
    monkeypatch.setattr(solar_refraction, '_VACUUM_CACHE', {})
    calls = []
    real_family = solar_refraction._family

    def counted(*args):
        calls.append(1)
        return real_family(*args)

    monkeypatch.setattr(solar_refraction, '_family', counted)
    first_cols = solar_refraction._vacuum_columns(h, shapes, x, ends)
    second_cols = solar_refraction._vacuum_columns(h, shapes, x, ends)
    assert second_cols is first_cols and len(calls) == 1
    third_cols = solar_refraction._vacuum_columns(h, shapes, x, ends_mod)
    assert third_cols is not first_cols and len(calls) == 2


def test_view_tables_reuse_across_solar_elevations_and_key_invalidation(molecular, monkeypatch):
    """Rotating rays to another solar elevation reuses knots and labels; changing any input invalidates."""
    from sosfuse2.foundation.harmonics import count as sh_count
    from sosfuse2.solve import refracted_transport

    beam = molecular.solar_beams[0]
    r0 = 6371.0 + 2.635
    elevation = np.deg2rad([0.45, 0.45, 1.35, 30.0, 90.0])
    azimuth = np.deg2rad([0.0, 110.0, 45.0, 170.0, 0.0])
    start0 = np.array([0.0, 0.0, r0])
    d0 = np.column_stack((np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)))
    # Rotate observer frame to a twilight solar zenith: starts, dirs and axes change, (radius, cosine) stay.
    chi = np.deg2rad(96.0)
    rot = np.array([[np.cos(chi), 0.0, np.sin(chi)], [0.0, 1.0, 0.0], [-np.sin(chi), 0.0, np.cos(chi)]])
    start1 = rot @ start0
    d1 = d0 @ rot.T

    monkeypatch.setattr(refracted_transport, '_VIEWS', {})
    classify_calls = []
    real_classify = refracted_transport._classify_rays

    def counted_classify(radius, cosine):
        classify_calls.append(1)
        return real_classify(radius, cosine)

    monkeypatch.setattr(refracted_transport, '_classify_rays', counted_classify)
    kernel = SimpleNamespace(xp=np, L=16, device_constants={})
    tables = dict(key=('chunk-a',))
    view0 = refracted_transport.view_tables(kernel, _view_bundle(start0, d0), tables, [beam])
    view1 = refracted_transport.view_tables(kernel, _view_bundle(start1, d1), tables, [beam])
    assert len(classify_calls) == 1
    assert view1['knots'] is view0['knots'] and view1['label'] is view0['label']
    assert not np.allclose(view1['axis'], view0['axis'])
    _assert_own_knots(view1, start1, d1, beam)

    # Changing the wavelength-table key forces a new entry.
    view_other_key = refracted_transport.view_tables(kernel, _view_bundle(start1, d1), dict(key=('chunk-b',)), [beam])
    assert len(classify_calls) == 2 and view_other_key['knots'] is not view0['knots']

    # Changing one ray's elevation cosine invalidates the ray-layout fast path.
    el_mod = elevation.copy()
    el_mod[2] += np.deg2rad(0.5)
    d_mod = np.column_stack((np.cos(el_mod) * np.cos(azimuth), np.cos(el_mod) * np.sin(azimuth), np.sin(el_mod)))
    d_mod = d_mod @ rot.T
    view_el = refracted_transport.view_tables(kernel, _view_bundle(start1, d_mod), tables, [beam])
    assert len(classify_calls) == 3 and view_el['knots'] is not view0['knots']
    _assert_own_knots(view_el, start1, d_mod, beam)

    # Changing observer altitude invalidates reuse.
    start_alt = start1 * ((r0 + 0.5) / r0)
    view_alt = refracted_transport.view_tables(kernel, _view_bundle(start_alt, d1), tables, [beam])
    assert len(classify_calls) == 4 and view_alt['knots'] is not view0['knots']
    _assert_own_knots(view_alt, start_alt, d1, beam)

    # Combined SH table reuses one buffer for the same source in table_query mode and rebuilds on change.
    K = sh_count(kernel.L)
    c = dict(ha=np.ones(2, 'f4'), strato_density=np.ones(2, 'f4'), hr=np.ones(2, 'f4'), chi=np.zeros(2, 'f4'),
             sh_combine_skip=True)
    src_a = np.ones((4, 10 + 2 * K, 1), 'f4')
    src_b = np.full((4, 10 + 2 * K, 1), 2.0, 'f4')
    s_token = SimpleNamespace()
    comb0 = refracted_transport._combined_table(kernel, s_token, c, src_a, True)
    comb1 = refracted_transport._combined_table(kernel, s_token, c, src_a, True)
    comb2 = refracted_transport._combined_table(kernel, s_token, c, src_b, True)
    comb3 = refracted_transport._combined_table(kernel, s_token, c, src_b, False)
    assert comb1 is comb0 and comb2 is not comb0 and comb3 is not comb2


def test_refracted_ground_skips_redundant_straight_set_ground(tmp_path, monkeypatch):
    """Positive-albedo refracted builds defer straight set_ground; refraction-off keeps its path."""
    from sosfuse2.atmosphere import stratosphere

    state = next(s for s in json.loads((ASSETS / 'states_v2.json').read_text())['states'] if s['id'] == 'clear_89')
    state['density'] = {'density_profile': 'usstd76', 'ozone_profile': 'usstd76', 'rayleigh_column': 'usstd'}
    assert state['parameters']['albedo'] > 0 and stratosphere.tau_of(state) > 0
    calls = []
    real_set_ground = stratosphere.set_ground

    def counted_set_ground(s, rows):
        calls.append(hasattr(s, 'solar_beams'))
        return real_set_ground(s, rows)

    monkeypatch.setattr(stratosphere, 'set_ground', counted_set_ground)
    shared = tmp_path / 'shared'
    cfg_on = settings_for(SimpleNamespace(settings_json=None, reduced=True))
    cfg_on['solar_refraction'] = True
    create_configured(tmp_path / 'on', cfg_on, [550.0], 'numpy', state, geometry_cache=shared, sun_scale=1)
    assert calls == [True]
    calls.clear()
    cfg_off = settings_for(SimpleNamespace(settings_json=None, reduced=True))
    create_configured(tmp_path / 'off', cfg_off, [550.0], 'numpy', state, geometry_cache=shared, sun_scale=1)
    assert calls == [False]
