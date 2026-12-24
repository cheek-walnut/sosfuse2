"""Polarized Mie aerosols: spin-2 modes, packaged tables, NumPy transport and refused combinations."""

import hashlib
import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sosfuse2.asset_tools import generate_aerosol_polarization as generator
from sosfuse2.atmosphere import aerosol_polarization, density, stratosphere, tropo_mie
from sosfuse2.backends import numpy_polarization, numpy_reference, sh_layout
from sosfuse2.backends.arithmetic import polar_basis
from sosfuse2.backends.sh_layout import FastTransport
from sosfuse2.backends.transport_settings import Device, Diagnostics, Mlx, Transport
from sosfuse2.foundation import harmonics, paths, spin2
from sosfuse2.outputs import radiance_table, source_records, stokes
from sosfuse2.solve import bundle_queries, configuration, endpoint_cells, source_iteration, transport_launch
from sosfuse2.solve.solver_settings import SolverSettings
from sosfuse2.solve.source_solver import Kernel
from sosfuse2.tests.solver_fixture import serial as serial
from sosfuse2.tests.solver_fixture import polarize, small_solver

MIE = dict(status='enabled', model='mie', optics_table='default')


def polarized_solver(folder, waves=(550.,), strato=True, **options):
    """small_solver with the Mie troposphere and both polarization tables."""
    s, ctx = small_solver(folder, wavelengths=np.asarray(waves), settings=SolverSettings(), **options)
    polarize(s, strato=strato)
    return s, ctx


def frame(d):
    """Unit vectors theta and phi of directions about the solar axis; the axis itself has azimuth zero."""
    st = np.hypot(d[:, 0], d[:, 1])
    axis = st < 1e-12
    x, y = (np.where(axis, v, d[:, i] / np.where(axis, 1, st)) for i, v in ((0, 1.), (1, 0.)))
    return np.stack([d[:, 2] * x, d[:, 2] * y, -st], -1), np.stack([-y, x, 0 * x], -1), x, y, st


def modes_of(d):
    _, _, x, y, st = frame(d)
    W, X = spin2.polar_factors(d[:, 2], st)
    scalar = polar_basis(d[:, 2], st, 16, 'f8')[:, spin2.SCALAR_ROWS] * np.cos(spin2.E_ORDER * np.arctan2(y, x)[:, None])
    return scalar, *spin2.mode_weights(W, X, x, y)


def scatter_directly(d, stokes, out, a, beta, alpha_e, alpha_b):
    """Sum of single scatterings with the matrix whose expansion has the given coefficients, by rotating tensors."""
    t, p, *_ = frame(d)
    T, P, *_ = frame(out)
    result = np.zeros((len(out), 3))
    for di, ti, pi, (light, Q, U) in zip(d, t, p, stokes):
        J = Q / 2 * (np.outer(ti, ti) - np.outer(pi, pi)) + U / 2 * (np.outer(ti, pi) + np.outer(pi, ti))
        normal = np.cross(di, out)
        length = np.linalg.norm(normal, axis=1)
        normal /= length[:, None]
        before, after = np.cross(normal, di), np.cross(normal, out)
        mu = out @ di
        p11 = p12 = total = difference = 0
        for k, degree in enumerate((2, 3, 4)):
            d02, plus, minus = generator.rotation_functions(degree, mu)
            n = 2 * degree + 1
            p11 = p11 + n * a[k] * np.polynomial.legendre.Legendre.basis(degree)(mu)
            p12 = p12 + n * beta[k] * d02
            total = total + n * (alpha_e[k] + alpha_b[k]) * plus
            difference = difference + n * (alpha_e[k] - alpha_b[k]) * minus
        qs = np.einsum('ni,ij,nj->n', before, J, before) - np.einsum('ni,ij,nj->n', normal, J, normal)
        us = 2 * np.einsum('ni,ij,nj->n', before, J, normal)
        q, u = p12 * light + (total + difference) / 2 * qs, (total - difference) / 2 * us
        ta, tn, pa, pn = ((v * w).sum(1) for v, w in ((T, after), (T, normal), (P, after), (P, normal)))
        result[:, 0] += p11 * light + p12 * qs
        result[:, 1] += q / 2 * (ta**2 - tn**2 - pa**2 + pn**2) + u * (ta * tn - pa * pn)
        result[:, 2] += q * (ta * pa - tn * pn) + u * (ta * pn + tn * pa)
    return result / (4 * math.pi)


@pytest.mark.parametrize('axis', [False, True])
def test_modes_scatter_like_the_matrix(axis):
    """Mirror pairs of polarized beams through all 21 modes, against the matrix itself; also from and to the axis."""
    rng = np.random.default_rng(5)
    a, beta, alpha_e, alpha_b = rng.normal(size=(4, 3))
    d = rng.normal(size=(6, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    stokes = rng.normal(size=(6, 3))
    if axis:
        d[0], d[1] = (0, 0, 1), (0, 0, -1)
        stokes[:2, 2] = 0  # U changes sign under reflection, which leaves these beams in place
    beams = np.concatenate([d, d * [1, -1, 1]])
    light = np.concatenate([stokes, stokes * [1, 1, -1]])
    out = rng.normal(size=(40, 3))
    out[:8, 1] = 0
    out /= np.linalg.norm(out, axis=1)[:, None]
    scalar, q, u = modes_of(beams)
    intensity, polarized = scalar.T @ light[:, 0], q.T @ light[:, 1] + u.T @ light[:, 2]
    e, b = polarized[: spin2.E_COUNT], polarized[spin2.E_COUNT :]
    rows = np.concatenate([beta[spin2.E_DEGREE] * intensity + alpha_e[spin2.E_DEGREE] * e, alpha_b[spin2.B_DEGREE] * b])
    scalar, q, u = modes_of(out)
    got = np.stack([scalar @ (a[spin2.E_DEGREE] * intensity + beta[spin2.E_DEGREE] * e), q @ rows, u @ rows], -1)
    want = scatter_directly(beams, light, out, a, beta, alpha_e, alpha_b)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * abs(want).max())
    assert np.all(abs(got[:8, 2]) < 1e-12 * abs(want).max())  # no U in the solar plane


def test_rayleigh_coefficients():
    mu, w = np.polynomial.legendre.leggauss(64)
    beta, alpha_e, alpha_b = generator.coefficients(mu, w, .75 * (mu * mu - 1), .75 * (1 + mu * mu), 1.5 * mu)
    np.testing.assert_allclose(beta, [-math.sqrt(6) / 10, 0, 0], atol=1e-14)
    np.testing.assert_allclose(alpha_e, [.6, 0, 0], atol=1e-14)
    np.testing.assert_allclose(alpha_b, 0, atol=1e-14)


def packaged_p12(name, wavelength, degrees):
    """P12 per steradian read from the file, without the module under test."""
    table = json.loads(aerosol_polarization.TABLES[name].read_bytes())
    rows = [np.interp(degrees, table['theta_deg'], row['p12']) for row in table['rows']]
    return np.array([np.interp(wavelength, table['wavelengths_nm'], column) for column in np.transpose(rows)]) / (4 * math.pi)


@pytest.mark.parametrize('name', ['troposphere', 'stratosphere'])
def test_direct_p12_follows_the_file(name):
    """Every angle, in particular the last degree before backscattering, where the rural P12 changes sign."""
    table = json.loads(aerosol_polarization.TABLES[name].read_bytes())
    waves = [430.5, 532.3333]
    optics = aerosol_polarization.layer_optics(name, table['scalar_sha256'], waves)
    c = dict(pol_p12=optics['p12'][None].astype('f4'), pol_angles=optics['angles'].astype('f4'))
    degrees = np.r_[0, .005, .013, .5, 1.99, 45.1, 90, 170, 179.1, 179.5, 179.75, 179.9, 180]
    got = numpy_polarization.direct_p12(np.deg2rad(degrees).astype('f4'), c)[0]
    want = np.stack([packaged_p12(name, wave, degrees) for wave in waves], -1)
    np.testing.assert_allclose(got, want, rtol=2e-3, atol=2e-6 * abs(want).max())
    if name == 'troposphere':
        assert want[degrees == 179.75, 1] < 0 and got[degrees == 179.75, 1] < 0


@pytest.mark.parametrize('name, scalar', [('troposphere', tropo_mie.DEFAULT), ('stratosphere', stratosphere.DEFAULT)])
def test_packaged_tables(name, scalar):
    """The file gives back the coefficients of its own P12 and belongs to the packaged scalar table."""
    table = aerosol_polarization.load_table(name, json.loads(aerosol_polarization.TABLES[name].read_bytes())['scalar_sha256'])
    assert aerosol_polarization.layer_optics(name, hashlib.sha256(scalar.read_bytes()).hexdigest(), [550.])['p12'].shape[1] == 1
    mu, w = np.polynomial.legendre.leggauss(400)
    p12 = np.stack([np.interp(np.rad2deg(np.arccos(mu)), table['theta_deg'], row) for row in table['p12']])
    beta = np.stack([generator.coefficients(mu, w, row, 0 * row, 0 * row)[0] for row in p12])
    np.testing.assert_allclose(beta, table['beta'], atol=2e-5)
    assert np.all(p12[:, abs(mu) < .2] < 0)  # sideways light vibrates across the scattering plane
    with pytest.raises(ValueError, match='E_POL_ASSET'):
        aerosol_polarization.load_table(name, '0' * 64)


def test_recovery_of_q_and_u():
    """Four FP32 tensor components of rays in every relation to the solar plane and axis."""
    rng = np.random.default_rng(7)
    d = rng.normal(size=(200, 3))
    d[:20, 1] = 0
    d[20], d[21] = (0, 0, 1), (0, 0, -1)
    d /= np.linalg.norm(d, axis=1)[:, None]
    chi = 1.1
    target = np.array([[-math.cos(chi), 0, math.sin(chi)], [0, -1, 0], [math.sin(chi), 0, math.cos(chi)]]).T
    g = dict(d=d, target=np.broadcast_to(target, (200, 3, 3)), dloc=d @ target)
    ray = numpy_polarization.RayPolarization(g)
    q, u = rng.uniform(-.5, .5, 200).astype('f4'), rng.uniform(-.5, .5, 200).astype('f4')
    u[:22] = 0
    value = np.zeros((200, 1, 4), 'f4')
    value += numpy_reference.frame_terms(g)[2][:, None] / 2
    ray.add(value, q[:, None], u[:, None])
    cq, cu = ray.recovery()
    np.testing.assert_allclose(np.einsum('nk,nk->n', value[:, 0], cq), q, atol=1e-4)
    np.testing.assert_allclose(np.einsum('nk,nk->n', value[:, 0], cu), u, atol=1e-4)


def rays_of(s, ctx, cells=(6, 12, 14)):
    geometry = endpoint_cells.TransientGeometry(s, ctx)
    return [geometry.cell(i) for i in cells]


def source_field(s, seed=42):
    rng = np.random.default_rng(seed)
    field = rng.normal(0., 1e-4, harmonics.source_shape(s)).astype('f4')
    field[:, :3] += np.float32(.05)
    return field


def test_direct_light_has_the_degree_of_the_matrix(tmp_path):
    """Q over I of light scattered once by one aerosol equals P12 over P11, across the scattering plane where negative."""
    s, ctx = polarized_solver(tmp_path / 'geo')
    g = rays_of(s, ctx, (6,))[0]
    c = dict(s.kernel.setup(s, g['nq']), gv=0 * s.kernel.setup(s, g['nq'])['gv'], gm=0 * s.gm.astype('f4'))
    c['pol_ground'] = 0 * c['pol_ground']
    zero = np.zeros(harmonics.source_shape(s), 'f4')
    for scattering in ('asca', 'strato_sca'):
        # Extinction stays, so only the scattering of one layer changes between the runs.
        bare = numpy_reference.transport(g, dict(c, asca=0 * c['asca'], strato_sca=0 * c['strato_sca']), zero, True)
        light = numpy_reference.transport(
            g, dict(c, **{k: 0 * c[k] for k in ('asca', 'strato_sca') if k != scattering}), zero, True) - bare
        layer = ('asca', 'strato_sca').index(scattering)
        mu = g['d'][:, 2].astype('f4')
        p11 = numpy_reference.tropo_phase(mu, c) if layer == 0 else numpy_reference.mie_phase(mu, c['strato_chi'])
        ray = numpy_polarization.RayPolarization(g)
        cq, cu = ray.recovery()
        intensity = light[..., :3].sum(-1)
        lit = intensity > 1e-3 * intensity.max()
        ratio = np.einsum('nwk,nk->nw', light, cq) / np.where(lit, intensity, 1)
        degrees = np.rad2deg(np.arctan2(np.hypot(g['d'][:, 0], g['d'][:, 1]), g['d'][:, 2]))
        want = packaged_p12(('troposphere', 'stratosphere')[layer], 550., degrees)[:, None] / p11
        np.testing.assert_allclose(ratio[lit], want[lit], atol=2e-3)
        # The normal of the plane through the ray and the sun is phi.
        assert lit.any() and np.all(abs(np.einsum('nwk,nk->nw', light, cu))[lit] < 2e-3 * intensity[lit])


def test_ground_moments_match_the_sum_over_directions(tmp_path):
    """At a cell, moments of the ground light scatter like the ground directions one by one."""
    s, ctx = polarized_solver(tmp_path / 'geo')
    c = s.kernel.setup(s, 12)
    cell = 6
    a, b = s.goff[cell : cell + 2]
    assert b > a and np.any(s.gval[a:b])
    chi = s.geo.chi[cell % len(s.geo.chi)]
    axes = np.array([[-math.cos(chi), 0, math.sin(chi)], [0, -1, 0], [math.sin(chi), 0, math.cos(chi)]])
    d = s.gdir[a:b] @ axes
    scalar, *_ = modes_of(d / np.linalg.norm(d, axis=1)[:, None])
    np.testing.assert_allclose(c['pol_ground'][cell], scalar.T @ s.gval[a:b], rtol=2e-5, atol=1e-6 * abs(s.gval[a:b]).sum())


@pytest.mark.parametrize('strato', [True, False])
def test_apply_adds_polarized_rows(tmp_path, strato):
    """One source evaluation: the scalar rows keep their place, E and B follow the layers, mirror symmetry holds."""
    s, ctx = polarized_solver(tmp_path / 'geo', waves=(550.,), strato=strato)
    planes = 2 if strato else 1
    assert harmonics.source_shape(s) == (s.geo.ns, 10 + planes * (s.kernel.K + 21), 1)
    geometry = endpoint_cells.TransientGeometry(s, ctx)
    solver = source_iteration.Solver(s, geometry, prepared=True, observer=lambda x: x)
    on = solver.apply(solver.apply(np.zeros(harmonics.source_shape(s), 'f4')))
    assert np.all(np.isfinite(on)) and np.any(on[:, -21 * planes :])
    s.aerosol_polarization = None
    s.kernel.constants.clear()
    s.kernel.transport_settings = replace(
        s.kernel.transport_settings, flags=tuple(f for f in s.kernel.flags if f != 'AEROSOL_POL'))
    off_solver = source_iteration.Solver(s, geometry, prepared=True, observer=lambda x: x)
    off = off_solver.apply(off_solver.apply(np.zeros(harmonics.source_shape(s), 'f4')))
    change = abs(on[:, 10] - off[:, 10]) / off[:, 10].max()
    assert off.shape[1] == on.shape[1] - 21 * planes and 0 < change.max() < .1


def test_thin_layers_leave_q_and_u_like_the_intensity(tmp_path, monkeypatch):
    """A wide launch drops a layer below the cut-off from the scalar plane, and from the E and B rows as well."""
    s, ctx = polarized_solver(tmp_path / 'geo', waves=np.linspace(450, 650, 15), T=80)
    g = rays_of(s, ctx, (6,))[0]
    g = bundle_queries.subset(g, [np.argmax(g['dloc'][:, 2])])  # upward through every height
    c = s.kernel.setup(s, g['nq'])
    c['ha'][:] = [1, 1, 1e-12, 1e-12, 1]
    c['strato_density'][:] = [1, 1e-12, 1, 1e-12, 1]
    unit = np.zeros(harmonics.source_shape(s), 'f4')
    unit[:, 10] = unit[:, 10 + s.kernel.K] = 1
    plane = sh_layout.combined_coefficients(unit[:, : 10 + 2 * s.kernel.K], c, 16, skip_thin=True)[:, 0, 0]
    seen, nc = [], len(s.geo.chi)

    def add_warm(value, q, densities, ray, field):
        for corner in range(4):
            seen.append((q['cells'][0, corner] // nc, float(densities[corner][0][0]), float(densities[corner][1][0])))

    monkeypatch.setattr(numpy_polarization, 'add_warm', add_warm)
    numpy_reference.transport(g, c, unit)
    heights = {height for height, *_ in seen}
    assert heights == {1, 2, 3, 4}  # one layer, the other, none, both
    for height, tropo, strato in seen:
        assert (tropo, strato) == ((0, 1)[height in (1, 4)], (0, 1)[height in (2, 4)])
        assert tropo + strato == plane[height * nc]


@pytest.mark.parametrize('mode', [spin2.E_COUNT - 1, spin2.MODE_COUNT - 1])
def test_mirrored_views_of_one_mode(tmp_path, mode):
    """E44 and B44 alone: reflected rays have the same I and Q and opposite U, and U is not zero."""
    s, ctx = polarized_solver(tmp_path / 'geo', waves=(550.,))
    field = np.zeros(harmonics.source_shape(s), 'f4')
    field[:, 10 + 2 * s.kernel.K + mode] = 1e-2
    ee, aa = np.array([20., 20., 60., 60.]), np.array([40., -40., 110., -110.])
    raw, = radiance_table.capture_rays(s, -2., ee, aa, np.empty(0, 'f4'))
    c = s.kernel.setup(s, raw['nq'])
    value = numpy_reference.transport(stokes.meridian_pack(raw, ee, aa), c, field)
    i, q, u = np.moveaxis(stokes._to_stokes(0 * value, value, np.ones(1)), -1, 0)[..., 0]
    scale = np.hypot(q, u).max()
    np.testing.assert_allclose(i, 0, atol=1e-6 * scale)
    np.testing.assert_allclose(q[::2], q[1::2], atol=1e-5 * scale)
    np.testing.assert_allclose(u[::2], -u[1::2], atol=1e-5 * scale)
    assert np.all(abs(u) > 1e-2 * scale)


def options(tmp_path, **raw):
    path = tmp_path / 'settings.json'
    path.write_text(json.dumps(dict(dict(nmu=6, nphi=16), **raw)))
    return SimpleNamespace(settings_json=path, reduced=True, polarization_model='preserving')


def state(**changes):
    result = dict(id='x', parameters=dict(aod550=.1, ssa=.9), troposphere_phase=dict(MIE))
    result.update(changes)
    return result


def test_refused_inputs(tmp_path):
    def check(settings, backend, inputs, transport=Transport(), mlx=Mlx(), persistent=False):
        configuration.check_polarization(settings, backend, inputs, transport, mlx, persistent=persistent)

    cfg = configuration.settings_for(options(tmp_path))
    assert cfg['polarization_model'] == 'preserving'
    check(cfg, 'cupy', state())
    # No scattering by the troposphere needs no matrix for it.
    check(cfg, 'numpy', dict(id='x', parameters=dict(aod550=0, ssa=.9)))

    def refused(code, *, settings=cfg, backend='cupy', selected={}, **changes):
        inputs = state(**changes)
        if inputs['troposphere_phase'] is None:
            del inputs['troposphere_phase']
        with pytest.raises(ValueError, match=code):
            check(settings, backend, inputs, **selected)

    refused('E_POL_PHASE', troposphere_phase=None)
    refused('E_POL_ASSET', troposphere_phase=dict(MIE, optics_table='other.json'))
    refused('E_POL_ASSET', parameters=dict(aod550=.1, ssa=.9, stratosphere_tau550=.01),
            stratosphere=dict(status='enabled', optics_table='other.json'))
    refused('E_POL_REFRACTION', settings=dict(cfg, solar_refraction=True))
    shells = density.with_layers(state(), edges_km=[0., 40., 80.], air=[1., .1])
    refused('E_POL_LAYERS', density=shells['density'])
    refused('E_POL_BACKEND', settings=dict(cfg, kernel=dict(flags=['WARM_RAYSPLIT'], block_size=128)))
    for selected in (
        dict(mlx=Mlx(enabled=True)), dict(persistent=True), dict(transport=Transport(ground_sh=16)),
        dict(transport=Transport(flags=('EXP_SECTION_CLOCKS',))), dict(transport=Transport(ksplit=3)),
        dict(transport=Transport(verify=True)),
    ):
        refused('E_POL_BACKEND', selected=selected)
    with pytest.raises(ValueError, match='E_POL_BACKEND'):
        configuration.check_queue_transport(cfg, [], persistent=True, gpu_lock=True)


def make_kernel(**settings):
    chosen = dict(dict(transport=Transport(), device=Device(), mlx=Mlx(), diagnostics=Diagnostics()), **settings)
    return Kernel(L=16, **chosen)


@pytest.mark.parametrize('settings', [
    dict(transport=Transport(ksplit=3)),
    dict(transport=Transport(verify=True)),
    dict(transport=Transport(ground_sh=16)),
    dict(mlx=Mlx(enabled=True)),
    dict(diagnostics=Diagnostics(export_moment=True)),
])
def test_refused_transports(settings):
    kernel = make_kernel(**settings)
    kernel.transport_settings = replace(kernel.transport_settings, flags=('AEROSOL_POL', 'STRATO'))
    with pytest.raises(ValueError, match='E_POL_BACKEND'):
        kernel._configure_wavelengths(SimpleNamespace(), 15)


def test_general_transport_is_selected():
    kernel = make_kernel(transport=Transport(ksplit=0))
    kernel.backend = 'cupy'
    kernel.transport_settings = replace(kernel.transport_settings, flags=('AEROSOL_POL', 'STRATO', 'TROPO_MIE'))
    kernel._configure_wavelengths(SimpleNamespace(), 15)
    assert not kernel.ksplit
    for first, phase in ((True, 0), (True, 2), (False, 0), (False, 1), (False, 2)):
        assert FastTransport.select(16, kernel.config(15), first, phase, ray_limit=first and not phase).role == 'none'
        assert not transport_launch._use_fast_vprod(kernel, first, phase, 15, False)


@pytest.mark.parametrize('raw', [dict(nmu=5), dict(nphi=10), dict(L=32, nphi=18)])
def test_refused_quadrature(tmp_path, raw):
    with pytest.raises(ValueError, match='E_POL_QUADRATURE'):
        configuration.settings_for(options(tmp_path, **raw))


def test_model_is_an_option_not_a_settings_file_entry(tmp_path):
    with pytest.raises(ValueError, match='E_SETTINGS_KEYS'):
        configuration.settings_for(options(tmp_path, polarization_model='preserving'))
    a = options(tmp_path)
    a.polarization_model = 'depolarizing'
    assert 'polarization_model' not in configuration.settings_for(a)


def test_flag_alone_does_not_select_the_model(tmp_path, monkeypatch):
    monkeypatch.setenv('SOSFUSE2_KERNEL_FLAGS', 'AEROSOL_POL')
    with pytest.raises(ValueError, match='E_KERNEL_FLAGS'):
        configuration.kernel_settings()
    settings = SolverSettings(transport=Transport(flags=('AEROSOL_POL',)))
    s, _ = small_solver(tmp_path / 'geo', wavelengths=np.array([550.]), settings=settings)
    with pytest.raises(ValueError, match='E_AEROSOL_POL_FLAG'):
        s.kernel.setup(s, 12)


def test_stored_sources():
    settings = dict(polarization_model='preserving')
    record = dict(state={}, backend='numpy', settings=settings, polarization_model='depolarizing')
    with pytest.MonkeyPatch.context() as m:
        m.setattr(source_records.content_identity, 'state_identity', lambda s: s)
        m.setattr(source_records, 'canonical_state', lambda s: s)
        with pytest.raises(ValueError, match='polarization differs'):
            source_records.check_source_identity(record, {}, 'numpy')
        source_records.check_source_identity(dict(record, polarization_model='preserving'), {}, 'numpy')
    with pytest.raises(ValueError, match='E_POL_SOURCE_REUSE'):
        radiance_table.evaluate_source(None, {}, settings, None, output=None, backend='numpy', reduced=True, group=1,
                                       batch=1, log=print, settings=SolverSettings())


def test_batch_accepts_a_finished_polarized_run(tmp_path):
    """tables_from_sources skips a table that run_state wrote with the option, instead of refusing its identity."""
    from sosfuse2.atmosphere import components
    from sosfuse2.jobs import run_metadata, tables_from_sources

    inputs = next(s for s in configuration.read_states(paths.ASSETS / 'states_v2.json', True) if s['id'] == 'clear_34')
    inputs = dict(inputs, troposphere_phase=dict(MIE))
    a = options(tmp_path)
    a.polarization_model = 'preserving'
    cfg = configuration.settings_for(a, settings=SolverSettings())
    tol = configuration.effective_tol(cfg)
    signature, hashes = run_metadata.signed_record(inputs, cfg, 'numpy', True, 'preserving')
    record = dict(state=components.canonical_state(inputs), backend='numpy', settings=cfg, anderson_tol=tol,
                  polarization_model='preserving', external_optics_sha256=components.external_optics_manifest(hashes))
    source = SimpleNamespace(state=inputs, header=SimpleNamespace(record=record, settings=cfg))
    meta = dict(backend='numpy', mode='reduced-validation', anderson_tol=tol, id=inputs['id'],
                parameters=inputs['parameters'], physics=components.physics(), optics_state=components.optics_state(inputs),
                table_method=dict(runner='run_gpu_state_v3'), polarization_model='preserving', signature=signature, settings=cfg)
    args = SimpleNamespace(backend='numpy', reduced=True)
    tables_from_sources.check_identity(meta, source, args)
    with pytest.raises(ValueError, match='polarization differs'):
        tables_from_sources.check_identity(dict(meta, polarization_model='depolarizing'), source, args)


def test_signature_names_the_tables_only_when_used():
    from sosfuse2.jobs import run_metadata

    names = {paths.rel(path) for path in aerosol_polarization.TABLES.values()}
    inputs = state(stratosphere=dict(status='enabled'), parameters=dict(aod550=.1, ssa=.9, stratosphere_tau550=.01))
    hashes = aerosol_polarization.asset_hashes(inputs)
    assert set(hashes) == names and not names & set(run_metadata.package_hashes())
