"""Homogeneous air shells in the default transport: input, refusals, the NumPy mirror against closed forms and the
opt-in shell observer, the unchanged default product, and CUDA against NumPy when a device is present."""

from sosfuse2.solve.solver_settings import SolverSettings, Preparation
from sosfuse2.backends.transport_settings import Device, Diagnostics, Mlx, Transport
from sosfuse2.backends import sh_layout
from sosfuse2.solve import ray_bundle
import json
import platform
import shutil
import subprocess
import sys
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from sosfuse2.solve import launch_budget
import pytest

from sosfuse2.atmosphere import density
from sosfuse2.backends import numpy_reference as nr
from sosfuse2.backends import vram_budget
from sosfuse2.backends.sh_layout import FastTransport, kernel_source
from sosfuse2.foundation import top
from sosfuse2.jobs import pipeline_payload
from sosfuse2.solve import configuration, engine, source_solver, transport_arguments, transport_launch
from sosfuse2.solve.build import create_configured
from sosfuse2.solve.layered_observer import _sun_transmission, query

R = 6371.0
EDGES = np.array([0, 0.7, 1.9, 4.3, 9.1, 13.7, 22.0, 31.5, 47.0, 63.0, 80.0])
AIR = np.exp(-(EDGES[:-1] + EDGES[1:]) / 16)
PURE = dict(aod550=0., angstrom=1., ssa=1., scale_height_km=1., g=0., ozone_du=0., albedo=0., stratosphere_tau550=0.,
            no2_du=0., o4=False)


def base_state(**parameters):
    return dict(id='shells', runnable=True, parameters=dict(PURE, **parameters), density=dict(density.DEFAULTS))


def shells(edges=EDGES, air=AIR, **parameters):
    return density.with_layers(base_state(**parameters), edges_km=edges, air=air)


def settings(folder, raw=None, reduced=True):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'settings.json'
    path.write_text(json.dumps(dict(dict(wavelengths=1, wavelengths_nm=[450.], spectral_mode='legacy', observer_km=0.),
                                    **(raw or {}))))
    return configuration.settings_for(NS(settings_json=path, reduced=reduced))


def solver(folder, state, backend='numpy', raw=None):
    cfg = configuration.resolve_settings(settings(folder, raw), state)
    return create_configured(folder / 'prepare', cfg, cfg['wavelengths_nm'], backend, state)


def saved_source(path, state, cfg):
    from sosfuse2.atmosphere.components import canonical_state

    record = dict(state=canonical_state(state), settings=cfg, anderson_tol=cfg['anderson_tol'],
                    backend='numpy', polarization_model='depolarizing')
    np.savez(path, wavelength_nm=cfg['wavelengths_nm'], source_record=json.dumps(record))


def test_full_layered_source_restores(tmp_path):
    from sosfuse2.outputs.radiance_table import restored_settings

    state = shells()
    cfg = configuration.resolve_settings(settings(tmp_path, reduced=False), state)
    assert cfg['nr'] > 44
    path = tmp_path / 'source.npz'
    saved_source(path, state, cfg)
    assert restored_settings(path, state, False, 'numpy', settings=SolverSettings()) == cfg


def test_layered_signature_grid_matches_output(tmp_path, monkeypatch):
    from sosfuse2.jobs import run_metadata
    from sosfuse2.precompute import host_cache
    from sosfuse2.solve import engine_core

    state = shells()
    cfg = configuration.resolve_settings(settings(tmp_path, reduced=False), state)
    signed = []
    original = run_metadata.grid_metadata
    monkeypatch.setattr(run_metadata, 'grid_metadata', lambda *a, **kw: signed.append(original(*a, **kw)) or signed[-1])
    run_metadata.signed_record(state, cfg, 'numpy', False, 'depolarizing')

    # The heights the solver is built on, which the output records as grid_metadata(cfg, geo.h), taken from the
    # geometry handed to the solver.
    class Built(Exception):
        pass

    def stop(ctx, geo, *args):
        raise Built(geo.h)

    monkeypatch.setattr(engine_core, 'Solver', stop)
    monkeypatch.setattr(source_solver, 'Kernel', lambda *a, **kw: None)
    monkeypatch.setattr(host_cache, 'sun_geometry', lambda *a, **kw: None)
    choices = SolverSettings(preparation=Preparation(host_cache=False))
    with pytest.raises(Built) as built:
        create_configured(tmp_path / 'prepare', cfg, cfg['wavelengths_nm'], 'numpy', state, settings=choices)
    heights = built.value.args[0]
    assert set(EDGES) <= set(heights.tolist())
    assert signed[0] == configuration.grid_metadata(cfg, heights)


def test_reduced_layered_source_preserves_query_nodes(tmp_path):
    from sosfuse2.outputs.radiance_table import restored_settings

    path = tmp_path / 'source.npz'
    raw = dict(wavelengths_nm=[550.], L=32, observer_km=0.1)
    for state, query_n in ((base_state(), None), (shells(), None), (base_state(), 11), (shells(), 11)):
        cfg = configuration.resolve_settings(settings(tmp_path, dict(raw, **({'query_n': query_n} if query_n else {}))), state)
        saved_source(path, state, cfg)
        restored = restored_settings(path, state, True, 'numpy', settings=SolverSettings())
        assert restored == (None if density.layers(state) is None and query_n is None else cfg)


def test_layered_flag_rejected_in_kernel_config(tmp_path, monkeypatch):
    from sosfuse2.backends import flags_env

    (tmp_path / 'custom.json').write_text(json.dumps(dict(kernel_flags=['LAYERED_AIR'], block_size=256)))
    monkeypatch.setattr(flags_env, 'HERE', tmp_path)
    with pytest.raises(SystemExit, match='E_CONFIG_FLAGS.*LAYERED_AIR'):
        flags_env.load('custom', {})


def test_queue_modes_rejected_before_preparation(tmp_path, monkeypatch):
    from sosfuse2.jobs import pipeline_options, plan_queue

    state_file = tmp_path / 'states.json'
    settings_file = tmp_path / 'queue-settings.json'
    state_file.write_text(json.dumps(dict(states=[shells()])))
    settings_file.write_text(json.dumps(dict(spectral_mode='legacy', wavelengths=1, wavelengths_nm=[550.])))
    pipe_args = ['--states', str(state_file), '--ids', 'shells', '--backend', 'numpy', '--reduced', '--workers', '1']
    with pytest.raises(ValueError, match='E_LAYERS_BACKEND.*--legacy'):
        pipeline_options.validate(pipeline_options.parser().parse_args(pipe_args), {})
    with pytest.raises(ValueError, match='E_LAYERS_BACKEND'):
        pipeline_options.validate(pipeline_options.parser().parse_args(pipe_args + ['--persistent']), {})
    assert pipeline_options.validate(pipeline_options.parser().parse_args(pipe_args + ['--legacy']), {}).legacy
    plan_args = ['--states', str(state_file), '--settings-json', str(settings_file), '--geometry-cache', str(tmp_path),
                 '--out', str(tmp_path / 'plan.json')]
    monkeypatch.setattr(plan_queue, 'collect', lambda *a: pytest.fail('preparation started'))
    with pytest.raises(ValueError, match='E_LAYERS_BACKEND'):
        plan_queue.plan_queue(plan_queue.parser().parse_args(plan_args))
    state_file.write_text(json.dumps(dict(states=[base_state()])))
    settings_file.write_text(json.dumps(dict(spectral_mode='legacy', solar_refraction=True)))
    with pytest.raises(ValueError, match='E_REFRACTION_BACKEND.*--persistent'):
        pipeline_options.validate(pipeline_options.parser().parse_args(pipe_args + ['--persistent', '--settings-json', str(settings_file)]), {})
    assert not pipeline_options.validate(pipeline_options.parser().parse_args(pipe_args + ['--settings-json', str(settings_file)]), {}).persistent
    with pytest.raises(ValueError, match='E_REFRACTION_BACKEND'):
        plan_queue.plan_queue(plan_queue.parser().parse_args(plan_args))


def test_layered_profile_mean_rejected_offline(tmp_path, monkeypatch):
    monkeypatch.setenv('SOSFUSE2_OFFLINE', '1')
    cfg = settings(tmp_path, dict(wavelengths_nm=[550.], spectral_mode='band', bin_edges_nm=[500., 600.],
                                  ozone_temperature='profile_mean'), reduced=False)
    monkeypatch.setattr(density, 'asset_path', lambda: pytest.fail('usstd76 asset requested'))
    with pytest.raises(ValueError, match='E_LAYERS_OZONE_PROFILE'):
        configuration.resolve_settings(cfg, shells())


@pytest.fixture(scope='module')
def layered(tmp_path_factory):
    return solver(tmp_path_factory.mktemp('shells'), shells())[0]


def frame(height, sza):
    chi = np.deg2rad(sza)
    up, ex = np.array([np.sin(chi), 0, np.cos(chi)]), np.array([-np.cos(chi), 0, np.sin(chi)])
    return (R + height) * up, up, ex


def limb(height, sza, tangent, azimuth=0.):
    """Origin and downward direction whose straight line is tangent at the given height."""
    p, up, ex = frame(height, sza)
    sine = (R + tangent) / (R + height)
    side = np.cos(np.deg2rad(azimuth)) * ex + np.sin(np.deg2rad(azimuth)) * np.cross(up, ex)
    return p, -np.sqrt(1 - sine * sine) * up + sine * side


def view(height, sza, zenith, azimuth=0.):
    p, up, ex = frame(height, sza)
    z, a = np.deg2rad(zenith), np.deg2rad(azimuth)
    return p, np.cos(z) * up + np.sin(z) * (np.cos(a) * ex + np.sin(a) * np.cross(up, ex))


def stress_rays():
    """Rays that stress the shell walk: tangent 1e-6 km on either side of a boundary and exactly on it, starts on a
    boundary in both directions, a ground hit, a round trip from the top, a horizontal start and steep views."""
    rays = [limb(9.1, 60, 4.3 + shift) for shift in (-1e-6, 0., 1e-6)] + [limb(80, 95, 31.5 + s) for s in (-1e-6, 1e-6)]
    rays += [view(13.7, 80, z, 30.) for z in (20., 160.)] + [limb(80, 100, -3.), limb(80, 70, 0.35, 90.)]
    rays += [view(0, 93, z, a) for z, a in ((0., 0.), (60., 0.), (90., 180.), (89., 45.))]
    return np.array([p for p, _ in rays]), np.array([d for _, d in rays])


def ball_lengths(p, d, end, edges=EDGES):
    """FP64 length of [0, end] inside the ball of each boundary, from the roots alone."""
    b, pp = np.sum(p * d, -1)[:, None], np.sum(p * p, -1)[:, None]
    disc = b * b - pp + (R + edges[None, :]) ** 2
    half = np.sqrt(np.maximum(disc, 0))
    return np.where(disc > 0, np.clip(-b + half, 0, end[:, None]) - np.clip(-b - half, 0, end[:, None]), 0)


def test_shell_pieces_and_optical_depth(layered):
    s = layered
    p, d = stress_rays()
    g = s.geo.pack(p, d, 8)
    cut = nr.split_layers(g, EDGES)
    length = np.diff(cut['edges'], axis=1)
    per_shell = np.stack([np.where(cut['layer'] == i, length, 0).sum(axis=1) for i in range(len(AIR))], axis=1)
    exact = np.diff(ball_lengths(p, d, g['edges'][:, -1]), axis=1)
    np.testing.assert_allclose(per_shell, exact, rtol=0, atol=1e-9)
    assert cut['edges'].shape[1] > g['edges'].shape[1] and np.all(length >= 0)
    # A piece is outgoing exactly when its far end is higher; the pieces of one ray never mix shells.
    radius = lambda t: np.linalg.norm(p[:, None, :] + t[..., None] * d[:, None, :], axis=-1)  # noqa: E731
    real = length > 1e-8
    assert np.array_equal(cut['lower'][real], (radius(cut['edges'][:, :-1]) <= radius(cut['edges'][:, 1:]))[real])
    middle = radius((cut['edges'][:, :-1] + cut['edges'][:, 1:]) / 2) - R
    assert np.all((middle >= EDGES[cut['layer']] - 1e-9)[real]) and np.all((middle <= EDGES[cut['layer'] + 1] + 1e-9)[real])
    # Optical depth of the FP32 mirror: Simpson over pieces of constant extinction is the sum of extinction x length.
    c = s.kernel.setup(s, 8)
    with nr.flush_to_zero():
        prefix = nr.SimpsonPrefix(cut, c)
        for segment in range(cut['edges'].shape[1] - 1):
            prefix.begin(segment)
            for step in range(8):
                q = nr.sample(cut, segment, step, c)
                if q['valid'].any():
                    prefix.node(q)
            prefix.finish()
    np.testing.assert_allclose((prefix.tau - prefix.tc)[:, 0], exact @ AIR * s.ext[0, 0], rtol=3e-6)
    # First order adds the night-side grazing points of the solar ray; they refine the same shells.
    solar = nr.split_layers(g, EDGES, solar=True)
    lengths = np.diff(solar['edges'], axis=1)
    again = np.stack([np.where(solar['layer'] == i, lengths, 0).sum(axis=1) for i in range(len(AIR))], axis=1)
    np.testing.assert_allclose(again, exact, rtol=0, atol=1e-9)
    assert (lengths > 1e-8).sum() > real.sum()


def test_solar_column_closed_form(layered):
    c = layered.kernel.setup(layered, 8)
    height = np.r_[EDGES, (EDGES[:-1] + EDGES[1:]) / 2, 0.01, 79.99]
    zenith = np.deg2rad([0., 40., 80., 89., 90., 91., 93., 96., 98.])
    h, angle = (x.ravel() for x in np.meshgrid(height, zenith))
    # The column belongs to the FP32 height it is given and to the FP64 boundaries: the FP32 number nearest 13.7 km
    # lies 1.9e-7 km below that boundary, where a horizontal solar ray has 0.05 km in the shell underneath.
    h = h.astype('f4').astype(float)
    q = (R + h)[:, None] * np.stack([np.sin(angle), np.zeros_like(angle), np.cos(angle)], axis=1)
    lit = (q[:, 2] >= 0) | (np.abs(q[:, 0]) >= R + 1e-3)
    reference = -np.log(_sun_transmission(q[lit], R + EDGES, AIR)) # optical depth per unit extinction coefficient
    got = nr.layer_sun_column(h[lit].astype('f4'), q[lit, 2].astype('f4'), c)
    np.testing.assert_allclose(got, reference, rtol=2e-5, atol=2e-3)
    assert lit.sum() > 150 and reference.max() > 400


DIRECTIONS = np.array([(0, 0), (30, 0), (60, 0), (78, 0), (86, 0), (89, 0), (60, 90), (78, 90), (86, 180), (89, 180),
                       (60, 180), (86, 45)], dtype=float)


def test_first_order_matches_shell_observer(layered):
    s = layered
    tau = AIR * np.diff(EDGES) * s.ext[0, 0]
    vza, vaa = DIRECTIONS.T
    for sza in (93, 96):
        got = s.query(90 - sza, 90 - vza, vaa, np.empty(0, 'f4'), first=True, n=24)[:, 0, 0] / s.solar[0]
        want = query(EDGES, tau, [0., 80.], [0., 180.], np.zeros((2, 2, 4)), sza, vza, vaa, path_order=64)[0]
        lit = want > 0
        assert 9 <= lit.sum() < len(lit)
        np.testing.assert_allclose(got[lit], want[lit], rtol=2e-4)
        assert np.all(got[~lit] == 0)  # directions in full shadow receive no direct light at all
    assert s.kernel.flags == ('LAYERED_AIR',) and s.geo.monitor_n == 6


def emitted(s, field, n=8):
    p, d = stress_rays()
    g = s.geo.pack(p, d, n)
    return g, nr.transport(g, s.kernel.setup(s, n), field, first=False)


def test_emission_uses_the_shell_of_the_point(layered, tmp_path):
    # A constant isotropic tensor emits air(point) x constant, so the radiance is 2 a (1 - exp(-tau)) / extinction on
    # every ray, also where the four source nodes around a point lie in other shells (heights 0, 0.1, 8, 80 km).
    s = layered
    rows = sh_layout.source_size(s)
    field = np.zeros((s.geo.ns, rows, 1), 'f4')
    field[:, :3] = 0.25
    g, value = emitted(s, field)
    tau = np.diff(ball_lengths(*stress_rays(), g['edges'][:, -1]), axis=1) @ AIR * s.ext[0, 0]
    np.testing.assert_allclose(value[:, 0, :3].sum(axis=1), 0.5 * -np.expm1(-tau) / s.ext[0, 0], rtol=1e-5)
    # One shell equals a constant table. Neighbouring nodes then differ in size and polarization, and some have no
    # trace at all, so both the log blend and its linear fallback run: the density must enter once, outside the blend.
    one = solver(tmp_path / 'one', shells([0., 80.], [0.5]))[0]
    z = density.grid(161)
    table = solver(tmp_path / 'table', density.with_profile(
        base_state(), z_km=z, table=np.column_stack([np.full(161, 0.5), np.zeros(161)]), mask=3))[0]
    rng = np.random.default_rng(7)
    field = np.zeros((one.geo.ns, rows, 1), 'f4')
    field[:, :3, 0] = rng.uniform(0.01, 1, (one.geo.ns, 3)) * 10 ** rng.uniform(-3, 0, (one.geo.ns, 1))
    field[:, 3, 0] = 0.3 * rng.uniform(-1, 1, one.geo.ns) * field[:, 0, 0]
    field[::5] = 0
    values = [emitted(x, field)[1] for x in (one, table)]
    assert np.abs(values[1]).max() > 0 and one.kernel.flags == ('LAYERED_AIR',) and table.kernel.flags == ()
    np.testing.assert_allclose(values[0], values[1], rtol=1e-6, atol=1e-12 * np.abs(values[1]).max())


REFUSALS = [
    ('E_LAYERS_AXIS', lambda f: shells([0.5, 1., 80.], [1., 1.])),
    ('E_LAYERS_AXIS', lambda f: shells([0., 2., 2., 80.], [1., 1., 1.])),
    ('E_LAYERS_AXIS', lambda f: shells([0., 1., 1. + 1e-9, 80.], [1., 1., 1.])),
    ('E_LAYERS_AXIS', lambda f: shells(np.linspace(0, 80, 130), np.ones(129))),
    ('E_LAYERS_AXIS', lambda f: shells([0., 1e-7, 80.], [1., 1.])),  # thinner than the pieces the device skips
    ('E_LAYERS_AIR', lambda f: shells([0., 40., 80.], [1.])),
    ('E_LAYERS_AIR', lambda f: shells([0., 40., 80.], [1., -1.])),
    ('E_LAYERS_AIR', lambda f: shells([0., 40., 80.], [0., 1.])),
    ('E_PROFILE_SCALE', lambda f: density.with_layers(base_state(), edges_km=[0., 80.], air=[1.], scale=0.)),
    ('E_PROFILE_PAYLOAD', lambda f: density.build(dict(base_state(), density=dict(density.DEFAULTS, external_profile=dict(
        version=1, kind='layers', edges_km=[0., 80.], air=[1.], scale=1.))))),
    ('E_LAYERS_TOP', lambda f: configuration.resolve_settings(settings(f), shells([0., 40., 70.], [1., 1.]))),
    ('E_LAYERS_TOP', lambda f: configuration.resolve_settings(
        settings(f, dict(top_km=120, upper_air='vacuum'), reduced=False), shells([0., 60., 120.], [1., 1.]))),
    ('E_LAYERS_TOP', lambda f: density.build(shells(), top.Domain())),
    ('E_SETTINGS_TOP', lambda f: configuration.resolve_settings(  # a tabulated external profile keeps its 80 km rule
        settings(f, dict(top_km=120), reduced=False),
        density.with_profile(base_state(), z_km=density.grid(161), table=np.ones((161, 2)), mask=3))),
    ('E_REFRACTION_DENSITY', lambda f: configuration.resolve_settings(
        settings(f, dict(solar_refraction=True), reduced=False), shells())),
    ('E_LAYERS_COMPONENTS', lambda f: configuration.resolve_settings(settings(f), shells(aod550=0.1))),
    ('E_LAYERS_COMPONENTS', lambda f: configuration.resolve_settings(settings(f), shells(albedo=0.2))),
    ('E_LAYERS_COMPONENTS', lambda f: configuration.resolve_settings(settings(f), shells(o4=True))),
    ('E_LAYERS_COMPONENTS', lambda f: configuration.resolve_settings(settings(f), shells(no2_du=0.2, ozone_du=300.))),
    ('E_LAYERS_COMPONENTS', lambda f: configuration.resolve_settings(
        settings(f), dict(shells(stratosphere_tau550=0.01), stratosphere=dict(status='enabled')))),
    ('E_LAYERS_BACKEND', lambda f: configuration.layer_scope(dict(wavelengths=15), shells())),
    ('E_LAYERS_BACKEND', lambda f: solver(f, shells(), backend='mlx')),
    # The native CPU kernel and the promotion of a CPU-prepared solver to CUDA do not carry the shells.
    ('E_LAYERS_BACKEND', lambda f: engine.create(shells(), f, 'reduced', 1, settings=SolverSettings(), domain=density.layer_domain(shells()))),
    ('E_LAYERS_BACKEND', lambda f: engine.create(shells(), f, 'reduced', 1, settings=SolverSettings(), kernel_factory=engine.Kernel,
                                                 domain=density.layer_domain(shells()))),
    # The same class from a private copy of the engine module is another class object: named as the factory, and
    # returned by a factory (made here without compiling the native library).
    ('E_LAYERS_BACKEND', lambda f: engine.create(shells(), f, 'reduced', 1, settings=SolverSettings(), kernel_factory=source_solver.load_engine().Kernel,
                                                 domain=density.layer_domain(shells()))),
    ('E_LAYERS_BACKEND', lambda f: engine.create(
        shells(), f, 'reduced', 1, settings=SolverSettings(), kernel_factory=lambda *a: object.__new__(source_solver.load_engine().Kernel),
        domain=density.layer_domain(shells()))),
    ('E_LAYERS_BACKEND', lambda f: pipeline_payload.promote_solver(solver(f, shells())[0], None, 'cupy', 128, 1)),
    ('E_LAYERS_BACKEND', lambda f: solver(f, shells()), dict(SOSFUSE2_KSPLIT='3')),
    ('E_LAYERS_BACKEND', lambda f: configuration.check_layer_backend(
        settings(f), 'numpy', shells(), Transport(), Mlx(), persistent=True)),
    ('E_KERNEL_FLAGS', lambda f: settings(f), dict(SOSFUSE2_KERNEL_FLAGS='LAYERED_AIR')),
    ('E_LAYERS_FLAG', lambda f: source_solver.Kernel(
        transport=Transport(flags=('LAYERED_AIR',)),
        device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
    ).setup(
        solver(f, dict(base_state(), density=dict(density.LEGACY)))[0], 4)),
]


@pytest.mark.parametrize('case', REFUSALS, ids=[f'{i}-{case[0]}' for i, case in enumerate(REFUSALS)])
def test_refusals(case, tmp_path, monkeypatch):
    code, call, environment = (*case, {})[:3]
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    with pytest.raises((ValueError, RuntimeError), match=code):
        call(tmp_path)


def test_layer_component_message_covers_default_absorbers():
    state = base_state()
    del state['parameters']['no2_du'], state['parameters']['o4']
    with pytest.raises(ValueError, match='E_LAYERS_COMPONENTS') as error:
        configuration.layer_scope({'wavelengths': 1}, state)
    assert 'no2_du to 0, o4 to false' in str(error.value)
    state['parameters'].update(no2_du=0, o4=False)
    configuration.layer_scope({'wavelengths': 1}, state)


def test_default_product_and_identities_are_unchanged(tmp_path):
    # Values recorded before homogeneous shells were added.
    assert json.dumps(top.Domain().identity(), sort_keys=True) == (
        '{"air_end_km": 80.0, "lower_end_km": 80.0, "step_km": 0.5, "top_km": 80.0, "upper_air": null, '
        '"upper_asset_sha256": null, "upper_heights_km": []}')
    assert 'layer_edges_km' not in top.Domain(200., 0.5, (90., 100., 200.), 'us76_neff').identity()
    from sosfuse2.foundation.numpy_primitives import _standard_domain

    assert _standard_domain(top.Domain()) and top.Domain().air_end == 80 and top.Domain().defines()[-2:] == (
        '-DAIR_END_KM=80.0f', '-DLOWER_END_KM=80.0f')
    legacy = density.build(dict(density=dict(density.LEGACY)))
    if sys.platform == 'darwin' and platform.machine() == 'arm64':
        # The table bytes come from the platform math library; the digest was recorded on macOS arm64.
        assert density.profile_identity(legacy)['sha256'] == (
            '566d392243af8dbbe1a8996390832a725569472ab58715443384ab174b281793')
    assert 'query_n' not in settings(tmp_path, reduced=False) and 'LAYERED_AIR' in configuration.AUTO_FLAGS
    k = source_solver.Kernel(transport=Transport(), device=Device(), mlx=Mlx(), diagnostics=Diagnostics())
    assert FastTransport.select(k.L, k.config(1), True, 0, False, True).role == 'first'
    assert not any('LAYER' in str(part) for part in k.kernel_key((), 1, 1, True, 0, False, ray_limit=True))
    # Shells enter the profile identity and the device tail, also when the sampled table is the same.
    a, b, c = (density.build(shells(e, v)) for e, v in (([0., 0.7, 80.], [1., 0.5]), ([0., 0.8, 80.], [1., 0.5]),
                                                       ([0., 0.7, 40., 80.], [1., 0.5, 0.5])))
    assert np.array_equal(a['table'], b['table']) and np.array_equal(a['table'], c['table'])
    assert len({density.profile_identity(x)['sha256'] for x in (a, b, c)}) == 3
    assert len({density.layer_buffer(x).tobytes() for x in (a, b, c)}) == 3
    # The tail holds the count, the boundaries, the air and what FP32 drops of each boundary (zero for 0 and 80).
    np.testing.assert_array_equal(density.layer_buffer(a), np.float32([2, 0, 0.7, 80, 1, 0.5, 0, 0.7 - float(np.float32(0.7)), 0]))
    assert a['domain'].identity()['layer_edges_km'] == [0., 0.7, 80.] and a['domain'].air_end == 80
    # A layered full grid takes every boundary as a source height; the iteration monitors keep their node count.
    full = shells(np.r_[np.arange(26), np.arange(27.5, 50.1, 2.5), np.arange(55, 121, 5)], np.ones(49))
    cfg = configuration.resolve_settings(settings(tmp_path, dict(top_km=120, query_n=32), reduced=False), full)
    assert (cfg['nr'], cfg['query_n']) == (84, 32) and configuration.resolve_settings(cfg, full) is cfg


def test_default_profile_identity_fields_are_unchanged():
    """The default (usstd76) PROFILE identity on every platform, except the table digest and the scale, which
    depend on the math library. The same fields in 1.12.1, before homogeneous shells were added. Separate from the
    test above because the default profile needs the IPRT inputs."""
    import hashlib

    optics = density.build(dict(density=dict(density.DEFAULTS)))
    usstd = density.profile_identity(optics)
    assert sorted(usstd) == ['interpolation', 'mask', 'n', 'normalization', 'origin', 'scale', 'sha256',
                             'source_sha256', 'step_km', 'table', 'top_km', 'version']
    assert {k: usstd[k] for k in ('version', 'n', 'step_km', 'top_km', 'interpolation', 'mask', 'origin')} == dict(
        version=1, n=161, step_km=0.5, top_km=80.0, interpolation='linear', mask=3, origin='asset')
    assert usstd['source_sha256'] == '05dfeb6e158e97fcccd2af30e3fd55ad1ea11fa0c8a58be51bd214de506c5795'
    assert usstd['normalization'] == ('asset: air*LEGACY_COLUMN/trapezoid, ozone*15/trapezoid on the 0.5 km asset '
                                      'nodes')
    # Both digests recomputed from the table bytes and the other fields (their values depend on the math library).
    table = np.ascontiguousarray(optics['table'], 'f8')
    assert usstd['table'] == dict(shape=[161, 3], dtype=np.dtype('f8').str,
                                  sha256=hashlib.sha256(table.tobytes()).hexdigest())
    fields = {k: v for k, v in usstd.items() if k != 'sha256'}
    assert usstd['sha256'] == hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    assert float.fromhex(usstd['scale']) == pytest.approx(float.fromhex('0x1.d493b8a7d81a3p-1'), rel=1e-12)


def layered_roles():
    k = source_solver.Kernel(
        L=16, transport=Transport(flags=('LAYERED_AIR',)),
        device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
    )
    cfg = k.config(1)
    cases = ((True, 0, False, True), (True, 2, False, False), (False, 0, False, False), (False, 1, False, False),
             (False, 2, False, False))
    for first, phase, boundary, ray_limit in cases:
        layout = FastTransport.select(k.L, cfg, first, phase, boundary, ray_limit)
        options = k.transport_options(layout, cfg.defines, (), first, phase, boundary)
        yield k, layout, first, phase, options + (('-DLAUNCH_RAY_LIMIT',) if ray_limit else ())


def test_layered_kernel_roles_and_symbol_free_source(monkeypatch):
    from sosfuse2.checks import testkit
    from sosfuse2.tests.cuda_host import STUB

    compiler = testkit.require_tool('clang++')
    source = STUB + kernel_source(16)
    def syntax(options, *more):
        defines = [o for o in options if o.startswith('-D')]
        return subprocess.run([compiler, options[0], '-fsyntax-only', '-x', 'c++', *defines, *more, '-'],
                              input=source, text=True, capture_output=True)

    for k, layout, first, phase, options in layered_roles():
        # First order runs in the general kernel and the query in sos_fused -DFAST_WARM. The warm passes take the
        # fast direct kernels without point records, with sos_fused -DFAST_WARM behind them when resources run out.
        assert layout.role == ('none' if first else 'warm')
        fast = transport_launch._use_fast_vprod(NS(config=k.config, backend='cupy', L=k.L), first, phase, 1, False)
        assert fast == (not first and phase != 2)
        result = syntax(options)
        assert result.returncode == 0, result.stderr
        if fast:
            direct = k.transport_options(replace(layout, role='direct'), k.config(1).defines, (), first, phase, False)
            result = syntax(direct)
            assert result.returncode == 0, result.stderr
    # The fast warm pass of a state with shells: direct only, ray rows as its whole scratch, no aerosol accepted.
    k = source_solver.Kernel(
        L=16, transport=Transport(flags=('LAYERED_AIR',)),
        device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
    )
    k.backend, k.layer_edges_km = 'cupy', EDGES
    monkeypatch.setattr(vram_budget, 'available_memory', lambda xp: 1 << 30)
    k.budget.device_profile = lambda: ('test', dict(launch_target_seconds=2.5, launch_budget_seconds=30), '')
    co, pc = np.arange(5, dtype='i8') * 400, np.arange(5, dtype='i8') * 200000
    rays = NS(_fast_vprod_meta=(co, pc), nq=6, _layer_work_key=EDGES.tobytes())
    launch = NS(c=dict(h=np.arange(2), chi=np.arange(2), asca=np.zeros(1, 'f4')), W=1, nr=int(co[-1]), mode='fixed',
                table_query=False, step=4, flux_only=False, xp=np, src=np.ones((4, 4, 1), 'f4'))
    plan = transport_launch._prepare_fast_transport(k, launch, rays, 0, True)
    assert plan is not None
    assert not plan.angular and not plan.zero_volume and plan.layout.role == 'direct'
    assert plan.work[-1] == 4 * pc[-1] + k.K * co[-1]
    assert vram_budget.transport_scratch(int(pc[-1]), 400, 4, k.K, 1, True, False, records=False) == 400 * (4 + k.K) * 4
    launch.c['asca'][:] = 0.1
    with pytest.raises(ValueError, match='E_LAYERS_COMPONENTS'):
        transport_launch._prepare_fast_transport(k, launch, rays, 0, True)
    # Without the symbol no line of the shell code remains, so every other build keeps its tokens.
    if shutil.which('unifdef') is None:
        pytest.skip('unifdef is not installed')
    plain = subprocess.run(['unifdef', '-ULAYERED_AIR'], input=kernel_source(), text=True, capture_output=True).stdout
    assert plain and not any(word in plain for word in ('LAYERED_AIR', 'AirLayers', 'LayerWalk', 'layer_air',
                                                        'layer_sun_column', 'air_layers'))
    assert plain.count('\n') < kernel_source().count('\n')


WALK_DRIVER = r"""
#include <cmath>
#include <cstdio>
#include <vector>
#define __device__
#define __forceinline__ inline
static inline float __shfl_sync(unsigned, float value, int) { return value; }
%s
int main() {
    int size, rays;
    if (scanf("%%d", &size) != 1) return 2;
    std::vector<float> tail(size);  // density.layer_buffer, as the device reads it
    for (float &x : tail) scanf("%%f", &x);
    const AirLayers layers = air_layers(tail.data());
    scanf("%%d", &rays);
    for (int ray = 0; ray < rays; ++ray) {
        float p[5], d[3], pd, gap, code, first, h, z;
        int solar, edges;
        for (float &x : p) scanf("%%f", &x);
        for (float &x : d) scanf("%%f", &x);
        scanf("%%f %%f %%f %%f %%d %%f %%f %%d", &pd, &gap, &code, &first, &solar, &h, &z, &edges);
        std::vector<float> t(edges), signed_length(edges);
        for (int i = 0; i < edges; ++i) scanf("%%f %%f", &t[i], &signed_length[i]);
        // The loop of integrate_segments around the walk.
        LayerWalk walk(layers, p, d, pd, gap, code, first, solar != 0, 0);
        double column = 0, total = 0;
        int pieces = 0;
        printf("%%.9g", layer_sun_column(h, z, layers));
        for (int seg = 0; seg + 1 < edges; ++seg) {
            if (std::fabs(signed_length[seg]) <= 1e-8f) continue;
            bool last = true, low = false;
            for (int later = seg + 1; later + 1 < edges; ++later)
                last = last && std::fabs(signed_length[later]) <= 1e-8f;
            float from, length;
            int shell;
            while (walk.next(t[seg + 1], last, from, length, shell, low)) {
                column += (double)layers.air[shell] * length;
                total += length;
                ++pieces;
                printf(" %%.9g %%.9g %%d %%d", from, length, shell, (int)low);
            }
        }
        printf(" | %%.9g %%.9g %%d\n", column, total, pieces);
    }
    return 0;
}
"""


def kernel_shell_code(text):
    """The shell structures of a kernel source: from AirLayers to the end of LayerWalk."""
    start = text.index('struct AirLayers {')
    return text[start:text.index('\n#endif', text.index('struct LayerWalk', start))]


@pytest.fixture(scope='module')
def walk_binary(tmp_path_factory):
    from sosfuse2.checks import testkit

    compiler = testkit.require_tool('clang++')
    folder = tmp_path_factory.mktemp('walk')
    (folder / 'walk.cpp').write_text(WALK_DRIVER % kernel_shell_code(kernel_source()))
    subprocess.run([compiler, '-std=c++17', '-O1', '-ffp-contract=off', '-o', str(folder / 'walk'), str(folder / 'walk.cpp')],
                   check=True, capture_output=True, text=True)
    return folder / 'walk'


def device_walk(binary, s, edges, air, p, d, solar=False, point=(1., 1.)):
    """Run the kernel's shell walk as host FP32 code on rays packed as for the device (ray_geometry.device_geometry and
    layer_paths). Returns per ray (pieces [from, length, shell, outward], air column, total length) and the solar
    column of `point` = (height, coordinate along the solar axis)."""

    tail = density.layer_buffer(dict(layers=dict(edges=np.asarray(edges, float), air=np.asarray(air, float))))
    lines = [str(len(tail)), ' '.join(f'{x:.9g}' for x in tail), str(len(d))]
    for one in range(len(d)):
        g = s.geo.pack(p[one:one + 1], d[one:one + 1], 4)
        packed = ray_bundle.device_geometry(ray_bundle.Bundle([g], np).arrays)
        aux = ray_bundle.layer_paths(p[one:one + 1], d[one:one + 1], edges)[0]
        stored = packed['edges']
        lines.append(' '.join(f'{x:.9g}' for x in (*packed['starts'][0], *packed['dirs'][0], packed['ray_geometry'][0, 0],
                                                    *aux)) + f' {int(solar)} {point[0]:.9g} {point[1]:.9g} {len(stored)}')
        lines.append(' '.join(f'{t:.9g} {length:.9g}' for t, length in stored))
    out = subprocess.run([str(binary)], input='\n'.join(lines) + '\n', capture_output=True, text=True, check=True).stdout
    rows = []
    for line in out.splitlines():
        head, tail = line.split('|')
        values = np.array(head.split(), float)
        column, total, pieces = (float(x) for x in tail.split())
        rows.append(dict(sun=values[0], pieces=values[1:].reshape(-1, 4), column=column, total=total))
        assert len(rows[-1]['pieces']) == pieces
    return rows


def thin_shell_rays():
    """(boundaries, air, starts, directions, nanometre flags) that stress the shell walk: steep, grazing and horizontal
    rays, starts on a boundary both ways, ground hits, tangents 1e-6 and 1e-12 km beside a boundary, and thin dense
    shells that hold a stored edge of the packing (the 10, 25 and 40 km shells, the tangent point, the shadow
    crossing). The flag marks tangents within a nanometre of a boundary."""
    edges = np.array([0., 0.7, 1.9, 4.3, 9.1, 10 - 2.0**-12, 10 + 2.0**-12, 13.7, 22., 25., 25 + 2.0**-11, 31.5,
                      40 - 2.0**-13, 40., 47., 63., 80.])
    air = np.where(np.diff(edges) < 1e-2, 300., np.exp(-(edges[:-1] + edges[1:]) / 16))
    grazing = [(limb(h, sza, e + shift, az), abs(shift) < 1e-9) for h, sza, az in ((80, 95, 0.), (47, 100, 40.), (22, 60, 170.))
               for e in (0.7, 9.1, 10 + 2.0**-12, 13.7) for shift in (-1e-6, -1e-12, 0., 1e-12, 1e-6) if e + shift < h]
    rays = [ray for ray, _ in grazing]
    rays += [view(h, sza, z, az) for h in (0., 0.7, 10 - 2.0**-12, 13.7, 25., 40., 80.) for sza, az in ((30, 0.), (97, 120.))
             for z in (0., 0.01, 45., 89.9, 90., 90.1, 135., 179.99, 180.) if not (h == 0 and z > 90) and not (h == 80 and z <= 90)]
    rays += [limb(80, 100, -3.), limb(63, 96, 10., 77.), limb(80, 93, 25 + 2.0**-12, 5.), limb(80, 99, 40 - 2.0**-14, 33.)]
    flags = np.r_[[flag for _, flag in grazing], np.zeros(len(rays) - len(grazing), bool)]
    return edges, air, np.array([x for x, _ in rays]), np.array([x for _, x in rays]), flags


def chords(p, d, s, edges):
    """FP64 length of each ray inside each shell, from the roots alone."""
    end = np.array([s.geo.pack(p[i:i + 1], d[i:i + 1], 4)['edges'][0, -1] for i in range(len(d))])
    return np.diff(ball_lengths(p, d, end, np.asarray(edges, float)), axis=1)


def test_device_walk_keeps_grazing_tangents_and_thin_shells(layered, walk_binary):
    s = layered
    # A tangent 1e-6 km below a boundary: FP32 rounds the discriminant of that boundary to zero, so the chord below
    # it (0.226 km of the only shell with air) exists only through the host's tangent gap.
    edges, air = np.array([0., 11., 80.]), np.array([1., 0.])
    p, d = (np.array([x]) for x in limb(80, 60, 11 - 1e-6))
    row = device_walk(walk_binary, s, edges, air, p, d)[0]
    want = float(chords(p, d, s, edges)[0] @ air)
    assert want == pytest.approx(0.22595581, rel=1e-6) and row['column'] == pytest.approx(want, rel=1e-5)
    # A shell 2**-13 km thick with a million times the air of its neighbours on a vertical ray: no tolerance
    # relative to the length of the ray may merge it into the next shell.
    edges, air = np.array([0., 60., 60 + 2.0**-13, 80.]), np.array([0.001, 1000., 0.001])
    p, d = (np.array([x]) for x in view(0, 30, 0.))
    row = device_walk(walk_binary, s, edges, air, p, d)[0]
    assert float(chords(p, d, s, edges)[0] @ air) == pytest.approx(0.20207019, rel=1e-7)
    assert row['column'] == pytest.approx(0.20207019, rel=1e-6) and row['total'] == pytest.approx(80, rel=1e-6)
    # A ray that only touches the ground ends there, as the host ends it: the walk does not pass the tangent point
    # and cross the far half of the atmosphere (1268.8 km instead of 256 km).
    edges, air = np.array([0., 80.]), np.array([1.])
    p, d = np.array([[R, 0., -256.]]), np.array([[0., 0., 1.]])
    assert s.geo.pack(p, d, 4)['edges'][0, -1] == 256 and chords(p, d, s, edges)[0, 0] == pytest.approx(256, rel=1e-12)
    row = device_walk(walk_binary, s, edges, air, p, d)[0]
    assert row['total'] == pytest.approx(256, rel=1e-6) and row['column'] == pytest.approx(256, rel=1e-6)
    # A start inside a shell thinner than the spacing of FP32 heights (2**-18 km at 60 km): the first length comes
    # from the host, so half of the shell is not counted as the whole shell.
    edges, air = np.array([0., 60., 60 + 2.0**-18, 80.]), np.array([1., 1024., 0.])
    for zenith, want in ((0., 2.0**-19 * 1024), (180., 2.0**-19 * 1024 + 60)):
        p, d = (np.array([x]) for x in view(60 + 2.0**-19, 30, zenith))
        row = device_walk(walk_binary, s, edges, air, p, d)[0]
        assert float(chords(p, d, s, edges)[0] @ air) == pytest.approx(want, rel=1e-9)
        assert row['column'] == pytest.approx(want, rel=1e-6), zenith
    # The same thin shell between boundaries that are not FP32 numbers (they round to 60 and 60 + 2**-18 km, three
    # times its thickness): its length is the FP64 thickness whether the ray starts below it, on it or grazes
    # beside it, where the half chords of both boundaries depend on their distance from the tangent.
    edges, air = np.array([0., 60.0000013, 60.0000025, 80.]), np.array([1e-6, 1024., 0.])
    for start, want in ((0., 0.0012888), (60.0000013, 0.0012288)):
        p, d = (np.array([x]) for x in view(start, 30, 0.))
        row = device_walk(walk_binary, s, edges, air, p, d)[0]
        assert float(chords(p, d, s, edges)[0] @ air) == pytest.approx(want, rel=1e-7)
        assert row['column'] == pytest.approx(want, rel=1e-6), start
        assert row['pieces'][row['pieces'][:, 2] == 1, 1].sum() == pytest.approx(1.2e-6, rel=1e-6), start
    p, d = (np.array([x]) for x in limb(80, 60, 60.0000005))
    row, want = device_walk(walk_binary, s, edges, air, p, d)[0], chords(p, d, s, edges)[0]
    got = np.array([row['pieces'][row['pieces'][:, 2] == k, 1].sum() for k in range(3)])
    assert want[1] == pytest.approx(0.1179, rel=1e-3)  # 0.284 km from the differences of the FP32 boundaries
    np.testing.assert_allclose(got, want, rtol=2e-5, atol=1e-7 * want.sum())
    # A start on the ground, horizontal or descending by less than the host's ground tolerance, where the squared
    # radius rounds below the ground's: the host does not end such a ray on the ground and neither does the walk
    # (no piece at all before); one that the host ends there has no length on the device either.
    for sza in (13, 30, 77):
        for tilt in (1e-16, 1e-9, 1e-6, 5e-6):
            p, d = view(0, sza, 90.)
            d = d - tilt * p / np.linalg.norm(p)
            p, d = p[None], (d / np.linalg.norm(d))[None]
            end = s.geo.pack(p, d, 4)['edges'][0, -1]
            assert end < 1e-5 or end == pytest.approx(1012.8, rel=1e-5)
            row, inside = device_walk(walk_binary, s, EDGES, AIR, p, d)[0], chords(p, d, s, EDGES)[0]
            assert row['total'] == pytest.approx(end, rel=2e-6, abs=1e-5), (sza, tilt)
            # The few metres such a ray spends a rounding below the ground belong to the lowest shell.
            assert end - inside.sum() < 0.07
            assert row['column'] == pytest.approx(float(inside @ AIR) + AIR[0] * (end - inside.sum()), rel=1e-5, abs=1e-5), (sza, tilt)
    edges, air, p, d, nanometre = thin_shell_rays()
    want = chords(p, d, s, edges)
    rows = device_walk(walk_binary, s, edges, air, p, d)
    for i, row in enumerate(rows):
        got = np.array([row['pieces'][row['pieces'][:, 2] == k, 1].sum() for k in range(len(air))])
        assert np.all(np.diff(row['pieces'][:, 0]) > 0) and np.all(row['pieces'][:, 1] > 0)
        assert row['total'] == pytest.approx(want[i].sum(), rel=2e-6)
        if nanometre[i]:
            # A tangent within a nanometre of a boundary is beyond FP64 as well: the chord beside it (up to 2.5e-4 km
            # here) is only known to that accuracy, in the reference too.
            np.testing.assert_allclose(got, want[i], rtol=2e-5, atol=3e-4, err_msg=f'ray {i}')
        else:
            # FP32 positions of the start and of the stored edges bound the absolute error of a shell that holds one.
            np.testing.assert_allclose(got, want[i], rtol=2e-5, atol=1e-7 * max(1., want[i].sum()), err_msg=f'ray {i}')
            assert row['column'] == pytest.approx(float(want[i] @ air), rel=3e-5, abs=1e-6), i
    assert len(rows) > 150 and sum(len(r['pieces']) for r in rows) > 1500
    # First order also cuts where the solar ray grazes a boundary on the night side, also for a ray almost along
    # the solar axis (squared sine 2.5e-7), where NumPy cuts too: here at 100 km for the 10 km boundary.
    edges, air = np.array([0., 10., 80.]), np.array([1., 0.1])
    p, d = np.array([[6380.95, 0., -250.]]), np.array([[0.0005, 0., np.sqrt(1 - 0.0005**2)]])
    cut = nr.split_layers(s.geo.pack(p, d, 4), edges, solar=True)['edges'][0]
    plain = nr.split_layers(s.geo.pack(p, d, 4), edges)['edges'][0]
    extra = np.setdiff1d(cut, plain)
    assert np.any(np.abs(extra - 100) < 1e-6)
    row = device_walk(walk_binary, s, edges, air, p, d, solar=True)[0]
    assert np.abs(row['pieces'][:, 0] - 100).min() < 0.05
    assert row['column'] == pytest.approx(float(chords(p, d, s, edges)[0] @ air), rel=1e-5)
    # Sixty such cuts on a ray whose FP32 direction is exactly the solar axis: the launch budget counts them from
    # the FP64 host coordinates (1 - dz * dz of the device copy is zero and hid them all).

    edges = np.r_[0., 10 + 0.0002 * np.arange(60), 80.]
    p, d = np.array([[6380.99, 0., -250.]]), np.array([[1e-4, 0., np.sqrt(1 - 1e-8)]])
    plain, cut = (len(device_walk(walk_binary, s, edges, np.ones(61), p, d, solar=flag)[0]['pieces']) for flag in (False, True))
    assert cut - plain == 60
    raw = ray_bundle.Bundle([s.geo.pack(p, d, 4)], np).arrays
    counter = source_solver.Kernel(
        L=s.kernel.L, transport=Transport(flags=('LAYERED_AIR',)),
        device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
    )
    counter.layer_edges_km = edges
    crossings, with_solar = launch_budget.layer_pieces(NS(arrays=ray_bundle.device_geometry(raw), nq=4, host_coordinates=raw), counter.xp, counter.host, counter.layer_edges_km)
    assert np.float32(d[0, 2]) == 1 and int(with_solar[-1]) - int(crossings[-1]) == 60


def test_solar_column_sums_shell_lengths(layered, walk_binary):
    # Shell 48 .. 48 + 2**-17 km with a million times the air of its neighbours, all values exact in FP32: a sum of
    # air jumps times lengths inside whole balls loses the thin shell to cancellation (+4.55 % for the zenith column
    # from the ground); the column is now air times the length inside each shell.
    edges, air = np.array([0., 48., 48 + 2.0**-17, 80.]), np.array([2.0**-10, 1024., 2.0**-10])
    constants = dict(layer_buffer=density.layer_buffer(dict(layers=dict(edges=edges, air=air))))
    exact = float(air @ np.diff(edges))
    assert exact == pytest.approx(0.08593749, rel=1e-7)
    got = nr.layer_sun_column(np.float32([0.]), np.float32([R]), constants)[0]
    assert got == pytest.approx(exact, rel=1e-6)
    p, d = (np.array([x]) for x in view(0, 30, 0.))
    assert device_walk(walk_binary, layered, edges, air, p, d, point=(0., R))[0]['sun'] == pytest.approx(exact, rel=1e-6)
    # A solar ray from the top that grazes the 48 km ball, all inputs exact in FP32: z * z rounded before the sum
    # cancels the squared half chord to zero and the 0.17 km chord of the lower shell with it.
    graze, z = (np.array([0., 48., 80.]), np.array([1., 0.])), np.float32(-641.74761962890625)
    chord = 2 * np.sqrt(float(z) ** 2 - 32. * 12870.)
    assert chord == pytest.approx(0.17087267, rel=1e-7)
    grazing = dict(layer_buffer=density.layer_buffer(dict(layers=dict(edges=graze[0], air=graze[1]))))
    assert nr.layer_sun_column(np.float32([80.]), np.float32([z]), grazing)[0] == pytest.approx(chord, rel=1e-6)
    assert device_walk(walk_binary, layered, *graze, p, d, point=(80., z))[0]['sun'] == pytest.approx(chord, rel=1e-6)
    # The same when the factors of the other product round: 12742 + 47.5 + h needs 25 bits here, and with the 0.7
    # and 13.7 km boundaries (not FP32 numbers) the difference from h rounds as well. z is the FP32 number that
    # leaves the shortest chord.
    for boundary, h in ((47.5, 79.43896484375), (0.7, 79.43896484375), (13.7, 63.20000076293945)):
        h = float(np.float32(h))
        steps = np.float32(-np.sqrt((R + h) ** 2 - (R + boundary) ** 2)) + np.arange(-40, 41, dtype='f4') * np.float32(2.0**-14)
        square = steps.astype(float) ** 2 + (boundary - h) * (12742 + boundary + h)
        z = steps[square > 0][np.argmin(square[square > 0])]
        chord = 2 * np.sqrt(square[square > 0].min())
        assert 0.01 < chord < 0.7 and (boundary != 47.5 or (z == -641.10888671875 and chord == pytest.approx(0.24863826, rel=1e-7)))
        graze = np.array([0., boundary, 80.]), np.array([1., 0.])
        grazing = dict(layer_buffer=density.layer_buffer(dict(layers=dict(edges=graze[0], air=graze[1]))))
        assert nr.layer_sun_column(np.float32([h]), np.float32([z]), grazing)[0] == pytest.approx(chord, rel=1e-5), boundary
        assert device_walk(walk_binary, layered, *graze, p, d, point=(h, z))[0]['sun'] == pytest.approx(chord, rel=1e-5), boundary
    # A thin shell between boundaries that are not FP32 numbers: the column takes its FP64 thickness.
    thin = np.array([0., 60.0000013, 60.0000025, 80.]), np.array([1e-6, 1024., 0.])
    unrounded = dict(layer_buffer=density.layer_buffer(dict(layers=dict(edges=thin[0], air=thin[1]))))
    assert nr.layer_sun_column(np.float32([0.]), np.float32([R]), unrounded)[0] == pytest.approx(0.0012888, rel=1e-6)
    assert device_walk(walk_binary, layered, *thin, p, d, point=(0., R))[0]['sun'] == pytest.approx(0.0012888, rel=1e-6)
    # Points in, on and between shells toward and away from the tangent, against FP64 lengths; device code = NumPy.
    rng = np.random.default_rng(5)
    height = np.r_[edges, rng.uniform(0, 80, 40)]
    angle = np.deg2rad(np.r_[0., 60., 89., 90., 91., 95., 99.])
    h, a = (x.ravel() for x in np.meshgrid(height, angle))
    q = (R + h)[:, None] * np.stack([np.sin(a), np.zeros_like(a), np.cos(a)], axis=1)
    lit = (q[:, 2] >= 0) | (np.abs(q[:, 0]) >= R + 1e-3)
    want = -np.log(_sun_transmission(q[lit], R + edges, air))
    got = nr.layer_sun_column(h[lit].astype('f4'), q[lit, 2].astype('f4'), constants)
    np.testing.assert_allclose(got, want, rtol=3e-5, atol=3e-3)
    for i in np.flatnonzero(lit)[::7]:
        device = device_walk(walk_binary, layered, edges, air, p, d, point=(np.float32(h[i]), np.float32(q[i, 2])))[0]['sun']
        mirror = nr.layer_sun_column(np.float32([h[i]]), np.float32([q[i, 2]]), constants)[0]
        assert device == pytest.approx(float(mirror), rel=2e-6, abs=1e-7)


def test_shell_bookkeeping_on_the_host(layered):

    s, k = layered, layered.kernel
    # Start shell and tangent boundary of a ray, from FP64 with one tie rule: a start on a boundary belongs to the
    # shell the ray enters, a horizontal start has its tangent there.
    p, d = (np.array(x) for x in zip(view(9.1, 60, 30.), view(9.1, 60, 150.), view(9.1, 60, 90.), limb(80, 60, 4.3 - 1e-6)))
    paths = ray_bundle.layer_paths(p, d, EDGES)
    np.testing.assert_allclose(paths[:, :2], [[R - (R + 9.1) / 2, 256 * 4], [R - (R + 9.1) / 2, 256 * 3],
                                              [13.7 - 9.1, 256 * 4 + 5], [1e-6, 256 * 9 + 3]], rtol=2e-5)
    # The first length: to the boundary ahead (13.7 km upward, 4.3 km downward, 13.7 km from a horizontal start,
    # 63 km on the way down from the top), from the FP64 roots.
    b, pp = np.sum(p * d, -1), np.sum(p * p, -1)
    reach = [-b[i] + sign * np.sqrt(b[i] ** 2 - pp[i] + (R + e) ** 2) for i, (e, sign) in enumerate(((13.7, 1), (4.3, -1), (13.7, 1), (63., -1)))]
    np.testing.assert_allclose(paths[:, 2], reach, rtol=1e-6)
    # A horizontal or barely descending start on the ground that the host continues to the top (its squared radius
    # rounds below the ground's): the tangent is in the lowest shell, not on the ground; a steeper one ends there.
    low = np.array([d_ / np.linalg.norm(d_) for d_ in (view(0, 13, 90.)[1] - tilt * frame(0, 13)[1] for tilt in (1e-16, 1e-6, 1e-3))])
    ends = s.geo.pack(np.array([frame(0, 13)[0]]), low, 4)['edges'][:, -1]
    assert ends[0] == pytest.approx(1012.8, rel=1e-5) and ends[1] == pytest.approx(1012.8, rel=1e-5) and ends[2] < 1e-6
    np.testing.assert_allclose(ray_bundle.layer_paths(frame(0, 13)[0], low, EDGES),
                               [[0.7, 1, -frame(0, 13)[0] @ low[0]], [0.7, 1, 6.371e-3], [6.371e-3 / 2, 0, 0]], rtol=1e-5, atol=1e-9)
    # The device constants of a ray gain those two values once per bundle; another state refuses such a bundle.
    g = s.geo.pack(p[3:], d[3:], 12)
    k.setup(s, 12)
    raw = ray_bundle.Bundle([g], np).arrays
    bundle = NS(arrays=ray_bundle.device_geometry(raw), nq=12)
    plain = bundle.arrays['ray_geometry']
    with pytest.raises(RuntimeError, match='E_LAYERS_BUNDLE'):  # FP32 coordinates would move the tangent by 0.1 m
        ray_bundle.layer_rays(bundle, k.xp, k.host, k.layer_edges_km)
    bundle.host_coordinates = raw
    ray_bundle.layer_rays(bundle, k.xp, k.host, k.layer_edges_km)
    wide = bundle.arrays['ray_geometry']
    ray_bundle.layer_rays(bundle, k.xp, k.host, k.layer_edges_km)
    assert bundle.arrays['ray_geometry'] is wide and wide.shape == (1, 6) and np.array_equal(wide[:, :3], plain)
    assert np.array_equal(wide[:, 3:], ray_bundle.layer_paths(p[3:], d[3:], EDGES))
    with pytest.raises(RuntimeError, match='E_LAYERS_BUNDLE'):
        transport_arguments.assemble_transport_arguments(NS(config=lambda W: NS(layered=False)), NS(W=1), bundle, s)
    # A prefix bundle shares the array of the whole bundle, whichever of the two is launched first: no view keeps
    # the narrow array alive.
    Rays = type('Rays', (NS,), {})  # a plain namespace takes no weak reference
    for first in ('whole', 'prefix'):
        whole = Rays(arrays=ray_bundle.device_geometry(raw), nq=12, host_coordinates=raw)
        prefix = Rays(arrays=dict(whole.arrays, ray_geometry=whole.arrays['ray_geometry'][:1]), nq=12,
                      host_coordinates=raw, ray_source=whole)
        whole.ray_prefixes = [weakref.ref(prefix)]
        ray_bundle.layer_rays(prefix if first == 'prefix' else whole, k.xp, k.host, k.layer_edges_km)
        assert prefix.arrays['ray_geometry'].base is whole.arrays['ray_geometry'] and np.array_equal(whole.arrays['ray_geometry'], wide)
    # First-order work counts the shells the solar column of every sample visits: one piece of 12 nodes between 79
    # and 80 km costs more under 128 shells than under 49.
    # The counts are kept per bundle for one set of boundaries: the same packed rays under other boundaries are
    # counted again (a vertical ray from 0.5 km crosses every inner boundary).
    up, whole = ([np.array([x]) for x in view(height, 60, 0.)] for height in (79, 0.5))
    one = NS(arrays=ray_bundle.device_geometry(ray_bundle.Bundle([s.geo.pack(*up, 12)], np).arrays), nq=12)
    column = NS(arrays=ray_bundle.device_geometry(ray_bundle.Bundle([s.geo.pack(*whole, 12)], np).arrays), nq=12)
    work, cells = [], []
    for count in (49, 128):
        other = source_solver.Kernel(
            L=k.L, transport=Transport(flags=k.flags),
            device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
        )
        other.layer_edges_km = np.r_[np.linspace(0, 70, count), 80.]
        assert int(launch_budget.layer_pieces(one, other.xp, other.host, other.layer_edges_km)[1][-1]) == 0
        work.append(launch_budget.layer_first_work(one, other.xp, other.host, other.layer_edges_km)[0][-1])
        assert int(launch_budget.layer_pieces(column, other.xp, other.host, other.layer_edges_km)[0][-1]) == count - 1
        assert launch_budget.layer_first_work(column, other.xp, other.host, other.layer_edges_km)[0][-1] == 12 * (4 + count - 1) * (1 + count / 16)  # four stored pieces
        cells.append(launch_budget.cell_work(column, other.xp, other.host, other.work_edges)[-1])
    assert work == [12 * (1 + 49 / 16), 12 * (1 + 128 / 16)] and cells[1] - cells[0] == 128 - 49
    # Constants prepared by another kernel still carry the boundaries, and the upload record belongs to the array
    # that holds the shells: the same count with other air under an unchanged profile table is stale.
    other = source_solver.Kernel(
        L=k.L, transport=Transport(flags=k.flags), domain=k.domain, **density.kernel_kwargs(k.profile_step_km),
        device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
    )
    other.constants = k.constants
    c = other.setup(s, 8)
    assert np.array_equal(other.layer_edges_km, EDGES)
    dc = k.constants_device(s, 8)
    k.check_upload(c, dc, 'test')
    swapped = dict(dc, sun_h=dc['sun_h'].copy())
    with pytest.raises(RuntimeError, match='E_PROFILE_STALE'):
        k.check_upload(c, swapped, 'test')


def test_case_tool_refuses_other_sources_and_references(layered, tmp_path):
    import importlib.util

    path = Path(__file__).resolve().parents[3] / 'tools' / 'iprt_e1' / 'e1_default.py'
    if not path.is_file():
        pytest.skip('the repository tools are not beside this installation')
    spec = importlib.util.spec_from_file_location('e1_default_tool', path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    s, cfg = layered, dict(path_n=6, nmu=12, nphi=16, anderson_tol=2e-4, query_n=16)
    size = (s.geo.ns, sh_layout.source_size(s), s.W)

    def stored(**changes):
        arrays = dict(source=np.zeros(size, 'f4'), h=s.geo.h, chi=s.geo.chi, settings=np.array(tool.source_settings(cfg, s)))
        np.savez(tmp_path / 'source.npz', **{k: v for k, v in dict(arrays, **changes).items() if v is not None})
        return tmp_path / 'source.npz'

    # A stored source serves another query_n and nothing else: not other source settings, harmonic order or shape.
    # The file is written after the solve and read by a solver that has not launched yet (no state flag so far).
    k = s.kernel
    stage1, same = k.stage1_flags, dict(deterministic=k.deterministic, domain=k.domain)
    fresh = NS(geo=s.geo, W=s.W, kernel=NS(L=k.L, flags=(), stage1_flags=stage1, **same))
    k.setup(s, 8)
    assert k.flags == ('LAYERED_AIR',)
    assert tool.load_source(stored(), fresh, dict(cfg, query_n=32)).shape == size
    longer = NS(geo=s.geo, W=s.W, kernel=NS(L=k.L + 8, flags=k.flags, stage1_flags=stage1, **same))
    compiled = NS(geo=s.geo, W=s.W, kernel=NS(L=k.L, flags=k.flags, stage1_flags=lambda: (*stage1(), 'FMAD'), **same))
    # The definitions the kernel compiles with besides the flags: deterministic accumulation and the domain.
    summed = NS(geo=s.geo, W=s.W, kernel=NS(L=k.L, flags=k.flags, stage1_flags=stage1, domain=k.domain,
                                            deterministic=not k.deterministic))
    stepped = NS(geo=s.geo, W=s.W, kernel=NS(L=k.L, flags=k.flags, stage1_flags=stage1, deterministic=k.deterministic,
                                             domain=replace(k.domain, step_km=k.domain.step_km / 2)))
    for file, solver_, settings_ in ((stored(), s, dict(cfg, path_n=8)), (stored(), s, dict(cfg, nmu=16)),
                                     (stored(), s, dict(cfg, anderson_tol=1e-4)), (stored(), longer, cfg),
                                     (stored(), compiled, cfg), (stored(), summed, cfg), (stored(), stepped, cfg),
                                     (stored(settings=None), s, cfg), (stored(h=s.geo.h[:-1]), s, cfg),
                                     (stored(source=np.zeros((size[0], size[1] - 1, size[2]), 'f4')), s, cfg)):
        with pytest.raises(ValueError, match='E_E1_SOURCE'):
            tool.load_source(file, solver_, settings_)


def test_case_tool_mc_judgment(tmp_path, monkeypatch, capsys):
    import csv
    import hashlib
    import importlib.util
    import json

    path = Path(__file__).resolve().parents[3] / 'tools' / 'iprt_e1' / 'e1_default.py'
    if not path.is_file():
        pytest.skip('the repository tools are not beside this installation')
    spec = importlib.util.spec_from_file_location('e1_default_mc', path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    reference = tmp_path / 'reference.csv'
    vza, az = np.asarray(tool.UNIQUE, float).T
    engine = tmp_path / 'engine96.npz'

    def write_reference(rows):
        with reference.open('w', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(['vza_deg', 'vaa_deg', 'pi_l_over_e0', 'se_pi_l_over_e0'])
            writer.writerows(rows)
        monkeypatch.setattr(tool, 'MC_SHA256', hashlib.sha256(reference.read_bytes()).hexdigest())

    def judgment():
        status = tool.judge_mc(tmp_path, reference)
        return status, json.loads(capsys.readouterr().out)

    rows = [(v, a, 1., .001) for v, a in tool.UNIQUE]
    write_reference(rows)
    radiance = np.ones(324)
    np.savez(engine, vza=vza, az=az, piL=radiance)
    status, report = judgment()
    assert status == 0 and report['96']['chi2'] == 0 and report['96']['chi2_upper_p'] == 1
    radiance[-1] = 1.02
    np.savez(engine, vza=vza, az=az, piL=radiance)
    status, report = judgment()
    assert status == 1 and report['96']['over_max'][0]['beyond_with_uncertainty']
    reference.write_text(reference.read_text() + '\n')
    assert judgment()[0] == 2  # digest mismatch
    for invalid in (rows[:-1], [*rows[:-1], (89, 180, float('nan'), .001)],
                    [*rows[:-1], (89, 180, 1., .0021)]):
        write_reference(invalid)
        status, report = judgment()
        assert status == 2 and 'E_E1_REFERENCE' in report['reason']
    write_reference(rows)
    radiance[-1] = np.nan
    np.savez(engine, vza=vza, az=az, piL=radiance)
    assert judgment()[0] == 2


def test_case_tool_judge_rejects_incomplete_inputs(tmp_path, monkeypatch, capsys):
    import hashlib
    import importlib.util
    import json
    from zipfile import BadZipFile

    path = Path(__file__).resolve().parents[3] / 'tools' / 'iprt_e1' / 'e1_default.py'
    if not path.is_file():
        pytest.skip('the repository tools are not beside this installation')
    spec = importlib.util.spec_from_file_location('e1_default_judge', path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    reference = tmp_path / 'reference.csv'
    reference.write_text('vza_deg,vaa_deg,pi_l_over_e0,se_pi_l_over_e0\n'
                         + ''.join(f'{v},{a},1,.001\n' for v, a in tool.UNIQUE))
    monkeypatch.setattr(tool, 'MC_SHA256', hashlib.sha256(reference.read_bytes()).hexdigest())
    vza, az = np.asarray(tool.UNIQUE, float).T
    engine = tmp_path / 'engine96.npz'

    def undecided():
        assert tool.judge_mc(tmp_path, reference) == 2
        report = json.loads(capsys.readouterr().out)
        assert report['verdict'] == 'UNDECIDED' and 'E_E1_' in report['reason']
        return report['reason']

    for v, a, radiance in ((vza[:-1], az, np.ones(324)), (vza, az[:-1], np.ones(324)),
                           (vza, az, np.ones(323)), (vza[:, None], az, np.ones(324)),
                           (vza, az, np.array(1.))):
        np.savez(engine, vza=v, az=a, piL=radiance)
        assert 'E_E1_OUTPUT' in undecided()
    engine.write_bytes(engine.read_bytes()[:40])
    undecided()
    np.savez(engine, vza=vza, az=az, piL=np.ones(324))
    with monkeypatch.context() as m:
        m.setattr(tool.np, 'load', lambda path: (_ for _ in ()).throw(BadZipFile('damaged archive')))
        assert 'BadZipFile' in undecided()


def test_layered_case_tool_scores_only_the_published_reference(tmp_path, monkeypatch, capsys):
    """e1_layered.py judge follows e1_default.py: equal radiances with another file stay UNDECIDED (status 2)."""
    import hashlib
    import importlib.util
    import json

    path = Path(__file__).resolve().parents[3] / 'tools' / 'iprt_e1' / 'e1_layered.py'
    if not path.is_file():
        pytest.skip('the repository tools are not beside this installation')
    spec = importlib.util.spec_from_file_location('e1_layered_tool', path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    vza, vaa = np.asarray(tool.UNIQUE, float).T
    for sza in (93, 96):
        np.savez(tmp_path / f'engine{sza}.npz', vza=vza, vaa=vaa, piL=np.ones(324))
    reference = tmp_path / 'reference.nc'
    reference.write_bytes(b'another file')
    monkeypatch.setattr(tool, 'smartg', lambda file, sza: np.ones(324))
    assert tool.judge(tmp_path, reference) == 2
    report = json.loads(capsys.readouterr().out)
    assert report['verdict'] == 'UNDECIDED' and 'E_E1_REFERENCE' in report['reason'] and '93' not in report
    monkeypatch.setattr(tool, 'SMARTG_SHA256', hashlib.sha256(reference.read_bytes()).hexdigest())
    assert tool.judge(tmp_path, reference) == 0
    # One snapshot: the angles are scored from the bytes whose digest was checked, also when the file is replaced
    # after that check (here while the engine output is read).
    reference.write_bytes(b'1.0')
    monkeypatch.setattr(tool, 'SMARTG_SHA256', hashlib.sha256(b'1.0').hexdigest())
    monkeypatch.setattr(tool, 'smartg', lambda source, sza: np.full(
        324, float(source if isinstance(source, bytes) else Path(source).read_bytes())))
    load = np.load

    def replaced(*args, **kwargs):
        reference.write_bytes(b'2.0')
        return load(*args, **kwargs)

    monkeypatch.setattr(tool.np, 'load', replaced)
    capsys.readouterr()
    assert tool.judge(tmp_path, reference) == 0, capsys.readouterr().out


def test_layered_case_tool_reads_smartg_by_keyword(tmp_path, monkeypatch):
    """smartg(path=..., sza=...) still works for scripts that import the tool; the file is read through _open."""
    import contextlib
    import importlib.util

    path = Path(__file__).resolve().parents[3] / 'tools' / 'iprt_e1' / 'e1_layered.py'
    if not path.is_file():
        pytest.skip('the repository tools are not beside this installation')
    spec = importlib.util.spec_from_file_location('e1_layered_tool', path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    vza, vaa = (np.unique(x) for x in np.asarray(tool.UNIQUE, float).T)
    radiance = np.zeros((1, 2, 1, vza.size, vaa.size, 1))
    radiance[0, 1] = 2.0
    data = dict(e1_sza=np.array([93.0, 96.0]), e1_vza=vza, e1_vaa=vaa, radiance_e1=radiance)
    opened = []
    monkeypatch.setattr(tool, '_open', lambda source: opened.append(source) or contextlib.nullcontext(data))
    reference = tmp_path / 'reference.nc'
    np.testing.assert_array_equal(tool.smartg(path=reference, sza=96), np.full(324, 2.0))
    assert opened == [reference]


def solve(folder, state, backend, tolerance=1e-5):
    from sosfuse2.solve.endpoint_cells import TransientGeometry
    from sosfuse2.solve.source_iteration import Solver

    s, scope = solver(folder / backend, state, backend, dict(anderson_tol=tolerance, query_n=12))
    source, info = Solver(s, TransientGeometry(s, scope)).solve(max_eval=64, tolerance=tolerance)
    host = s.kernel.host(source)
    field = np.zeros((*host.shape[:2], 2 * s.W), 'f4')
    field[..., ::2] = host
    vza, vaa = DIRECTIONS.T
    out = dict(source=host)
    for sza in (93, 96):
        out[f'first{sza}'] = s.query(90 - sza, 90 - vza, vaa, field, first=True)[:, 0, 0]
        out[f'multiple{sza}'] = s.query(90 - sza, 90 - vza, vaa, field, first=False)[:, 0, 0]
    return s, out


def constant_source_rays(device, edges, air, p, d, rel=2e-5):
    """Shell lengths and optical depth on the device, through the packed FP32 rays: a constant isotropic source gives
    2 a (1 - exp(-tau)) / extinction, with tau from FP64 chords. Returns the relative errors."""
    field = np.zeros((device.geo.ns, sh_layout.source_size(device), 2), 'f4')
    field[:, :3] = 0.25
    errors = []
    for one in range(len(d)):  # a device bundle holds rays of one start point
        g = device.geo.pack(p[one:one + 1], d[one:one + 1], 8)
        value = device.kernel.transport(g, device, field, first=False)[0, 0, 0, :3].sum()
        shell_km = np.diff(ball_lengths(p[one:one + 1], d[one:one + 1], g['edges'][:, -1], edges), axis=1)[0]
        tau = float(shell_km @ air * device.ext[0, 0])
        errors.append(value / (0.5 * -np.expm1(-tau) / device.ext[0, 0]) - 1)
        assert rel is None or abs(errors[-1]) < rel, (one, tau, errors[-1])
    return np.array(errors)


def test_fast_warm_pass_matches_fused(tmp_path, monkeypatch):
    """One warm evaluation of the same source through the fast direct kernels and through sos_fused -DFAST_WARM."""
    cupy = pytest.importorskip('cupy', reason='CuPy is unavailable')
    if cupy.cuda.runtime.getDeviceCount() < 1:
        pytest.skip('no CUDA device')
    from sosfuse2.solve.endpoint_cells import TransientGeometry
    from sosfuse2.solve.source_iteration import Solver

    s, scope = solver(tmp_path, shells(), 'cupy', dict(anderson_tol=1e-5, query_n=12))
    step = Solver(s, TransientGeometry(s, scope))
    source = step.apply(cupy.zeros((s.geo.ns, sh_layout.source_size(s), s.W), 'f4'))  # the first-order source
    fast = s.kernel.host(step.apply(source))
    kinds = set(s.kernel.budget.launch_log['by_kind'])
    assert {'first0_phase0_W1_direct', 'first0_phase1_W1_direct'} <= kinds and 'first0_phase0_W1' not in kinds
    monkeypatch.setattr(transport_launch, '_use_fast_vprod', lambda *args: False)
    fused = s.kernel.host(step.apply(source))
    assert 'first0_phase0_W1' in set(s.kernel.budget.launch_log['by_kind'])
    first = s.kernel.host(source)
    assert np.abs(fused - first).max() > 1e-3 * np.abs(first).max()  # the warm pass adds a second order
    np.testing.assert_allclose(fast, fused, rtol=1e-4, atol=1e-6 * np.abs(fused).max())


def test_cuda_matches_numpy(tmp_path):
    cupy = pytest.importorskip('cupy', reason='CuPy is unavailable')
    if cupy.cuda.runtime.getDeviceCount() < 1:
        pytest.skip('no CUDA device')
    # Two states with one sampled table and different shells, opened one after the other in this process.
    states = (shells(), shells(np.r_[EDGES[:1], 0.9, EDGES[2:]], AIR * np.linspace(1.2, 0.8, len(AIR))))
    uploads = set()
    for i, state in enumerate(states):
        device, got = solve(tmp_path / str(i), state, 'cupy')
        _, want = solve(tmp_path / str(i), state, 'numpy')
        kinds = set(device.kernel.budget.launch_log['by_kind'])
        # The warm passes ran the fast direct kernels; nothing fell back to sos_fused and no table was built.
        assert device.kernel.flags == ('LAYERED_AIR',) and not any('angular' in k for k in kinds)
        assert {'first0_phase0_W1_direct', 'first0_phase1_W1_direct'} <= kinds
        assert not {'first0_phase0_W1', 'first0_phase1_W1'} & kinds
        for name in want:
            floor = 1e-6 * np.abs(want[name]).max()
            np.testing.assert_allclose(got[name], want[name], rtol=1e-3, atol=floor, err_msg=f'state {i} {name}')
        uploads |= set(device.kernel.device_layer_sha256.values())
        if i == 0:
            # The stress rays and one that only touches the ground: the device walk ends there, as the host does.
            p, d = stress_rays()
            constant_source_rays(device, EDGES, AIR, np.vstack([p, [[R, 0., -256.]]]), np.vstack([d, [[0., 0., 1.]]]))
    assert len(uploads) == 2
    # A third state with another shell count in the same process: the count is read from the uploaded tail.
    few = np.array([0., 3., 11., 30., 80.])
    air = np.array([1., 0.6, 0.2, 0.02])
    third = solver(tmp_path / 'few', shells(few, air), 'cupy')[0]
    vza, vaa = DIRECTIONS.T
    got = third.query(-3, 90 - vza, vaa, np.empty(0, 'f4'), first=True, n=24)[:, 0, 0] / third.solar[0]
    want = query(few, air * np.diff(few) * third.ext[0, 0], [0., 80.], [0., 180.], np.zeros((2, 2, 4)), 93, vza, vaa,
                 path_order=64)[0]
    np.testing.assert_allclose(got[want > 0], want[want > 0], rtol=2e-4)
    assert np.all(got[want == 0] == 0) and len(set(third.kernel.device_layer_sha256.values()) | uploads) == 3
    # Shells that FP32 crossing roots lose (test_device_walk_keeps_grazing_tangents_and_thin_shells), on the device.
    for edges, air, ray in (([0., 11., 80.], [1., 1e-4], limb(80, 60, 11 - 1e-6)),
                            ([0., 60., 60 + 2.0**-13, 80.], [0.001, 1000., 0.001], view(0, 30, 0.))):
        edges, air = np.array(edges), np.array(air)
        constant_source_rays(solver(tmp_path / f'thin{len(air)}', shells(edges, air), 'cupy')[0], edges, air, *(x[None, :] for x in ray))
    edges, air, p, d, nanometre = thin_shell_rays()
    air = air * 2e-3  # optical depths below one, so that every shell shows
    constant_source_rays(solver(tmp_path / 'slivers', shells(edges, air), 'cupy')[0], edges, air, p[~nanometre], d[~nanometre])


def test_solar_grazing_packed_coordinates_lose_information():

    p = np.array([[6380.999999, 0., -250.], [6380.9999992, 0., -250.]])
    d = np.tile([1e-8, 0., np.sqrt(1 - 1e-16)], (2, 1))
    radius = np.linalg.norm(p, axis=1)
    origins = np.column_stack((p, radius - R, radius)).astype('f4')
    aux = ray_bundle.layer_paths(p, d, [0., 10., 80.])
    assert np.array_equal(origins[0], origins[1])
    assert np.array_equal(aux[0], aux[1])
    assert np.float32(p[0] @ d[0]) == np.float32(p[1] @ d[1])
    crossings = (R + 10. - p[:, 0]) / d[:, 0]
    np.testing.assert_allclose(crossings, [100., 80.], rtol=1e-5)


def test_cuda_e1_near_solar_axis_transmission():
    cupy = pytest.importorskip('cupy', reason='CuPy is unavailable')
    try:
        if cupy.cuda.runtime.getDeviceCount() < 1:
            pytest.skip('no CUDA device')
    except cupy.cuda.runtime.CUDARuntimeError as exc:
        if exc.status in (35, 100, 803):  # missing or incompatible CUDA driver/device
            pytest.skip('no usable CUDA device')
        raise
    from sosfuse2.rays.incoming_rings import incoming
    from sosfuse2.rays.shell_segments import frame, grids
    from sosfuse2.solve.ray_bundle import layer_paths

    edges = np.r_[np.arange(26), np.arange(27.5, 50.1, 2.5), np.arange(55, 121, 5)].astype(float)
    radii = R + edges
    # The probe uses the E1 shell boundaries and a smooth density approximation, not the E1 optical-depth file.
    air = np.exp(-(edges[1:] + edges[:-1]) / 16.)
    base_h, base_chi = grids(1)
    heights = configuration.layer_heights(
        np.r_[configuration.refined_heights(base_h, 'b4a6'), np.arange(85, 121, 5)], edges)
    chi = configuration.refined_chi(base_chi, 0.125)
    # Keep every shell boundary and every fourth remaining height, and all zenith nodes from 80 to 120 degrees.
    # This covers the dense twilight grid and shell discontinuities while keeping the production-ray probe short.
    extra = heights[np.min(abs(heights[:, None] - edges), axis=1) > 1e-9]
    heights = np.sort(np.r_[edges, extra[::4]])
    chi = chi[(np.rad2deg(chi) >= 80 - 1e-9) & (np.rad2deg(chi) <= 120 + 1e-9)]
    starts, directions, weights, cells = [], [], [], []
    for h in heights:
        for angle in chi:
            local, w = incoming(R + h, angle, 12, 16, 4., True)
            p, up, ex = frame(np.array(R + h), np.array(angle))
            d = local[:, :1] * ex + local[:, 1:2] * np.cross(up, ex) + local[:, 2:] * up
            selected = np.flatnonzero(np.hypot(d[:, 0], d[:, 1]) < 1e-4)
            starts.extend([p] * len(selected))
            directions.extend(d[selected])
            weights.extend(w[selected] / w.sum())
            cells.extend([len(chi) * np.searchsorted(heights, h) + np.searchsorted(chi, angle)] * len(selected))
    p, d = np.asarray(starts), np.asarray(directions)
    weights, cells = np.asarray(weights), np.asarray(cells)
    assert len(p) > 0, 'E_SOLAR_GRID: no near-axis production rays'
    pd64 = np.sum(p * d, axis=1)
    pp = np.sum(p * p, axis=1)
    ground = pd64**2 - pp + R**2
    ground_end = -pd64 - np.sqrt(np.maximum(ground, 0))
    length = np.where((ground >= 0) & (pd64 < 0) & (ground_end > 1e-7), ground_end,
                      -pd64 + np.sqrt(np.maximum(pd64**2 - pp + (R + 120.)**2, 0)))
    tn = length[:, None] * np.linspace(.02, .98, 16)
    points = p[:, None, :] + tn[:, :, None] * d[:, None, :]
    rho2 = points[:, :, 0]**2 + points[:, :, 1]**2
    g = np.sqrt(np.maximum(radii[None, None, :]**2 - rho2[:, :, None], 0))
    inside = np.maximum(0, g - np.maximum(points[:, :, 2, None], -g))
    reference_column = np.diff(inside, axis=2) @ air
    a = np.sum(d[:, :2]**2, axis=1)[:, None]
    b = np.sum(p[:, :2] * d[:, :2], axis=1)[:, None]
    c = np.sum(p[:, :2]**2, axis=1)[:, None] - radii[None, :]**2
    disc = b*b - a*c
    q = -(b + np.copysign(np.sqrt(np.maximum(disc, 0)), b))
    with np.errstate(divide='ignore', invalid='ignore'):
        roots = np.concatenate((np.where(q != 0, c/q, np.inf), np.where(a > 1e-20, q/a, np.inf)), axis=1)
        valid = (np.tile(disc > 0, (1, 2)) & (roots > 0) & (roots < length[:, None]) &
                 (p[:, 2, None] + roots * d[:, 2, None] < 0))
    reference_cuts = [np.sort(row[mask]) for row, mask in zip(roots, valid, strict=True)]
    radius = np.linalg.norm(p, axis=1)
    p5 = np.column_stack((p, radius - R, radius)).astype('f4')
    tail = density.layer_buffer(dict(layers=dict(edges=edges, air=air)))
    code = kernel_shell_code(kernel_source()) + r'''
    extern "C" __global__ void batch(const float *tail, const float *p5, const float *d3, const float *aux3,
                                     const float *pd, const float *end, const float *tn, float *cuts, float *col) {
        const int ray = blockIdx.x, lane = threadIdx.x;
        const float *p = p5 + 5 * ray, *d = d3 + 3 * ray, *aux = aux3 + 3 * ray;
        AirLayers layers = air_layers(tail);
        LayerWalk walk(layers, p, d, pd[ray], aux[0], aux[1], aux[2], true, lane);
        float from = 0.f;
        for (int k = 0; k < 9; ++k) {
            const float cut = walk.solar_cut(from, end[ray]);
            if (!(cut < end[ray])) break;
            if (lane == 0) cuts[ray * 9 + k] = cut;
            from = cut;
        }
        if (lane < 16) {
            const float t = tn[ray * 16 + lane], diff = t * (2.f * pd[ray] + t);
            const float radius = sqrtf(fmaf(p[4], p[4], diff));
            col[ray * 16 + lane] = layer_sun_column(p[3] + diff / (radius + p[4]),
                                                    fmaf(t, d[2], p[2]), layers);
        }
    }
    '''
    inputs = [cupy.asarray(x) for x in (tail, p5, d.astype('f4'), layer_paths(p, d, edges), pd64.astype('f4'),
                                         length.astype('f4'), tn.astype('f4'))]
    for options in (('--std=c++17', '--fmad=false'),
                    ('--std=c++17', '--fmad=true', '--prec-div=false', '--prec-sqrt=false', '--ftz=true')):
        kernel = cupy.RawModule(code=code, options=options).get_function('batch')
        cuts, column = cupy.full((len(p), 9), np.inf, 'f4'), cupy.zeros((len(p), 16), 'f4')
        kernel((len(p),), (32,), (*inputs, cuts, column))
        cuts, column = cuts.get(), column.get()
        transmission_error = np.abs(np.exp(-.0216 * reference_column) - np.exp(-.0216 * column.astype('f8')))
        assert np.isfinite(transmission_error).all() and transmission_error.max() <= 1e-4, (
            f'E_SOLAR_TRANSMISSION: {options}, maximum {transmission_error.max()}')
        bad = np.array([len(got := np.sort(row[np.isfinite(row)])) != len(ref) or
                        not np.allclose(got, ref, rtol=1e-3, atol=1e-3)
                        for row, ref in zip(cuts, reference_cuts, strict=True)])
        bad_weight = np.bincount(cells[bad], weights=weights[bad], minlength=len(heights) * len(chi))
        assert bad_weight.max(initial=0.) <= 1e-8, f'E_SOLAR_WEIGHT: {options}, maximum {bad_weight.max()}'


# Air of the two grazing cases: a density ratio of 10⁶, then E1's 9--10 and 10--11 km shell densities, extended
# across the two test shells.
GRAZING_AIR = (np.array([1000., .001]), np.array([0.3109576224709673, 0.27479166384848464]))
GRAZING_ANGLES = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4)
# (case, angle, quantity) outside the tolerance on a CUDA device: the solar tangent cut at 1e-8, 1e-7 and 1e-6 rad with
# either air, and with the 10⁶ density ratio the column at 1e-8 rad and the first-order radiance at 1e-8 and 1e-7 rad.
# The other 21 cases agree with NumPy: the column and the radiance at 1e-6 rad and every quantity at 1e-5 and 1e-4 rad,
# with the case-E1 densities the column and the radiance at 1e-8 and 1e-7 rad, and with the 10⁶ density ratio the
# column at 1e-7 rad.
GRAZING_LOST = ({(case, angle, 'cut') for case in range(len(GRAZING_AIR)) for angle in (1e-8, 1e-7, 1e-6)}
                | {(0, 1e-8, 'column'), (0, 1e-8, 'radiance'), (0, 1e-7, 'radiance')})
GRAZING_REASON = ('E_SOLAR_GRAZING: within about 1e-6 rad of the solar axis the FP32 ray constants do not fix the '
                  'solar tangent cut to the test tolerance (docs/KERNEL.md, homogeneous air shells)')


def grazing_cell(case, angle, name):
    if (case, angle, name) in GRAZING_LOST:
        return pytest.param(case, angle, name, marks=pytest.mark.xfail(strict=True, raises=AssertionError,
                                                                       reason=GRAZING_REASON))
    return pytest.param(case, angle, name)


@pytest.fixture(scope='module')
def grazing(tmp_path_factory):
    """Per (case, angle): {quantity: (device value, NumPy value, absolute tolerance)} of a ray `angle` rad from the
    solar axis whose solar tangent cut lies 100 km along it."""
    cupy = pytest.importorskip('cupy', reason='CuPy is unavailable')
    try:
        if cupy.cuda.runtime.getDeviceCount() < 1:
            pytest.skip('no CUDA device')
    except cupy.cuda.runtime.CUDARuntimeError as exc:
        if exc.status in (35, 100, 803):  # missing or incompatible CUDA driver/device
            pytest.skip('no usable CUDA device')
        raise

    # Compile the production shell functions themselves, so the diagnostics use the same device arithmetic.
    code = kernel_shell_code(kernel_source()) + r'''
    extern "C" __global__ void grazing(const float *tail, const float *p, const float *d,
                                        const float *aux, float pd, float *out) {
        AirLayers layers = air_layers(tail);
        LayerWalk walk(layers, p, d, pd, aux[0], aux[1], aux[2], true, threadIdx.x);
        float cut = walk.solar_cut(0.f, 200.f);
        if (threadIdx.x == 0) {
            float t = 101.f, diff = t * (2.f * pd + t);
            float radius = sqrtf(fmaf(p[4], p[4], diff));
            float h = p[3] + diff / (radius + p[4]);
            out[0] = cut;
            out[1] = layer_sun_column(h, fmaf(t, d[2], p[2]), layers);
        }
    }
    '''
    probe = cupy.RawModule(code=code, options=('--std=c++17', '--fmad=false')).get_function('grazing')
    edges = np.array([0., 10., 80.])
    values = {}
    for case, air in enumerate(GRAZING_AIR):
        state = shells(edges, air)
        folder = tmp_path_factory.mktemp(f'grazing{case}')
        device, _ = solver(folder / 'device', state, 'cupy')
        reference, _ = solver(folder / 'host', state, 'numpy')
        tail = density.layer_buffer(dict(layers=dict(edges=edges, air=air)))
        constants = dict(layer_buffer=tail)
        field = np.zeros((device.geo.ns, sh_layout.source_size(device), 2), 'f4')
        for angle in GRAZING_ANGLES:
            p = np.array([[R + 10. - 100. * angle, 0., -250.]])
            d = np.array([[angle, 0., np.sqrt(1. - angle * angle)]])
            g = reference.geo.pack(p, d, 8)
            packed = ray_bundle.device_geometry(ray_bundle.Bundle([g], np).arrays)
            aux = ray_bundle.layer_paths(p, d, edges)[0]
            out = cupy.zeros(2, 'f4')
            probe((1,), (32,), (cupy.asarray(tail), cupy.asarray(packed['starts'][0]),
                                cupy.asarray(packed['dirs'][0]), cupy.asarray(aux),
                                packed['ray_geometry'][0, 0], out))
            got = out.get()
            cuts = nr.split_layers(g, edges, solar=True)['edges'][0]
            point = p[0] + 101. * d[0]
            h = np.float32(np.linalg.norm(point) - R)
            radiance = device.kernel.transport(device.geo.pack(p, d, 8), device, field, first=True)
            expected_radiance = reference.kernel.transport(g, reference, field, first=True)
            values[case, angle] = dict(
                cut=(got[0], cuts[np.argmin(abs(cuts - 100.))], 1e-3),
                column=(got[1], nr.layer_sun_column(np.array([h]), np.array([point[2]], 'f4'), constants)[0], 1e-6),
                radiance=(radiance, expected_radiance, 1e-6 * np.max(np.abs(expected_radiance))))
    return values


@pytest.mark.parametrize('case,angle,name', [grazing_cell(case, angle, name) for case in range(len(GRAZING_AIR))
                                             for angle in GRAZING_ANGLES for name in ('cut', 'column', 'radiance')])
def test_cuda_solar_grazing_against_numpy(grazing, case, angle, name):
    actual, expected, atol = grazing[case, angle][name]
    assert np.allclose(actual, expected, rtol=1e-3, atol=atol), f'E_SOLAR_GRAZING: {actual} != {expected}'


@pytest.mark.parametrize('backend', ['numpy', 'cupy'])
@pytest.mark.parametrize('absorption_below', [True, False])
def test_absorbing_shell_first_and_multiple(tmp_path, backend, absorption_below):
    if backend == 'cupy':
        pytest.importorskip('cupy')
    edges = np.array([0., 40., 80.])
    air = np.array([0., .2]) if absorption_below else np.array([.2, 0.])
    absorption = np.where(air > 0, 0., .014)
    state = density.with_layers(base_state(), edges_km=edges, air=air,
                                absorption_km_inv=absorption, absorption_wavelength_nm=450)
    s, _ = solver(tmp_path, state, backend)
    scatter = air * s.ext[0, 0]
    total = scatter + absorption
    # Vertical view, oblique sun. Integrate in physical distance inside the emitting shell.
    mu = .5
    axis = np.array([np.sqrt(1 - mu**2), 0., mu])
    k = int(air.argmax())
    nodes, weights = np.polynomial.legendre.leggauss(48)
    heights = edges[k] + 20 * (1 + nodes)
    q = (R + heights[:, None]) * axis
    view = np.exp(-(total[:k] @ np.diff(edges)[:k] + total[k] * (heights - edges[k])))
    sunlight = _sun_transmission(q, R + edges, total)
    mix = (1 - s.delta) / (1 + s.delta / 2)
    phase = (mix * .75 * (1 + mu**2) + 1 - mix) / (4 * np.pi)
    first = s.query(30., np.array([90.]), np.array([0.]), np.empty(0, 'f4'), first=True, n=16)
    np.testing.assert_allclose(first[0, 0, 0] / s.solar[0], 20 * scatter[k] * phase * (weights @ (sunlight * view)),
                               rtol=1e-3)
    field = np.zeros((s.geo.ns, sh_layout.source_size(s), 2), 'f4')
    field[:, :3, 0] = .25
    multiple = s.query(30., np.array([90.]), np.array([0.]), field, first=False, n=16)
    np.testing.assert_allclose(multiple[0, 0, 0] / s.solar[0], 20 * .5 * air[k] * (weights @ view), rtol=1e-3)


def test_upper_shell_absorption_and_settings(tmp_path):
    import importlib.util

    path = Path(__file__).resolve().parents[3] / 'tools/iprt_e1/e1_default.py'
    if not path.exists():
        pytest.skip('repository tool unavailable')
    spec = importlib.util.spec_from_file_location('shell_case', path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    edges = [0., 80., 100., 120.]
    air = [.5, .1, .03]

    def make(beta):
        return density.with_layers(base_state(), edges_km=edges, air=air,
                                   absorption_km_inv=beta, absorption_wavelength_nm=320.)

    plain = density.with_layers(base_state(), edges_km=edges, air=air)
    assert make([0., 0., 0.]) == plain
    from sosfuse2.atmosphere.components import canonical_state

    explicit = make([0., 0., 0.])
    explicit['density']['external_profile'].update(absorption_km_inv=[0., 0., 0.], absorption_wavelength_nm=320.)
    assert canonical_state(explicit) == canonical_state(plain)
    a, b = (density.build(make(beta)) for beta in ([0., 0., .01], [0., .01, 0.]))
    assert density.column_identity(a) != density.column_identity(b)
    with pytest.raises(ValueError, match='E_LAYERS_WAVELENGTH'):
        solver(tmp_path / 'bad', density.with_layers(base_state(), edges_km=[0, 80], air=[1],
                                                    absorption_km_inv=[.01], absorption_wavelength_nm=320.))
    # A vertical ray from the surface crosses the absorbing shell above 100 km. Both the
    # observer path prefix and the direct-sun chord must transmit exp(-.20) due to this shell.
    p, d = np.array([[0., 0., R]]), np.array([[0., 0., 1.]])
    cols = density.exact_profile_columns(p, d, np.array([120.]), a)
    np.testing.assert_allclose(np.exp(-cols[0, 1]), np.exp(-.20), rtol=1e-3)
    buf = density.layer_buffer(a)
    c = dict(layer_buffer=buf)
    tau = nr.layer_sun_column(np.float32([0]), np.float32([R]), c, buf[-3:])
    np.testing.assert_allclose(np.exp(-tau), np.exp(-.20), rtol=1e-3)
    # Same total, same wavelength, heights and compiler settings.
    k = NS(L=16, flags=(), stage1_flags=lambda: (), deterministic=False, domain=a['domain'])
    sa, sb = (NS(kernel=k, density_optics=o) for o in (a, b))
    stored = tmp_path / 'source.npz'
    np.savez(stored, source=np.ones((1, 1, 1), 'f4'), h=[0], chi=[0], settings=tool.source_settings({}, sa))
    with pytest.raises(ValueError, match='E_E1_SOURCE'):
        tool.load_source(stored, sb, {})


@pytest.mark.parametrize('backend', ['numpy', 'cupy'])
def test_upper_absorption_view_and_sun(tmp_path, backend):
    if backend == 'cupy':
        pytest.importorskip('cupy')
    from sosfuse2.atmosphere.rayleigh import coefficient

    # Only the middle shell absorbs. Emission below it is attenuated on the solar leg;
    # emission above it is attenuated on the observer leg.
    edges = np.array([0., 80., 115., 120.])
    air = np.array([.01, 0., .09])
    absorption = np.array([0., .012, 0.])
    state = density.with_layers(base_state(), edges_km=edges, air=air, absorption_km_inv=absorption,
                                absorption_wavelength_nm=320.)
    raw = dict(top_km=120., upper_heights_km=[115., 120.], wavelengths_nm=[320.], h_refine='none',
               nmu=2, nphi=4, path_n=4)
    cfg = configuration.resolve_settings(settings(tmp_path, raw, reduced=False), state)
    s, _ = create_configured(tmp_path / 'prepare', cfg, [320.], backend, state, sun_scale=1)
    up = np.array([np.sqrt(.75), 0., .5])
    scatter = air * coefficient(320.)
    beta = scatter + absorption
    nodes, weights = np.polynomial.legendre.leggauss(48)
    integral = 0.
    for k in (0, 2):
        width = np.diff(edges)[k]
        h = edges[k] + width / 2 * (1 + nodes)
        q = (R + h[:, None]) * up
        view = np.exp(-(beta[:k] @ np.diff(edges)[:k] + beta[k] * (h - edges[k])))
        integral += width / 2 * scatter[k] * (weights @ (view * _sun_transmission(q, R + edges, beta)))
    mix = (1 - s.delta) / (1 + s.delta / 2)
    phase = (mix * .75 * 1.25 + 1 - mix) / (4 * np.pi)
    radiance = s.query(30., np.array([90.]), np.array([0.]), np.empty(0, 'f4'), first=True, n=16)
    np.testing.assert_allclose(radiance[0, 0, 0] / s.solar[0], integral * phase, rtol=1e-3)
    np.testing.assert_allclose(s.geo.sun.col[0, -1, 2], absorption @ np.diff(edges), rtol=1e-3)


def test_case_stokes_csv_and_signed_statistics(tmp_path, monkeypatch, capsys):
    import hashlib

    tools = Path(__file__).resolve().parents[3] / 'tools/iprt_e1'
    if not tools.is_dir():
        pytest.skip('repository tools unavailable')
    monkeypatch.syspath_prepend(str(tools))
    import case_stokes as case

    # Synthetic off-grid SZA for the independent-reference interface. Shuffle directions.
    v, a = np.array(case.UNIQUE)[::-1].T
    ref = tmp_path / 'cells.csv'
    def write_reference():
        with ref.open('w') as f:
            f.write('sza_deg,vza_deg,vaa_deg,I,Q,U\n')
            for vv, aa in zip(v, a):
                f.write(f'94,{vv},{aa},2,-0.2,0\n')
    write_reference()
    np.savez(tmp_path / 'engine94.npz', vza=v, az=a, piL=np.full(324, 2.))
    q = np.full(324, -.2)
    q[0] -= .021
    np.savez(tmp_path / 'stokes94.npz', vza=v, az=a, I=np.full(324, 2.), Q=q, U=np.zeros(324))
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.glob('*.npz')}
    (tmp_path / 'solve.json').write_text(json.dumps(dict(case='e2', status='complete',
        config=dict(wavelengths_nm=[320.]), sha256=digests)))
    assert case.judge_cases(tmp_path, 'e2', None, ref, [94]) == 1
    result = json.loads(capsys.readouterr().out)['angles']['94']
    assert result['I']['passed'] and result['U']['passed'] and not result['Q']['passed']
    assert result['Q']['worst_vza_vaa'] == [89, 180]
    assert result['Q']['worst_signed'] == pytest.approx(-1.05, rel=1e-3)
    ref.write_text(ref.read_text().replace('94,89,180,2,', '94,89,180,-1,'))
    assert case.judge_cases(tmp_path, 'e2', None, ref, [94]) == 2
    assert 'positive I' in capsys.readouterr().out
    ref.write_text(ref.read_text().replace('I,Q,U', 'I,Q,wrong'))
    assert case.judge_cases(tmp_path, 'e2', None, ref, [94]) == 2
    assert 'header' in capsys.readouterr().out
    write_reference()
    (tmp_path / 'solve.json').write_text(json.dumps(dict(status='incomplete', reason='E_NOT_CONVERGED')))
    assert case.judge_cases(tmp_path, 'e2', None, ref, [94]) == 2
    assert 'E_NOT_CONVERGED' in capsys.readouterr().out


def test_mc_intensity_csv_cli(tmp_path, monkeypatch, capsys):
    import hashlib

    tools = Path(__file__).resolve().parents[3] / 'tools/iprt_e1'
    if not tools.is_dir():
        pytest.skip('repository tools unavailable')
    monkeypatch.syspath_prepend(str(tools))
    import e1_default as tool

    reference = tmp_path / 'independent.csv'
    rows = 'vza_deg,vaa_deg,pi_l_over_e0,se_pi_l_over_e0\n' + ''.join(
        f'{v},{a},2,.004\n' for v, a in reversed(tool.UNIQUE))
    reference.write_text(rows)
    digest = hashlib.sha256(reference.read_bytes()).hexdigest()
    v, a = np.array(tool.UNIQUE).T
    radiance = np.full(len(v), 2.)
    radiance[-1] -= .026
    for sza in (93, 96):
        np.savez(tmp_path / f'engine{sza}.npz', vza=v, az=a, piL=radiance)

    def run(*args):
        monkeypatch.setattr(sys, 'argv', ['tool', 'judge', '--out', str(tmp_path), '--reference', str(reference), *args])
        return tool.main(), json.loads(capsys.readouterr().out)

    assert run()[0] == 2  # correct header, unregistered bytes
    monkeypatch.setattr(tool, 'MC_SHA256', digest)
    status, report = run()
    assert status == 1 and report['reference_pinned'] and report['sza'] == 96
    for sza in (93, 96):
        status, report = run('--case', 'e2', '--sza', str(sza))
        assert status == 1 and report['reference_pinned'] is False and report['reference_sha256'] == digest
        assert report[str(sza)]['worst_signed'] == pytest.approx(-1.3)
        assert report[str(sza)]['chi2'] == pytest.approx(6.5**2)
    reference.write_text(rows.replace('.004', '.0041', 1))
    status, report = run('--case', 'e2', '--sza', '93')
    assert status == 2 and '0.20%' in report['reason']
    reference.write_text(rows.replace('pi_l_over_e0', 'wrong', 1))
    assert run('--case', 'e2', '--sza', '93')[0] == 2


def test_mc_polarization_csv_and_smartg_scope(tmp_path, monkeypatch, capsys):
    import hashlib

    tools = Path(__file__).resolve().parents[3] / 'tools/iprt_e1'
    if not tools.is_dir():
        pytest.skip('repository tools unavailable')
    monkeypatch.syspath_prepend(str(tools))
    import case_stokes as case
    import e1_default as tool

    v, a = np.array(tool.UNIQUE).T
    intensity, _ = tool.mc_reference(tools / 'mc_sza96.csv')
    q, u = np.full(len(v), -.2), np.full(len(v), .3)
    q[-1] -= .026
    u[-1] += .016
    np.savez(tmp_path / 'engine96.npz', vza=v, az=a, piL=intensity)
    np.savez(tmp_path / 'stokes96.npz', vza=v, az=a, I=intensity, Q=q, U=u)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.glob('*.npz')}
    (tmp_path / 'solve.json').write_text(json.dumps(dict(case='e1', config=dict(wavelengths_nm=[450.]), sha256=hashes)))
    header = 'vza_deg,vaa_deg,pi_q_over_e0,se_pi_q_over_e0,pi_u_over_e0,se_pi_u_over_e0,pi_i_over_e0,se_pi_i_over_e0\n'
    rows = ''.join(f'{vv},{aa},-.2,.004,.3,.003,2,.01\n' for vv, aa in reversed(tool.UNIQUE))
    reference = tmp_path / 'polarization.csv'
    reference.write_text(header + rows)
    smartg = tmp_path / 'synthetic.nc'
    smartg.write_bytes(b'synthetic SMART-G file')
    monkeypatch.setitem(case.PUBLISHED, 'e1', hashlib.sha256(smartg.read_bytes()).hexdigest())
    monkeypatch.setattr(case, 'read_smartg', lambda *_: np.tile([1., .5, -.5], (324, 1)))

    def run(*args):
        monkeypatch.setattr(sys, 'argv', ['tool', 'judge', '--out', str(tmp_path), *map(str, args)])
        return tool.main(), json.loads(capsys.readouterr().out)

    status, report = run('--reference', reference)
    scores = report['angles']['96']
    assert status == 1 and set(scores) == {'Q', 'U'}
    assert scores['Q']['worst_signed'] == pytest.approx(-1.3)
    assert scores['U']['worst_signed'] == pytest.approx(.8)
    status, report = run('--sza', 96, '--smartg', smartg)
    assert status == 0 and set(report['angles']['96']) == {'I'}
    assert not report['informational_smartg_96']['Q']['passed']
    status, report = run('--sza', 96, '--smartg', smartg, '--reference', reference)
    assert status == 1 and set(report['angles']['96']) == set('IQU')
    for original in ('.004', '.003'):
        reference.write_text(header + rows.replace(original, '.0041', 1))
        status, report = run('--reference', reference)
        assert status == 2 and '0.20%' in report['reason']
    reference.write_text(header.replace('se_pi_i_over_e0', 'wrong') + rows)
    assert run('--reference', reference)[0] == 2


def test_day_source_routing(tmp_path, monkeypatch, capsys):
    import hashlib

    tools = Path(__file__).resolve().parents[3] / 'tools/iprt_e1'
    if not tools.is_dir():
        pytest.skip('repository tools unavailable')
    monkeypatch.syspath_prepend(str(tools))
    import e1_default as tool

    v, a = np.array(tool.UNIQUE).T
    def single(out, settings, work, source, *, case, szas):
        cfg = json.loads(settings.read_text())
        cfg['wavelengths_nm'] = [450.] if case == 'e1' else [320.]
        step = cfg.get('chi_day_step_deg')
        assert all((s in (30, 60, 80)) == (step == 5) for s in szas)
        arrays = {}
        src = out / 'source.npz'
        np.savez(src, step=float(step or 0))
        sha = hashlib.sha256(src.read_bytes()).hexdigest()
        for sza in szas:
            i = np.ones(len(v))
            for name, values in [('engine', dict(piL=i)), ('stokes', dict(I=i, Q=-i, U=i))]:
                path = out / f'{name}{sza}.npz'
                np.savez(path, vza=v, az=a, **values)
                arrays[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        (out / 'solve.json').write_text(json.dumps(dict(case=case, config=cfg, sha256=arrays,
            source_by_sza={str(s): sha for s in szas})))

    monkeypatch.setattr(tool, 'run', single)
    ref = tmp_path / 'cells.csv'
    ref.write_text('sza_deg,vza_deg,vaa_deg,I,Q,U\n' + ''.join(
        f'{s},{vv},{aa},1,-1,1\n' for s in (80, 87) for vv, aa in tool.UNIQUE))
    for name in ('e1', 'e2'):
        out = tmp_path / name
        args = ['--out', str(out), '--case', name, '--sza', '80', '87']
        monkeypatch.setattr(sys, 'argv', ['tool', 'run', *args])
        assert tool.main() == 0
        monkeypatch.setattr(sys, 'argv', ['tool', 'judge', *args, '--reference', str(ref)])
        assert tool.main() == 0
        origin = json.loads(capsys.readouterr().out)['source_by_sza']
        assert origin['80']['source'] == 'day/source.npz' and origin['87']['source'] == 'source.npz'
        assert origin['80']['sha256'] != origin['87']['sha256']
        (out / 'day/source.npz').write_bytes((out / 'source.npz').read_bytes())
        assert tool.main() == 2 and 'source differs' in capsys.readouterr().out

    def stopped(*args, **kwargs):
        raise RuntimeError('twilight stopped')

    # A rerun that stops in its first half leaves no earlier day record to score.
    monkeypatch.setattr(tool, 'run', stopped)
    monkeypatch.setattr(sys, 'argv', ['tool', 'run', *args])
    with pytest.raises(RuntimeError, match='twilight stopped'):
        tool.main()
    assert json.loads((out / 'day/solve.json').read_text())['status'] == 'incomplete'


def test_day_ladder_candidates_and_missing_runs(tmp_path, monkeypatch):
    tools = Path(__file__).resolve().parents[3] / 'tools/iprt_e1'
    if not tools.is_dir():
        pytest.skip('repository tools unavailable')
    monkeypatch.syspath_prepend(str(tools))
    import ladder

    result = ladder.compare(tmp_path, 'e2')
    assert result['day_candidate_step_deg'] is None and not result['passed']
    assert all(r['status'] == 'UNDECIDED' and 'FileNotFoundError' in r['reason'] for r in result['results'])

    def scores(root, case, a, b, sza):
        ok = not (b in missed and sza == 80)
        return dict(total={k: dict(passed=ok if k == 'U' else True) for k in 'IQU'})

    missed = {'low', 'day2.5'}
    monkeypatch.setattr(ladder, 'compare_angles', scores)
    result = ladder.compare(tmp_path, 'e1')
    assert result['day_candidate_step_deg'] == 2.5 and result['passed']
    missed.add('day1.25')
    assert ladder.compare(tmp_path, 'e1')['day_candidate_step_deg'] == 1.25
    missed.update({'day0.625', 'day0.3125'})
    assert ladder.compare(tmp_path, 'e1')['day_candidate_step_deg'] is None
    missed.clear()
    assert ladder.compare(tmp_path, 'e1')['day_candidate_step_deg'] == 5

    def unmeasured(root, case, a, b, sza):
        if b in ('day0.625', 'day0.3125'):
            raise FileNotFoundError(b)
        return scores(root, case, a, b, sza)

    missed = {'low', 'day2.5'}
    monkeypatch.setattr(ladder, 'compare_angles', unmeasured)
    result = ladder.compare(tmp_path, 'e1')
    assert result['day_candidate_step_deg'] == 2.5 and result['passed']
    missed.add('day1.25')
    result = ladder.compare(tmp_path, 'e1')
    assert result['day_candidate_step_deg'] is None and not result['passed']



def iprt_tools(monkeypatch):
    tools = Path(__file__).resolve().parents[3] / 'tools/iprt_e1'
    if not tools.is_dir():
        pytest.skip('repository tools unavailable')
    monkeypatch.syspath_prepend(str(tools))
    return tools


def synthetic_output(folder, case, szas, q=-.2, **record):
    """Complete engine and stokes files with matching digests, as run writes them."""
    import hashlib

    from e1_layered import UNIQUE

    folder.mkdir(parents=True, exist_ok=True)
    v, a = np.array(UNIQUE, dtype=float).T
    ones = np.ones(len(v))
    digests = {}
    for sza in szas:
        for name, values in [('engine', dict(piL=2 * ones)), ('stokes', dict(I=2 * ones, Q=q * ones, U=0 * ones))]:
            path = folder / f'{name}{sza}.npz'
            np.savez(path, vza=v, az=a, **values)
            digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    config = dict(wavelengths_nm=[450. if case == 'e1' else 320.], **record.pop('config', {}))
    (folder / 'solve.json').write_text(json.dumps(dict(case=case, status='complete', config=config,
                                                       sha256=digests, **record)))


def test_e2_undecided_angle_stays_out_of_the_verdict(tmp_path, monkeypatch, capsys):
    iprt_tools(monkeypatch)
    import case_stokes as case

    synthetic_output(tmp_path / 'day', 'e2', [80], q=0., config=dict(chi_day_step_deg=5.))
    synthetic_output(tmp_path, 'e2', [87])
    ref = tmp_path / 'cells.csv'
    ref.write_text('sza_deg,vza_deg,vaa_deg,I,Q,U\n' + ''.join(
        f'{s},{v},{a},2,-.2,0\n' for s in (80, 87) for v, a in case.UNIQUE))
    assert case.judge_cases(tmp_path, 'e2', None, ref, [80, 87]) == 0
    report = json.loads(capsys.readouterr().out)
    assert set(report['angles']) == {'87'} and not report['undecided_angles']['80']['Q']['passed']
    assert report['source_by_sza']['80']['source'] == 'day/source.npz'
    assert case.judge_cases(tmp_path, 'e2', None, ref, [80]) == 2
    assert 'E_IPRT_DAY_GRID' in json.loads(capsys.readouterr().out)['reason']


def test_day_ladder_per_angle_rule_for_e2(tmp_path, monkeypatch):
    iprt_tools(monkeypatch)
    import ladder

    def scores(root, case, a, b, sza):
        ok = not (b in ladder.DAY_STEPS and sza == 80)
        return dict(total={k: dict(passed=ok) for k in 'IQU'})

    monkeypatch.setattr(ladder, 'compare_angles', scores)
    e2 = ladder.compare(tmp_path, 'e2')
    assert e2['day_rule'] == 'per_angle' and e2['passed'] and e2['day_candidate_step_deg'] is None
    assert e2['day_candidate_by_sza'] == {30: 5, 60: 5, 80: None}
    e1 = ladder.compare(tmp_path, 'e1')
    assert e1['day_rule'] == 'common' and not e1['passed'] and e1['day_candidate_by_sza'][30] == 5
    # An unmeasured 80 degree pair is not a measured failure: the angle stays open and compare gives exit 2.

    def missing(root, case, a, b, sza):
        if b in ladder.DAY_STEPS and sza == 80:
            raise FileNotFoundError('engine80.npz')
        return dict(total={k: dict(passed=True) for k in 'IQU'})

    monkeypatch.setattr(ladder, 'compare_angles', missing)
    e2 = ladder.compare(tmp_path, 'e2')
    assert not e2['passed'] and e2['day_candidate_by_sza'] == {30: 5, 60: 5, 80: None}


def test_ladder_compare_checks_rung_settings_and_s0_source(tmp_path, monkeypatch):
    iprt_tools(monkeypatch)
    import ladder

    s0 = dict(settings=ladder.S0, source_by_sza={'87': 'abc'})
    synthetic_output(tmp_path / 'S0', 'e1', [87], **s0)
    synthetic_output(tmp_path / 'C32', 'e1', [87], **s0)  # S0 output copied into C32
    with pytest.raises(ValueError, match='E_LADDER_GRID'):
        ladder.compare_angles(tmp_path, 'e1', 'S0', 'C32', 87)
    synthetic_output(tmp_path / 'C32', 'e1', [87], settings=ladder.SETTINGS['C32'], solve=dict(reused_source_sha256='old'))
    with pytest.raises(ValueError, match='E_LADDER_SOURCE'):
        ladder.compare_angles(tmp_path, 'e1', 'S0', 'C32', 87)
    synthetic_output(tmp_path / 'C32', 'e1', [87], settings=ladder.SETTINGS['C32'], solve=None)
    with pytest.raises(ValueError, match='E_LADDER_SOURCE'):
        ladder.compare_angles(tmp_path, 'e1', 'S0', 'C32', 87)
    synthetic_output(tmp_path / 'C32', 'e1', [87], settings=ladder.SETTINGS['C32'], solve=dict(reused_source_sha256='abc'))
    reads = []
    verify = ladder.verify_output
    monkeypatch.setattr(ladder, 'verify_output', lambda out, *a, **k: reads.append(out.name) or verify(out, *a, **k))
    assert ladder.compare_angles(tmp_path, 'e1', 'S0', 'C32', 87)['total']['I']['passed']
    assert reads == ['S0', 'C32']  # the S0 record that is scored is also the one the source check uses
    monkeypatch.setattr(ladder, 'verify_output', verify)
    synthetic_output(tmp_path / 'low', 'e1', [30], settings=ladder.SETTINGS['low'])
    synthetic_output(tmp_path / 'P', 'e1', [30], settings=ladder.SETTINGS['P'])
    with pytest.raises(ValueError, match='0-80'):
        ladder.compare_angles(tmp_path, 'e1', 'P', 'low', 30)
    low = dict(chi_refine_deg=[[85., 100.], [0., 80.]])
    synthetic_output(tmp_path / 'low', 'e1', [30], settings=ladder.SETTINGS['low'], config=low)
    synthetic_output(tmp_path / 'P', 'e1', [30], settings=ladder.SETTINGS['P'], config=low)  # low copied into P
    with pytest.raises(ValueError, match='E_LADDER_GRID: P'):
        ladder.compare_angles(tmp_path, 'e1', 'P', 'low', 30)


def test_smartg_judge_runs_through_the_cli(tmp_path, monkeypatch, capsys):
    """judge --smartg scores I, Q and U from the Stokes file; a 1.15.0 folder without it is UNDECIDED with a reason."""
    import hashlib

    iprt_tools(monkeypatch)
    import case_stokes as case
    import e1_default as tool

    reference = tmp_path / 'smartg.nc'
    reference.write_bytes(b'stand-in')
    monkeypatch.setattr(case, 'read_smartg', lambda source, c, sza: np.tile([2., -.2, 0.], (324, 1)))
    out = tmp_path / 'out'
    synthetic_output(out, 'e1', [93])

    def judge():
        monkeypatch.setattr(sys, 'argv', ['tool', 'judge', '--out', str(out), '--smartg', str(reference),
                                          '--sza', '93'])
        return tool.main(), json.loads(capsys.readouterr().out)

    status, report = judge()
    assert status == 2 and 'SMART-G SHA-256 differs' in report['reason']
    monkeypatch.setitem(case.PUBLISHED, 'e1', hashlib.sha256(reference.read_bytes()).hexdigest())
    status, report = judge()
    assert status == 0 and all(report['angles']['93'][k]['passed'] for k in 'IQU')
    with monkeypatch.context() as m:
        m.setattr(case, 'read_smartg', lambda *_: (_ for _ in ()).throw(ImportError('h5py unavailable')))
        status, report = judge()
        assert status == 2 and 'h5py unavailable' in report['reason']
    # As 1.15.0 wrote it: engine93.npz and a record with its hash only.
    (out / 'stokes93.npz').unlink()
    record = json.loads((out / 'solve.json').read_text())
    record['sha256'] = {'engine93.npz': record['sha256']['engine93.npz']}
    (out / 'solve.json').write_text(json.dumps(record))
    status, report = judge()
    assert status == 2 and 'E_IPRT_RUN' in report['reason'] and 'stokes93.npz' in report['reason']


def test_judge_scores_the_bytes_it_hashed(tmp_path, monkeypatch, capsys):
    """A reference replaced after its first read changes neither the scores nor the recorded SHA-256."""
    import hashlib

    iprt_tools(monkeypatch)
    import case_stokes as case
    import e1_default as tool

    v, a = np.array(tool.UNIQUE, dtype=float).T
    np.savez(tmp_path / 'engine93.npz', vza=v, az=a, piL=np.full(324, 2.))
    mc = tmp_path / 'mc.csv'
    mc.write_text('vza_deg,vaa_deg,pi_l_over_e0,se_pi_l_over_e0\n'
                  + ''.join(f'{x},{y},2,.001\n' for x, y in tool.UNIQUE))
    cells = tmp_path / 'cells.csv'
    cells.write_text('sza_deg,vza_deg,vaa_deg,I,Q,U\n' + ''.join(f'87,{x},{y},2,-.2,0\n' for x, y in tool.UNIQUE))
    synthetic_output(tmp_path / 'out', 'e2', [87])
    originals = {p: p.read_bytes() for p in (mc, cells)}
    opened, path_open = [], Path.open

    def replacing_open(self, *args, **kwargs):
        if self in originals:
            if opened.count(self):  # every later read sees I scaled by 1.5
                with open(self, 'w') as f:
                    f.write(originals[self].decode().replace(',2,', ',3,'))
            opened.append(self)
        return path_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', replacing_open)
    assert tool.judge_mc(tmp_path, mc, case='e2', sza=93) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['reference_sha256'] == hashlib.sha256(originals[mc]).hexdigest()
    assert case.judge_cases(tmp_path / 'out', 'e2', None, cells, [87]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['reference_sha256'] == hashlib.sha256(originals[cells]).hexdigest()


def test_judge_reports_malformed_outputs_as_undecided(tmp_path, monkeypatch, capsys):
    """A solve.json that is not an object, and an empty engine file, give exit 2 with a reason, not a traceback."""
    import hashlib

    tools = iprt_tools(monkeypatch)
    import e1_default as tool

    (tmp_path / 'solve.json').write_text('[]')
    assert tool.judge_mc(tmp_path, tools / 'mc_sza96.csv', 'e1', 96) == 2
    report = json.loads(capsys.readouterr().out)
    assert report['verdict'] == 'UNDECIDED' and 'E_IPRT_RUN' in report['reason']
    (tmp_path / 'solve.json').unlink()
    (tmp_path / 'engine96.npz').write_bytes(b'')
    assert tool.judge_mc(tmp_path, tools / 'mc_sza96.csv', 'e1', 96) == 2
    report = json.loads(capsys.readouterr().out)
    assert report['verdict'] == 'UNDECIDED' and 'EOFError' in report['reason']
    # The same empty file recorded in solve.json: the verified bytes are scored, not a second read of the path.
    empty = hashlib.sha256(b'').hexdigest()
    (tmp_path / 'solve.json').write_text(json.dumps(dict(case='e1', config=dict(wavelengths_nm=[450.]),
                                                         sha256={'engine96.npz': empty})))
    import case_stokes

    verify = case_stokes.verify_output

    def swap_after_check(out, *a, **k):  # the path changes after its bytes were verified
        record = verify(out, *a, **k)
        np.savez(out / 'engine96.npz', piL=np.ones(3))
        return record

    monkeypatch.setattr(case_stokes, 'verify_output', swap_after_check)
    assert tool.judge_mc(tmp_path, tools / 'mc_sza96.csv', 'e1', 96) == 2
    report = json.loads(capsys.readouterr().out)
    assert report['verdict'] == 'UNDECIDED' and 'EOFError' in report['reason']
    assert report['engine_sha256'] == empty


def test_stokes_csv_refuses_extra_fields(tmp_path, monkeypatch):
    iprt_tools(monkeypatch)
    import case_stokes as case

    ref = tmp_path / 'cells.csv'
    ref.write_text('sza_deg,vza_deg,vaa_deg,I,Q,U\n' + ''.join(f'93,{v},{a},1,0,0,EXTRA\n' for v, a in case.UNIQUE))
    with pytest.raises(ValueError, match='E_IPRT_CSV'):
        case.csv_cells(ref, 93)


def test_failed_run_records_its_reason(tmp_path, monkeypatch):
    iprt_tools(monkeypatch)
    import case_stokes as case
    import e1_default as tool

    monkeypatch.setattr(tool, 'create', lambda *args, **kwargs: (None, None, None, {}, None, {}))
    monkeypatch.setattr(tool, 'load_source', lambda *args: (_ for _ in ()).throw(ValueError('E_E1_SOURCE: x')))
    settings = tmp_path / 'settings.json'
    settings.write_text('{}')
    (tmp_path / 'x.npz').write_bytes(b'x')
    with pytest.raises(ValueError, match='E_E1_SOURCE'):
        tool.run(tmp_path, settings, tmp_path / 'w', source=tmp_path / 'x.npz')
    assert 'E_E1_SOURCE' in json.loads((tmp_path / 'solve.json').read_text())['reason']
    with pytest.raises(ValueError, match='E_E1_SOURCE'):
        case.verify_output(tmp_path, 'e1', 96)


def test_reused_source_hash_names_the_queried_bytes(tmp_path, monkeypatch):
    """The queried source and reused_source_sha256 come from one read, even if S0 rewrites the file in between."""
    import hashlib

    iprt_tools(monkeypatch)
    import e1_default as tool

    source = tmp_path / 'source.npz'
    source.write_bytes(b'A')
    def load(stream, s, cfg):
        source.write_bytes(b'B')  # a concurrent S0 rerun
        return stream.read()
    monkeypatch.setattr(tool, 'load_source', load)
    host, info = tool.reuse_source(source, None, {})
    assert host == b'A' and info['reused_source_sha256'] == hashlib.sha256(b'A').hexdigest()


def test_readme_commands_produce_the_judged_angles(monkeypatch):
    import shlex

    tools = iprt_tools(monkeypatch)
    import case_stokes as case

    lines = [shlex.split(line) for line in (tools / 'README.md').read_text().splitlines()
             if line.startswith('python tools/iprt_e1/e1_default.py ')]
    def option(words, name, default=None):
        if name not in words:
            return default
        values = []
        for w in words[words.index(name) + 1:]:
            if w.startswith('--'):
                break
            values.append(w)
        return values
    def angles(words):
        return {float(s) for s in option(words, '--sza', case.ANGLES[option(words, '--case', ['e1'])[0]])}
    runs = {(option(w, '--case', ['e1'])[0], option(w, '--out')[0]): w for w in lines if w[2] == 'run'}
    assert option(runs['e1', 'e1_default'], '--day-settings') == ['tools/iprt_e1/day_settings_e1.json']
    for w in lines:
        if w[2] == 'judge':
            key = option(w, '--case', ['e1'])[0], option(w, '--out')[0]
            stamp = angles(w) if '--sza' in w or '--smartg' in w else {96.}
            assert stamp <= angles(runs[key]), w


def test_day_spacings_agree_between_run_and_judge(tmp_path, monkeypatch, capsys):
    iprt_tools(monkeypatch)
    import case_stokes as case
    import e1_default as tool
    import ladder

    assert tuple(ladder.DAY_STEPS.values()) == case.DAY_STEPS_DEG
    for step in case.DAY_STEPS_DEG:
        out = tmp_path / f'{step:g}'
        synthetic_output(out / 'day', 'e1', [30], config=dict(chi_day_step_deg=step))
        assert case.scoring_source(out, 'e1', 30)[1]['chi_day_step_deg'] == step
    settings = tmp_path / 'day.json'
    settings.write_text(json.dumps(dict(chi_day_step_deg=.15625)))
    synthetic_output(tmp_path / 'day', 'e1', [30], config=dict(chi_day_step_deg=5.))  # an earlier complete run
    args = NS(out=tmp_path, work=None, diagnostic_low_chi=False, day_settings=settings, case='e1')
    with pytest.raises(ValueError, match='0.625, 0.3125'):
        tool.run_case(args, [30])
    record = json.loads((tmp_path / 'day' / 'solve.json').read_text())
    assert record['status'] == 'incomplete' and 'E_IPRT_GRID' in record['reason']
    flat = tmp_path / 'flat'  # a day record written straight into out, as the ladder day rungs do
    synthetic_output(flat, 'e1', [30], config=dict(chi_day_step_deg=5.))
    assert case.scoring_source(flat, 'e1', 30)[1]['chi_day_step_deg'] == 5.
    with pytest.raises(ValueError, match='E_IPRT_GRID'):
        tool.run_case(NS(out=flat, work=None, diagnostic_low_chi=False, day_settings=settings, case='e1'), [30])
    with pytest.raises(ValueError, match='E_IPRT_GRID: day settings'):
        case.scoring_source(flat, 'e1', 30)


def test_absorbing_cuda_warm_source(tmp_path):
    pytest.importorskip('cupy')
    state = density.with_layers(base_state(), edges_km=EDGES, air=AIR, absorption_km_inv=.014 * AIR[::-1],
                                absorption_wavelength_nm=450.)
    s, got = solve(tmp_path, state, 'cupy')
    _, expected = solve(tmp_path, state, 'numpy')
    assert {'first0_phase0_W1_direct', 'first0_phase1_W1_direct'} <= set(s.kernel.budget.launch_log['by_kind'])
    for key in expected:
        np.testing.assert_allclose(got[key], expected[key], rtol=1e-3,
                                   atol=1e-6 * np.abs(expected[key]).max(), err_msg=key)


def absorbing_shells():
    return density.build(density.with_layers(base_state(), edges_km=[0., 40., 80.], air=[.5, .1],
                                             absorption_km_inv=[.01, .02], absorption_wavelength_nm=320.))


@pytest.mark.parametrize('method', ['exact', 'table-v1'])
def test_boundary_end_columns_integrate_absorbing_shells(method, monkeypatch):
    from sosfuse2.atmosphere.components import MOLECULAR_COLUMNS

    from sosfuse2.atmosphere.column_settings import ColumnSettings

    columns = ColumnSettings(main_method=method)
    opt = absorbing_shells()
    p, d = np.array([[0., 0., R + 80.]]), np.array([[0., 0., -1.]])
    exact = density.exact_profile_columns(p, d, np.array([80.]), opt)
    np.testing.assert_allclose(exact[0, 1], .01 * 40 + .02 * 40, rtol=1e-12)
    g = dict(p=p[0], d=d, end_columns=np.full((1, 8), 7., 'f4'), edges=np.array([[0., 80.]]))
    endcol, _ = nr.boundary_end_columns(g, {'columns': columns, 'density_optics': dict(opt, old=NS(domain=opt['domain']))}, False)
    np.testing.assert_allclose(endcol[:, list(MOLECULAR_COLUMNS)], exact, rtol=1e-6)


def test_absorbing_shell_profile_matches_the_device():
    prof = np.ones((2, 5), 'f4')
    nr._shell_profile(prof, dict(layer_buffer=density.layer_buffer(absorbing_shells())), np.array([0, 1]))
    np.testing.assert_array_equal(prof, np.float32([[.5, 0, .01, 0, 0], [.1, 0, .02, 0, 0]]))
    plain = density.build(density.with_layers(base_state(), edges_km=[0., 40., 80.], air=[.5, .1]))
    prof = np.ones((2, 5), 'f4')
    nr._shell_profile(prof, dict(layer_buffer=density.layer_buffer(plain)), np.array([0, 1]))
    np.testing.assert_array_equal(prof, np.float32([[.5, 1, 1, 1, 1], [.1, 1, 1, 1, 1]]))


@pytest.mark.parametrize('absorption', [None, [.01, .02]])
def test_air_ratio_beyond_fp32_o4_range_is_refused(absorption):
    extra = {} if absorption is None else dict(absorption_km_inv=absorption, absorption_wavelength_nm=450.)
    # 1e-18 gives a ratio squared of 1e36, finite in FP32; only the chord length of about 2026 km pushes it past.
    with pytest.raises(ValueError, match='E_LAYERS_AIR'):
        density.with_layers(base_state(), edges_km=[0., 40., 80.], air=[1e-18, 1.], **extra)
    # Accepted shells keep a finite FP32 O4 column even on the longest chord, tangent to the inner boundary.
    opt = density.build(density.with_layers(base_state(), edges_km=[0., 40., 80.], air=[5e-18, 1.], **extra))
    half = np.sqrt((R + 80.) ** 2 - (R + 40.) ** 2)
    column = density.exact_profile_columns(np.array([[-half, 0., R + 40.]]), np.array([[1., 0., 0.]]),
                                           np.array([2 * half]), opt)
    assert np.isfinite(column.astype('f4')).all()


def test_integer_wavelength_beyond_float_range_keeps_its_code():
    def make(w):
        return density.with_layers(base_state(), edges_km=[0., 80.], air=[1.], absorption_km_inv=[.01],
                                   absorption_wavelength_nm=w)

    with pytest.raises(ValueError, match='E_LAYERS_WAVELENGTH'):
        make(10 ** 400)
    assert make(10 ** 100) == make(1e100)


def test_absorbing_ray_columns_check_one_edge_vector_per_ray():
    from sosfuse2.rays import ray_columns

    opt = density.build(density.with_layers(base_state(), edges_km=[0., 80.], air=[1.], absorption_km_inv=[.01],
                                            absorption_wavelength_nm=320.))
    p = np.array([[0., 0., R]])
    d = np.array([[0., 0., 1.], [1., 0., 0.]])
    with pytest.raises(ValueError, match='E_COLUMN_RAYS'):
        ray_columns.integrate(p, d, None, optics=opt, edges=np.array([[0., 80.]]))
    for one_row in (np.ma.array([[0., 80.]]), [[0., 80.]]):  # a subclass or a list reuses no edge row either
        with pytest.raises(ValueError, match='E_COLUMN_RAYS'):
            ray_columns.integrate(p, d, None, optics=opt, edges=one_row)
    with pytest.raises(ValueError, match='E_COLUMN_RAYS'):
        ray_columns.integrate(p, d[:, :2], None, optics=opt, edges=np.array([[0., 80.], [0., 80.]]))

    class Rows:  # an array-like edge object that is not an ndarray
        def __getitem__(self, key):
            return np.array([[0., 80.]])[key]

    one_probe = NS(probe=NS(boundaries=lambda p, d: np.array([[0., 80.]])))
    for kw in (dict(old=None, edges=Rows()), dict(old=one_probe, edges=None)):
        with pytest.raises(ValueError, match='E_COLUMN_RAYS'):
            ray_columns.integrate(p, d, kw['old'], optics=opt, edges=kw['edges'])


def test_e1_layered_rejects_duplicate_missing_and_extra_directions(tmp_path, monkeypatch):
    """e1_layered.judge rejects duplicate, missing, extra or length-mismatched directions."""
    import hashlib
    import importlib.util

    path = Path(__file__).resolve().parents[3] / 'tools' / 'iprt_e1' / 'e1_layered.py'
    if not path.is_file():
        pytest.skip('the repository tools are not beside this installation')
    spec = importlib.util.spec_from_file_location('e1_layered_directions', path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    vza, vaa = np.asarray(tool.UNIQUE, float).T
    ref = tmp_path / 'ref.nc'
    ref.write_bytes(b'ref')
    monkeypatch.setattr(tool, 'SMARTG_SHA256', hashlib.sha256(b'ref').hexdigest())
    monkeypatch.setattr(tool, 'smartg', lambda source, sza: np.ones(len(tool.UNIQUE)))
    np.savez(tmp_path / 'engine96.npz', vza=vza, vaa=vaa, piL=np.ones(len(vza)))

    cases = (
        (np.r_[vza[0], vza], np.r_[vaa[0], vaa], np.r_[99.0, np.ones(len(vza))]),  # wrong duplicate before valid row
        (vza[:-1], vaa[:-1], np.ones(len(vza) - 1)),                               # missing direction
        (np.r_[vza, 45.0], np.r_[vaa, 5.0], np.ones(len(vza) + 1)),                # extra direction
        (vza, vaa, np.ones(len(vza) - 1)),                                         # mismatched lengths
    )
    for bv, ba, bp in cases:
        np.savez(tmp_path / 'engine93.npz', vza=bv, vaa=ba, piL=bp)
        with pytest.raises(ValueError, match='E_E1_OUTPUT'):
            tool.judge(tmp_path, ref)


def test_e1_default_preserves_own_source_and_rejects_cross_run_overlap(tmp_path, monkeypatch):
    """Re-querying out/source.npz does not rewrite it, and overlapping inputs across twilight/day stop before any write."""
    import hashlib

    iprt_tools(monkeypatch)
    import case_stokes
    import e1_default as tool

    # Own source.npz in run() is kept intact without rewriting.
    out = tmp_path / 'own'
    out.mkdir()
    settings_path = out / 'settings.json'
    settings_path.write_text('{}')
    src = out / 'source.npz'
    src.write_bytes(b'original-source-bytes')
    orig_sha = hashlib.sha256(b'original-source-bytes').hexdigest()

    vza, az = tool.directions()
    fake_s = NS(
        W=1,
        solar=np.array([1.0]),
        geo=NS(h=np.array([0.0]), chi=np.array([0.0]), query_n=12, monitor_n=12),
        kernel=NS(flags=[], budget=NS(launch_log={}), metrics={}, pool_peaks={}, L=16,
                  stage1_flags=lambda: (), deterministic=False, domain=NS(defines=lambda: ())),
        query=lambda *a, **kw: np.ones((len(vza), 1, 1)),
    )
    monkeypatch.setattr(tool, 'create', lambda *a, **kw: (fake_s, None, None, {'query_n': 12}, None, {}))
    monkeypatch.setattr(tool, 'reuse_source', lambda p, s, cfg: (
        np.zeros((1, 4, 1), 'f4'), dict(reused_source=str(p), reused_source_sha256=orig_sha)
    ))
    monkeypatch.setattr(case_stokes, 'check_frame', lambda *a, **kw: None)
    monkeypatch.setattr(case_stokes, 'write_stokes', lambda o, s, h, sza, *r: (
        (o / f'stokes{sza}.npz').write_bytes(b'stokes') and (o / f'stokes{sza}.npz') or (o / f'stokes{sza}.npz')
    ))
    from sosfuse2.jobs import pipeline_execution
    monkeypatch.setattr(pipeline_execution, 'release_device', lambda *a, **kw: None)

    saved_paths = []
    real_savez = tool.np.savez_compressed

    def tracking_savez(path, *a, **kw):
        saved_paths.append(Path(path))
        return real_savez(path, *a, **kw)

    monkeypatch.setattr(tool.np, 'savez_compressed', tracking_savez)
    tool.run(out, settings_path, tmp_path / 'work', source=src, case='e1', szas=[96])
    assert src not in saved_paths
    assert src.read_bytes() == b'original-source-bytes'
    record = json.loads((out / 'solve.json').read_text())
    assert record['source_by_sza']['96'] == orig_sha

    # Cross-run overlap in run_case(): twilight output would overwrite day's --day-source (or vice versa).
    tw_set = tmp_path / 'tw.json'
    day_set = tmp_path / 'day.json'
    tw_set.write_text('{}')
    day_set.write_text(json.dumps({'chi_day_step_deg': 5}))
    monkeypatch.setattr(tool, 'run', lambda *a, **kw: pytest.fail('run should not start on source overlap'))

    cross1 = tmp_path / 'cross1'
    cross1.mkdir()
    (cross1 / 'source.npz').write_bytes(b'shared-twilight')
    args1 = NS(out=cross1, work=None, diagnostic_low_chi=False, settings=tw_set, day_settings=day_set,
               source=None, day_source=cross1 / 'source.npz', case='e1')
    with pytest.raises(ValueError, match='E_E1_SOURCE'):
        tool.run_case(args1, [80, 96])
    assert not (cross1 / 'solve.json').exists() and not (cross1 / 'day').exists()
    assert (cross1 / 'source.npz').read_bytes() == b'shared-twilight'

    cross2 = tmp_path / 'cross2'
    (cross2 / 'day').mkdir(parents=True)
    (cross2 / 'day' / 'source.npz').write_bytes(b'shared-day')
    args2 = NS(out=cross2, work=None, diagnostic_low_chi=False, settings=tw_set, day_settings=day_set,
               source=cross2 / 'day' / 'source.npz', day_source=None, case='e1')
    with pytest.raises(ValueError, match='E_E1_SOURCE'):
        tool.run_case(args2, [80, 96])
    assert not (cross2 / 'solve.json').exists() and not (cross2 / 'day' / 'solve.json').exists()
    assert (cross2 / 'day' / 'source.npz').read_bytes() == b'shared-day'
