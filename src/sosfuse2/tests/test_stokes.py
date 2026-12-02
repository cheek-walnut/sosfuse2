"""Observer-frame signs and Stokes spectra from a saved packed source."""

import json
import os
import stat
import sys
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from sosfuse2.atmosphere import components, stratosphere
from sosfuse2.jobs import run_storage, walkthrough
from sosfuse2.outputs import radiance_table, stokes
from sosfuse2.precompute import host_cache
from sosfuse2.solve import build
from sosfuse2.solve.build import create_configured
from sosfuse2.solve.configuration import resolve_settings, settings_for


def save_source(folder, s, field, cfg, state):
    run_storage.write_source(folder, [field], s.geo.h, s.geo.chi, np.array(cfg['wavelengths_nm']),
                             physical=components.physics(), optics=components.optics_state(state),
                             contract=dict(state=components.canonical_state(state), settings=cfg, backend='numpy',
                                           anderson_tol=cfg['anderson_tol'], polarization_model='depolarizing'))
    return folder / 'source.npz'


def test_rayleigh_spectra_and_saved_source(tmp_path, monkeypatch):
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    for pool in ('GROUND', 'COLUMN', 'SUN', 'GEOMETRY'):
        monkeypatch.setenv(f'SOSFUSE2_{pool}_WORKERS', '1')
    state = walkthrough.example_state()
    state['parameters'].update(aod550=0., albedo=0., ozone_du=0., no2_du=0., stratosphere_tau550=0.)
    cfg = resolve_settings(settings_for(SimpleNamespace(reduced=True, settings_json=None)), state)
    wl = np.array(cfg['wavelengths_nm'])
    create = partial(create_configured, sun_scale=1)
    monkeypatch.setattr(stokes, 'create_configured', create)
    prepare = tmp_path / 'prepare'
    s, _ = create(prepare / 'prepare_0', cfg, wl, 'numpy', state, geometry_cache=host_cache.default_root())
    field = np.zeros((s.geo.ns, 10 + s.kernel.K, s.W), 'f4')
    views = np.array([[90., 0.], [90., 45.], [35., 50.], [35., -50.]])
    first = stokes.query_stokes(s, field, [0], views)[0, :, 0]

    # Unpolarised sunlight on the horizon. Its transverse components in the observer frame
    # are sx and sz. The Rayleigh dipole coherency matrix is proportional to Id - s s^T.
    el, az = np.deg2rad(views).T
    sx, sz, mu = -np.sin(el) * np.cos(az), -np.sin(az), np.cos(el) * np.cos(az)
    mix = (1 - 0.03) / (1 + 0.03 / 2)
    denom = 1 + mu**2 + 4 * (1 - mix) / (3 * mix)
    np.testing.assert_allclose(first[:, 1] / first[:, 0], (sz**2 - sx**2) / denom, atol=1e-6)
    np.testing.assert_allclose(first[:, 2] / first[:, 0], -2 * sx * sz / denom, atol=1e-6)

    # A diffuse tensor with an xz moment exercises the stored multiple-scattering field.
    field[:, :4, 0] = [1.2e-6, 0.6e-6, 1.4e-6, 0.3e-6]
    total = stokes.query_stokes(s, field, [-3.], views)[0, :, 0]
    interleaved = np.zeros((s.geo.ns, field.shape[1], 2 * s.W), 'f4')
    interleaved[..., ::2] = field
    scalar = sum(s.query(-3., *views.T, field=interleaved, first=f) for f in (True, False))[:, 0, 0]
    np.testing.assert_allclose(total[:, 0], scalar, rtol=1e-6)
    np.testing.assert_allclose(total[2], total[3] * [1, 1, -1], rtol=1e-6)
    np.testing.assert_allclose(total[1], [total[0, 0], -total[0, 2], total[0, 1]], atol=1e-6*scalar[0])

    source = save_source(tmp_path, s, field, cfg, state)
    out = tmp_path / 'stokes.npz'
    argv = ['stokes', '--source', str(source), '--prepare', str(prepare), '--out', str(out), '--sun', '-3']
    for elevation, azimuth in views:
        argv.extend(['--view', str(elevation), str(azimuth)])
    monkeypatch.setattr(sys, 'argv', argv)
    previous = os.umask(0o027)
    try:
        stokes.main()
    finally:
        os.umask(previous)
    assert stat.S_IMODE(out.stat().st_mode) == 0o640
    with np.load(out, allow_pickle=False) as saved:
        assert saved['units'].item() == radiance_table.UNITS
        assert json.loads(str(saved['meta']))['observer_backend'] == 'numpy'
        np.testing.assert_array_equal(saved['relative_azimuth_deg'], views[:, 1])
        actual = np.stack([saved[k][0, :, 0] for k in 'IQU'], axis=-1)
        np.testing.assert_array_equal(actual, total)
        np.testing.assert_allclose(saved['DoLP'], np.hypot(saved['Q'], saved['U']) / saved['I'])
        np.testing.assert_allclose(saved['AoLP_deg'], 0.5 * np.rad2deg(np.arctan2(saved['U'], saved['Q'])))
    with pytest.raises(FileExistsError, match='E_STOKES_OUTPUT_EXISTS'):
        stokes.export_stokes(source, prepare, source, [-3.], views)


def test_replay_with_attach_cache_off(tmp_path, monkeypatch):
    state = walkthrough.example_state()
    state['stratosphere'] = dict(status='enabled')
    state['parameters']['stratosphere_tau550'] = 0.004
    cfg = settings_for(SimpleNamespace(reduced=True, settings_json=None))
    prepare = tmp_path / 'prepare'
    create = partial(create_configured, sun_scale=1)
    monkeypatch.setattr(stokes, 'create_configured', create)
    monkeypatch.setattr(build, 'create_configured', create)
    for pool in ('GROUND', 'COLUMN', 'SUN', 'GEOMETRY'):
        monkeypatch.setenv(f'SOSFUSE2_{pool}_WORKERS', '1')
    monkeypatch.delenv('STRATO_ATTACH_CACHE', raising=False)
    s, _ = create(prepare / 'prepare_0', cfg, np.array(cfg['wavelengths_nm']), 'numpy', state)
    field = np.zeros((s.geo.ns, 10 + 2 * s.kernel.K, s.W), 'f4')
    source = save_source(tmp_path, s, field, cfg, state)

    cwd = tmp_path / 'cwd'
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(stratosphere, '_GEOM_MEMO', {})  # Exercise a cold attach during replay.
    _, suns, el, az = radiance_table.axes(True)
    out = tmp_path / 'stokes.npz'
    monkeypatch.setattr(sys, 'argv', ['stokes', '--source', str(source), '--prepare', str(prepare), '--out', str(out),
                                      '--sun', str(suns[0]), '--view', str(el[0]), str(az[0]), '--attach-cache', 'off'])
    stokes.main()
    assert list(cwd.iterdir()) == []

    states = tmp_path / 'states.json'
    states.write_text(json.dumps(dict(states=[state])))
    table = tmp_path / 'table.npz'
    monkeypatch.setattr(sys, 'argv', ['radiance_table', '--states', str(states), '--id', state['id'],
                                      '--source', str(source), '--prepare', str(prepare), '--out', str(table),
                                      '--backend', 'numpy', '--reduced'])
    radiance_table.main()
    with np.load(out) as spectra, np.load(table) as sky:
        np.testing.assert_allclose(spectra['I'][0, 0], sky['radiance'][0, 0, 0], rtol=1e-6)


def test_output_parent_checked_before_opening_source(tmp_path):
    with pytest.raises(NotADirectoryError, match='E_STOKES_OUTPUT_DIR'):
        stokes.export_stokes(tmp_path / 'absent.npz', tmp_path, tmp_path / 'absent' / 'out.npz', [0], [[90, 0]])


def test_zero_intensity_and_unpolarised_angle():
    degree, angle = stokes.linear_polarisation(np.array([0., 1., 1.]), np.zeros(3), np.array([0., 0., -1.]))
    np.testing.assert_equal(degree, [np.nan, 0., 1.])
    np.testing.assert_equal(angle, [np.nan, np.nan, -45.])
