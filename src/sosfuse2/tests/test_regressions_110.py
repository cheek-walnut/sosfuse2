"""Regression tests for defects fixed before the 1.1.0 release."""

import ast
import errno
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sosfuse2.solve.solver_settings import SolverSettings
from sosfuse2.jobs import cache_pull, cache_store, cache_transfer, cache_units
from sosfuse2.precompute import column_parallel
from sosfuse2.atmosphere.column_settings import ColumnSettings
from sosfuse2.atmosphere import density, tropo_profile
from sosfuse2.checks import reference_checks, testkit
from sosfuse2.outputs import radiance_table, quantized_table
from sosfuse2.tests import (
    test_optical_components,
    test_cache_store,
    test_density_order,
    test_spectral,
    test_strato_precision,
    test_tropo_mie,
)
from sosfuse2.atmosphere.components import canonical_state, optics_state, physics


def test_density_parallel_really_runs_and_matches_serial(monkeypatch):
    monkeypatch.setattr(column_parallel, 'CHUNK', 2)
    monkeypatch.setattr(column_parallel, 'TASK_CHUNKS', 1)
    monkeypatch.setattr(column_parallel, 'MIN_RAYS', 1)
    old = test_optical_components.old_solver()
    old.columns = ColumnSettings(main_method='gl24')
    optics = test_optical_components.atmosphere(True)
    starts = np.array([[0.0, 0.0, 6371.0], [0.0, 0.0, 6381.0]])
    dirs = np.array([[0.0, 0.0, 1.0], [0.2, 0.0, np.sqrt(0.96)], [0.0, 0.0, 1.0], [0.6, 0.0, 0.8]])
    offsets = np.array([0, 2, 4])
    p = starts[np.repeat(np.arange(2), 2)]
    base = old.total_columns(p, dirs, 24)
    expected = density.correct_columns(p, dirs, base, old, optics)
    actual = base.copy()
    assert column_parallel.parallel_columns(actual, 'density', starts, offsets, dirs, old, optics, count=2)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=0)


def test_default_workers_and_column_method():
    from sosfuse2.precompute.preparation_settings import Preparation

    assert column_parallel.workers(Preparation().column_workers) == column_parallel.default_workers()
    assert ColumnSettings().main_method == 'table-v1'


@pytest.mark.parametrize('name', ['identity.json', 'source_height.json'])
def test_endpoint_metadata_conflict_does_not_publish_packed(tmp_path, name):
    stage, root = tmp_path / 'stage', tmp_path / 'mirror'
    key = test_cache_store.endpoints(stage, 'a' * 20)
    old = test_cache_store.put(root, key + '/' + name, 'different')
    unit = cache_units.Unit(key, 'endpoints', [])
    assert cache_pull.publish(unit, stage, root) == 'E_CACHE_CONFLICT'
    assert old.read_text() == 'different'
    assert not (root / key / 'packed').exists()


def test_endpoint_identical_existing_metadata_is_safe(tmp_path):
    stage, root = tmp_path / 'stage', tmp_path / 'mirror'
    key = test_cache_store.endpoints(stage, 'a' * 20)
    for name in ('identity.json', 'source_height.json'):
        test_cache_store.put(root, key + '/' + name, (stage / key / name).read_bytes())
    assert cache_pull.publish(cache_units.Unit(key, 'endpoints', []), stage, root) == 'published'
    assert (root / key / 'packed/complete.json').is_file()


def test_link_error_never_overwrites_racing_writer(tmp_path, monkeypatch):
    source, dest = tmp_path / 'source', tmp_path / 'target'
    source.write_text('download')

    def race(src, dst):
        Path(dst).write_text('other writer')
        raise OSError(errno.EPERM, 'hard links unsupported')

    monkeypatch.setattr(cache_pull.os, 'link', race)
    with pytest.raises(OSError) as error:
        cache_pull._link(source, dest)
    assert error.value.errno == errno.EPERM
    assert dest.read_text() == 'other writer'
    assert source.read_text() == 'download'


@pytest.mark.parametrize(
    'args',
    [
        ('--flagsets', 'C3_typo'),
        ('--flagsets', 'C3,C3_typo'),
        ('--flagsets', ''),
        ('--fixtures', 'FX-C3,missing'),
        ('--fixtures', ''),
    ],
)
def test_reference_checks_refuses_unknown_selection(tmp_path, args):
    out = tmp_path / 'reference_checks'
    assert reference_checks.main(['--precheck', '--out', str(out), *args]) == 2
    report = json.loads((out / 'reference_checks.json').read_text())
    assert report['code'] == 'E_CHECK_CONFIG'
    assert not report['fixtures']


def test_reference_checks_refuses_empty_selection():
    with pytest.raises(reference_checks.CheckError, match='E_CHECK_CONFIG'):
        reference_checks.selected({'fixtures': {}}, SimpleNamespace(flagsets=None, fixtures=None))


@pytest.mark.parametrize('absolute', [False, True])
def test_extra_source_file_is_work_root_relative(tmp_path, monkeypatch, absolute):
    from sosfuse2.jobs import run_metadata
    from sosfuse2.jobs.extra_elevations import CheckedSource, DerivedTable

    work = tmp_path if absolute else Path('work')
    args = SimpleNamespace(
        work_root=work, reduced=True, backend='numpy', id='test', polarization_model='depolarizing',
        threads=1, attempt=1, group=1, batch=1,
    )
    kernel = SimpleNamespace(deterministic=True, flags=(), block_size=128, profile_n=161)
    inputs = SimpleNamespace(
        name='extra', state=dict(parameters={}), cfg=dict(anderson_tol=0.001), optics={}, hashes={},
        derived={}, numerical_environment={}, run_inputs={}, signature='derived-id', gpu=None,
    )
    source = CheckedSource(
        work / 'tmp' / 'job' / 'source.npz', meta=dict(signature='source-id'), sha256='file-hash', optical_meta={}
    )
    rows = DerivedTable(
        np.zeros((1, 1, 1, 1)), None, SimpleNamespace(kernel=kernel, geo=SimpleNamespace(h=np.array([0.]))), source,
        table_density={}, create_seconds=0, query_seconds=0,
    )
    monkeypatch.setattr(run_metadata, 'grid_metadata', lambda *args: {})
    record = run_metadata.derived(inputs, args, rows, {}, {}, 0)
    assert record['source_file'] == 'tmp/job/source.npz'
    assert record['source_sha256'] == 'file-hash'
    assert record['source_signature'] == 'source-id'


def _source_fixture(path):
    state = {'id': 'one', 'parameters': {'ozone_du': 280.0, 'aod550': 0.15, 'o4': False}}
    settings = dict(nr=4, nchi=10, nmu=1, nphi=2, path_n=4, L=32, interpolation='log', observer_km=0.1)  # the selftest grid
    settings.update(view_shape=[4, 6], solar_elevation_deg=[-3., -6.])
    solver = SimpleNamespace(fuse_state=state, geo=SimpleNamespace(h=np.array([0.0]), chi=np.array([0.0])))
    arrays = dict(
        source=np.ones((1, 571, 1), 'f4'),
        h=solver.geo.h,
        chi=solver.geo.chi,
        wavelength_nm=[550.0],
        physics=np.array(json.dumps(physics())),
        optics_state=np.array(json.dumps(optics_state(state))),
    )
    record = dict(
        state=canonical_state(state), settings=dict(settings), anderson_tol=0.001, backend='numpy', polarization_model='depolarizing'
    )
    np.savez(path, **arrays, source_record=np.array(json.dumps(record)))
    return solver, settings, arrays, record


def test_source_record_rejects_wrong_state_settings_and_missing(tmp_path, monkeypatch):
    for name in ('SOSFUSE2_KERNEL_FLAGS', 'SOSFUSE2_BLOCK_SIZE'):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / 'source.npz'
    solver, settings, arrays, record = _source_fixture(path)
    assert radiance_table.load_source(path, solver, [550.0], cfg=settings, backend='numpy', solver_settings=SolverSettings()).shape == (1, 571, 1)
    for key, value in [('ozone_du', 600.0), ('aod550', 0.4)]:
        changed = json.loads(json.dumps(solver.fuse_state))
        changed['parameters'][key] = value
        with pytest.raises(ValueError, match='E_SOURCE_RECORD'):
            radiance_table.load_source(
                path, SimpleNamespace(fuse_state=changed, geo=solver.geo), [550.0], cfg=settings, backend='numpy', solver_settings=SolverSettings()
            )
    with pytest.raises(ValueError, match='E_SOURCE_RECORD'):
        radiance_table.load_source(path, solver, [550.0], cfg=dict(settings, nphi=64), backend='numpy', solver_settings=SolverSettings())
    with pytest.raises(ValueError, match='E_SOURCE_RECORD'):
        radiance_table.load_source(path, solver, [550.0], cfg=settings, backend='cupy', solver_settings=SolverSettings())
    assert radiance_table.load_source(
        path, solver, [550.0], cfg=settings, backend='numpy', full_settings=True, solver_settings=SolverSettings()
    ).shape == (1, 571, 1)
    with pytest.raises(ValueError, match='E_SOURCE_RECORD'):
        radiance_table.load_source(
            path,
            solver,
            [550.0],
            cfg=dict(settings, spectral={'mode': 'different'}),
            backend='numpy',
            full_settings=True, solver_settings=SolverSettings(),
        )
    record['settings']['spectral'] = {'mode': 'different'}
    np.savez(path, **arrays, source_record=np.array(json.dumps(record)))
    with pytest.raises(ValueError, match='E_SOURCE_RECORD'):
        radiance_table.load_source(path, solver, [550.0], cfg=settings, backend='numpy', solver_settings=SolverSettings())
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match='E_SOURCE_RECORD: source record missing'):
        radiance_table.load_source(path, solver, [550.0], cfg=settings, backend='numpy', solver_settings=SolverSettings())


@pytest.mark.parametrize('name, sibling', [('table.npz', False), ('sky.npz', False), ('sky.npz', True)])
def test_table_fast_cli_writes_current_physics_for_q16(tmp_path, monkeypatch, name, sibling):
    path = tmp_path / name
    if sibling:
        (tmp_path / 'table.npz').touch()
        (tmp_path / 'meta.json').write_text('{}')
    source = tmp_path / 'source.npz'
    solver, settings, _, _ = _source_fixture(source)
    states = tmp_path / 'states.json'
    states.write_text(json.dumps({'states': [solver.fuse_state]}))
    monkeypatch.setattr(radiance_table, 'build_solver', lambda *args: (solver, {}, settings))
    monkeypatch.setattr(
        radiance_table, 'make_table', lambda s, f, hs, el, az, *args: (np.arange(1, 49, dtype='f4').reshape(2, 4, 6, 1), [])
    )
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'table_fast',
            '--id',
            'one',
            '--states',
            str(states),
            '--source',
            str(source),
            '--prepare',
            str(tmp_path / 'prepare'),
            '--out',
            str(path),
            '--backend',
            'numpy',
            '--reduced',
        ],
    )
    radiance_table.main()
    sidecar = tmp_path / ('meta.json' if name == 'table.npz' else 'sky.npz.meta.json')
    assert json.loads(sidecar.read_text())['optics_state'] == optics_state(solver.fuse_state)
    quantized_table.save(path, tmp_path / 'q.npz')
    header = quantized_table.load(tmp_path / 'q.npz')['header']
    assert header['physics'] == physics() and header['optics_state'] == optics_state(solver.fuse_state)
    assert quantized_table.round_trip(path, tmp_path / 'q.npz')['max_rel'] <= quantized_table.MAX_REL


def test_spectral_child_forwards_state():
    node = next(
        n for n in ast.walk(ast.parse(test_spectral.CHILD)) if isinstance(n, ast.FunctionDef) and n.name == 'patched'
    )
    calls = []

    def original(b, w, state):
        calls.append((b, w, state))
        return {'solar': np.ones(3), 'ozone': np.ones(3)}

    scope = {'orig': original, 'kind': 'E', 'k': 1}
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<child>', 'exec'), scope)
    result = scope['patched']('band', [550.0], {'state': 1})
    assert calls == [('band', [550.0], {'state': 1})] and result['solar'][1] == 2


def test_strato_host_occupancy_model():
    from sosfuse2.tests.test_strato_parallel_host import occupancy_tests

    report = occupancy_tests()
    assert report['pass_'] and report['remaining_C3_STRATO_bytes'] == 101376 - 40440


@pytest.mark.skipif(shutil.which('clang++') is None, reason='clang++ required')
def test_density_native_uses_all_three_profile_columns(tmp_path):
    native = test_density_order.compile_native(tmp_path)
    optics = test_optical_components.atmosphere(True)
    table = optics['table'].astype('f4')
    h = np.array([0.0, 12.3, 80.0], 'f4')
    actual = np.array([[native.profile_c(float(x), table.ctypes.data, k) for k in range(3)] for x in h], 'f4')
    np.testing.assert_allclose(actual, density.interpolate32(h, table), rtol=1e-6, atol=0)
    p, d = np.array([0.0, 0.0, 6371.0]), np.array([0.0, 0.0, 1.0])
    basis, dlocal = np.eye(3, dtype='f4'), np.array([0.0, 0.0, 1.0], 'f4')
    heights, chi = np.array([0.0, 80.0], 'f4'), np.array([0.0, np.pi], 'f4')
    sun = np.zeros((2, 2, 5), 'f4')
    output = np.empty(4, 'f4')
    native.sample_c(
        p.ctypes.data,
        d.ctypes.data,
        basis.ctypes.data,
        dlocal.ctypes.data,
        0.0,
        1.0,
        1,
        0.5,
        1.0,
        heights.ctypes.data,
        len(heights),
        chi.ctypes.data,
        len(chi),
        1.2,
        heights.ctypes.data,
        len(heights),
        sun.ctypes.data,
        2,
        table.ctypes.data,
        3,
        float(optics['air_surface']),
        output.ctypes.data,
    )
    from sosfuse2.backends.numpy_reference import profile_at

    expected = profile_at(output[:1], dict(height=np.float32(1.2), density_optics=optics))[0, :3]
    np.testing.assert_allclose(output[1:], expected, rtol=1e-6, atol=0)


@pytest.mark.skipif(shutil.which('clang++') is None, reason='clang++ required')
@pytest.mark.parametrize('waves', [1, 15])
def test_strato_native_lut_has_full_allocation_and_exact_path(tmp_path, waves):
    from sosfuse2.foundation import paths

    root = paths.PKG  # the package directory: kernel.cu, assets/kernel_C2_strato_base.cu
    coeff = np.zeros((33, waves), 'f4')
    coeff[0] = 1.0
    coeff[1] = 0.1
    mu = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], 'f4')
    exact = test_strato_precision.NativePhase(root, waves, 'exact', tmp_path)
    lut = test_strato_precision.NativePhase(root, waves, 'lut', tmp_path)
    assert lut.bins == 16384 and exact.bins == 0
    np.testing.assert_allclose(
        exact.evaluate(mu, coeff), test_strato_precision.numpy_phase(mu, coeff), rtol=1e-6, atol=0
    )
    np.testing.assert_allclose(
        lut.evaluate(mu, coeff), test_strato_precision.numpy_lut(mu, coeff, 16384), rtol=1e-6, atol=0
    )


def test_tropo_fp32_overflow_rejected_and_normal_profile_unchanged():
    state = dict(parameters=dict(aod550=0.15), troposphere_profile=dict(status='enabled', model='two_layer'))
    normal = tropo_profile.build(state)
    assert np.isfinite(tropo_profile.profile32([0.0, 1.0, 1.5, 2.0], normal['kernel'])).all()
    state['troposphere_profile']['ft_scale_height_km'] = 0.005
    with pytest.raises(ValueError, match='E_TROPO_PROFILE_FP32'):
        tropo_profile.build(state)


@pytest.mark.parametrize('requested', [[], ['--static']])
def test_tropo_mie_empty_or_unavailable_check_fails(tmp_path, monkeypatch, requested):
    monkeypatch.setattr(test_tropo_mie, 'ROOT', None)
    monkeypatch.setattr(sys, 'argv', ['test_tropo_mie', '--out', str(tmp_path), *requested])
    with pytest.raises(SystemExit) as exc:
        test_tropo_mie.main()
    assert exc.value.code == 1
    assert json.loads((tmp_path / 'tropo_mie_tests.json').read_text())['pass_'] is False
    assert test_tropo_mie.judge([])['pass_'] is False


def test_tropo_mie_static_uses_package_import(tmp_path):
    script = '''
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
from sosfuse2.tests import test_tropo_mie as t
t.ROOT = Path(sys.argv[2])
with patch.object(t.shutil, 'which', return_value='tool'), patch.object(t, 'base_ref', return_value='base'), \\
     patch.object(t.subprocess, 'check_output', return_value=''), patch.object(t, 'preprocess', return_value=(0, '', '')), \\
     patch.object(t.itertools, 'product', return_value=[]):
    assert 'mie_preprocess' in t.static(t.ROOT)
'''
    result = subprocess.run(
        [sys.executable, '-B', '-I', '-c', script, str(Path(test_tropo_mie.__file__).parents[2]), str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(('energy_ok', 'full_ok'), [(True, True), (False, True), (True, False)])
def test_strato_v3_affects_overall_verdict(tmp_path, monkeypatch, energy_ok, full_ok):
    """Catch missing V1 outputs or a V1 or V3 failure lost from the CLI verdict."""
    from sosfuse2.checks import stratosphere_checks as v, validate

    baseline = tmp_path / 'baseline'
    baseline.mkdir()
    np.savez(baseline / 'selftest_values.npz', radiance=[1.0])
    np.savez(baseline / 'full_35_values.npz', single=[2.0])
    source = tmp_path / 'source.npz'

    def full_queries(out, backend, block_size, full_source, settings=None):
        assert (backend, full_source) == ('numpy', source)
        np.savez(out / 'full_35_values.npz', single=[2.0 if full_ok else 3.0])

    def reduced(out, backend, block_size, settings=None):
        np.savez(out / 'selftest_values.npz', radiance=[1.0])

    monkeypatch.setattr(v, '_configure_process', lambda: None)
    monkeypatch.setattr(validate, 'full_queries', full_queries)
    monkeypatch.setattr(validate, 'reduced', reduced)
    monkeypatch.setattr(v, 'thin_case', lambda *args: ({'pass_': True}, None, None, None))
    monkeypatch.setattr(v, 'energy', lambda: {'source_integral_pass_': energy_ok})
    monkeypatch.setattr(v, 'additivity', lambda *args: {'pass_': True})
    monkeypatch.setattr(v, 'profile_grid', lambda *args: {'pass_': True})
    monkeypatch.setattr(v.json, 'load', lambda f: {'checks': {'sample': {'pass_': True}}})
    monkeypatch.setattr(
        sys, 'argv', ['stratosphere_checks', '--out', str(tmp_path / 'out'), '--baseline', str(baseline),
                      '--full-source', str(source), '--skip-timing']
    )
    report = v.main()
    assert report['V1']['pass_'] is full_ok
    assert report['local_numeric_pass_'] is (energy_ok and full_ok)


def test_strato_v1_without_full_source_still_reports(tmp_path, monkeypatch):
    """A missing full source fails V1 with its reason; the CLI still runs the other checks and returns a report."""
    from sosfuse2.checks import stratosphere_checks as v, validate

    baseline = tmp_path / 'baseline'
    baseline.mkdir()
    np.savez(baseline / 'selftest_values.npz', radiance=[1.0])
    np.savez(baseline / 'full_35_values.npz', single=[2.0])

    def full_queries(out, backend, block_size, full_source, settings=None):
        raise RuntimeError('E_FULL_SOURCE_INPUT: set --full-source or SOSFUSE2_FULL_SOURCE')

    monkeypatch.delenv('SOSFUSE2_FULL_SOURCE', raising=False)
    monkeypatch.setattr(v, '_configure_process', lambda: None)
    monkeypatch.setattr(validate, 'full_queries', full_queries)
    monkeypatch.setattr(validate, 'reduced', lambda out, backend, block_size, settings=None: None)
    monkeypatch.setattr(v, 'thin_case', lambda *args: ({'pass_': True}, None, None, None))
    monkeypatch.setattr(v, 'energy', lambda: {'source_integral_pass_': True})
    monkeypatch.setattr(v, 'additivity', lambda *args: {'pass_': True})
    monkeypatch.setattr(v, 'profile_grid', lambda *args: {'pass_': True})
    monkeypatch.setattr(v.json, 'load', lambda f: {'checks': {'sample': {'pass_': True}}})
    monkeypatch.setattr(
        sys, 'argv', ['stratosphere_checks', '--out', str(tmp_path / 'out'), '--baseline', str(baseline), '--skip-timing']
    )
    report = v.main()
    assert report['V1']['pass_'] is False
    assert report['V1']['reason'].startswith('E_FULL_SOURCE_INPUT')
    assert report['V2'] == {'pass_': True} and report['local_numeric_pass_'] is False
    assert not list((tmp_path / 'out' / 'val_zero').glob('*.npz'))


def test_common_geometry_identity_tracks_endpoint_sources(tmp_path, monkeypatch):
    from sosfuse2.precompute import endpoint_identity as gc

    original_root = gc.ROOT
    for name in gc.UPSTREAM:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((original_root / name).read_bytes())
    monkeypatch.setattr(gc, 'ROOT', tmp_path)
    solver = SimpleNamespace(geo=SimpleNamespace(h=np.array([0.0, 80.0]), chi=np.array([0.0, 1.0]), cfg={}))
    solver.ctx = SimpleNamespace(columns=ColumnSettings())
    content, baseline = gc.identity(solver)
    for name in (
        'rays/ray_columns.py',
        'atmosphere/density.py',
        'atmosphere/components.py',
        'solve/ray_geometry_parallel.py',
        'precompute/column_parallel.py',
        'jobs/run_state.py',
    ):
        target = tmp_path / name
        before = target.read_bytes()
        assert 'sosfuse2/' + name in content['files']
        target.write_bytes(before + b'\nIDENTITY_PROBE = 1\n')
        assert gc.identity(solver)[1] != baseline
        target.write_bytes(before)
    assert gc.identity(solver)[1] == baseline


@pytest.mark.parametrize(
    'stored,requested',
    [
        (np.arange(45.0), np.arange(15.0)),
        (np.array([550.0]), np.full(15, 550.0)),
        (np.full((1, 15), 550.0), np.full(15, 550.0)),
        (np.arange(15.0), np.arange(15.0) + 1),
    ],
)
def test_source_wavelength_shape_and_values_are_checked(tmp_path, stored, requested):
    path = tmp_path / 'source.npz'
    solver, settings, arrays, record = _source_fixture(path)
    arrays['wavelength_nm'] = stored
    np.savez(path, **arrays, source_record=np.array(json.dumps(record)))
    with pytest.raises(ValueError, match='^E_SOURCE_WAVELENGTH$'):
        radiance_table.load_source(path, solver, requested, cfg=settings, backend='numpy', solver_settings=SolverSettings())


def _multispectral_source(tmp_path, monkeypatch, count, block_size=128, strato=False, export_first_order=False):
    from sosfuse2.foundation import paths
    from sosfuse2.jobs import run_state as run

    for name in ('SOSFUSE2_KERNEL_FLAGS', 'SOSFUSE2_BLOCK_SIZE'):
        monkeypatch.delenv(name, raising=False)
    if block_size != 128:
        monkeypatch.setenv('SOSFUSE2_BLOCK_SIZE', str(block_size))
    state = next(s for s in json.loads((paths.ASSETS / 'states_v1.json').read_text())['states'] if s.get('runnable'))
    if strato:
        state['stratosphere']['status'] = 'enabled'
        state['parameters']['stratosphere_tau550'] = 0.01
    raw = dict(view_shape=[1, 2], solar_elevation_deg=[-3.0, -6.0])
    if export_first_order:
        raw.update(export_first_order=True)
    if count != 45:
        raw.update(wavelengths=count, spectral_mode='band')

    class SettingsFile:
        def read_text(self):
            return json.dumps(raw)

    cfg = run.resolve_settings(run.settings_for(SimpleNamespace(reduced=False, settings_json=SettingsFile())), state)
    h, chi = np.array([0.0]), np.array([0.0])
    values = np.arange(1, count + 1, dtype='f4')
    arrays = dict(
        source=np.tile(values, (1, 12 if strato else 11, 1)),
        h=h,
        chi=chi,
        wavelength_nm=cfg['wavelengths_nm'],
        physics=np.array(json.dumps(physics())),
        optics_state=np.array(json.dumps(optics_state(state))),
    )
    record = dict(state=canonical_state(state), settings=cfg, anderson_tol=cfg['anderson_tol'], backend='cupy', polarization_model='depolarizing')
    path = tmp_path / 'source.npz'
    np.savez(path, **arrays, source_record=np.array(json.dumps(record)))
    return state, cfg, arrays, record, path


def test_replay_refuses_optics_replaced_between_wavelength_chunks(tmp_path, monkeypatch):
    import hashlib
    from sosfuse2.solve import build

    state, cfg, arrays, record, source = _multispectral_source(tmp_path, monkeypatch, 31, strato=True)
    table = tmp_path / 'optics.json'
    table.write_bytes(b'original')
    state['stratosphere']['optics_table'] = str(table)
    key = 'external/stratosphere/optics.json'
    record.update(state=canonical_state(state), external_optics_sha256={key: hashlib.sha256(b'original').hexdigest()})
    np.savez(source, **arrays, source_record=json.dumps(record))


    def create(output, cfg_arg, waves, backend, state, block, *, geometry_cache, settings):
        return SimpleNamespace(W=len(waves), fuse_state=state,
                               geo=SimpleNamespace(h=arrays['h'], chi=arrays['chi'], ns=1),
                               kernel=SimpleNamespace(K=1, constants={}, device_constants={}),
                               strato=dict(meta=dict(optics_sha256=hashlib.sha256(table.read_bytes()).hexdigest()))), None

    def query(s, field, hs, el, az, *args):
        assert table.read_bytes() == b'original'
        table.write_bytes(b'replacement')
        return np.zeros((len(hs), len(el), len(az), s.W), 'f4'), []

    monkeypatch.setattr(build, 'create_configured', create)
    monkeypatch.setattr(radiance_table, 'make_table', query)
    with pytest.raises(ValueError, match='E_SOURCE_OPTICS'):
        radiance_table.restored_table(
            source, state, cfg, tmp_path, 'cupy', 1, 1, lambda message: None, settings=SolverSettings()
        )
    assert table.read_bytes() == b'replacement'


def test_restored_source_rejects_changed_settings_and_shape(tmp_path, monkeypatch):
    state, cfg, arrays, record, path = _multispectral_source(tmp_path, monkeypatch, 45)
    assert radiance_table.restored_settings(path, state, False, 'cupy', settings=SolverSettings()) == cfg
    with pytest.raises(ValueError, match='E_SOURCE_RECORD'):
        radiance_table.restored_settings(path, state, False, 'numpy', settings=SolverSettings())
    bad_record = json.loads(json.dumps(record))
    bad_record['settings']['spectral']['asset_sha256'] = 'changed'
    np.savez(path, **arrays, source_record=np.array(json.dumps(bad_record)))
    with pytest.raises(ValueError, match='E_SOURCE_RECORD'):
        radiance_table.restored_settings(path, state, False, 'cupy', settings=SolverSettings())
    arrays['wavelength_nm'] = arrays['wavelength_nm'][:-1]
    np.savez(path, **arrays, source_record=np.array(json.dumps(record)))
    with pytest.raises(ValueError, match='E_SOURCE_WAVELENGTH'):
        radiance_table.restored_settings(path, state, False, 'cupy', settings=SolverSettings())


def test_restored_source_rejects_field_shape_before_slicing(tmp_path, monkeypatch):
    from sosfuse2.solve import build

    state, cfg, arrays, record, path = _multispectral_source(tmp_path, monkeypatch, 45)
    arrays['source'] = arrays['source'][..., :-1]
    np.savez(path, **arrays, source_record=np.array(json.dumps(record)))

    def create(output, cfg_arg, waves, backend, state, block_size, *, geometry_cache, settings):
        return SimpleNamespace(
            W=len(waves),
            geo=SimpleNamespace(h=arrays['h'], chi=arrays['chi'], ns=1),
            kernel=SimpleNamespace(K=1),
            fuse_state=state,
        ), {}

    monkeypatch.setattr(build, 'create_configured', create)
    with pytest.raises(ValueError, match='E_SOURCE_SHAPE'):
        radiance_table.restored_table(
            path, state, cfg, tmp_path / 'prepare', 'cupy', 1, 1, lambda message: None, settings=SolverSettings()
        )


@pytest.mark.parametrize(
    'count,block_size,strato', [(45, 128, False), (31, 128, False), (15, 128, False), (45, 256, False), (45, 128, True)]
)
def test_multispectral_sources_replay_and_batch_preview(tmp_path, monkeypatch, count, block_size, strato):
    from sosfuse2.jobs import run_storage, tables_from_sources as batch
    from sosfuse2.solve import build
    from sosfuse2.outputs import pack_state as pm

    state, cfg, arrays, _, source = _multispectral_source(tmp_path, monkeypatch, count, block_size, strato)
    seen = []

    def create(output, cfg_arg, waves, backend, state, requested_block, *, geometry_cache, settings):
        assert cfg_arg == cfg and backend == 'cupy' and requested_block == block_size
        seen.append(np.array(waves))
        kernel = SimpleNamespace(K=1, constants={}, device_constants={})
        optics = (
            dict(meta=dict(stratosphere_tau550=0.01, optics_table='test', optics_sha256='f' * 64)) if strato else None
        )
        return SimpleNamespace(
            W=len(waves),
            geo=SimpleNamespace(h=arrays['h'], chi=arrays['chi'], ns=1),
            kernel=kernel,
            fuse_state=state,
            strato=optics,
        ), {}

    def make(solver, field, hs, el, az, *args):
        np.testing.assert_array_equal(solver.ms[..., ::2], field)
        assert np.all(solver.ms[..., 1::2] == 0)
        return np.broadcast_to(field[0, 0], (len(hs), len(el), len(az), solver.W)).copy(), []

    monkeypatch.setattr(build, 'create_configured', create)
    monkeypatch.setattr(radiance_table, 'make_table', make)
    rendered = []

    def save(path, rgb):
        rendered.append(np.array(rgb))
        path.write_bytes(b'preview')

    monkeypatch.setattr(
        pm,
        'render_functions',
        lambda: dict(
            Y=np.array([0.2126, 0.7152, 0.0722]),
            projection=lambda *args: None,
            project=lambda pano, projection: pano,
            central=lambda projected: (None, 1.0),
            tone=lambda rgb, k: rgb,
            save_png=save,
        ),
    )
    real_pack = pm.pack_state
    monkeypatch.setattr(
        pm, 'pack_state', lambda out, pack, compression, started=None: real_pack(out, pack, 'gzip', started=started)
    )

    args = SimpleNamespace(reduced=False, backend='cupy', group=1, batch=2, threads=1, run_inputs={})
    assert batch.process(tmp_path, 'state', source, state, args, lambda message: None, SolverSettings(), {}).startswith(
        'done '
    )
    meta = json.loads((tmp_path / 'out/state/meta.json').read_text())
    assert meta['source_file'] == str(source.relative_to(tmp_path))
    with tarfile.open(tmp_path / 'pack/state.tar.gz') as archive:
        assert json.load(archive.extractfile('meta.json'))['source_file'] == str(source.relative_to(tmp_path))
    assert meta['stratosphere']['status'] == ('enabled' if strato else 'disabled')
    assert meta['parameters_computed']['stratosphere_tau550'] == (0.01 if strato else 0.0)
    assert meta['unsupported_parameters'] == []
    with np.load(tmp_path / 'out/state/table.npz') as table:
        np.testing.assert_array_equal(table['radiance'][0, 0, 0], arrays['source'][0, 0])
        np.testing.assert_array_equal(table['wavelength_nm'], np.asarray(cfg['wavelengths_nm'], 'f4'))
    assert len(seen) == (count + 14) // 15 and all(len(chunk) == 15 for chunk in seen)
    if count % 15:
        assert np.all(seen[-1][count % 15 :] == seen[-1][count % 15 - 1])
    assert (tmp_path / 'pack/state.tar.gz').is_file() and len(rendered) == 2
    common_previews = list(rendered)
    assert (
        batch.process(tmp_path, 'state', source, state, args, lambda message: None, SolverSettings(), {})
        == 'packed-existing'
    )
    for first, repacked in zip(common_previews, rendered[2:]):
        np.testing.assert_array_equal(first, repacked)
    monkeypatch.setattr(pm, 'previews', pm.previews)
    run_storage.enable_spectral_previews(pm)
    pm.previews(tmp_path / 'out/state')
    for common, production in zip(common_previews, rendered[4:]):
        np.testing.assert_array_equal(common, production)
    states = tmp_path / 'states.json'
    states.write_text(json.dumps({'states': [state]}))
    out = tmp_path / 'cli/table.npz'
    out.parent.mkdir()
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'table_fast',
            '--id',
            state['id'],
            '--states',
            str(states),
            '--source',
            str(source),
            '--prepare',
            str(tmp_path / 'prepare'),
            '--out',
            str(out),
            '--backend',
            'cupy',
        ],
    )
    radiance_table.main()
    with np.load(out) as table:
        np.testing.assert_array_equal(table['radiance'][0, 0, 0], arrays['source'][0, 0])


@pytest.mark.parametrize(
    'platform,flags', [('darwin', ['-dynamiclib']), ('linux', ['-shared', '-fPIC', '-nostdinc++'])]
)
def test_host_harness_link_flags(tmp_path, monkeypatch, platform, flags):
    commands = []

    class StopCompile(Exception):
        pass

    def capture(command, **kwargs):
        commands.append(command)
        raise StopCompile

    monkeypatch.setattr(sys, 'platform', platform)
    monkeypatch.setattr(subprocess, 'run', capture)
    with pytest.raises(StopCompile):
        test_density_order.compile_native(tmp_path)
    for flag in ('-dynamiclib', '-shared', '-fPIC', '-nostdinc++'):
        assert (flag in commands[0]) == (flag in flags)


def test_batch_failure_status_and_continue(tmp_path, monkeypatch, capsys):
    from sosfuse2.jobs import tables_from_sources as batch

    states = tmp_path / 'states.json'
    states.write_text(json.dumps({'states': [dict(id=name, runnable=True) for name in ('bad1', 'bad2', 'good')]}))
    for name in ('bad1', 'bad2', 'good'):
        source = tmp_path / 'tmp' / name / 'source.npz'
        source.parent.mkdir(parents=True)
        source.write_bytes(b'not an npz')
    seen = []

    def process(root, ident, source, state, args, log, settings, environ):
        seen.append(ident)
        if ident == 'bad1':
            raise ValueError('invalid')
        if ident == 'bad2':
            raise RuntimeError('failed')
        return 'done'

    monkeypatch.setattr(batch, 'process', process)
    monkeypatch.setattr(sys, 'argv', ['batch', '--work-roots', str(tmp_path), '--states', str(states)])
    assert batch.main() == 1
    assert seen == ['bad1', 'bad2', 'good']
    output = capsys.readouterr().out
    assert 'FAIL ' + tmp_path.name + '/bad1: invalid' in output
    assert 'FAIL ' + tmp_path.name + '/bad2: failed' in output
    assert 'TABLES ' + tmp_path.name + '/good done' in output
    monkeypatch.setattr(batch, 'process', lambda *args: 'done')
    assert batch.main() == 0
    from sosfuse2.foundation import paths

    result = subprocess.run(
        [
            sys.executable,
            '-B',
            '-m',
            'sosfuse2.jobs.tables_from_sources',
            '--work-roots',
            str(tmp_path),
            '--states',
            str(states),
        ],
        env=paths.child_env(),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1 and all(
        f'FAIL {tmp_path.name}/{name}:' in result.stdout for name in ('bad1', 'bad2', 'good')
    )


@pytest.mark.parametrize(
    'remote',
    [
        ':s3,provider=Cloudflare,access_key_id=AKIAEXAMPLE,secret_access_key=SECRETEXAMPLE,endpoint=https://x:bucket/p',
        ':s3,secret_access_key="SECRET,WITH:COLON",access_key_id=AKIAEXAMPLE:bucket/p',
        "store,custom='SECRET''WITH,QUOTE',access_key_id=AKIAEXAMPLE:bucket/p",
    ],
)
def test_cache_remote_redacted_in_rows_and_errors(tmp_path, monkeypatch, capsys, remote):
    seen = []

    def listing(value):
        seen.append(value)
        return {}, set()

    monkeypatch.setattr(cache_transfer, 'remote_listing', listing)
    monkeypatch.setattr(cache_transfer, 'REMOTE', remote)
    (tmp_path / 'source').mkdir()
    report = tmp_path / 'report.json'
    assert cache_store.main(['push', str(tmp_path / 'source'), '--report', str(report)]) == 0
    assert cache_store.main(['pull', '--all', str(tmp_path / 'target')]) == 0
    text = capsys.readouterr().out + report.read_text()
    for secret in ('Cloudflare', 'AKIAEXAMPLE', 'SECRET', 'https://x'):
        assert secret not in text
    assert ':bucket/p' in text and ('":s3,' in text or '"store,' in text)
    assert seen == [remote, remote]
    monkeypatch.setattr(
        cache_transfer,
        'remote_listing',
        lambda value: (_ for _ in ()).throw(cache_units.CacheStoreError('E_CACHE_RCLONE', f'lsjson rc=7 for {remote}')),
    )
    assert cache_store.main(['list', '--json']) == 2
    captured = capsys.readouterr()
    text = captured.out + captured.err
    assert 'E_CACHE_RCLONE' in text and 'rc=7' in text and ':bucket/p' in text
    assert 'AKIAEXAMPLE' not in text and 'SECRET' not in text


@pytest.mark.parametrize('label', ['access_key_id', 'client_key', 'my_key_id', 'client_secret', 'secret_access_key'])
def test_cache_clean_secret_names_and_quoted_values(label):
    result = cache_transfer.clean(f'problem {label}="SECRET, WITH SPACE" rc=7')
    assert result == f'problem {label}=<redacted> rc=7'
    assert cache_transfer.clean(f'problem {label}="SECRET, WITH SPACE') == f'problem {label}=<redacted>'


def test_cache_redaction_preserves_paths_with_commas_and_spaces():
    path = 'bucket/a,mode=keep path/folder,foo=bar'
    remote = ':s3,secret_access_key=SECRET:' + path
    assert cache_transfer.redact_connections(remote, remote=True) == ':s3,<redacted>:' + path
    assert cache_transfer.redact_connections('local/dir,mode=keep', remote=True) == 'local/dir,mode=keep'
    assert cache_transfer.clean('failure :s3,secret=SECRET:bucket/a,mode=keep reason=bad') == (
        'failure :s3,<redacted>:bucket/a,mode=keep reason=bad'
    )
    assert cache_transfer.clean(f'failure "{remote}" reason=bad') == f'failure ":s3,<redacted>:{path}" reason=bad'


@pytest.mark.parametrize('binary', [False, True])
def test_rclone_failure_redacts_connection(monkeypatch, binary):
    remote = ":s3,secret_access_key='SECRET,ONE:TWO',access_key_id=AKIAEXAMPLE:bucket/p"
    message = f'failed to create filesystem for {remote}: cause rc=7'
    monkeypatch.setattr(cache_transfer, 'CONFIG', None)
    monkeypatch.setattr(cache_transfer, 'rclone_exe', lambda: 'fake-rclone')
    monkeypatch.setattr(
        cache_transfer.subprocess,
        'run',
        lambda *a, **kw: SimpleNamespace(returncode=7, stderr=message.encode() if binary else message, stdout=''),
    )
    with pytest.raises(cache_units.CacheStoreError) as exc:
        cache_transfer.rclone(['cat', remote], binary=binary)
    assert exc.value.code == 'E_CACHE_RCLONE' and ':bucket/p' in exc.value.detail and 'cause rc=7' in exc.value.detail
    assert 'SECRET' not in exc.value.detail and 'AKIAEXAMPLE' not in exc.value.detail


@pytest.mark.parametrize('invalid', [b'', b'{broken', b'null', b'[]', b'\xff'])
def test_kernel_stamp_rebuild_and_atomic_publication(tmp_path, monkeypatch, invalid):
    import hashlib
    from sosfuse2.solve import engine

    monkeypatch.setattr(engine.paths, 'work_root', lambda: tmp_path)
    monkeypatch.setattr(engine.shutil, 'which', lambda name: 'fake-compiler')
    monkeypatch.setattr(engine, '_native_cpu', lambda: b'test-cpu')
    digest = hashlib.sha256((engine.paths.NATIVE / 'sh_cpu.cpp').read_bytes() + b'2\0test-cpu').hexdigest()
    target = tmp_path / 'build' / f'kernel_t2_{digest[:12]}.so'
    target.parent.mkdir()
    target.write_bytes(b'old')
    stamp = target.with_suffix('.json')
    stamp.write_bytes(invalid)
    builds = []

    def compile_fake(args, **kwargs):
        builds.append(args)
        Path(args[-1]).write_bytes(b'new')

    real_replace = engine.os.replace

    def check_replace(src, dst):
        if Path(dst) == stamp:
            assert stamp.read_bytes() == invalid
            assert json.loads(Path(src).read_text())['source_hash'] == digest
        real_replace(src, dst)

    monkeypatch.setattr(engine.subprocess, 'run', compile_fake)
    monkeypatch.setattr(engine.os, 'replace', check_replace)
    assert engine.compile_kernel() == target and target.read_bytes() == b'new'
    assert json.loads(stamp.read_text())['source_hash'] == digest
    assert engine.compile_kernel() == target and len(builds) == 1
    assert sorted(target.parent.iterdir()) == sorted([target, stamp])


def test_spectral_output_refuses_nonempty_without_removal(tmp_path, monkeypatch):
    monkeypatch.setenv(testkit.ENV, str(tmp_path))
    monkeypatch.setattr(testkit, 'research_inputs', lambda _: dict(
        legacy_commit='a' * 40, legacy_archive=['assets'], legacy_runner='runner.py'
    ))
    out = tmp_path / 'out'
    out.mkdir()
    marker = out / 'keep'
    marker.write_text('keep')
    with pytest.raises(SystemExit, match='E_SPECTRAL_OUT_NOT_EMPTY'):
        test_spectral.runs(out, 1)
    assert marker.read_text() == 'keep' and list(out.iterdir()) == [marker]
    with pytest.raises(SystemExit, match='E_SPECTRAL_OUT_NOT_DIRECTORY'):
        test_spectral.runs(marker, 1)
    assert marker.read_text() == 'keep'


@pytest.mark.parametrize('archive_rc', [0, 7])
def test_spectral_archive_uses_argument_arrays_and_checks_git(tmp_path, monkeypatch, archive_rc):
    root = tmp_path / 'research ; $quoted'
    root.mkdir()
    out = tmp_path / 'output ; $quoted'
    out.mkdir()
    monkeypatch.setenv(testkit.ENV, str(root))
    inputs = dict(legacy_commit='a' * 40, legacy_archive=['assets', 'scripts'], legacy_runner='runner.py')
    monkeypatch.setattr(testkit, 'research_inputs', lambda _: inputs)
    calls = []

    class Archive:
        def __init__(self, args, **kwargs):
            calls.append(('git', args, kwargs))
            self.args = args
            self.stdout = io.BytesIO()
            self.returncode = archive_rc

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait(self):
            return self.returncode

    class StopAfterArchive(Exception):
        pass

    def tar(args, **kwargs):
        calls.append(('tar', args, kwargs))

    def stop(jobs):
        raise StopAfterArchive

    monkeypatch.setattr(test_spectral.subprocess, 'Popen', Archive)
    monkeypatch.setattr(test_spectral.subprocess, 'run', tar)
    monkeypatch.setattr(test_spectral, 'ThreadPoolExecutor', stop)
    with pytest.raises(StopAfterArchive if archive_rc == 0 else subprocess.CalledProcessError):
        test_spectral.runs(out, 1)
    assert calls[0][1] == ['git', '-C', str(root), 'archive', inputs['legacy_commit'], *inputs['legacy_archive']]
    assert calls[0][2] == {'stdout': subprocess.PIPE}
    assert calls[1][1] == ['tar', '-x', '-C', str(out / 'legacy_tree')]
    assert calls[1][2]['check'] is True and 'shell' not in calls[1][2]


def _batch_roots(tmp_path, names):
    states = tmp_path / 'states.json'
    states.write_text(json.dumps({'states': [dict(id=name, runnable=True) for name in names]}))
    for name in names:
        source = tmp_path / 'tmp' / name / 'source.npz'
        source.parent.mkdir(parents=True)
        source.write_bytes(b'not an npz')
        (tmp_path / 'out' / name).mkdir(parents=True)
    return ['batch', '--work-roots', str(tmp_path), '--states', str(states)]


def test_batch_skips_worker_owned_output(tmp_path, monkeypatch, capsys):
    import fcntl
    from sosfuse2.jobs import tables_from_sources as batch

    argv = _batch_roots(tmp_path, ['owned'])
    monkeypatch.setattr(batch, 'process', lambda *args: pytest.fail('process() ran on an output a worker owns'))
    monkeypatch.setattr(sys, 'argv', argv)
    with (tmp_path / 'out' / 'owned' / '.worker.lock').open('a') as worker:
        fcntl.flock(worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert batch.main() == 0
    assert 'SKIP ' + tmp_path.name + '/owned: a worker owns the output' in capsys.readouterr().out


def test_batch_holds_worker_lock_through_process(tmp_path, monkeypatch):
    import fcntl
    from sosfuse2.jobs import tables_from_sources as batch

    argv = _batch_roots(tmp_path, ['fine', 'broken'])
    seen = {}

    def process(root, ident, source, state, args, log, settings, environ):
        with (root / 'out' / ident / '.worker.lock').open('a') as probe:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                seen[ident] = 'free'
            except BlockingIOError:
                seen[ident] = 'held'
        if ident == 'broken':
            raise ValueError('invalid')
        return 'done'

    monkeypatch.setattr(batch, 'process', process)
    monkeypatch.setattr(sys, 'argv', argv)
    assert batch.main() == 1
    assert seen == {'fine': 'held', 'broken': 'held'}
    for ident in seen:  # released after a normal and after a failed run
        with (tmp_path / 'out' / ident / '.worker.lock').open('a') as probe:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_batch_rechecks_completed_outputs_after_lock(tmp_path, monkeypatch, capsys):
    import fcntl
    from sosfuse2.jobs import tables_from_sources as batch

    argv = _batch_roots(tmp_path, ['late', 'half'])
    from sosfuse2.tests.test_verify_pack import fake_zstd
    from sosfuse2.outputs.pack_state import pack_state
    from sosfuse2.jobs import run_state
    from sosfuse2.solve import configuration

    import hashlib

    fake_zstd(tmp_path, monkeypatch)
    state = dict(id='late', runnable=True, parameters={'o4': False})
    (tmp_path / 'states.json').write_text(json.dumps(dict(states=[state, dict(id='half', runnable=True)])))
    args = SimpleNamespace(reduced=True, settings_json=None)
    cfg = run_state.resolve_settings(run_state.settings_for(args), state)
    cfg['L'] = 32
    wl, hs, el, az = radiance_table.axes(True)
    source = tmp_path / 'tmp/late/source.npz'
    record = dict(state=canonical_state(state), settings=cfg, anderson_tol=.001, backend='numpy', polarization_model='depolarizing')
    np.savez(source, wavelength_nm=wl, source_record=json.dumps(record))
    signature, _ = batch.signature_of(state, 'numpy', True, wl, hs, len(el), len(az))
    argv.extend(['--reduced', '--backend', 'numpy'])
    ran = []
    real_flock = fcntl.flock

    def flock(handle, operation):
        real_flock(handle, operation)
        path = Path(handle.name)
        if path.name == '.worker.lock':  # the other writer finishes between the first look and the lock
            (path.parent / 'table.npz').write_bytes(b'x')
            if path.parent.name == 'late':
                out = path.parent
                data = np.ones((len(hs), len(el), len(az), len(wl)), 'f4')
                radiance_table.save_table(out / 'table.npz', data, wl, hs, el, az)
                meta = dict(complete=True, settings=cfg, anderson_tol=.001, signature=signature,
                            table_method=dict(runner='tables_from_sources'), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), id='late',
                            record_format=configuration.RECORD_FORMAT, mode='reduced-validation', backend='numpy',
                            parameters=state['parameters'], physics=physics(), optics_state=optics_state(state))
                (out / 'meta.json').write_text(json.dumps(meta))
                for name in ('preview_m03.png', 'preview_m06.png'):
                    (out / name).write_bytes(b'preview')
                pack_state(out, tmp_path / 'pack', 'zstd', reuse_previews=True)

    monkeypatch.setattr(fcntl, 'flock', flock)
    monkeypatch.setattr(batch, 'process', lambda root, ident, *args: ran.append(ident) or 'done')
    monkeypatch.setattr(sys, 'argv', argv)
    assert batch.main() == 0
    assert ran == ['half']  # a table without its pack is still unfinished work
    assert 'SKIP ' + tmp_path.name + '/late: finished while waiting for the locks' in capsys.readouterr().out


@pytest.mark.parametrize('computed', [True, False])
def test_legacy_batch_records_computed_stratosphere(tmp_path, monkeypatch, computed):
    """A source on the legacy wavelength grid (restored_settings -> None) records the stratosphere the legacy solver
    built, not 'unsupported'."""
    from sosfuse2.atmosphere import components
    from sosfuse2.foundation import paths
    from sosfuse2.outputs import radiance_table as tf
    from sosfuse2.jobs import run_storage, tables_from_sources as batch

    state = json.loads((paths.ASSETS / 'states_v2.json').read_text())['states'][0]
    assert state['stratosphere']['status'] == 'enabled'
    optics = (
        dict(meta=dict(stratosphere_tau550=0.004, optics_table='test', optics_sha256='f' * 64)) if computed else None
    )
    wl, hs, el, az = tf.axes(True)
    source = tmp_path / 'source.npz'
    np.savez(source, wavelength_nm=wl, source_record=json.dumps(dict(settings={'legacy': True})))

    monkeypatch.setattr(components, 'production_only', lambda: None)
    monkeypatch.setattr(tf, 'restored_settings', lambda *args, **kw: None)
    monkeypatch.setattr(batch, 'signature_of', lambda *args: ('sig', {}))
    monkeypatch.setattr(tf, 'build_solver', lambda *args: (SimpleNamespace(strato=optics), {}, {'legacy': True}))
    monkeypatch.setattr(tf, 'load_source', lambda *args, **kw: None)
    monkeypatch.setattr(tf, 'make_table', lambda *args: (np.zeros((len(hs), len(el), len(az), len(wl)), 'f4'), 0.0))
    monkeypatch.setattr(tf, 'save_table', lambda *args: None)
    monkeypatch.setattr(run_storage, 'pack_output', lambda *args, **kw: None)  # no table file to pack and compare
    args = SimpleNamespace(reduced=True, backend='numpy', group=1, batch=1, threads=1, run_inputs={})
    assert batch.process(tmp_path, 'legacy', source, state, args, lambda message: None, SolverSettings(), {}).startswith(
        'done '
    )
    meta = json.loads((tmp_path / 'out/legacy/meta.json').read_text())
    assert meta['unsupported_parameters'] == []
    assert meta['stratosphere']['status'] == ('enabled' if computed else 'disabled')
    assert meta['parameters_computed']['stratosphere_tau550'] == (0.004 if computed else 0.0)


def test_rclone_exe_without_home_is_rclone_missing(monkeypatch):
    """No rclone on PATH and no home directory (container user without a passwd entry): E_CACHE_RCLONE_MISSING,
    not the bare RuntimeError of Path.expanduser."""
    monkeypatch.delenv('SKY_CACHE_RCLONE', raising=False)
    monkeypatch.setattr(cache_transfer.shutil, 'which', lambda name: None)

    def no_home(self):
        raise RuntimeError('Could not determine home directory.')

    monkeypatch.setattr(Path, 'expanduser', no_home)
    with pytest.raises(cache_units.CacheStoreError) as caught:
        cache_transfer.rclone_exe()
    assert caught.value.code == 'E_CACHE_RCLONE_MISSING'


@pytest.mark.parametrize('count', [31, 45])
def test_replay_first_order_outputs_and_connection_lanes(tmp_path, monkeypatch, count):
    from sosfuse2.solve import build

    state, cfg, arrays, _, source = _multispectral_source(tmp_path, monkeypatch, count, export_first_order=True)
    states = tmp_path / 'states.json'
    states.write_text(json.dumps({'states': [state]}))
    recorded = []

    def create(path, cfg, wl, backend, state, block, *, geometry_cache, settings):
        return SimpleNamespace(W=len(wl), wl=wl, fuse_state=state,
                               geo=SimpleNamespace(h=arrays['h'], chi=arrays['chi'], ns=1),
                               kernel=SimpleNamespace(K=1, constants={}, device_constants={})), None

    def make(s, field, hs, el, az, *args):
        table = np.broadcast_to(field[0, 0], (len(hs), len(el), len(az), s.W)).copy()
        s.first_order_table = table * (1 + len(recorded))
        return table, []

    def connection(s):
        return dict(upper_air_connection=dict(wavelength_nm=s.wl.tolist(),
                    beta_rayleigh_80_minus_per_km=(2 * s.wl).tolist(), absolute_us76_ratio=(3 * s.wl).tolist()))

    monkeypatch.setattr(build, 'create_configured', create)
    monkeypatch.setattr(density, 'metadata', connection)
    monkeypatch.setattr(radiance_table, 'make_table', make)
    argv = ['radiance_table', '--id', state['id'], '--states', str(states), '--source', str(source),
            '--prepare', str(tmp_path / 'prepare'), '--out']
    for name in ('table.npz', 'other.npz'):
        monkeypatch.setattr(sys, 'argv', argv + [str(tmp_path / name)])
        radiance_table.main()
        meta_name = 'meta.json' if name == 'table.npz' else name + '.meta.json'
        meta = json.loads((tmp_path / meta_name).read_text())
        conn = meta['density']['upper_air_connection']
        waves = np.array(cfg['wavelengths_nm'])
        np.testing.assert_array_equal(conn['wavelength_nm'], waves)
        np.testing.assert_array_equal(conn['beta_rayleigh_80_minus_per_km'], 2 * waves)
        np.testing.assert_array_equal(conn['absolute_us76_ratio'], 3 * waves)
        first = tmp_path / meta['first_order']['file']
        recorded.append(first)
        q = tmp_path / 'q.npz'
        quantized_table.save(first, q)
        header = quantized_table.load(q)['header']
        assert header['physics'] == meta['physics']
        assert header['optics_state'] == meta['optics_state']
        assert quantized_table.round_trip(first, q)['max_rel'] <= quantized_table.MAX_REL
        meta['first_order']['file'] = 'different.npz'
        (tmp_path / meta_name).write_text(json.dumps(meta))
        with pytest.raises(quantized_table.TableQError, match='E_TABLE_Q_METADATA'):
            quantized_table.save(first, q)
    assert recorded[0] != recorded[1]
    for i, path in enumerate(recorded, start=1):
        with np.load(path) as saved:
            np.testing.assert_array_equal(saved['radiance'][0, 0, 0], arrays['source'][0, 0] * i)
        monkeypatch.setattr(sys, 'argv', argv + [str(path)])
        with pytest.raises(SystemExit) as exc:
            radiance_table.main()
        assert exc.value.code == 2


def test_source_rejects_extra_wavelength_and_corrupt_archive(tmp_path):
    path = tmp_path / 'source.npz'
    solver, settings, arrays, record = _source_fixture(path)
    arrays['source'] = np.ones((1, 571, 2), 'f4')
    np.savez(path, **arrays, source_record=np.array(json.dumps(record)))
    with pytest.raises(ValueError, match='E_SOURCE_SHAPE'):
        radiance_table.load_source(path, solver, [550.0], cfg=settings, backend='numpy', solver_settings=SolverSettings())
    path.write_bytes(b'not an archive')
    with pytest.raises(ValueError, match='E_SOURCE_RECORD'):
        radiance_table.restored_settings(path, solver.fuse_state, True, 'numpy', settings=SolverSettings())
    with pytest.raises(ValueError, match='E_SOURCE_RECORD'):
        radiance_table.load_source(path, solver, [550.0], cfg=settings, backend='numpy', solver_settings=SolverSettings())


def test_source_npy_is_not_an_archive(tmp_path):
    path = tmp_path / 'array.npy'
    np.save(path, np.ones(1))
    solver = SimpleNamespace(fuse_state={})
    with pytest.raises(ValueError, match='E_SOURCE_RECORD'):
        radiance_table.load_source(path, solver, [550.], cfg=None, backend='numpy', solver_settings=SolverSettings())
    with pytest.raises(ValueError, match='E_SOURCE_RECORD'):
        radiance_table.restored_settings(path, {}, True, 'numpy', settings=SolverSettings())


def test_native_kernel_cpu_identity(tmp_path, monkeypatch):
    from sosfuse2.solve import engine

    monkeypatch.setattr(engine.paths, 'work_root', lambda: tmp_path)
    monkeypatch.setattr(engine.shutil, 'which', lambda name: 'fake-compiler')
    monkeypatch.setattr(engine.subprocess, 'run', lambda args, **kw: Path(args[-1]).touch())
    targets = set()
    for cpu in (b'model1 flags1', b'model2 flags1', b'model2 flags2'):
        monkeypatch.setattr(engine, '_native_cpu', lambda: cpu, raising=False)
        targets.add(engine.compile_kernel())
    assert len(targets) == 3


def test_old_source_and_new_key_priority(tmp_path, monkeypatch):
    for name in ('SOSFUSE2_KERNEL_FLAGS', 'SOSFUSE2_BLOCK_SIZE'):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / 'source.npz'
    solver, settings, arrays, record = _source_fixture(path)
    arrays['source_contract'] = json.dumps(record)
    np.savez(path, **arrays)
    assert radiance_table.load_source(path, solver, [550.0], cfg=settings, backend='numpy', solver_settings=SolverSettings()).shape == (1, 571, 1)
    np.savez(path, **arrays, source_record='{}')
    with pytest.raises(ValueError, match='E_SOURCE_RECORD'):
        radiance_table.load_source(path, solver, [550.0], cfg=settings, backend='numpy', solver_settings=SolverSettings())
    arrays['source_contract'] = '{}'
    np.savez(path, **arrays, source_record=json.dumps(record))
    assert radiance_table.load_source(path, solver, [550.0], cfg=settings, backend='numpy', solver_settings=SolverSettings()).shape == (1, 571, 1)


def test_full_disk_during_a_download_is_not_reported_as_rclone(tmp_path, monkeypatch):
    """The failed write closes rclone's pipe, so rclone fails too; the disk is still the reason."""
    writer = [sys.executable, '-c', "import sys\nwhile True: sys.stdout.buffer.write(bytes(1 << 16))"]
    monkeypatch.setattr(cache_transfer, 'rclone_cmd', lambda args: writer)

    def full(stream, key, dst):
        stream.read(1)
        raise OSError(errno.ENOSPC, 'No space left on device')

    monkeypatch.setattr(cache_transfer, 'extract_tar', full)
    with pytest.raises(OSError) as caught:
        cache_transfer.stream_tar('remote', 'key', tmp_path)
    assert caught.value.errno == errno.ENOSPC
