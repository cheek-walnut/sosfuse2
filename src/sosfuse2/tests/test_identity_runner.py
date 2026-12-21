"""Runner identities, stored-source compatibility and shared resource helpers."""

import argparse
import copy
import errno
import json
import os
import resource
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sosfuse2.backends import device_profile
from sosfuse2.foundation import host_limits, content_identity, paths
from sosfuse2.checks import solver_diagnostics
from sosfuse2.outputs import radiance_table
from sosfuse2.jobs import run_metadata, tables_from_sources
from sosfuse2.jobs import run_state as runner
from sosfuse2.atmosphere.components import canonical_state, optics_state, physics


@pytest.fixture
def state():
    return json.loads((paths.ASSETS / 'states_v2.json').read_text())['states'][0]


def settings(state):
    return runner.resolve_settings(runner.settings_for(SimpleNamespace(reduced=True, settings_json=None)), state)


@pytest.mark.parametrize('size', [1, 2, 15, 16, 30, 31, 46])
def test_wavelength_chunks_keep_the_source_in_step(size):
    from sosfuse2.solve.configuration import kernel_wavelengths, wavelength_chunks

    waves = np.linspace(410, 680, size, dtype='f4')
    full = np.stack([waves, waves * 2], axis=0)[None]
    chunks = wavelength_chunks(waves)
    assert list(map(len, chunks)) == [min(15, size - i) for i in range(0, size, 15)]
    stitched = []
    start = 0
    for chunk in chunks:
        padded = kernel_wavelengths(chunk, single_chunk=len(chunks) == 1)
        assert len(padded) == (1 if size == 1 else 15)
        field = radiance_table.source_field(full, start, len(chunk), len(padded))
        np.testing.assert_array_equal(padded[:len(chunk)], chunk, strict=True)
        np.testing.assert_array_equal(padded[len(chunk):], chunk[-1])
        np.testing.assert_array_equal(field[0, 0], padded, strict=True)
        query = radiance_table.interleaved_source(field)
        np.testing.assert_array_equal(query[..., 1::2], 0.0)
        stitched.append(query[..., :2 * len(chunk):2])
        start += len(chunk)
    np.testing.assert_array_equal(np.concatenate(stitched, axis=-1), full, strict=True)


def test_shared_identity_and_comment_mutation(state, monkeypatch):
    assert runner.package_hashes is content_identity.package_hashes
    assert runner.signed_record is run_metadata.signed_record
    assert runner.RECORD_FORMAT == 'v6'
    cfg = settings(state)
    baseline_hashes = runner.package_hashes()
    baseline = runner.signed_record(state, cfg, 'numpy', True, 'depolarizing')
    original = Path.read_bytes
    suffix = b'\n# Additional explanation.\n'

    def read(path):
        raw = original(path)
        return raw + suffix if path == paths.PKG / 'foundation/host_limits.py' else raw

    monkeypatch.setattr(Path, 'read_bytes', read)
    assert runner.package_hashes() == baseline_hashes
    assert runner.signed_record(state, cfg, 'numpy', True, 'depolarizing') == baseline
    suffix = b'\nIDENTITY_PROBE = 1\n'
    assert runner.package_hashes() != baseline_hashes
    assert runner.signed_record(state, cfg, 'numpy', True, 'depolarizing')[0] != baseline[0]


def test_state_labels_and_parameters(state):
    cfg = settings(state)
    before = runner.signed_record(state, cfg, 'numpy', True, 'depolarizing')[0]
    changed = copy.deepcopy(state)
    changed.update(description='Updated description', group='diagnostic')
    assert runner.signed_record(changed, cfg, 'numpy', True, 'depolarizing')[0] == before
    changed['parameters']['aod550'] += 0.01
    assert runner.signed_record(changed, cfg, 'numpy', True, 'depolarizing')[0] != before


@pytest.mark.parametrize('layer', ['stratosphere', 'troposphere'])
def test_optics_digest_identifies_bytes_parsed_during_replacement(tmp_path, monkeypatch, state, layer):
    import hashlib
    from sosfuse2.atmosphere import stratosphere, tropo_mie

    table = tmp_path / 'optics.json'
    raw = (stratosphere.DEFAULT if layer == 'stratosphere' else tropo_mie.DEFAULT).read_bytes()
    table.write_bytes(raw)
    parse = json.loads

    def replace_after_read(data):
        table.write_bytes(raw + b'\n')
        return parse(data)

    monkeypatch.setattr(json, 'loads', replace_after_read)
    if layer == 'stratosphere':
        state['stratosphere'] = dict(status='enabled', optics_table=str(table))
        state['parameters']['stratosphere_tau550'] = 0.004
        optics = stratosphere.build_optics(state, np.array([0., 20., 40., 80.]), [550.])
    else:
        state['troposphere_phase'] = dict(status='enabled', model='mie', optics_table=str(table))
        optics = tropo_mie.build_optics(state, [550.])
    assert table.read_bytes() != raw
    assert optics['meta']['optics_sha256'] == hashlib.sha256(raw).hexdigest()


def test_external_table_link_to_bundled_data_keeps_its_digest(tmp_path, state):
    import hashlib
    from sosfuse2.atmosphere import stratosphere
    from sosfuse2.atmosphere.components import optics_table_hashes

    link = tmp_path / 'optics.json'
    link.symlink_to(stratosphere.DEFAULT)
    state['stratosphere'] = dict(status='enabled', optics_table=str(link))
    state['parameters']['stratosphere_tau550'] = 0.004
    assert optics_table_hashes(state, external_only=True) == {
        'external/stratosphere/optics.json': hashlib.sha256(stratosphere.DEFAULT.read_bytes()).hexdigest()
    }


def source(path, state, cfg, version):
    solver = SimpleNamespace(fuse_state=state, geo=SimpleNamespace(h=np.array([0.0]), chi=np.array([0.0])))
    record = dict(record_format=version, state=dict(canonical_state(state), description='Stored description', group='stored'),
                    settings=cfg, anderson_tol=cfg['anderson_tol'], backend='numpy', polarization_model='depolarizing')
    np.savez(path, source=np.ones((1, 571, 1), 'f4'), h=solver.geo.h, chi=solver.geo.chi,
             wavelength_nm=cfg['wavelengths_nm'], physics=json.dumps(physics()),
             optics_state=json.dumps(optics_state(state)), source_record=json.dumps(record))
    return solver


@pytest.mark.parametrize('member,value,code', [
    ('wavelength_nm', '550', 'E_SOURCE_WAVELENGTH'),
    ('wavelength_nm', 550 + 0j, 'E_SOURCE_WAVELENGTH'),
    ('chi', 0 + 0j, 'E_SOURCE_GRID'),
    ('h', '0', 'E_SOURCE_GRID'),
    ('source', '0', 'E_SOURCE_RECORD: source must be a real numeric array'),
    ('source', 1 + 2j, 'E_SOURCE_RECORD: source must be a real numeric array'),
])
def test_invalid_saved_arrays(tmp_path, state, member, value, code):
    cfg = settings(state)
    path = tmp_path / 'source.npz'
    solver = source(path, state, cfg, 'v5')
    with np.load(path) as saved:
        arrays = dict(saved)
    values = np.full(arrays[member].shape, 0, dtype=np.asarray(value).dtype)
    values.flat[values.size // 2] = value
    np.savez(path, **dict(arrays, **{member: values}))

    with pytest.raises(ValueError, match=code):
        radiance_table.load_source(path, solver, [550.], settings=cfg, backend='numpy')
    if member == 'wavelength_nm':
        with pytest.raises(ValueError, match=code):
            radiance_table.restored_settings(path, state, True, 'numpy')


def test_source_header_reused_without_loading_field(tmp_path, state, monkeypatch):
    from sosfuse2.outputs import source_records, stokes

    path = tmp_path / 'source.npz'
    cfg = settings(state)
    source(path, state, cfg, 'v6')
    reads = []
    get = np.lib.npyio.NpzFile.__getitem__

    def record(archive, name):
        reads.append(name)
        return get(archive, name)

    monkeypatch.setattr(np.lib.npyio.NpzFile, '__getitem__', record)
    with path.open('rb') as stream:
        args = SimpleNamespace(reduced=True, backend='numpy')
        info = tables_from_sources._BatchSource.read(stream, state, args)
        assert info.header.settings == cfg
    assert sorted(reads) == ['source_record', 'wavelength_nm']

    reads.clear()
    with path.open('rb') as stream:
        snapshot = stokes._read_snapshot(stream, 'numpy')
        assert snapshot.settings == cfg and stream.tell() == 0
    assert sorted(reads) == ['physics', 'source_record', 'wavelength_nm']

    # The old member can be present as well. Replay chooses the current one.
    np.savez(path, source_contract='invalid', source_record=json.dumps(info.header.record), wavelength_nm=[550.])
    assert source_records.read_source_header(path).settings == cfg


@pytest.mark.parametrize('kind', ['empty', 'text', 'npy', 'truncated', 'bad_record', 'missing_record'])
def test_unreadable_sources_report_the_operation_and_keep_the_cause(tmp_path, kind):
    from sosfuse2.outputs import stokes

    path = tmp_path / 'source.npz'
    if kind == 'npy':
        with path.open('wb') as stream:
            np.save(stream, [550.])
    elif kind in ('text', 'empty'):
        path.write_bytes(b'not an archive' if kind == 'text' else b'')
    else:
        members = {} if kind == 'missing_record' else {'source_record': '{'}
        np.savez(path, wavelength_nm=[550.], **members)
        if kind == 'truncated':
            path.write_bytes(path.read_bytes()[:48])
    with pytest.raises(ValueError, match='^E_SOURCE_RECORD:') as table:
        radiance_table.restored_settings(path, {}, True, 'numpy')
    assert table.value.__cause__ is not None
    with path.open('rb') as snapshot, pytest.raises(ValueError, match='^E_STOKES_SOURCE:') as spectra:
        stokes._read_snapshot(snapshot, 'numpy')
    assert type(spectra.value.__cause__) is type(table.value)
    assert str(spectra.value.__cause__) == str(table.value)


def test_table_query_pins_archive_across_solver_build(tmp_path, state, monkeypatch):
    """A newly published file at the same path belongs to the next query."""
    cfg = settings(state)
    path = tmp_path / 'source.npz'
    solver = source(path, state, cfg, 'v5')
    states = tmp_path / 'states.json'
    states.write_text(json.dumps(dict(states=[state])))
    monkeypatch.setattr(sys, 'argv', [
        'radiance_table', '--id', state['id'], '--states', str(states), '--source', str(path),
        '--prepare', str(tmp_path / 'prepare'), '--out', str(tmp_path / 'table.npz'),
        '--backend', 'numpy', '--reduced',
    ])

    class ReadComplete(Exception):
        pass

    def evaluate(snapshot, *args, **kwargs):
        replacement = tmp_path / 'new.npz'
        np.savez(replacement, replacement=True)
        replacement.replace(path)
        field = radiance_table.load_source(snapshot, solver, [550.], settings=cfg, backend='numpy')
        np.testing.assert_array_equal(field, 1.)
        raise ReadComplete

    monkeypatch.setattr(radiance_table, 'evaluate_source', evaluate)
    with pytest.raises(ReadComplete):
        radiance_table.main()


@pytest.mark.parametrize('version', ['v3', 'v4', 'v5'])
@pytest.mark.parametrize('order', [16, 32])
def test_stored_labels_and_legacy_order(tmp_path, state, version, order):
    cfg = settings(state)
    cfg['L'] = order
    path = tmp_path / 'source.npz'
    solver = source(path, state, cfg, version)
    restored = radiance_table.restored_settings(path, state, True, 'numpy')
    assert restored == (None if order == 32 else cfg)
    assert radiance_table.load_source(path, solver, [550.0], settings=cfg, backend='numpy',
                                  full_settings=order == 16).shape == (1, 571, 1)
    changed = copy.deepcopy(state)
    changed['parameters']['aod550'] += 0.1
    solver.fuse_state = changed
    with pytest.raises(ValueError, match='E_SOURCE_RECORD: state differs'):
        radiance_table.load_source(path, solver, [550.0], settings=cfg, backend='numpy', full_settings=True)
    if order == 16:
        with pytest.raises(ValueError, match='E_SOURCE_RECORD: state differs'):
            radiance_table.restored_settings(path, changed, True, 'numpy')


@pytest.mark.parametrize('platform,scale', [('darwin', 1), ('linux', 1024)])
def test_rss_units(monkeypatch, platform, scale):
    monkeypatch.setattr(resource, 'getrusage', lambda who: SimpleNamespace(ru_maxrss=12345))
    monkeypatch.setattr(sys, 'platform', platform)
    assert host_limits.peak_rss_bytes() == 12345 * scale
    assert solver_diagnostics.peak() == 12345 * scale
    assert isinstance(host_limits.peak_rss_bytes(), int)


@pytest.mark.parametrize(
    'driver_gib,cached_gib,used_gib,cap_gib,limit_gib',
    [(3, 0, 1, '5', None), (4, 0, 0, '5', 3), (8, 0, 0, '5', 5), (2, 2, 1, '', 4)],
)
def test_apply_pool_limit(monkeypatch, driver_gib, cached_gib, used_gib, cap_gib, limit_gib):
    monkeypatch.setenv('SOSFUSE2_POOL_LIMIT_GIB', cap_gib)
    gib = 1024**3
    limits = []
    driver_free = driver_gib * gib
    pool = SimpleNamespace(
        free_bytes=lambda: cached_gib * gib, used_bytes=lambda: used_gib * gib,
        set_limit=lambda *, size: limits.append(size),
    )
    runtime = SimpleNamespace(memGetInfo=lambda: (driver_free, 10 * gib))
    xp = SimpleNamespace(cuda=SimpleNamespace(runtime=runtime), get_default_memory_pool=lambda: pool)
    if limit_gib is None:
        with pytest.raises(RuntimeError, match=rf'E_VRAM_FREE: .*free_bytes={3 * gib}, required_bytes={4 * gib}'):
            device_profile.apply_pool_limit(xp)
        assert limits == []
    else:
        limit = limit_gib * gib
        assert device_profile.apply_pool_limit(xp) == (limit, driver_free)
        assert limits == [limit]


@pytest.mark.parametrize('module', [radiance_table, tables_from_sources])
def test_cli_states_default_and_parent(tmp_path, state, monkeypatch, module):
    parent = dict(state, id='parent')
    own = dict(state, id='own')
    (tmp_path / 'parent.json').write_text(json.dumps(dict(states=[parent])))
    (tmp_path / 'states_v2.json').write_text(json.dumps(dict(parent='parent.json', states=[own])))
    monkeypatch.setattr(paths, 'ASSETS', tmp_path)
    parse = argparse.ArgumentParser.parse_args
    observed = []

    def parse_args(parser):
        argv = (['--id', 'parent', '--source', str(tmp_path / 'source.npz'), '--prepare', str(tmp_path / 'prepare'),
                 '--out', str(tmp_path / 'table.npz')] if module is radiance_table else
                ['--work-roots', str(tmp_path), '--dry-run', '--threads', '2'])
        args = parse(parser, argv)
        assert args.states == tmp_path / 'states_v2.json'
        return args

    read = runner.read_states

    def read_states(path, include_parent=False):
        assert include_parent is True
        rows = read(path, include_parent)
        assert [s['id'] for s in rows] == ['own', 'parent']
        observed.append(rows)
        return rows

    monkeypatch.setattr(argparse.ArgumentParser, 'parse_args', parse_args)
    from sosfuse2.solve import configuration

    monkeypatch.setattr(configuration, 'read_states', read_states)
    if module is radiance_table:
        np.savez(tmp_path / 'source.npz', wavelength_nm=[550.], source_record=json.dumps({'state': parent, 'settings': {}}))

        class ReadComplete(Exception):
            pass

        def restored(path, selected, *args):
            assert selected == parent
            raise ReadComplete

        monkeypatch.setattr(radiance_table, 'restored_settings', restored)
        with pytest.raises(ReadComplete):
            module.main()
    else:
        assert module.main() == 0
    assert len(observed) == 1


@pytest.fixture
def run_args(tmp_path, state, monkeypatch):
    monkeypatch.setattr(runner.shutil, 'which', lambda name: name)
    monkeypatch.setattr(run_metadata, 'package_hashes', lambda: {'module': 'current'})
    states = tmp_path / 'states.json'
    states.write_text(json.dumps(dict(states=[dict(state, runnable=True)])))
    return SimpleNamespace(states=states, id=state['id'], out_name='target', source_out_name='source',
                           work_root=tmp_path, backend='numpy', reduced=True, settings_json=None,
                           polarization_model='depolarizing', threads=2, stratosphere=None,
                           extra_elevations='-4', rss_gb=6, block_size=128)


def _small_numpy_run(root, states, config, name, block_size):
    """Run the reduced CLI path, including the solve and the saved observation table."""
    from unittest.mock import patch

    argv = ['run_state', '--states', str(states), '--settings-json', str(config), '--id', name,
            '--work-root', str(root), '--threads', '1', '--block-size', str(block_size),
            '--reduced', '--backend', 'numpy', '--fixed-boxes']
    with patch.dict(os.environ), patch.object(sys, 'argv', argv), patch.object(runner, 'SUN_SCALE', 1):
        runner.main()
    out = root / 'out' / name
    solve = json.loads((out / 'meta.json').read_text())['source_solve']
    assert solve['converged'] == [True]
    with np.load(out / 'table.npz') as table:
        return dict(table), solve['evaluations']


def test_interleaved_runner_kernels(tmp_path, monkeypatch):
    """Compare a real A/device/B sequence with a cold B solve in a fresh interpreter."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from sosfuse2.jobs.walkthrough import example_state
    from sosfuse2.foundation.timers import TIMERS

    a = example_state()
    a.update(id='first', runnable=True)
    a['parameters'].update(scale_height_km=1.2, aod550=0.02, ssa=0.05, albedo=0.01)
    b = copy.deepcopy(a)
    b['id'] = 'second'
    b['parameters'].update(scale_height_km=2.4, aod550=0.025)
    states = tmp_path / 'states.json'
    states.write_text(json.dumps(dict(states=[a, b])))
    config = tmp_path / 'settings.json'
    config.write_text(json.dumps(dict(nphi=1, path_n=1, view_shape=[2, 2], wavelengths_nm=[800.], anderson_tol=0.01)))
    for key in runner.POOL_WORKER_ENV:
        monkeypatch.setenv(key, '1')
    monkeypatch.setenv('SOSFUSE2_KSPLIT', '0')
    monkeypatch.setenv('SOSFUSE2_MLX', '0')
    monkeypatch.setenv('SOSFUSE2_HOST_CACHE', '1')

    mixed = tmp_path / 'mixed'
    first, _ = _small_numpy_run(mixed, states, config, 'first', 128)
    device_value = object()
    device_host = np.array([37.0])
    device = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(getDeviceCount=lambda: 1)),
                             asnumpy={device_value: device_host}.__getitem__)
    monkeypatch.setitem(sys.modules, 'cupy', device)
    monkeypatch.setattr(TIMERS, 'xp', None)
    monkeypatch.setattr(runner, 'SUN_SCALE', 1)
    cfg = runner.settings_for(SimpleNamespace(reduced=True, settings_json=config))
    gpu, _ = runner.create_configured(mixed / 'device', cfg, [800.], 'cupy', a, geometry_cache=mixed / 'geometry_cache')
    second, evaluations = _small_numpy_run(mixed, states, config, 'second', 256)
    assert gpu.kernel.host(device_value) is device_host
    assert np.isfinite(second['radiance']).all() and (second['radiance'] > 0).any()
    assert not np.array_equal(first['radiance'], second['radiance'])

    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn')) as pool:
        reference = pool.submit(_small_numpy_run, tmp_path / 'alone', states, config, 'second', 256)
        alone, reference_evaluations = reference.result()
    assert second.keys() == alone.keys()
    for name in alone:
        np.testing.assert_array_equal(second[name], alone[name], strict=True, err_msg=name)
    assert evaluations == reference_evaluations


def test_timers_keep_device_events_across_numpy_kernel_creation(monkeypatch):
    from sosfuse2.foundation.timers import Timers
    from sosfuse2.solve import source_solver

    class Event:
        def record(self):
            self.recorded = True

        def synchronize(self):
            self.synchronized = True

    def elapsed(begin, end):
        assert begin.recorded and end.recorded and end.synchronized
        return 2.0  # milliseconds

    cuda = SimpleNamespace(runtime=SimpleNamespace(getDeviceCount=lambda: 1), Event=Event, get_elapsed_time=elapsed)
    device = SimpleNamespace(cuda=cuda)
    timers = Timers()
    monkeypatch.setattr(source_solver, 'TIMERS', timers)
    monkeypatch.setitem(sys.modules, 'cupy', device)
    monkeypatch.setenv('SOSFUSE2_KSPLIT', '0')

    gpu = source_solver.Kernel(backend='cupy', L=16)
    with timers.stage('transfer', device=True):
        pass
    cpu = source_solver.Kernel(backend='numpy', L=16)
    assert timers.report()['cuda_event_seconds'] == {'transfer': 0.002}
    with timers.stage('host_copy', device=cpu.xp is not np):
        pass
    with timers.stage('transfer', device=True):
        pass
    with timers.stage('kernel', device=gpu.xp is not np):
        timers.bind(np)  # The open interval still belongs to the original event provider.
    mixed = timers.snapshot()
    assert set(mixed) == {'wall_seconds', 'counts', 'cuda_event_seconds', 'backend', 'note'}
    assert mixed['counts'] == {'transfer': 2, 'host_copy': 1, 'kernel': 1}
    assert mixed['cuda_event_seconds'] == {'transfer': 0.004, 'kernel': 0.002}
    assert mixed['backend'] == 'cupy'
    timers.bind(gpu.xp)
    with timers.stage('host_copy', device=cpu.xp is not np):
        pass
    host = timers.report()
    assert host['backend'] == 'numpy' and host['cuda_event_seconds'] == {}


@pytest.mark.parametrize('fail_at', ['sync', 'token', 'lease'])
def test_run_ends_monitor_and_attempts_every_release(monkeypatch, fail_at, tmp_path):
    from sosfuse2.jobs import pipeline_execution

    seen = []

    def release(step):
        seen.append(step)
        if fail_at == step:
            raise RuntimeError(step)

    job = SimpleNamespace(
        s=object(), token=SimpleNamespace(release=lambda: release('token')),
        leased=SimpleNamespace(cache=tmp_path), released=False,
        geometry=None, stop=SimpleNamespace(set=lambda: release('stop')),
    )
    args = SimpleNamespace(geometry_cache=tmp_path, keep_geometry=False)
    monkeypatch.setattr(pipeline_execution, 'release_device', lambda *args: release('sync'))

    def end_lease(root, cache, success, keep):
        assert not success
        release('lease')

    monkeypatch.setattr(runner, 'release_geometry', end_lease)
    with pytest.raises(RuntimeError, match=fail_at):
        runner._release_run_resources(job, args)
    assert seen == ['sync', 'token', 'lease', 'stop']
    assert job.token is None


def test_run_frees_chunk_device_memory_before_next_admission(run_args, monkeypatch):
    from sosfuse2.backends import compile_cache
    from sosfuse2.solve import ray_geometry_cpu, source_solver

    run_args.backend = 'cupy'
    run_args.reduced = False
    run_args.geometry_cache = run_args.work_root
    run_args.geometry_layers = 2
    run_args.fixed_boxes = run_args.keep_geometry = False
    run_args.max_eval = 1
    run_args.group = run_args.batch = 1
    cfg = dict(wavelengths_nm=list(range(500, 516)), solar_elevation_deg=[0.0], view_shape=[1, 1],
               anderson_tol=runner.ANDERSON_TOLERANCE)
    geometry = SimpleNamespace(stats={'signature': 'mock'}, cache=run_args.work_root, prepare=lambda: None)
    geometry.bundle = SimpleNamespace(ksplit=object(), arrays={'edges': object()})
    geometry.ground_bundle = SimpleNamespace(ksplit=object())
    edges = geometry.bundle.arrays['edges']
    events = []
    gib = 1024**3

    def mem_info():
        previous_chunk_held = 'table_done' in events and 'free' not in events
        events.append('admit')
        return (2 if previous_chunk_held else 8) * gib, 10 * gib

    def free_blocks():
        assert geometry.bundle.ksplit is None
        assert geometry.ground_bundle.ksplit is None
        assert geometry.bundle.arrays['edges'] is edges
        assert geometry.s.kernel.ksplit_aero is None
        assert not geometry.s.kernel.ground_sh_tables
        events.append('free')

    pool = SimpleNamespace(free_bytes=lambda: 0, used_bytes=lambda: gib, set_limit=lambda **kw: None,
                           free_all_blocks=free_blocks)
    xp = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=mem_info)),
                         get_default_memory_pool=lambda: pool)

    def create(_path, _cfg, wavelengths, *_args, **_kwargs):
        kernel = SimpleNamespace(xp=xp, profile_n=161, sync=lambda: None, host=np.asarray, constants={},
                                 device_constants={}, ksplit_aero=object(), ground_sh_tables={'temp': object()})
        return SimpleNamespace(kernel=kernel, W=len(wavelengths)), None

    class SecondChunkStarted(Exception):
        pass

    def phase(_name, event, **info):
        if event == 'source_start' and info['chunk'] == 1:
            raise SecondChunkStarted
        if event == 'table_done':
            events.append('table_done')

    monkeypatch.setattr(runner, 'phase', phase)
    monkeypatch.setattr(runner, 'resolve_settings', lambda *_: cfg)
    monkeypatch.setattr(runner, 'signed_record', lambda *_: ('mock', {}))
    monkeypatch.setattr(runner, 'create_configured', create)
    monkeypatch.setattr(runner, 'register_geometry', lambda *_: geometry)
    monkeypatch.setattr(runner, 'release_geometry', lambda *_: None)
    monkeypatch.setattr(runner.threading, 'Thread', lambda **_: SimpleNamespace(start=lambda: None))
    monkeypatch.setattr(ray_geometry_cpu, 'build_cells', lambda _: None)
    monkeypatch.setattr(ray_geometry_cpu, 'cache_complete', lambda _: False)
    monkeypatch.setattr(ray_geometry_cpu, 'ensure_column', lambda _: 'mock')
    monkeypatch.setattr(device_profile, 'smi_device_name', lambda: None)
    monkeypatch.setattr(compile_cache, 'configure', lambda *_: None)
    monkeypatch.setattr(source_solver, 'Solver', lambda *a, **kw: SimpleNamespace(timings={'solve_worker': {}}))
    monkeypatch.setattr(runner, 'solve_chunk', lambda *_: (np.zeros((1, 1, 15)), {'evaluations': 1}))
    monkeypatch.setattr(runner, 'chunk_summary', lambda *_: {})
    monkeypatch.setattr(radiance_table, 'make_table', lambda *_: (np.zeros((1, 1, 1, 15)), None))
    monkeypatch.setenv('SOSFUSE2_DEVICE_PROFILE', 'split')
    monkeypatch.setenv('SOSFUSE2_POOL_LIMIT_GIB', '')
    monkeypatch.setenv('STRATO_ATTACH_CACHE', '')
    monkeypatch.setenv('SOSFUSE2_VRAM_TRACE', '0')
    monkeypatch.delenv('SOSFUSE2_EXPORT_MOMENT', raising=False)
    with pytest.raises(SecondChunkStarted):
        runner.run(run_args)
    assert events == ['admit', 'table_done', 'free', 'admit']


@pytest.mark.parametrize('version', ['v3', 'v4', 'v5'])
@pytest.mark.parametrize('entry', [runner.run, runner.run_extra])
def test_old_output_rejected_before_work(run_args, state, version, entry, monkeypatch):
    out = run_args.work_root / 'out' / 'target'
    out.mkdir(parents=True)
    effective = runner.effective_state(dict(state, runnable=True), run_args)
    cfg = settings(effective)
    derived = runner.extra_record(cfg, run_args.extra_elevations, run_args.source_out_name) if entry is runner.run_extra else None
    current = runner.signed_record(effective, cfg, 'numpy', True, 'depolarizing', derived)[0]
    with monkeypatch.context() as patch:
        patch.setattr(run_metadata, 'RECORD_FORMAT', version)
        old = runner.signed_record(effective, cfg, 'numpy', True, 'depolarizing', derived)[0]
    assert old != current  # Only the format version differs in these signed inputs.
    (out / 'meta.json').write_text(json.dumps(dict(contract=version, signature=old, optics_state=optics_state(state))))
    with pytest.raises(RuntimeError, match='E_OUTPUT_IDENTITY') as caught:
        entry(run_args)
    assert f"E_OUTPUT_IDENTITY: {out}: signature differs (stored format='{version}')." in str(caught.value)
    assert 'rerun with a new --work-root or --out-name.' in str(caught.value)
    assert not (out / 'table.npz').exists()


@pytest.mark.parametrize('version', ['v3', 'v4', 'v5'])
def test_old_extra_source_rejected_with_reason(run_args, state, monkeypatch, version):
    from sosfuse2.backends import compile_cache
    from sosfuse2.atmosphere import density

    monkeypatch.setattr(compile_cache, 'configure', lambda *args: None)
    monkeypatch.setattr(runner.threading, 'Thread', lambda **kw: SimpleNamespace(start=lambda: None))
    out = run_args.work_root / 'out' / 'source'
    out.mkdir(parents=True)
    source_dir = run_args.work_root / 'tmp' / 'source'
    source_dir.mkdir(parents=True)
    (source_dir / 'source.npz').touch()
    meta = dict(complete=True, contract=version, physics=physics(), optics_state=optics_state(state),
                id=state['id'], settings=settings(state), backend='numpy', polarization_model='depolarizing',
                mode='reduced-validation', code_hashes={'module': 'old'}, density=density.build(state)['meta'])
    (out / 'meta.json').write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match='E_EXTRA_SOURCE: source meta differs: record_format,code_hashes'):
        runner.run_extra(run_args)


def stale_source(run_args, state, monkeypatch):
    """A finished source job without a density record, so run_extra stops at the first comparison after reading it."""
    from sosfuse2.backends import compile_cache

    monkeypatch.setattr(compile_cache, 'configure', lambda *args: None)
    monkeypatch.setattr(runner.threading, 'Thread', lambda **kw: SimpleNamespace(start=lambda: None))
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'CUDA_CACHE_PATH'):
        # run_extra sets them. setenv records the earlier state, also of a name that was not set, so the fixture
        # puts it back; delenv records nothing for a name that is absent.
        monkeypatch.setenv(name, os.environ.get(name, ''))
    out = run_args.work_root / 'out' / 'source'
    out.mkdir(parents=True)
    source_dir = run_args.work_root / 'tmp' / 'source'
    source_dir.mkdir(parents=True)
    (source_dir / 'source.npz').touch()
    meta = dict(complete=True, record_format=runner.RECORD_FORMAT, physics=physics(), optics_state=optics_state(state),
                id=state['id'], settings=settings(state), backend='numpy', polarization_model='depolarizing',
                mode='reduced-validation', code_hashes={'module': 'current'})
    (out / 'meta.json').write_text(json.dumps(meta))
    return out / '.worker.lock'


def test_extra_elevations_stop_while_a_worker_writes_the_source(run_args, state, monkeypatch):
    import fcntl

    lock = stale_source(run_args, state, monkeypatch)
    with lock.open('a') as writer:  # run() holds this lock while it rewrites source.npz, table.npz and meta.json
        fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match=r'E_EXTRA_SOURCE: source job is owned by a running worker'):
            runner.run_extra(run_args)
    opened = []
    real_open = type(lock).open

    def refuse_append(path, mode='r', *args, **kwargs):  # a lock file of another user, or a read-only mount
        opened.append((path.name, mode))
        if path == lock and mode == 'a':
            raise OSError(errno.EROFS, 'read-only file system')
        return real_open(path, mode, *args, **kwargs)

    with lock.open('r') as writer:
        fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monkeypatch.setattr(type(lock), 'open', refuse_append)
        with pytest.raises(RuntimeError, match=r'E_EXTRA_SOURCE: source job is owned by a running worker'):
            runner.run_extra(run_args)
    assert ('.worker.lock', 'r') in opened  # the shared hold was taken on a file opened for reading


def test_extra_elevations_output_must_differ_from_the_source(run_args, state, monkeypatch):
    stale_source(run_args, state, monkeypatch)
    run_args.out_name = run_args.source_out_name
    with pytest.raises(ValueError, match='E_EXTRA_SOURCE: output must differ from source'):
        runner.run_extra(run_args)
    assert sorted(p.name for p in (run_args.work_root / 'out' / 'source').iterdir()) == ['meta.json']  # left as it was


def test_extra_elevations_need_the_source_arrays_beside_the_record(run_args, state, monkeypatch):
    stale_source(run_args, state, monkeypatch)
    (run_args.work_root / 'tmp' / 'source' / 'source.npz').unlink()
    with pytest.raises(RuntimeError, match='E_EXTRA_SOURCE: source.npz missing'):
        runner.run_extra(run_args)


def test_extra_elevations_hold_the_source_against_a_rerun(run_args, state, monkeypatch):
    import fcntl

    lock = stale_source(run_args, state, monkeypatch)
    seen = {}

    def phase(_name, event, **_info):
        if event != 'source_reuse_start':
            return
        with lock.open('a') as other:  # a second derived job reads the same source
            fcntl.flock(other, fcntl.LOCK_SH | fcntl.LOCK_NB)
        with lock.open('a') as rerun:  # the source job started again under the same name
            try:
                fcntl.flock(rerun, fcntl.LOCK_EX | fcntl.LOCK_NB)
                seen['rerun'] = 'admitted'
            except BlockingIOError:
                seen['rerun'] = 'refused'

    monkeypatch.setattr(runner, 'phase', phase)
    with lock.open('a') as reader:  # another derived job already holds the source
        fcntl.flock(reader, fcntl.LOCK_SH | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match='E_EXTRA_SOURCE: density profile missing'):  # the first stop after the read
            runner.run_extra(run_args)
        assert seen == {'rerun': 'refused'}
    seen.clear()
    with pytest.raises(RuntimeError, match='E_EXTRA_SOURCE: density profile missing'):
        runner.run_extra(run_args)  # alone: only this job's own hold can refuse the rerun
    assert seen == {'rerun': 'refused'}
    with lock.open('a') as rerun:  # released when the derived job ends, also when it ends with an error
        fcntl.flock(rerun, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_script_path_peak():
    import runpy

    namespace = runpy.run_path(str(paths.PKG / 'checks/solver_diagnostics.py'))
    assert namespace['peak']() > 0


def test_batch_tolerance(state, monkeypatch):
    captured = []
    monkeypatch.setattr(content_identity, 'package_hashes', lambda: {})
    original = tables_from_sources.json.dumps

    def dumps(value, **kw):
        captured.append(value)
        return original(value, **kw)

    monkeypatch.setattr(tables_from_sources.json, 'dumps', dumps)
    tables_from_sources.signature_of(state, 'numpy', True, np.array([550.0]), np.array([-3.0]), 4, 6)
    assert captured[-1]['tolerance'] == runner.ANDERSON_TOLERANCE


def test_persistent_disconnect_preserves_reason(tmp_path, monkeypatch):
    from multiprocessing import connection
    from sosfuse2.solve import source_solver
    from sosfuse2.jobs import pipeline_execution

    closed = []
    monkeypatch.setenv('SOS_PERSISTENT_ROOT', str(tmp_path))
    monkeypatch.setenv('SOS_PERSISTENT_KEY', '00')
    monkeypatch.delenv('SOS_PERSISTENT_TEST_PREP_FAIL', raising=False)
    monkeypatch.setattr(connection, 'Client', lambda *a, **kw: SimpleNamespace(close=lambda: closed.append(True)))

    def disconnected(*args, **kwargs):
        raise ConnectionResetError('connection reset')

    monkeypatch.setattr(source_solver, 'Solver', disconnected)
    with pytest.raises(RuntimeError, match='E_PERSISTENT_SERVICE_LOST: ConnectionResetError: connection reset'):
        pipeline_execution.persistent_chunk(None, None, None, SimpleNamespace(), 'one', lambda *a, **kw: None)
    assert closed == [True]


def test_query_cache_uses_source_identity(tmp_path, monkeypatch):
    from sosfuse2.precompute import endpoint_identity, host_cache
    from sosfuse2.jobs import pipeline_tables

    monkeypatch.setattr(host_cache, 'enabled', lambda: True)
    monkeypatch.setattr(endpoint_identity, 'identity', lambda solver: ({}, 'geometry'))
    solver = SimpleNamespace(host_cache_root=tmp_path, geo=SimpleNamespace(),
                             ctx=SimpleNamespace(b=SimpleNamespace(sh=SimpleNamespace(OBS=0.1), R=6371.0)))
    observed = []

    class KeyCaptured(Exception):
        pass

    def cached(path, key, build):
        observed.append(key)
        raise KeyCaptured

    monkeypatch.setattr(host_cache, 'cached', cached)
    with pytest.raises(KeyCaptured):
        pipeline_tables.captured_queries(solver, [-3.0], [0], np.array([1.0]), np.array([2.0]), None)
    assert observed[0]['sources'] == {
        'sosfuse2/' + name: content_identity.file_sha(paths.PKG / name)
        for name in (
            'outputs/radiance_table.py', 'solve/ray_geometry.py', 'jobs/pipeline_tables.py',
            'solve/bundle_queries.py', 'precompute/query_cache.py',
        )
    }


def test_extra_source_without_density_is_rejected(run_args, state, monkeypatch):
    from sosfuse2.backends import compile_cache
    from sosfuse2.atmosphere import density

    monkeypatch.setattr(compile_cache, 'configure', lambda *args: None)
    monkeypatch.setattr(runner.threading, 'Thread', lambda **kw: SimpleNamespace(start=lambda: None))
    monkeypatch.setattr(runner, 'create_configured', lambda *args, **kw: (
        SimpleNamespace(fuse_state=state, density_optics=density.build(state)), {}))
    run_args.geometry_cache = run_args.work_root / 'geometry'
    out = run_args.work_root / 'out/source'
    out.mkdir(parents=True)
    source_dir = run_args.work_root / 'tmp/source'
    source_dir.mkdir(parents=True)
    (source_dir / 'source.npz').touch()
    meta = dict(complete=True, record_format=runner.RECORD_FORMAT, physics=physics(), optics_state=optics_state(state),
                id=state['id'], settings=settings(state), backend='numpy', polarization_model='depolarizing',
                mode='reduced-validation', code_hashes={'module': 'current'})
    (out / 'meta.json').write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match='E_EXTRA_SOURCE: density profile missing'):
        runner.run_extra(run_args)


def test_reduced_legacy_view_shape(tmp_path, state):
    cfg = settings(state)
    cfg['L'] = 32
    path = tmp_path / 'source.npz'
    source(path, state, cfg, 'v5')
    assert radiance_table.restored_settings(path, state, True, 'numpy') is None
    cfg['view_shape'] = [1, 2]
    source(path, state, cfg, 'v5')
    restored = radiance_table.restored_settings(path, state, True, 'numpy')
    _, _, el, az = radiance_table.restored_axes(restored)
    assert [len(el), len(az)] == cfg['view_shape']


@pytest.mark.parametrize('override', [dict(nphi=1, path_n=1), dict(nmu=2)])
def test_legacy_needs_the_legacy_grid(tmp_path, state, override):
    """L=32 alone does not make a source legacy: build_solver would rebuild the selftest grid, not the recorded one."""
    raw = tmp_path / 'settings.json'
    raw.write_text(json.dumps(dict(L=32, **override)))
    cfg = runner.resolve_settings(runner.settings_for(SimpleNamespace(reduced=True, settings_json=raw)), state)
    assert cfg['L'] == 32 and all(cfg[k] == v for k, v in override.items())
    path = tmp_path / 'source.npz'
    source(path, state, cfg, 'v5')
    assert radiance_table.restored_settings(path, state, True, 'numpy') == cfg


def test_worker_provenance_names_the_running_install():
    # The loose record keeps the full path so a run can be matched to its install; the archive strips it (pack_state).
    solver = SimpleNamespace(
        solve=lambda max_eval, tol: (None, {'tolerance': tol}), timings={},
        kernel=SimpleNamespace(L=16, domain=SimpleNamespace(top_km=80)),
    )
    runner.solve_chunk(solver, 2, 1e-3)
    worker = solver.timings['solve_worker']
    assert Path(worker['file']).resolve() == paths.PKG / '__init__.py'


def test_block_size_alone_is_signed(state, monkeypatch):
    for name in ('SOSFUSE2_BLOCK_SIZE', 'SOSFUSE2_KERNEL_FLAGS', 'SOSFUSE2_GROUND_SH_L'):
        monkeypatch.delenv(name, raising=False)
    parser = runner.build_parser()
    default_args = parser.parse_args(['--reduced'])
    explicit_args = parser.parse_args(['--reduced', '--block-size', '256'])
    default = runner.resolve_settings(runner.settings_for(default_args), state)
    explicit = runner.resolve_settings(runner.settings_for(explicit_args), state)
    assert 'kernel' not in default
    assert explicit['kernel']['block_size'] == 256
    monkeypatch.setenv('SOSFUSE2_BLOCK_SIZE', '256')
    assert explicit == runner.resolve_settings(runner.settings_for(default_args), state)
    assert runner.signed_record(state, default, 'numpy', True, 'depolarizing')[0] != runner.signed_record(
        state, explicit, 'numpy', True, 'depolarizing'
    )[0]


@pytest.mark.parametrize('failure', ['source', 'table'])
def test_interrupted_rerun_invalidates_meta_before_replacing_source(tmp_path, state, failure, monkeypatch):
    from sosfuse2.jobs import run_storage
    out, prepare = tmp_path / 'out', tmp_path / 'prepare'
    out.mkdir()
    prepare.mkdir()
    meta = out / 'meta.json'
    meta.write_text(json.dumps({'complete': True, 'signature': 'original'}))
    source = prepare / 'source.npz'
    source.write_bytes(b'old source')
    field = np.ones((1, 1, 1))
    savez = np.savez

    def save(target, **arrays):
        if failure == 'source' or 'radiance' in arrays:
            if hasattr(target, 'write'):
                target.write(b'partial')
            else:
                Path(target).write_bytes(b'partial')
            raise OSError('interrupted')
        savez(target, **arrays)

    monkeypatch.setattr(np, 'savez', save)
    with pytest.raises(OSError, match='interrupted'):
        run_storage.write_run_arrays(
            out, prepare, np.ones((1, 1, 1, 1)), np.array([550.]), np.array([-3.]), np.array([40.]), np.array([0.]),
            fields=[field], h=[0], chi=[0], moments=[], order=16, physical=physics(), optics=optics_state(state),
            record=dict(state=canonical_state(state), anderson_tol=1e-3, settings={}, backend='numpy',
                          polarization_model='depolarizing'),
        )
    assert json.loads(meta.read_text()) == {'complete': False, 'signature': 'original'}
    if failure == 'source':
        assert source.read_bytes() == b'old source'
    else:
        with np.load(source) as result:
            np.testing.assert_allclose(result['source'], field, rtol=1e-3, atol=0)
    assert list(prepare.iterdir()) == [source]


def test_block_256_from_the_environment_is_not_rebuilt_at_128(tmp_path, state, monkeypatch):
    """With SOSFUSE2_BLOCK_SIZE=256 for both the recorded source and this run, the kernel records match, but
    build_solver would construct block 128; the source is restored from its own settings instead."""
    monkeypatch.setenv('SOSFUSE2_BLOCK_SIZE', '256')
    monkeypatch.delenv('SOSFUSE2_KERNEL_FLAGS', raising=False)
    cfg = settings(state)
    cfg['L'] = 32
    assert cfg['kernel']['block_size'] == 256
    path = tmp_path / 'source.npz'
    source(path, state, cfg, 'v5')
    assert radiance_table.restored_settings(path, state, True, 'numpy') == cfg


def test_block_size_option_alone_restores_on_the_legacy_grid_and_odd_values_are_refused(tmp_path, state, monkeypatch):
    """A source recorded with --block-size 256 alone restores from its settings even when it looks like the legacy
    grid (L 32, default axes), whose rebuild would take the kernel of the environment; a recorded block size the runner
    cannot record, or a kernel entry that is not an object, is E_SOURCE_RECORD."""
    monkeypatch.delenv('SOSFUSE2_BLOCK_SIZE', raising=False)
    monkeypatch.delenv('SOSFUSE2_KERNEL_FLAGS', raising=False)
    cfg = runner.resolve_settings(runner.settings_for(SimpleNamespace(reduced=True, settings_json=None, block_size=256)),
                                  state)
    assert cfg['kernel']['block_size'] == 256
    cfg['L'] = 32
    path = tmp_path / 'source.npz'
    solver = source(path, state, cfg, 'v5')
    restored = radiance_table.restored_settings(path, state, True, 'numpy')
    assert restored == cfg
    assert radiance_table.load_source(path, solver, [550.0], settings=restored, backend='numpy').shape == (1, 571, 1)
    for kernel in (dict(cfg['kernel'], block_size=64), 'bad', dict(cfg['kernel'], block_size=True)):
        source(path, state, dict(cfg, kernel=kernel), 'v5')
        with pytest.raises(ValueError, match='E_SOURCE_RECORD'):
            radiance_table.restored_settings(path, state, True, 'numpy')
        with pytest.raises(ValueError, match='E_SOURCE_RECORD'):
            radiance_table.load_source(path, solver, [550.0], settings=dict(cfg, kernel=kernel), backend='numpy')
