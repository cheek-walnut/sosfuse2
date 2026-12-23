"""Live-worker detection for old and current state runner commands."""

import os
from functools import partial
from pathlib import Path

import pytest

from sosfuse2.solve.solver_settings import SolverSettings
from sosfuse2.jobs import tables_from_sources
from sosfuse2.solve import build


def test_live_workers_accepts_old_and_current_runner_paths(tmp_path, monkeypatch):
    proc = tmp_path / 'proc'
    # Only the program a Python interpreter runs counts: the script after its options, or the -m module.
    commands = (
        (['python', 'run_gpu_state_v3.py'], True),
        (['python', '-m', 'sosfuse2.run_gpu_state_v3'], True),
        (['python', '-m', 'sosfuse2.jobs.run_state'], True),
        (['python', 'jobs/run_state.py'], True),
        (['python', '/package/sosfuse2/jobs/run_state.py'], True),
        (['/usr/bin/python3.12', '-B', '-X', 'dev', '-W', 'ignore', '-m', 'sosfuse2.jobs.run_state'], True),
        (['python3', '-Bu', '-Wignore', '-msosfuse2.jobs.run_state'], True),
        (['python', '-I', '-Bm', 'sosfuse2.jobs.run_state'], True),
        (['python', '/other/notjobs/run_state.py'], False),
        (['python', '/other/jobs/run_state.py.backup'], False),
        (['python', 'sosfuse2.jobs.run_state'], False),  # a module name in the script place is not a module
        (['vim', '/package/sosfuse2/jobs/run_state.py'], False),
        (['git', 'diff', '--', 'src/sosfuse2/jobs/run_state.py'], False),
        (['python', '-m', 'pytest', '/package/sosfuse2/jobs/run_state.py'], False),
        (['python', '-c', 'import sys', 'jobs/run_state.py'], False),
        (['python', '-X', 'dev', 'tool.py', 'jobs/run_state.py'], False),
        (['python', '-X', '', '-m', 'sosfuse2.jobs.run_state'], True),  # an empty option value keeps its place
        (['python', '-X', '', '-c', 'import time  # /jobs/run_state.py'], False),
        (['python', '--', 'run_gpu_state_v3.py'], True),
    )
    for index, (command, _) in enumerate(commands):
        folder = proc / str(index + 1)
        folder.mkdir(parents=True)
        args = [*command, '--id', str(index), '--work-root', str(tmp_path)]
        (folder / 'cmdline').write_bytes(b'\0'.join(arg.encode() for arg in args) + b'\0')
    monkeypatch.setattr(tables_from_sources, 'Path', lambda path: proc if path == '/proc' else Path(path))
    assert tables_from_sources.live_workers() == {
        (str(tmp_path.resolve()), str(index)) for index, (_, matches) in enumerate(commands) if matches
    }


def test_numerical_environment_in_solve_and_stored_source_tables(tmp_path, monkeypatch):
    import json
    import shutil
    import sys
    from unittest.mock import patch

    from sosfuse2.jobs import run_inputs, run_options, run_state
    from sosfuse2.jobs.walkthrough import example_state
    from sosfuse2.outputs import radiance_table

    # One wavelength, small solar table, and a weakly scattering state for a short CPU solve.
    state = example_state()
    state.update(id='sample', runnable=True)
    state['parameters'].update(aod550=0.02, ssa=0.05, albedo=0.01)
    states = tmp_path / 'states.json'
    states.write_text(json.dumps(dict(states=[state])))
    settings = tmp_path / 'settings.json'
    settings.write_text(json.dumps(dict(nphi=1, path_n=1, view_shape=[2, 2], wavelengths_nm=[800.], anderson_tol=0.01)))
    for key in run_options.POOL_WORKER_ENV:
        monkeypatch.setenv(key, '1')
    monkeypatch.setattr(run_inputs, 'SUN_SCALE', 1)
    # The replay builds through solve.build, whose default solar column resolution does not follow run_state.
    monkeypatch.setattr(build, 'create_configured', partial(build.create_configured, sun_scale=1))
    monkeypatch.setenv('SOSFUSE2_MLX', '0')
    monkeypatch.delenv('SOSFUSE2_SUN_METHOD', raising=False)
    monkeypatch.setenv('SOSFUSE2_COLUMN_METHOD', ' gl24 ')

    common = ['--states', states, '--backend', 'numpy', '--reduced']
    solve = ['--id', 'sample', '--settings-json', settings, '--fixed-boxes', '--threads', '1', '--work-root', tmp_path]

    def run(module, *args):
        with patch.dict(os.environ), patch.object(sys, 'argv', [module.__name__, *map(str, [*common, *args])]):
            assert module.main() in (0, None)

    def record(path):
        return json.loads(path.read_text())['numerical_environment']

    run(run_state, *solve)
    origin = record(tmp_path / 'out/sample/meta.json')
    assert (origin['scope'], origin['sun_method'], origin['column_method']) == ('solve-and-query', 'gl', 'gl24')
    assert origin['overrides']['SOSFUSE2_COLUMN_METHOD'] == ' gl24 '
    assert 'SOSFUSE2_SUN_METHOD' not in origin['overrides']

    # The replay process can have different settings from the producer of source.npz.
    monkeypatch.setenv('SOSFUSE2_SUN_METHOD', ' exact ')
    run(run_state, *solve, '--out-name', 'extra', '--source-out-name', 'sample', '--extra-elevations=-4')
    source = tmp_path / 'tmp/sample/source.npz'
    batch = tmp_path / 'batch'
    (batch / 'tmp/sample').mkdir(parents=True)
    shutil.copyfile(source, batch / 'tmp/sample/source.npz')
    run(tables_from_sources, '--work-roots', batch, '--threads', '1')
    run(radiance_table, '--id', 'sample', '--prepare', tmp_path / 'prepare', '--source', source,
        '--out', tmp_path / 'single.npz')
    for path in (tmp_path / 'out/extra/meta.json', batch / 'out/sample/meta.json', tmp_path / 'single.npz.meta.json'):
        current = record(path)
        assert (current['scope'], current['sun_method'], current['column_method']) == ('query', 'exact', 'gl24')
        assert current['overrides']['SOSFUSE2_SUN_METHOD'] == ' exact '
        assert 'SOSFUSE2_WORK_ROOT' not in current['overrides']


def test_numerical_environment_defaults_and_invalid_methods(monkeypatch):
    import pytest
    from sosfuse2.solve.configuration import numerical_environment

    for key in ('SOSFUSE2_SUN_METHOD', 'SOSFUSE2_COLUMN_METHOD'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('SOSFUSE2_STRATO_HOST_NOPREFIX', '')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    record = numerical_environment('query', os.environ)
    assert (record['sun_method'], record['column_method']) == ('gl', 'table-v1')
    assert record['overrides']['SOSFUSE2_STRATO_HOST_NOPREFIX'] == ''
    assert 'CUDA_VISIBLE_DEVICES' not in record['overrides']
    for key in ('SUN_METHOD', 'COLUMN_METHOD'):
        with monkeypatch.context() as changed:
            changed.setenv('SOSFUSE2_' + key, 'unknown')
            with pytest.raises(ValueError, match='E_' + key):
                numerical_environment('query', os.environ)


def test_default_source_round_trip_and_density_records(tmp_path, monkeypatch):
    """A block-free NumPy state is reusable by both table command entry points."""
    import json
    import shutil
    import subprocess
    import sys

    import numpy as np

    from sosfuse2.atmosphere import density
    from sosfuse2.foundation import paths
    from sosfuse2.jobs import run_state

    state = next(s for s in run_state.read_states(paths.ASSETS / 'states_v2.json', True) if s['id'] == 'clear_34')
    assert 'density' not in state
    state['parameters']['o4'] = False
    state['stratosphere'] = dict(status='disabled')
    states = tmp_path / 'states.json'
    states.write_text(json.dumps(dict(states=[state])))
    for name in ('SOSFUSE2_SUN_WORKERS', 'SOSFUSE2_GROUND_WORKERS', 'SOSFUSE2_COLUMN_WORKERS'):
        monkeypatch.setenv(name, '1')
    monkeypatch.setenv('SOSFUSE2_OFFLINE', '1')

    def run(module, *args, code=0):
        proc = subprocess.run(
            [sys.executable, '-B', '-m', module, *map(str, args)],
            capture_output=True, text=True, timeout=600, env=paths.child_env(),
        )
        assert proc.returncode == code, proc.stdout + proc.stderr
        return proc.stdout + proc.stderr

    run('sosfuse2.jobs.run_state', '--states', states, '--id', state['id'], '--reduced', '--backend', 'numpy', '--threads', '1', '--work-root', tmp_path / 'solve')
    source = tmp_path / 'solve/tmp' / state['id'] / 'source.npz'
    batch_root = tmp_path / 'batch'
    batch_source = batch_root / 'tmp' / state['id'] / 'source.npz'
    batch_source.parent.mkdir(parents=True)
    shutil.copyfile(source, batch_source)
    batch_args = ('--states', states, '--work-roots', batch_root, '--reduced', '--backend', 'numpy', '--threads', '1')
    run('sosfuse2.jobs.tables_from_sources', *batch_args)
    cli = tmp_path / 'single/table.npz'
    cli.parent.mkdir()
    single_args = ('--states', states, '--id', state['id'], '--source', source, '--prepare', tmp_path / 'prepare', '--out', cli, '--reduced', '--backend', 'numpy')
    run('sosfuse2.outputs.radiance_table', *single_args)
    expected = density.build(state)['meta']
    for path in (batch_root / 'out' / state['id'] / 'meta.json', cli.with_name('meta.json')):
        assert json.loads(path.read_text())['density'] == expected
    with np.load(source) as saved:
        arrays = dict(saved)
    record = json.loads(str(arrays['source_record']))
    assert record['state']['density'] == density.DEFAULTS
    record['state'].pop('density')
    arrays['source_record'] = np.array(json.dumps(record))
    np.savez(source, **arrays)
    rejected_root = tmp_path / 'rejected'
    rejected_source = rejected_root / 'tmp' / state['id'] / 'source.npz'
    rejected_source.parent.mkdir(parents=True)
    shutil.copyfile(source, rejected_source)
    rejected_args = tuple(rejected_root if value == batch_root else value for value in batch_args)
    assert 'E_SOURCE_DENSITY' in run('sosfuse2.jobs.tables_from_sources', *rejected_args, code=1)
    assert 'E_SOURCE_DENSITY' in run('sosfuse2.outputs.radiance_table', *single_args, code=1)


def test_block_size_option_alone_source_is_restored_by_both_table_commands(tmp_path, monkeypatch):
    """--block-size without SOSFUSE2_BLOCK_SIZE is recorded in settings.kernel; both table commands restore it."""
    import json
    import shutil
    import subprocess
    import sys

    from sosfuse2.foundation import paths
    from sosfuse2.jobs import run_state

    state = next(s for s in run_state.read_states(paths.ASSETS / 'states_v2.json', True) if s['id'] == 'clear_34')
    state['parameters']['o4'] = False
    state['stratosphere'] = dict(status='disabled')
    states = tmp_path / 'states.json'
    states.write_text(json.dumps(dict(states=[state])))
    for name in ('SOSFUSE2_SUN_WORKERS', 'SOSFUSE2_GROUND_WORKERS', 'SOSFUSE2_COLUMN_WORKERS'):
        monkeypatch.setenv(name, '1')
    monkeypatch.setenv('SOSFUSE2_OFFLINE', '1')
    monkeypatch.delenv('SOSFUSE2_BLOCK_SIZE', raising=False)
    monkeypatch.delenv('SOSFUSE2_KERNEL_FLAGS', raising=False)

    def run(module, *args, code=0, env=None):
        proc = subprocess.run(
            [sys.executable, '-B', '-m', module, *map(str, args)],
            capture_output=True, text=True, timeout=600, env=paths.child_env(env),
        )
        assert proc.returncode == code, proc.stdout + proc.stderr
        return proc.stdout + proc.stderr

    run('sosfuse2.jobs.run_state', '--states', states, '--id', state['id'], '--reduced', '--backend', 'numpy',
        '--threads', '1', '--block-size', '256', '--work-root', tmp_path / 'solve')
    source = tmp_path / 'solve/tmp' / state['id'] / 'source.npz'
    import numpy as np

    with np.load(source) as saved:
        kernel = json.loads(str(saved['source_record']))['settings']['kernel']
    assert kernel['block_size'] == 256 and kernel['flags'] == []
    batch_root = tmp_path / 'batch'
    (batch_root / 'tmp' / state['id']).mkdir(parents=True)
    shutil.copyfile(source, batch_root / 'tmp' / state['id'] / 'source.npz')
    run('sosfuse2.jobs.tables_from_sources', '--states', states, '--work-roots', batch_root, '--reduced',
        '--backend', 'numpy', '--threads', '1')
    assert json.loads((batch_root / 'out' / state['id'] / 'meta.json').read_text())['complete']
    cli = tmp_path / 'single/table.npz'
    cli.parent.mkdir()
    single_args = ('--states', states, '--id', state['id'], '--source', source, '--prepare', tmp_path / 'prepare',
                   '--out', cli, '--reduced', '--backend', 'numpy')
    run('sosfuse2.outputs.radiance_table', *single_args)
    assert cli.is_file()
    # The environment may still name a block size, but not another one than the source records.
    other = dict(paths.child_env(), SOSFUSE2_BLOCK_SIZE='128')
    assert 'E_KERNEL_BLOCK_SIZE' in run('sosfuse2.outputs.radiance_table', *single_args, code=1, env=other)
    # --config C3 (block 256) wins over the variable, so the source is accepted.
    run('sosfuse2.outputs.stokes', '--source', source, '--prepare', tmp_path / 'stokes', '--out', tmp_path / 'q.npz',
        '--sun', '-6', '--view', '45', '0', '--observer-backend', 'numpy', '--config', 'C3', env=other)


def test_external_optics_reuse_through_both_table_commands(tmp_path, monkeypatch, capsys):
    import hashlib
    import json
    import shutil
    import sys
    from unittest.mock import patch

    import numpy as np
    import pytest

    from sosfuse2.atmosphere import density, stratosphere, tropo_mie
    from sosfuse2.foundation import paths
    from sosfuse2.jobs import run_inputs, run_options, run_state
    from sosfuse2.outputs import pack_state, preview_functions, radiance_table
    from sosfuse2.solve.source_iteration import Solver

    state = next(s for s in run_state.read_states(paths.ASSETS / 'states_v2.json', True) if s['id'] == 'clear_34')
    state['density'] = dict(density.LEGACY)
    state['parameters'].update(o4=False, stratosphere_tau550=0.004, aod550=0.02, albedo=0.01, ssa=0.05)
    tables = {}
    expected = {}
    for layer, asset in [('stratosphere', stratosphere.DEFAULT), ('troposphere', tropo_mie.DEFAULT)]:
        path = tmp_path / layer / 'optics.json'
        path.parent.mkdir()
        shutil.copyfile(asset, path)
        tables[layer] = path
        expected[f'external/{layer}/optics.json'] = hashlib.sha256(asset.read_bytes()).hexdigest()
    state['stratosphere'] = dict(status='enabled', optics_table=str(tables['stratosphere']))
    state['troposphere_phase'] = dict(status='enabled', model='mie', optics_table=str(tables['troposphere']))
    states = tmp_path / 'states.json'
    states.write_text(json.dumps(dict(states=[state])))
    settings = tmp_path / 'settings.json'
    settings.write_text(json.dumps(dict(L=32, nphi=1, path_n=1)))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    for name in run_options.POOL_WORKER_ENV:
        monkeypatch.setenv(name, '1')
    monkeypatch.setattr(run_inputs, 'SUN_SCALE', 1)
    # The replay builds through solve.build, whose default solar column resolution does not follow run_state.
    monkeypatch.setattr(build, 'create_configured', partial(build.create_configured, sun_scale=1))
    monkeypatch.setattr(stratosphere, '_GEOM_MEMO', {})
    projection = preview_functions.projection
    monkeypatch.setattr(preview_functions, 'projection', lambda w, h, fov, tilt: projection(32, 18, fov, tilt))

    # A fixed isotropic source keeps this file-identity test independent of transport convergence.
    def constant_source(solver, field):
        result = np.zeros_like(field)
        result[:, :3] = 1e-6
        return result

    monkeypatch.setattr(Solver, 'apply', constant_source)
    monkeypatch.setattr(Solver, 'boxes', lambda solver, field: np.broadcast_to(field[0, 0], (5, 7, solver.s.W)))

    def run(module, *args):
        monkeypatch.setattr(sys, 'argv', [module.__name__, '--states', str(states), *map(str, args)])
        with patch.dict(os.environ), patch.object(pack_state, 'previews', pack_state.previews):
            return module.main()

    run(run_state, '--backend', 'auto', '--threads', '1', '--settings-json', settings, '--id', state['id'],
        '--work-root', tmp_path / 'solve')
    captured = capsys.readouterr()
    assert 'W_REDUCED_GRID' in captured.err
    packed = next(json.loads(line) for line in captured.out.splitlines() if '"phase": "pack_done"' in line)
    primary = tmp_path / 'solve/out' / state['id']
    for record in (packed, json.loads((primary / 'meta.json').read_text())):
        assert record['mode'] == 'reduced-validation' and record['reduced_by_backend'] is True
        assert record['grid_purpose'] == 'software validation only'
    source = tmp_path / 'batch/tmp' / state['id'] / 'source.npz'
    source.parent.mkdir(parents=True)
    shutil.copyfile(tmp_path / 'solve/tmp' / state['id'] / 'source.npz', source)
    with np.load(source) as archive:
        arrays = dict(archive)
    record = json.loads(str(arrays['source_record']))
    assert record['external_optics_sha256'] == expected

    single = tmp_path / 'single/table.npz'
    single.parent.mkdir()
    one = (radiance_table, '--id', state['id'], '--source', source, '--prepare', tmp_path / 'prepare',
           '--out', single, '--reduced', '--backend', 'numpy')
    batch = (tables_from_sources, '--work-roots', tmp_path / 'batch', '--reduced', '--backend', 'numpy', '--threads', '1')

    def rejected():
        with pytest.raises(ValueError, match='E_SOURCE_OPTICS'):
            run(*one)
        assert run(*batch) == 1
        assert 'E_SOURCE_OPTICS' in capsys.readouterr().out

    run(*one)
    assert run(*batch) == 0
    out = tmp_path / 'batch/out' / state['id']
    batch_meta = json.loads((out / 'meta.json').read_text())
    assert {k: batch_meta['code_hashes'][k] for k in expected} == expected
    assert json.loads(single.with_name('meta.json').read_text())['external_optics_sha256'] == expected
    for replay in (single, out / 'table.npz'):
        np.testing.assert_allclose(radiance_table.read_table(replay)[1],
                                   radiance_table.read_table(primary / 'table.npz')[1], rtol=1e-3, atol=0)
    wl, hs, el, az = radiance_table.axes(True)

    def batch_signature():
        signature, _ = tables_from_sources.signature_of(state, 'numpy', True, wl, hs, len(el), len(az), record['settings'])
        return signature

    assert batch_signature() == batch_meta['signature']
    for path in tables.values():
        original = path.read_bytes()
        path.write_bytes(original + b'\n')
        assert batch_signature() != batch_meta['signature']
        rejected()
        path.write_bytes(original)

    del record['external_optics_sha256']
    np.savez(source, **dict(arrays, source_record=json.dumps(record)))
    rejected()
    assert json.loads((out / 'meta.json').read_text()) == batch_meta


def test_live_workers_resolve_defaults_and_relative_roots_from_process_cwd(tmp_path, monkeypatch):
    proc = tmp_path / 'proc'
    cwd = tmp_path / 'worker-cwd'
    cwd.mkdir()
    for index, options in enumerate(([], ['--work-root=relative', '--out-name=custom'], ['--id', 'other']), start=1):
        directory = proc / str(index)
        directory.mkdir(parents=True)
        (directory / 'cwd').symlink_to(cwd, target_is_directory=True)
        argv = ['python', '-m', 'sosfuse2.jobs.run_state', *options]
        (directory / 'cmdline').write_bytes(b'\0'.join(x.encode() for x in argv))
    monkeypatch.setattr(tables_from_sources, 'Path', lambda path: proc if path == '/proc' else Path(path))
    assert tables_from_sources.live_workers() == {
        (str(cwd / 'work'), 'clear_34'), (str(cwd / 'relative'), 'custom'), (str(cwd / 'work'), 'other'),
    }


def test_table_output_is_source_is_refused_before_the_source_is_read(tmp_path, monkeypatch, capsys):
    """`--out` is replaced by the table, so naming the source there (directly, through a link, or as a second name of
    the same file) stops with exit status 2 before the source, the states file or a solver is touched."""
    import sys

    import pytest

    from sosfuse2.outputs import radiance_table

    content = b'not an archive: the command must stop before it opens this file'
    source = tmp_path / 'source.npz'
    source.write_bytes(content)
    linked = tmp_path / 'linked.npz'
    linked.symlink_to(source)
    second_name = tmp_path / 'second.npz'
    os.link(source, second_name)
    for out in (source, tmp_path / 'sub' / '..' / 'source.npz', linked, second_name):
        monkeypatch.setattr(sys, 'argv', [
            'radiance_table', '--id', 'A', '--states', str(tmp_path / 'missing.json'), '--source', str(source),
            '--prepare', str(tmp_path / 'prepare'), '--out', str(out), '--backend', 'numpy', '--reduced',
        ])
        with pytest.raises(SystemExit) as stop:
            radiance_table.main()
        assert stop.value.code == 2 and 'E_TABLE_OUTPUT_IS_SOURCE' in capsys.readouterr().err, out
        assert source.read_bytes() == content and linked.is_symlink() and second_name.read_bytes() == content
    assert sorted(p.name for p in tmp_path.iterdir()) == ['linked.npz', 'second.npz', 'source.npz']


def test_table_output_is_source_check_passes_a_different_file(tmp_path, monkeypatch, capsys):
    """Another path in the same folder is not the source: the command goes on to read the states file (absent here)."""
    import sys

    import pytest

    from sosfuse2.outputs import radiance_table

    source = tmp_path / 'source.npz'
    source.write_bytes(b'x')
    monkeypatch.setattr(sys, 'argv', [
        'radiance_table', '--id', 'A', '--states', str(tmp_path / 'missing.json'), '--source', str(source),
        '--prepare', str(tmp_path / 'prepare'), '--out', str(tmp_path / 'table.npz'), '--backend', 'numpy', '--reduced',
    ])
    with pytest.raises((OSError, ValueError)):
        radiance_table.main()
    assert 'E_TABLE_OUTPUT_IS_SOURCE' not in capsys.readouterr().err and source.read_bytes() == b'x'


def test_radiance_table_protects_source_from_sidecar_and_temp_outputs(tmp_path, monkeypatch, capsys):
    """Source files matching metadata or exported first-order outputs are refused before compute,
    and per-call temporary names keep .tmp source files intact and clean up on write failure."""
    import json
    import sys

    import numpy as np
    import pytest

    from sosfuse2.outputs import radiance_table

    # Source matching the metadata output path is refused before reading source or states.
    for out_name, meta_name in (('table.npz', 'meta.json'), ('custom.npz', 'custom.npz.meta.json')):
        folder = tmp_path / out_name.replace('.', '_')
        folder.mkdir()
        source = folder / meta_name
        source.write_bytes(b'protected meta source')
        monkeypatch.setattr(sys, 'argv', [
            'radiance_table', '--id', 'A', '--states', str(tmp_path / 'missing.json'), '--source', str(source),
            '--prepare', str(tmp_path / 'prepare'), '--out', str(folder / out_name), '--backend', 'numpy', '--reduced',
        ])
        with pytest.raises(SystemExit) as stop:
            radiance_table.main()
        assert stop.value.code == 2 and 'E_TABLE_OUTPUT_IS_SOURCE' in capsys.readouterr().err
        assert source.read_bytes() == b'protected meta source'

    # Source matching first_order output is refused only when export_first_order is enabled.
    from sosfuse2.jobs.walkthrough import example_state

    state = example_state()
    state.update(id='sample', runnable=True)
    states = tmp_path / 'states.json'
    states.write_text(json.dumps(dict(states=[state])))
    for export_flag in (True, False):
        folder = tmp_path / f'first_{export_flag}'
        folder.mkdir()
        source = folder / 'first_order.npz'
        np.savez(source, source_record=json.dumps(dict(state=state, settings={})), wavelength_nm=[550.])
        protected = source.read_bytes()
        monkeypatch.setattr(radiance_table, 'restored_settings', lambda *a, **kw: {
            'export_first_order': export_flag, 'wavelengths_nm': [550.0], 'solar_elevation_deg': [-3.0, -6.0], 'view_shape': [4, 6],
        })
        called = []

        def fake_restored(*a, **kw):
            called.append(True)
            raise RuntimeError('STOP_BEFORE_WRITE')

        monkeypatch.setattr(radiance_table, 'restored_table', fake_restored)
        monkeypatch.setattr(sys, 'argv', [
            'radiance_table', '--id', 'sample', '--states', str(states), '--source', str(source),
            '--prepare', str(tmp_path / 'prepare'), '--out', str(folder / 'table.npz'), '--backend', 'numpy', '--reduced',
        ])
        if export_flag:
            with pytest.raises(SystemExit) as stop:
                radiance_table.main()
            assert stop.value.code == 2 and 'E_TABLE_OUTPUT_IS_SOURCE' in capsys.readouterr().err
            assert not called
        else:
            with pytest.raises(RuntimeError, match='STOP_BEFORE_WRITE'):
                radiance_table.main()
            assert called == [True]
        assert source.read_bytes() == protected

    # Writing a table or metadata uses per-call temporary names so existing *.tmp files are preserved and failures clean up.
    tmp_dir = tmp_path / 'tmp_safe'
    tmp_dir.mkdir()
    table_tmp_source = tmp_dir / 'table.npz.tmp'
    meta_tmp_source = tmp_dir / 'meta.json.tmp'
    table_tmp_source.write_bytes(b'keep table tmp')
    meta_tmp_source.write_bytes(b'keep meta tmp')
    wl, hs, el, az = radiance_table.axes(True)
    table = np.ones((len(hs), len(el), len(az), len(wl)), 'f4')
    radiance_table.save_table(tmp_dir / 'table.npz', table, wl, hs, el, az)
    radiance_table.mark_incomplete(tmp_dir / 'table.npz')
    assert table_tmp_source.read_bytes() == b'keep table tmp'
    assert meta_tmp_source.read_bytes() == b'keep meta tmp'
    assert sorted(p.name for p in tmp_dir.iterdir()) == ['meta.json', 'meta.json.tmp', 'table.npz', 'table.npz.tmp']

    with monkeypatch.context() as m:
        m.setattr(np, 'savez_compressed', lambda *a, **kw: (_ for _ in ()).throw(OSError('disk full')))
        with pytest.raises(OSError, match='disk full'):
            radiance_table.save_table(tmp_dir / 'table.npz', table, wl, hs, el, az)
    assert sorted(p.name for p in tmp_dir.iterdir()) == ['meta.json', 'meta.json.tmp', 'table.npz', 'table.npz.tmp']


def test_batch_restores_source_density_for_bundled_state(tmp_path, monkeypatch):
    """tables_from_sources restores non-default density from source.npz for a bundled state without a density block."""
    import json
    import shutil
    import sys
    from unittest.mock import patch

    from sosfuse2.atmosphere import density
    from sosfuse2.jobs import run_inputs, run_options, run_state
    from sosfuse2.jobs.walkthrough import example_state

    state = example_state()
    state.pop('density', None)
    state.update(id='sample_alt', runnable=True)
    state['parameters'].update(aod550=0.02, ssa=0.05, albedo=0.01, o4=False)
    state['stratosphere'] = dict(status='disabled')
    states = tmp_path / 'states.json'
    states.write_text(json.dumps(dict(states=[state])))
    settings = tmp_path / 'settings.json'
    settings.write_text(json.dumps(dict(nphi=1, path_n=1, view_shape=[2, 2], wavelengths_nm=[800.], anderson_tol=0.01)))
    for key in run_options.POOL_WORKER_ENV:
        monkeypatch.setenv(key, '1')
    monkeypatch.setattr(run_inputs, 'SUN_SCALE', 1)
    monkeypatch.setattr(build, 'create_configured', partial(build.create_configured, sun_scale=1))
    monkeypatch.setenv('SOSFUSE2_MLX', '0')

    def run(module, *args):
        with patch.dict(os.environ), patch.object(sys, 'argv', [module.__name__, *map(str, args)]):
            assert module.main() in (0, None)

    run(run_state, '--states', states, '--id', 'sample_alt', '--reduced', '--backend', 'numpy',
        '--settings-json', settings, '--fixed-boxes', '--threads', '1',
        '--density-profile', 'exp8', '--ozone-profile', 'triangle', '--rayleigh-column', 'keep',
        '--work-root', tmp_path / 'solve')
    batch = tmp_path / 'batch'
    batch_source = batch / 'tmp/sample_alt/source.npz'
    batch_source.parent.mkdir(parents=True)
    shutil.copyfile(tmp_path / 'solve/tmp/sample_alt/source.npz', batch_source)
    run(tables_from_sources, '--states', states, '--work-roots', batch, '--reduced', '--backend', 'numpy', '--threads', '1')
    meta = json.loads((batch / 'out/sample_alt/meta.json').read_text())
    expected = density.build(dict(state, density=dict(density.LEGACY)))['meta']
    assert meta['complete'] is True and meta['density'] == expected
    args = tables_from_sources.parser().parse_args(['--work-roots', str(batch), '--reduced', '--backend', 'numpy'])
    assert tables_from_sources.output_complete(batch / 'out/sample_alt', batch / 'pack/sample_alt.tar.zst',
                                               batch_source, state, args, settings=SolverSettings())


def test_tables_from_sources_checks_zstd_unless_dry_run(tmp_path, monkeypatch):
    """Missing zstd fails immediately in main() before processing, while --dry-run still succeeds."""
    import shutil
    import sys

    import pytest

    monkeypatch.setattr(shutil, 'which', lambda name: None if name == 'zstd' else name)
    monkeypatch.setattr(tables_from_sources, 'process', lambda *a, **kw: pytest.fail('ran process without zstd'))
    monkeypatch.setattr(sys, 'argv', [
        'tables_from_sources', '--work-roots', str(tmp_path), '--reduced', '--backend', 'numpy', '--threads', '1',
    ])
    with pytest.raises(RuntimeError, match='E_ZSTD_MISSING'):
        tables_from_sources.main()
    monkeypatch.setattr(sys, 'argv', [
        'tables_from_sources', '--work-roots', str(tmp_path), '--reduced', '--backend', 'numpy', '--threads', '1', '--dry-run',
    ])
    assert tables_from_sources.main() == 0


@pytest.mark.parametrize('option, message', [
    (['--ids'], 'expected at least one argument'),  # an empty list would select every stored source
    (['--batch', '0'], 'E_TABLE_BATCH'),
    (['--batch', '-1'], 'E_TABLE_BATCH'),
])
def test_batch_command_refuses_unusable_options(tmp_path, monkeypatch, capsys, option, message):
    import sys

    monkeypatch.setattr(sys, 'argv', ['tables_from_sources', '--work-roots', str(tmp_path), '--dry-run', *option])
    with pytest.raises(SystemExit) as stop:
        tables_from_sources.main()
    assert stop.value.code == 2 and message in capsys.readouterr().err


@pytest.mark.parametrize('fails', [False, True])
def test_batch_command_gives_the_environment_back(tmp_path, monkeypatch, fails):
    import sys

    monkeypatch.setenv('OMP_NUM_THREADS', '7')
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    before, seen = dict(os.environ), []

    def candidates(roots, ids):
        seen.append((os.environ['OMP_NUM_THREADS'], os.environ['CUDA_VISIBLE_DEVICES']))
        if fails:
            raise RuntimeError('stop')
        return []

    monkeypatch.setattr(tables_from_sources, 'candidates', candidates)
    monkeypatch.setattr(sys, 'argv', ['tables_from_sources', '--work-roots', str(tmp_path), '--dry-run', '--gpu', '2'])
    if fails:
        with pytest.raises(RuntimeError, match='stop'):
            tables_from_sources.main()
    else:
        assert tables_from_sources.main() == 0
    assert seen == [('4', '2')] and dict(os.environ) == before
