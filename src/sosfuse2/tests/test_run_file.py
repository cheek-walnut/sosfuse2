"""The run file: the same values give the same settings from the file, the retired variables and the options."""

import argparse
import json
import os
from dataclasses import fields, is_dataclass
from types import SimpleNamespace

import pytest

from sosfuse2.backends import flags_env
from sosfuse2.foundation import run_file
from sosfuse2.jobs import pipeline_options, precompile, run_options, run_state
from sosfuse2.solve.solver_settings import SolverSettings

# One value of each key that differs from the default, and its text in the retired variable.
VALUES = dict(
    column_method='gl24', sun_method='exact', column_workers=3, sun_workers=4, ground_workers=5, geometry_workers=6,
    host_cache=False, kernel_flags=['STRATO'], block_size=256, ground_sh=24, fmad=False, fastmath=True,
    deterministic=True, ksplit=0, ksplit_fallback=False, ksplit_aero_mb=1.5, device_profile='split',
    launch_budget_seconds=0, launch_target_seconds=2.5, launch_pause_ms=0.5, launch_cells=0, pool_limit_gib=4,
    field_reserve=20, field_reserve_min=1, anderson_history='host', rss_gb=12, mlx=True, mlx_tile_samples=4096,
)


def text(value):
    return str(int(value)) if isinstance(value, bool) else ','.join(value) if isinstance(value, list) else str(value)


def write(path, **parts):
    path.write_text(json.dumps(dict(run_file=1, **parts)))
    return path


def resolve(environ, file=None, options=None):
    given = run_file.execution(environ, file, options)
    return SolverSettings.resolve(given.values, environ), given


def test_every_key_has_a_test_value():
    assert set(VALUES) == set(run_file.EXECUTION)


@pytest.mark.parametrize('name', VALUES)
def test_file_and_variable_give_the_same_settings(name, tmp_path):
    file = run_file.load(write(tmp_path / 'run.json', execution={name: VALUES[name]}))
    from_file, given = resolve({}, file)
    assert from_file != SolverSettings() and given.sources == {name: 'file'}
    environ = {run_file.VARIABLES[name]: text(VALUES[name])}
    from_variable, given = resolve(environ)
    assert from_variable == from_file and given.sources == {name: 'environment'}
    assert environ == {} and given.retired == (run_file.VARIABLES[name],)
    assert run_file.VARIABLES[name] in run_file.retired_message(given.retired)


def test_a_variable_replaces_the_file_and_an_option_replaces_both(tmp_path):
    file = run_file.load(write(tmp_path / 'run.json', execution=dict(ksplit=3, ground_sh=16, block_size=256)))
    settings, given = resolve({'SOSFUSE2_KSPLIT': '', 'SOSFUSE2_GROUND_SH_L': '', 'SOSFUSE2_BLOCK_SIZE': '64'}, file,
                              dict(ground_sh=24, block_size=128))
    # An empty variable selects the default over the file. A variable that an option replaces is not read.
    assert (settings.transport.ksplit, settings.transport.ground_sh, settings.block_size) == (None, 24, 128)
    assert given.sources == dict(ksplit='environment', ground_sh='option', block_size='option')


def test_settings_fields_are_keys_paths_or_diagnostics():
    """A new field of SolverSettings needs a key in the run file or a place in this list."""
    kept = {
        'columns.strato_walk', 'columns.strato_component_radius', 'preparation.column_cache', 'preparation.table_cache',
        'preparation.job_root', 'preparation.attach_cache', 'transport.fl_project', 'transport.verify',
        'transport.verify_rtol', 'transport.verify_atol', 'device.compile_cache', 'device.vram_trace',
        'mlx.eval_shadow', 'mlx.query_shadow',
    }
    found = set()
    for item in fields(SolverSettings):
        value = getattr(SolverSettings(), item.name)
        found |= {f'{item.name}.{x.name}' for x in fields(value)} if is_dataclass(value) else {item.name}
    found = {name for name in found if not name.startswith('diagnostics.')}
    assert found == kept | {key.field for key in run_file.EXECUTION.values()}


@pytest.mark.parametrize('document, message', [
    (dict(run_file=2), 'run_file must be 1'),
    (dict(run_file=1, physics={}), 'unknown sections'),
    (dict(run_file=1, execution=dict(kspilt=1)), 'unknown key execution.kspilt'),
    (dict(run_file=1, queue=dict(threads=1)), 'unknown key queue.threads'),
    (dict(run_file=1, execution=None), 'execution: expected an object'),
    (dict(run_file=1, execution=dict(host_cache='false')), 'execution.host_cache: expected true or false'),
    (dict(run_file=1, execution=dict(host_cache=0.0)), 'execution.host_cache: expected true or false'),
    (dict(run_file=1, execution=dict(ksplit=None)), 'execution.ksplit: expected an integer'),
    (dict(run_file=1, execution=dict(threads=True)), 'execution.threads: expected an integer'),
    (dict(run_file=1, execution=dict(threads=8.0)), 'execution.threads: expected an integer'),
    (dict(run_file=1, execution=dict(rss_gb=10**400)), 'execution.rss_gb: expected a finite number'),
])
def test_wrong_documents_are_refused(document, message):
    with pytest.raises(ValueError, match=f'^E_RUN_FILE: {message}'):
        run_file.sections(document)


def test_a_value_out_of_range_has_the_code_of_its_key(tmp_path):
    with pytest.raises(ValueError, match='^E_KSPLIT_FLAGS: execution.ksplit must be 0, 1, 2 or 3, got 4'):
        run_file.sections(dict(run_file=1, execution=dict(ksplit=4)))


def test_settings_alone_and_an_empty_run_file_are_the_same_run(tmp_path):
    grids = []
    for name, content in (('plain', {}), ('run', dict(run_file=1)), ('sections', dict(run_file=1, settings={}))):
        path = tmp_path / f'{name}.json'
        path.write_text(json.dumps(content))
        grids.append(run_state.settings_for(SimpleNamespace(settings_json=path, reduced=True), settings=SolverSettings()))
    assert grids[0] == grids[1] == grids[2]


def test_typed_options_win_and_are_recognized_by_name(tmp_path):
    path = write(tmp_path / 'run.json', state=dict(density_profile='usstd76'),
                 execution=dict(threads=8, keep_geometry=True, max_eval=20), queue=dict(workers=1, persistent=True))
    a = run_file.parse_args(run_options.build_parser(description=''),
                            ['--settings-json', str(path), '--no-keep-geometry', '--max-eval', '20'])
    assert (a.threads, a.keep_geometry, a.max_eval, a.density_profile) == (8, False, 20, 'usstd76')
    assert a.typed == {'settings_json', 'keep_geometry', 'max_eval'}
    sources = run_file.sources(run_file.Execution(), a)
    assert (sources['threads'], sources['max_eval'], sources['group']) == ('file', 'option', 'default')
    assert (sources['density_profile'], sources['ozone_profile']) == ('file', 'state')
    queue = run_file.parse_args(pipeline_options.parser(), ['--settings-json', str(path), '--no-persistent'])
    assert (queue.workers, queue.persistent) == ('1', False)


def test_an_option_of_the_file_is_checked_by_the_parser(tmp_path, capsys):
    path = write(tmp_path / 'run.json', execution=dict(backend='metal'))
    with pytest.raises(SystemExit):
        run_file.parse_args(run_options.build_parser(description=''), ['--settings-json', str(path)])
    assert 'invalid choice' in capsys.readouterr().err


@pytest.mark.parametrize('request_gb, expected', [(None, 5.0), ('4', 4.0), ('6', None)])
def test_rss_limit_of_the_file_and_the_request(tmp_path, monkeypatch, request_gb, expected):
    path = write(tmp_path / 'run.json', execution=dict(rss_gb=5))
    seen = []
    monkeypatch.setattr(run_state, 'run', lambda a, environ: seen.append((a.solver.rss_gb, a.rss_gb)))
    argv = ['run_state', '--work-root', str(tmp_path), '--backend', 'numpy', '--reduced', '--settings-json', str(path)]
    monkeypatch.setattr('sys.argv', argv + (['--rss-gb', request_gb] if request_gb else []))
    monkeypatch.setenv('SOSFUSE2_STATE_ID', '')
    if expected is None:
        with pytest.raises(SystemExit):
            run_state.main()
    else:
        run_state.main()
        assert seen == [(5.0, expected)]


def test_queue_children_read_the_resolved_copy(tmp_path):
    """Children get no retired variable, the values of the parent, and its sources."""
    from sosfuse2.jobs.pipeline_children import queue_environment

    path = write(tmp_path / 'run.json', settings=dict(L=16), execution=dict(ksplit=0, column_workers=2))
    a = run_file.parse_args(pipeline_options.parser(), [
        '--ids', 'clear_34', '--backend', 'numpy', '--workers', '1', '--settings-json', str(path), '--reduced'])
    environ = {'SOSFUSE2_ANDERSON_HISTORY': 'host'}
    a = pipeline_options.validate(a, environ)
    env, execution, _ = queue_environment(a, environ)
    assert not set(env) & set(run_file.VARIABLES.values())
    copy = tmp_path / 'copy.json'
    run_file.write(copy, a, execution)
    child = run_file.load(copy)
    assert child.settings == dict(L=16) and child.options['threads'] == a.threads
    for name, value in execution.values.items():
        assert child.execution[name] == value
    settings = SolverSettings.resolve(child.execution, {})
    assert (settings.anderson_history, settings.transport.ksplit) == ('host', 0)
    record = run_file.record(env, run_file.execution({}, child), settings, SimpleNamespace(run_file=child, threads=1))
    rows = record['execution']
    assert [rows[k]['source'] for k in ('ksplit', 'anderson_history', 'sun_workers', 'mlx', 'threads')] == [
        'file', 'environment', 'derived', 'default', 'default']
    assert record['file_sha256'] == run_file.load(path).sha256


def test_queue_refuses_refraction_in_the_settings_section(tmp_path):
    path = write(tmp_path / 'run.json', settings=dict(solar_refraction=True), queue=dict(persistent=True))
    a = run_file.parse_args(pipeline_options.parser(), [
        '--ids', 'clear_34', '--backend', 'numpy', '--reduced', '--settings-json', str(path)])
    with pytest.raises(ValueError, match='E_REFRACTION_BACKEND'):
        pipeline_options.validate(a, {})


def test_precompile_reads_the_kernels_of_the_run_file(tmp_path, monkeypatch):
    path = write(tmp_path / 'run.json', settings=dict(L=24), execution=dict(block_size=256, device_profile='cuda'))
    jobs = []

    class Pool:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def map(self, function, listed):
            jobs.extend(listed)
            return ()

    monkeypatch.setattr(precompile, 'ProcessPoolExecutor', Pool)
    monkeypatch.setattr('sys.argv', ['precompile', '--cache', str(tmp_path), '--settings-json', str(path)])
    precompile.main()
    assert {(job.L, job.block_size, job.settings.device.profile) for job in jobs} == {(24, 256, 'cuda')}


def test_commands_with_stored_physics_say_that_they_ignore_it(tmp_path, capsys):
    parser = argparse.ArgumentParser()
    flags_env.add_execution_file(parser)
    path = write(tmp_path / 'run.json', settings=dict(L=24), execution=dict(ksplit=0))
    execution = flags_env.read_execution(parser.parse_args(['--settings-json', str(path)]), dict(os.environ))
    assert execution.values['ksplit'] == 0
    assert 'W_RUN_FILE' in capsys.readouterr().err


def test_plan_queue_column_workers_replace_a_wrong_variable():
    args = argparse.Namespace(column_workers=2, settings_json=None)
    execution = flags_env.read_execution(args, {'SOSFUSE2_COLUMN_WORKERS': 'bad'})
    assert (execution.values['column_workers'], execution.sources['column_workers']) == (2, 'option')


def test_a_changed_polarization_model_makes_a_plan_stale(tmp_path):
    from sosfuse2.jobs import queue_inputs

    path = write(tmp_path / 'run.json', state=dict(polarization_model='preserving'))
    a = run_file.parse_args(pipeline_options.parser(), ['--settings-json', str(path)])
    a = pipeline_options.read_settings(a, {})
    inputs = dict(
        options=queue_inputs.profile_options(a), settings_sha256=run_file.settings_sha({}), geometry_layers=2,
        **{name: a.solver.execution_value(name) for name in queue_inputs.SURVEY_VALUES},
    )
    queue_inputs._check_options(a, dict(inputs, polarization_model='preserving'))
    with pytest.raises(ValueError, match='E_PIPELINE_PLAN_STALE.*polarization_model'):
        queue_inputs._check_options(a, dict(inputs, polarization_model='depolarizing'))


def test_the_record_of_a_table_command_has_the_hash_of_the_file(tmp_path):
    file = run_file.load(write(tmp_path / 'run.json', execution=dict(ksplit=0)))
    settings, given = resolve({}, file)
    assert run_file.record({}, given, settings)['file_sha256'] == file.sha256


def test_precompile_refuses_an_unknown_polarization_model(tmp_path, monkeypatch):
    path = write(tmp_path / 'run.json', state=dict(polarization_model='preservng'))
    monkeypatch.setattr('sys.argv', ['precompile', '--cache', str(tmp_path), '--settings-json', str(path)])
    with pytest.raises(ValueError, match='^E_RUN_FILE: state.polarization_model'):
        precompile.main()
