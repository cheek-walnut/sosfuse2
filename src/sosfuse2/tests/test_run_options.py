"""Options shared by the runner, queue and planner.

When an option sets an environment variable, the settings must match what a
user would get by setting the variable by hand.

The defaults: a command with no argument, or with some of them, resolves to the same arguments as the command typed in
full.
"""

import argparse
import json

import pytest

from sosfuse2.backends import flags_env

NAMES = (
    'SOSFUSE2_KERNEL_FLAGS',
    'SOSFUSE2_BLOCK_SIZE',
    'SOSFUSE2_GROUND_SH_L',
    'SOSFUSE2_DEVICE_PROFILE',
    'SOSFUSE2_COMPILE_CACHE',
    'STRATO_ATTACH_CACHE',
)


def parse(*argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('--block-size', type=int, choices=(128, 256))
    flags_env.add_run_options(parser)
    return parser.parse_args(argv)


def test_no_option_leaves_the_environment_unchanged():
    environ = {'SOSFUSE2_KERNEL_FLAGS': 'X', 'OTHER': '1'}
    flags_env.apply_run_options(parse(), environ)
    assert environ == {'SOSFUSE2_KERNEL_FLAGS': 'X', 'OTHER': '1'}


@pytest.mark.parametrize('name', ['C3', 'C3_nostrato'])
def test_config_sets_flags_and_block_size_like_the_export_line(name):
    config = flags_env.load(name)
    environ = {'SOSFUSE2_KERNEL_FLAGS': 'OLD', 'SOSFUSE2_BLOCK_SIZE': '128'}
    flags_env.apply_run_options(parse('--config', name), environ)
    assert environ['SOSFUSE2_KERNEL_FLAGS'] == ','.join(sorted(config['kernel_flags']))
    assert environ['SOSFUSE2_BLOCK_SIZE'] == str(config['block_size'])


def test_unknown_config_and_block_size_conflict_are_errors():
    with pytest.raises(ValueError, match='E_CONFIG_UNKNOWN'):
        flags_env.apply_run_options(parse('--config', 'no_such_config'), {})
    other = 128 if flags_env.load('C3')['block_size'] == 256 else 256
    environ = {}
    with pytest.raises(ValueError, match='E_KERNEL_BLOCK_SIZE'):
        flags_env.apply_run_options(parse('--config', 'C3', '--block-size', str(other)), environ)
    assert environ == {}


@pytest.mark.parametrize('value', ['64', '0', 'abc', '128.0'])
def test_block_size_variable_is_128_or_256(monkeypatch, value):
    from sosfuse2.solve.configuration import kernel_settings

    monkeypatch.setenv('SOSFUSE2_BLOCK_SIZE', value)
    with pytest.raises(ValueError, match='E_KERNEL_BLOCK_SIZE: SOSFUSE2_BLOCK_SIZE must be 128 or 256'):
        kernel_settings()


def test_each_option_overrides_its_variable(tmp_path):
    environ = dict.fromkeys(NAMES, 'before')
    args = parse(
        '--ground-sh', '24', '--device-profile', 'cuda', '--compile-cache', str(tmp_path / 'nvrtc'),
        '--attach-cache', str(tmp_path / 'attach'),
    )
    flags_env.apply_run_options(args, environ)
    assert environ['SOSFUSE2_GROUND_SH_L'] == '24'
    assert environ['SOSFUSE2_DEVICE_PROFILE'] == 'cuda'
    assert environ['SOSFUSE2_COMPILE_CACHE'] == str((tmp_path / 'nvrtc').resolve())
    assert environ['STRATO_ATTACH_CACHE'] == str((tmp_path / 'attach').resolve())
    assert environ['SOSFUSE2_KERNEL_FLAGS'] == environ['SOSFUSE2_BLOCK_SIZE'] == 'before'


@pytest.mark.parametrize('text', ['off', 'OFF', ' Off '])
def test_attach_cache_off(text):
    environ = {}
    flags_env.apply_run_options(parse('--attach-cache', text), environ)
    assert environ == {'STRATO_ATTACH_CACHE': 'off'}


def test_kernel_settings_from_options_equal_those_from_variables(monkeypatch):
    from sosfuse2.jobs import run_state

    for name in NAMES:
        monkeypatch.delenv(name, raising=False)
    config = flags_env.load('C3')
    monkeypatch.setenv('SOSFUSE2_KERNEL_FLAGS', ','.join(config['kernel_flags']))
    monkeypatch.setenv('SOSFUSE2_BLOCK_SIZE', str(config['block_size']))
    monkeypatch.setenv('SOSFUSE2_GROUND_SH_L', '24')
    typed = run_state.kernel_settings()
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)
    environ = {}
    flags_env.apply_run_options(parse('--config', 'C3', '--ground-sh', '24'), environ)
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    assert run_state.kernel_settings() == typed
    assert typed['ground_sh']['order'] == 24


def test_profile_overrides_reach_the_runner_queue_and_planner():
    from sosfuse2.atmosphere import density_options
    from sosfuse2.jobs import pipeline_options, plan_queue, run_state
    from sosfuse2.jobs.queue_inputs import QUEUE_OPTIONS

    states = ['--states', 'states.json']
    for parser, required in (
        (run_state.build_parser(), []),
        (pipeline_options.parser(), states),
        (plan_queue.parser(), [*states, '--geometry-cache', 'geometry', '--out', 'plan.json']),
    ):
        defaults = parser.parse_args(required)
        assert all(getattr(defaults, key) is None for key in QUEUE_OPTIONS)
        for profile in (density_options.LEGACY, density_options.DEFAULTS):
            options = dict(stratosphere='on', **profile)
            overrides = [f'--{key.replace("_", "-")}={value}' for key, value in options.items()]
            args = parser.parse_args(required + overrides)
            assert {key: getattr(args, key) for key in QUEUE_OPTIONS} == options


def test_both_parsers_accept_the_options(tmp_path):
    from sosfuse2.jobs import pipeline_options, run_state

    options = ['--config', 'C3', '--ground-sh', '16', '--device-profile', 'cuda', '--compile-cache', str(tmp_path),
               '--attach-cache', 'off']
    a = run_state.build_parser().parse_args(['--id', 'clear_34', '--work-root', str(tmp_path), *options])
    b = pipeline_options.parser().parse_args(['--states', str(tmp_path / 'states.json'), *options])
    for args in (a, b):
        assert (args.config, args.ground_sh, args.device_profile, args.attach_cache) == ('C3', 16, 'cuda', 'off')
        assert args.compile_cache == str(tmp_path)


@pytest.mark.parametrize('text', ['', '  '])
def test_blank_cache_options_select_the_default_like_an_empty_variable(text):
    environ = {'SOSFUSE2_COMPILE_CACHE': '/before', 'STRATO_ATTACH_CACHE': '/before'}
    flags_env.apply_run_options(parse('--compile-cache', text, '--attach-cache', text), environ)
    assert environ == {'SOSFUSE2_COMPILE_CACHE': '', 'STRATO_ATTACH_CACHE': ''}


def test_run_options_environment_restores_the_variables():
    environ = {'SOSFUSE2_GROUND_SH_L': '16', 'OTHER': '1'}
    with flags_env.run_options_environment(parse('--ground-sh', '24', '--config', 'C3'), environ):
        assert environ['SOSFUSE2_GROUND_SH_L'] == '24' and 'SOSFUSE2_KERNEL_FLAGS' in environ
    assert environ == {'SOSFUSE2_GROUND_SH_L': '16', 'OTHER': '1'}
    unknown = parse('--ground-sh', '24', '--config', 'no_such_config')
    with pytest.raises(ValueError, match='E_CONFIG_UNKNOWN'), flags_env.run_options_environment(unknown, environ):
        raise AssertionError('the block must not run')
    assert environ == {'SOSFUSE2_GROUND_SH_L': '16', 'OTHER': '1'}


def test_pipeline_main_leaves_the_environment_as_it_was(tmp_path, monkeypatch, capsys):
    import os

    from sosfuse2.jobs import pipeline

    for name in flags_env.RUN_OPTION_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('SOSFUSE2_GROUND_SH_L', '16')
    before = {name: os.environ.get(name) for name in flags_env.RUN_OPTION_VARIABLES}
    # no --ids and no --plan: the preflight fails after the options were applied
    with pytest.raises(SystemExit):
        pipeline.main(['--states', str(tmp_path / 'states.json'), '--ground-sh', '24', '--config', 'C3'])
    assert 'E_PIPELINE_ARGUMENTS' in capsys.readouterr().err
    assert {name: os.environ.get(name) for name in flags_env.RUN_OPTION_VARIABLES} == before


def no_cuda():
    return False


def never():
    raise AssertionError('a typed backend must not look for a device')


@pytest.mark.parametrize(
    'typed, cuda, full_numpy, expected, note_count',
    [
        (('auto', False), lambda: True, False, ('cupy', False), 1),
        (('auto', True), lambda: True, False, ('cupy', True), 1),
        (('auto', False), no_cuda, False, ('numpy', True), 2),
        (('auto', True), no_cuda, False, ('numpy', True), 1),
        (('numpy', False), never, False, ('numpy', True), 1),
        (('numpy', True), never, False, ('numpy', True), 0),
        (('numpy', False), never, True, ('numpy', False), 0),
        (('cupy', False), never, False, ('cupy', False), 0),
        (('cupy', True), never, False, ('cupy', True), 0),
    ],
)
def test_resolve_backend_fills_only_what_was_not_typed(typed, cuda, full_numpy, expected, note_count):
    backend, reduced, notes = flags_env.resolve_backend(*typed, full_numpy=full_numpy, cuda=cuda)
    assert (backend, reduced) == expected
    assert len(notes) == note_count


def test_cuda_device_present(monkeypatch):
    from sosfuse2.backends import device_profile

    cupy_installed = [False]
    monkeypatch.setattr(flags_env.importlib.util, 'find_spec', lambda name: object() if cupy_installed[0] else None)
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    monkeypatch.setattr(flags_env.sys, 'platform', 'linux')
    monkeypatch.setattr(flags_env.shutil, 'which', lambda name: None)
    monkeypatch.setattr(device_profile, 'smi_device_name', never)
    assert flags_env.cuda_device_present() is False
    # CuPy without nvidia-smi: a CUDA machine is possible, so no silent choice of the reduced NumPy table
    cupy_installed[0] = True
    with pytest.raises(ValueError, match='E_BACKEND_AUTO: CuPy is installed'):
        flags_env.cuda_device_present()
    monkeypatch.setattr(flags_env.shutil, 'which', lambda name: '/usr/bin/' + name)
    monkeypatch.setattr(device_profile, 'smi_device_name', lambda: 'some device')
    assert flags_env.cuda_device_present() is True
    # a device without CuPy (the package installed without the gpu extra): cupy would fail at its import
    cupy_installed[0] = False
    with pytest.raises(ValueError, match=r'E_BACKEND_AUTO: nvidia-smi names a CUDA device but CuPy is not installed'):
        flags_env.cuda_device_present()
    cupy_installed[0] = True
    monkeypatch.setattr(device_profile, 'smi_device_name', lambda: None)
    with pytest.raises(ValueError, match='E_BACKEND_AUTO: nvidia-smi is installed'):
        flags_env.cuda_device_present()
    # every device hidden: nvidia-smi would still answer for device 0
    monkeypatch.setattr(device_profile, 'smi_device_name', never)
    for blank in ('', '  '):
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', blank)
        assert flags_env.cuda_device_present() is False
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES')
    monkeypatch.setattr(flags_env.sys, 'platform', 'darwin')
    assert flags_env.cuda_device_present() is False


def test_pipeline_asks_for_ids_before_it_looks_for_a_device(monkeypatch, capsys):
    from sosfuse2.jobs import pipeline

    monkeypatch.setattr(flags_env, 'cuda_device_present', never)
    with pytest.raises(SystemExit):
        pipeline.main([])
    assert '--ids or --plan required' in capsys.readouterr().err


def test_column_cache_plan_looks_for_no_device(monkeypatch, capsys):
    from sosfuse2.jobs import pipeline

    monkeypatch.setattr(flags_env, 'cuda_device_present', never)
    assert pipeline.main(['--column-cache-plan', '--ids', 'clear_34']) in (0, None)
    assert 'clear_34' in capsys.readouterr().out


def test_column_cache_plan_groups_equal_profiles_and_skips_inactive_layers(tmp_path, capsys):
    from sosfuse2.jobs import pipeline

    def state(name, tau, **layer):
        return dict(id=name, runnable=True, parameters=dict(stratosphere_tau550=tau), stratosphere=layer)

    states = [
        state('first', 0.03, status='enabled'),
        state('second', 0.05, center_km='21', sigma_km=3, status='disabled'),
        state('empty', 0, sigma_km=0, status='enabled'),
        state('third', 0.05, center_km=22, status='enabled'),
    ]
    path = tmp_path / 'states.json'
    path.write_text(json.dumps(dict(states=states)))
    args = ['--column-cache-plan', '--states', str(path), '--ids', 'second,third,first,empty']
    assert pipeline.main(args) == 0
    assert json.loads(capsys.readouterr().out)['inactive_ids'] == ['second', 'empty']
    assert pipeline.main([*args, '--stratosphere', 'on']) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['inactive_ids'] == ['empty']
    assert plan['profiles'] == [
        dict(center=21.0, sigma=3.0, ids=['second', 'first']),
        dict(center=22.0, sigma=3.0, ids=['third']),
    ]


@pytest.mark.parametrize('tau, layer, code', [
    (-0.03, {}, 'E_STRATO_TAU'),
    ('NaN', {}, 'E_STRATO_TAU'),
    ('inf', {}, 'E_STRATO_TAU'),
    (0.03, dict(profile='unsupported'), 'E_STRATO_PROFILE'),
    (0.03, dict(center_km=None), 'E_STRATO_PROFILE_PARAMETERS'),
    (0.03, dict(sigma_km=0), 'E_STRATO_PROFILE_UNSUPPORTED'),
])
def test_column_cache_plan_reports_solver_input_errors(tmp_path, capsys, tau, layer, code):
    from sosfuse2.atmosphere import stratosphere
    from sosfuse2.jobs import pipeline

    state = dict(id='case', runnable=True, parameters=dict(stratosphere_tau550=tau),
                 stratosphere=dict(status='enabled', **layer))
    path = tmp_path / 'states.json'
    path.write_text(json.dumps(dict(states=[state])))
    with pytest.raises(ValueError, match=code):
        if stratosphere.tau_of(state):
            stratosphere.profile_config(state)
    with pytest.raises(SystemExit) as exc:
        pipeline.main(['--column-cache-plan', '--states', str(path), '--ids', 'case'])
    assert exc.value.code == 2
    assert f'E_PIPELINE_PROFILE: case: {code}' in capsys.readouterr().err


def test_plan_queue_commands_name_the_backend(tmp_path, monkeypatch):
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    import shlex
    from types import SimpleNamespace

    from sosfuse2.jobs import plan_commands

    a = SimpleNamespace(
        work_root=None,
        states=tmp_path / 'states.json',
        geometry_cache=tmp_path / 'geometry',
        geometry_layers=3,
        settings_json=None,
        stratosphere=None,
        density_profile=None,
        ozone_profile=None,
        rayleigh_column=None,
    )
    lists = [dict(gpu=0, ids=['a']), dict(gpu=1, ids=['b'])]
    plan_commands.commands(a, lists, None, None, tmp_path / 'plan.json', dict(workers=1, column_workers=1))
    for row in lists:
        words = shlex.split(row['command'])
        assert words.count('--backend') == 1 and words[words.index('--backend') + 1] == 'cupy'


def resolved_run_state(monkeypatch, tmp_path, *argv):
    """The arguments run_state.main hands to run() for `argv`, on a machine without a CUDA device, started in tmp_path."""
    import sys

    from sosfuse2.jobs import run_state

    seen = {}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(flags_env, 'cuda_device_present', no_cuda)
    monkeypatch.setattr(run_state, 'run', lambda a: seen.update(vars(a)))
    monkeypatch.setattr(sys, 'argv', ['run_state', *argv])
    for name in ('SOSFUSE2_COLUMN_CACHE_JOB', 'SOSFUSE2_STATE_ID', 'STRATO_ATTACH_CACHE'):
        monkeypatch.setenv(name, '')  # main writes these; monkeypatch restores them
    run_state.main()
    return seen


FULL = ('--id', 'clear_34', '--work-root', 'work', '--backend', 'numpy', '--reduced')


def test_run_state_without_arguments_is_the_quick_start_command(monkeypatch, tmp_path, capsys):
    full = resolved_run_state(monkeypatch, tmp_path, *FULL)
    assert capsys.readouterr().err == ''
    bare = resolved_run_state(monkeypatch, tmp_path)
    assert bare.pop('reduced_by_backend') is True
    assert full.pop('reduced_by_backend') is False
    assert bare == full
    assert (bare['id'], bare['backend'], bare['reduced']) == ('clear_34', 'numpy', True)
    assert bare['work_root'] == (tmp_path / 'work').resolve()
    err = capsys.readouterr().err
    assert '--backend auto: numpy' in err and 'W_REDUCED_GRID' in err and 'software validation only' in err


@pytest.mark.parametrize(
    'argv',
    [
        ('--id', 'clear_34'),
        ('--work-root', 'work'),
        ('--backend', 'numpy'),
        ('--reduced',),
        ('--backend', 'numpy', '--work-root', 'work'),
    ],
)
def test_run_state_with_some_arguments_equals_the_full_command(monkeypatch, tmp_path, argv):
    args = resolved_run_state(monkeypatch, tmp_path, *argv)
    full = resolved_run_state(monkeypatch, tmp_path, *FULL)
    assert args == dict(full, reduced_by_backend='--reduced' not in argv)


def test_run_state_typed_values_are_kept(monkeypatch, tmp_path):
    a = resolved_run_state(monkeypatch, tmp_path, '--id', 'clear_40', '--work-root', str(tmp_path / 'elsewhere'))
    assert (a['id'], a['work_root']) == ('clear_40', (tmp_path / 'elsewhere').resolve())


def test_pipeline_defaults(monkeypatch, capsys):
    from sosfuse2.foundation import paths
    from sosfuse2.jobs import pipeline, pipeline_options

    monkeypatch.setattr(flags_env, 'cuda_device_present', no_cuda)
    a = pipeline_options.parser().parse_args([])
    assert a.states == paths.ASSETS / 'states_v2.json' and a.states.is_file()
    assert (str(a.work_root), a.backend, a.reduced, a.ids) == ('work', 'auto', False, None)
    a = pipeline_options.fill_backend(a)
    assert (a.backend, a.reduced) == ('numpy', True)
    assert pipeline_options.fill_backend(a) is a and (a.backend, a.reduced) == ('numpy', True)
    # the queue itself is not defaulted: without --ids or --plan nothing starts
    with pytest.raises(SystemExit):
        pipeline.main([])
    assert '--ids or --plan required' in capsys.readouterr().err


def test_pipeline_validate_with_only_ids(monkeypatch, tmp_path):
    from sosfuse2.jobs import pipeline_options

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(flags_env, 'cuda_device_present', no_cuda)
    a = pipeline_options.validate(pipeline_options.parser().parse_args(['--ids', 'clear_34', '--workers', '1']))
    assert (a.ids, a.backend, a.reduced) == (['clear_34'], 'numpy', True)
    assert a.work_root == (tmp_path / 'work').resolve()


def test_pipeline_default_gpu_lock_is_per_user_and_host_local(tmp_path, monkeypatch):
    import os
    import tempfile
    from pathlib import Path
    from sosfuse2.jobs import pipeline_options

    parser = pipeline_options.parser()
    options = ['--ids', 'clear_34', '--workers', '1', '--backend', 'numpy']

    def locks():
        return [
            pipeline_options.validate(parser.parse_args([*options, '--work-root', str(tmp_path / run)])).gpu_lock
            for run in ('first', 'second')
        ]

    # The session runtime folder must not change the lock: cron and login shells of one user share it.
    runtime = tmp_path / 'runtime'
    runtime.mkdir()
    monkeypatch.setenv('XDG_RUNTIME_DIR', str(runtime))
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    with_runtime = locks()
    monkeypatch.delenv('XDG_RUNTIME_DIR')
    without_runtime = locks()
    assert with_runtime[0] == with_runtime[1] == without_runtime[0] == without_runtime[1]
    lock = without_runtime[0]
    assert lock.parent == Path(tempfile.gettempdir()).resolve()
    if hasattr(os, 'getuid'):
        assert lock.name == f'sosfuse2_gpu-{os.getuid()}.lock'
        assert pipeline_options.default_gpu_lock(1).name == f'sosfuse2_gpu-{os.getuid()}-gpu1.lock'


@pytest.mark.parametrize('separator', ['/', '\\'])
def test_config_name_cannot_contain_path_separators(tmp_path, monkeypatch, separator):
    folder = tmp_path / 'configs'
    folder.mkdir()
    name = f'..{separator}settings'
    file = folder / (name + '.json') if separator == '\\' else tmp_path / 'settings.json'
    file.write_text('{"kernel_flags": [], "block_size": 128}')
    monkeypatch.setattr(flags_env, 'HERE', folder)
    with pytest.raises(ValueError, match='E_CONFIG_UNKNOWN'):
        flags_env.apply_run_options(parse('--config', name), {})


def test_pipeline_reduced_origin(monkeypatch, tmp_path):
    from pathlib import Path
    from sosfuse2.jobs import pipeline_children, pipeline_options

    for explicit in (False, True):
        argv = ['--ids', 'clear_34', '--backend', 'numpy', '--workers', '1']
        if explicit:
            argv.append('--reduced')
        a = pipeline_options.validate(pipeline_options.fill_backend(pipeline_options.parser().parse_args(argv)))
        cmd = pipeline_children.child_command(a, 'clear_34')
        result = resolved_run_state(monkeypatch, tmp_path, *cmd[cmd.index('--id'):])
        assert result['reduced'] and result['reduced_by_backend'] is (not explicit)
        a.runner = Path(__file__)
        assert '--reduced' in pipeline_children.child_command(a, 'clear_34')


def test_precompile_help_describes_refraction():
    from sosfuse2.jobs import precompile

    assert 'refracted_rays' in precompile.parser().format_help()
