"""The front door `python -m sosfuse2 <command>`: its command table against the runnable modules, its dispatch, and
its refusal of unknown commands before a computing module is loaded."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from sosfuse2 import __main__ as front
from sosfuse2.foundation import paths

MAIN_TESTS = {"__name__ == '__main__'", "'__main__' == __name__"}


def runnable(path):
    """True when the file has a top-level `if __name__ == '__main__':` block that does more than set
    sys.dont_write_bytecode. solve/ray_geometry_cpu.py has only such a block: it is imported, never run, and is no
    command."""
    for node in ast.parse(path.read_bytes()).body:
        if isinstance(node, ast.If) and ast.unparse(node.test) in MAIN_TESTS:
            if any(ast.unparse(statement) != 'sys.dont_write_bytecode = True' for statement in node.body):
                return True
    return False


def module_file(module):
    return paths.PKG.joinpath(*module.split('.')[1:]).with_suffix('.py')


def python(*args):
    return subprocess.run([sys.executable, '-B', *args], capture_output=True, text=True, timeout=120, env=paths.child_env())


def test_command_names_are_module_names():
    rows = [module for _, group in front.GROUPS for module, _ in group]
    assert len(rows) == len(set(rows)) == len(front.COMMANDS)
    for name, module in front.COMMANDS.items():
        assert module.split('.') == ['sosfuse2', module.split('.')[1], name], (name, module)


@pytest.mark.parametrize('name', sorted(front.COMMANDS))
def test_command_runs_a_module(name):
    path = module_file(front.COMMANDS[name])
    assert path.is_file(), f'{name}: no module file {path.relative_to(paths.PKG)}'
    assert runnable(path), f'{name}: {path.relative_to(paths.PKG)} has no `__main__` block'


def test_every_runnable_module_has_a_command():
    found = set()
    for path in paths.PKG.rglob('*.py'):
        rel = path.relative_to(paths.PKG)
        if rel.parts[0] == 'tests' or rel == Path('__main__.py') or path.name.startswith('._'):
            continue
        if runnable(path):
            found.add('.'.join(('sosfuse2', *rel.with_suffix('').parts)))
    assert found - set(front.COMMANDS.values()) == set(), 'add these modules to the table in sosfuse2/__main__.py'


@pytest.mark.parametrize('args', [('C3_nostrato',), ('no such config',), ('--help',), ('devices',)])
def test_dispatch_passes_arguments_and_exit_status(args):
    """flags_env reads its first argument as a config name: a config that exists prints exports (status 0); a name
    with spaces, one that looks like an option, or a JSON in the same folder that is not a kernel config
    (devices.json) is passed on unchanged, and the module stops with E_CONFIG_UNKNOWN on stderr and an empty stdout
    (status 1, no traceback) exactly as when it is run directly."""
    door = python('-m', 'sosfuse2', 'flags_env', *args)
    direct = python('-m', front.COMMANDS['flags_env'], *args)
    assert (door.returncode, door.stdout, door.stderr) == (direct.returncode, direct.stdout, direct.stderr)
    if args == ('C3_nostrato',):
        assert door.returncode == 0 and door.stdout.startswith('export SOSFUSE2_BLOCK_SIZE=')
    else:
        assert door.returncode == 1 and f'backends/configs/{args[0]}.json' in door.stderr
        assert door.stdout == '' and door.stderr.startswith('E_CONFIG_UNKNOWN: ') and 'Traceback' not in door.stderr


def loaded_modules(stderr):
    """Module names from the `-X importtime` lines of a run."""
    return {
        line.rpartition('|')[2].strip()
        for line in stderr.splitlines()
        if line.startswith('import time:') and not line.rstrip().endswith('imported package')
    }


@pytest.mark.parametrize(
    'args, status', [((), 0), (('--help',), 0), (('-h',), 0), (('no_such_command',), 2), (('jobs.run_state',), 2),
                     (('sosfuse2.jobs.run_state',), 2), (('Run_State',), 2), (('--run_state',), 2)]
)
def test_listing_and_refusal_load_no_computing_module(args, status):
    run = python('-X', 'importtime', '-m', 'sosfuse2', *args)
    assert run.returncode == status, run.stderr[-2000:]
    loaded = loaded_modules(run.stderr)
    assert 'sosfuse2' in loaded
    assert {m for m in loaded if m.startswith('sosfuse2.')} <= {'sosfuse2.__main__'}
    assert 'numpy' not in loaded
    if status == 2:
        assert run.stdout == '' and f'E_UNKNOWN_COMMAND: {args[0]!r}' in run.stderr
        return
    for name in front.COMMANDS:
        assert f'\n  {name} ' in run.stdout, name
    public, _, internal = run.stdout.partition('\nInternal')
    assert 'pipeline_execution' in internal and 'pipeline_execution' not in public


@pytest.mark.parametrize(
    'word, command',
    [('run-state', 'run_state'), ('Plan-Queue', 'plan_queue'), ('sosfuse2.jobs.run_state', 'run_state'),
     ('--run_state', 'run_state'), ('pipline', 'pipeline'), ('tables', 'tables_from_sources'),
     ('no_such_command', None), ('generate', None), ('pipeline-execut', None), ('-', None), ('', None)],
)
def test_refusal_names_the_command_a_mistyped_word_is_close_to(word, command):
    """The refusal keeps its code, exit status 2 and empty stdout. It names one command when the word differs from it
    only in hyphens, capitals, a module path or a small typo, or is the start of exactly one name; a word that fits
    several commands, none, or only the internal one gets no guess."""
    assert front.closest(word) == command
    run = python('-m', 'sosfuse2', word)
    assert run.returncode == 2 and run.stdout == '' and f'E_UNKNOWN_COMMAND: {word!r}' in run.stderr
    assert ('Did you mean' in run.stderr) == (command is not None)
    if command is not None:
        assert run.stderr.rstrip().endswith(f'Did you mean `{command}`?') and command in front.COMMANDS


@pytest.mark.parametrize('option', ['--version', '-V'])
def test_version_is_printed_without_loading_a_computing_module(option):
    from sosfuse2.foundation.version import __version__

    run = python('-X', 'importtime', '-m', 'sosfuse2', option)
    assert run.returncode == 0 and run.stdout == f'sosfuse2 {__version__}\n'
    loaded = loaded_modules(run.stderr)
    assert {m for m in loaded if m.startswith('sosfuse2.')} == {'sosfuse2.foundation', 'sosfuse2.foundation.version'}
    assert 'numpy' not in loaded
    assert '--version' in python('-m', 'sosfuse2', '--help').stdout


HELP_PARSERS = {
    'pipeline': 'jobs.pipeline', 'plan_queue': 'jobs.plan_queue', 'tables_from_sources': 'jobs.tables_from_sources',
    'cache_store': 'jobs.cache_store', 'precompile': 'jobs.precompile', 'radiance_table': 'outputs.radiance_table',
}


@pytest.mark.parametrize('name', sorted(HELP_PARSERS))
def test_every_option_of_these_commands_has_a_description(name):
    """Each option and positional argument of these commands, and of their subcommands, has help text, the usage line
    names the command as it is typed, and the help page formats (a stray % in a help string would raise). Only the
    parser is built: no command runs."""
    import argparse
    from importlib import import_module

    assert front.COMMANDS[name] == f'sosfuse2.{HELP_PARSERS[name]}'
    pages = [import_module(front.COMMANDS[name]).parser()]
    for action in pages[0]._actions:
        if isinstance(action, argparse._SubParsersAction):
            assert {choice.dest for choice in action._choices_actions} == set(action.choices), 'subcommand without help'
            pages += action.choices.values()
    for page in pages:
        assert page.prog.startswith(f'python -m sosfuse2 {name}'), page.prog
        assert f'python -m sosfuse2 {name}' in page.format_help()  # not at a fixed place: the line may be coloured
        bare = [a.dest for a in page._actions if not isinstance(a, argparse._SubParsersAction) and not a.help]
        assert not bare, f'{page.prog}: no help for {bare}'


def test_dispatch_preserves_isolated_flag(monkeypatch):
    from types import SimpleNamespace

    calls = []
    monkeypatch.setattr(front.os, 'execv', lambda exe, argv: calls.append((exe, argv)))
    for isolated, expected in ((0, ['-B']), (1, ['-I', '-B'])):
        calls.clear()
        monkeypatch.setattr(front.sys, 'flags', SimpleNamespace(isolated=isolated))
        front.main(['flags_env', 'C3'])
        assert calls == [(sys.executable, [sys.executable, *expected, '-m', 'sosfuse2.backends.flags_env', 'C3'])]


def test_old_reference_module():
    from sosfuse2.checks import gate, reference_checks

    assert gate is reference_checks


@pytest.mark.parametrize('command', [('sosfuse2.checks.gate',), ('sosfuse2', 'gate')])
def test_old_reference_command(command):
    run = python('-m', *command, '--help')
    assert run.returncode == 0 and '--all' in run.stdout
    assert run.stderr.splitlines() == ['Use python -m sosfuse2 reference_checks instead.']
