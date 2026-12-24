"""run_state --threads: default 2; an explicit value also sizes the unset or blank preparation pools in every mode,
for the call only."""

import os
import sys
from unittest import mock

import pytest

from sosfuse2.foundation import run_file
from sosfuse2.jobs import run_options, run_state
from sosfuse2.tests.solver_fixture import POOL_VARIABLES

MODES = {
    'solve': ([], 'run'),
    'geometry-only': (['--geometry-only'], 'geometry_only'),
    'extra-elevations': (['--extra-elevations=-3.5', '--source-out-name', 'src'], 'run_extra'),
}


def test_explicit_threads_fill_only_unset_pools():
    execution = run_file.execution({'SOSFUSE2_COLUMN_WORKERS': '6', 'SOSFUSE2_SUN_WORKERS': '  '})
    run_options.bound_pool_workers(3, execution)
    assert execution.values == dict(column_workers=6, sun_workers=3, ground_workers=3, geometry_workers=3)
    assert execution.sources['column_workers'] == 'environment' and execution.sources['sun_workers'] == 'derived'


def call_main(monkeypatch, tmp_path, extra, entry, preset=None):
    """Run main() up to the mode call; return (a.threads, the pool sizes of its settings)."""
    seen = {}

    def record(a, environ):
        seen['threads'] = a.threads
        seen['pools'] = [getattr(a.solver.preparation, name) for name in run_file.POOLS]
        assert not set(environ) & set(run_file.VARIABLES.values())

    for name in ('run', 'geometry_only', 'run_extra'):
        monkeypatch.setattr(run_state, name, lambda a, n=name: pytest.fail(f'unexpected mode {n}'))
    monkeypatch.setattr(run_state, entry, record)
    argv = ['run_state', '--id', 'clear_34', '--work-root', str(tmp_path), '--backend', 'numpy', '--reduced', *extra]
    monkeypatch.setattr(sys, 'argv', argv)
    with mock.patch.dict(os.environ):
        for name in POOL_VARIABLES:
            os.environ.pop(name, None)
        os.environ.update(preset or {})
        before = {name: os.environ.get(name) for name in POOL_VARIABLES}
        run_state.main()
        assert {name: os.environ.get(name) for name in POOL_VARIABLES} == before
    return seen['threads'], seen['pools']


@pytest.mark.parametrize('mode', MODES)
def test_threads_and_pools_in_every_mode(monkeypatch, tmp_path, mode):
    extra, entry = MODES[mode]
    assert call_main(monkeypatch, tmp_path, extra, entry) == (2, [None] * 4)
    preset = {'SOSFUSE2_COLUMN_WORKERS': '5', 'SOSFUSE2_SUN_WORKERS': ''}
    assert call_main(monkeypatch, tmp_path, [*extra, '--threads', '1'], entry, preset) == (1, [5, 1, 1, 1])


@pytest.mark.parametrize('value', ['0', '-2'])
def test_non_positive_threads_rejected(monkeypatch, tmp_path, value):
    with pytest.raises(SystemExit) as e:
        call_main(monkeypatch, tmp_path, ['--threads', value], 'run')
    assert e.value.code == 2
