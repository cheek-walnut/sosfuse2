"""Regression tests added after 1.10.7: switches checked at the start of a run, and the error code of an unreadable table."""

import json

import pytest

from sosfuse2.atmosphere import components, stratosphere
from sosfuse2.foundation import paths
from sosfuse2.solve.configuration import numerical_environment


@pytest.mark.parametrize('name,value,code', [('SOSFUSE2_MLX', 'yes', 'E_MLX'),
                                             ('SOSFUSE2_MLX_TILE_SAMPLES', '0', 'E_MLX_TILE_SAMPLES')])
def test_mlx_switches_are_read_when_the_run_starts(monkeypatch, tmp_path, name, value, code):
    import os
    from unittest import mock
    from sosfuse2.jobs import run_inputs, run_state

    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=code):
        numerical_environment('query', os.environ)
    # A state run stops on the switch before it signs the run, creates its output folder or prepares its grid.
    arguments = ['--work-root', str(tmp_path), '--backend', 'numpy', '--reduced', '--threads', '1']
    a = run_state.build_parser().parse_args(arguments)
    monkeypatch.setattr(run_inputs, 'signed_record', lambda *args: pytest.fail('signed before the switches were read'))
    monkeypatch.setattr(run_state, '_prepare_run_grid', lambda *args: pytest.fail('grid prepared before the switches'))
    with mock.patch.dict(os.environ), pytest.raises(ValueError, match=code):
        run_state.run(a, {name: value})
    assert not (tmp_path / 'out').exists()


def test_unreadable_optics_table_is_not_a_source_mismatch(tmp_path, monkeypatch):
    state = json.loads((paths.ASSETS / 'states_v2.json').read_text())['states'][0]
    assert stratosphere.tau_of(state) > 0
    monkeypatch.setattr(stratosphere, 'table_path', lambda state: tmp_path / 'missing.json')
    with pytest.raises(ValueError, match='E_OPTICS_TABLE_READ: cannot read external/stratosphere/missing.json'):
        components.optics_table_hashes(state)


def test_batch_reads_the_switches_before_any_replay(tmp_path, monkeypatch):
    """tables_from_sources checks the numerical environment before its pack-recovery branch can replay a table."""
    import io
    from types import SimpleNamespace
    from sosfuse2.jobs import tables_from_sources
    from sosfuse2.outputs import radiance_table
    from sosfuse2.solve.solver_settings import SolverSettings

    monkeypatch.setattr(radiance_table, 'restored_table', lambda *args, **kw: pytest.fail('replayed before the check'))
    with pytest.raises(ValueError, match='E_MLX'):
        tables_from_sources.process_source(
            tmp_path, 'one', tmp_path / 'source.npz', io.BytesIO(b'x'), {}, SimpleNamespace(), print,
            settings=SolverSettings(), environ={'SOSFUSE2_MLX': 'yes'},
        )
    assert not (tmp_path / 'out').exists()  # refused before the output folder or any existing output was touched


SWITCHES = {
    'SOSFUSE2_DETERMINISTIC': '1', 'SOSFUSE2_MLX': '0', 'SOSFUSE2_MLX_TILE_SAMPLES': '4096',
    'SOSFUSE2_SUN_METHOD': 'gl', 'SOSFUSE2_COLUMN_METHOD': 'gl24', 'SOSFUSE2_COLUMN_WORKERS': '2',
    'SOSFUSE2_SUN_WORKERS': '2', 'SOSFUSE2_GROUND_WORKERS': '2', 'SOSFUSE2_GEOMETRY_WORKERS': '2',
    'SOSFUSE2_HOST_CACHE': 'off', 'SOSFUSE2_KERNEL_FLAGS': 'STRATO', 'SOSFUSE2_BLOCK_SIZE': '256',
    'SOSFUSE2_FMAD': '0', 'SOSFUSE2_FASTMATH': '0', 'SOSFUSE2_DEVICE_PROFILE': 'cuda',
    'SOSFUSE2_LAUNCH_BUDGET_SECONDS': '30', 'SOSFUSE2_LAUNCH_TARGET_SECONDS': '2', 'SOSFUSE2_LAUNCH_CELLS': '24',
    'SOSFUSE2_LAUNCH_PAUSE_MS': '0', 'SOSFUSE2_POOL_LIMIT_GIB': '4', 'SOSFUSE2_FIELD_RESERVE': '30',
    'SOSFUSE2_FIELD_RESERVE_MIN': '10', 'SOSFUSE2_ANDERSON_HISTORY': 'host', 'SOSFUSE2_GROUND_SH_L': '24',
    'SOSFUSE2_KSPLIT': '0', 'SOSFUSE2_KSPLIT_FALLBACK': '1', 'SOSFUSE2_KSPLIT_AERO_MB': '64',
    'SOSFUSE2_KSPLIT_VERIFY': '0', 'SOSFUSE2_FL_PROJECT': '0', 'SOSFUSE2_STRATO_HOST_COMPONENT_RADIUS': '1',
    'SOSFUSE2_STRATO_HOST_NOPREFIX': '1', 'OMP_NUM_THREADS': '3', 'OPENBLAS_NUM_THREADS': '3',
    'MKL_NUM_THREADS': '3', 'VECLIB_MAXIMUM_THREADS': '3', 'NUMEXPR_NUM_THREADS': '3', 'BLIS_NUM_THREADS': '3',
}


@pytest.mark.parametrize('name', sorted(SWITCHES))
def test_numerical_environment_records_each_explicit_switch(monkeypatch, name):
    import os

    for key in [k for k in os.environ if k.startswith('SOSFUSE2_') or k in SWITCHES]:
        monkeypatch.delenv(key)
    assert name not in numerical_environment('query', os.environ)['overrides']
    monkeypatch.setenv(name, SWITCHES[name])
    assert numerical_environment('query', os.environ)['overrides'] == {name: SWITCHES[name]}
