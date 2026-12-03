"""Regression tests added after 1.10.7: switches checked at the start of a run, and the error code of an unreadable table."""

import json

import pytest

from sosfuse2.atmosphere import components, stratosphere
from sosfuse2.foundation import paths
from sosfuse2.solve.configuration import numerical_environment


@pytest.mark.parametrize('name,value,code', [('SOSFUSE2_MLX', 'yes', 'E_MLX'),
                                             ('SOSFUSE2_MLX_TILE_SAMPLES', '0', 'E_MLX_TILE_SAMPLES')])
def test_mlx_switches_are_read_when_the_run_starts(monkeypatch, name, value, code):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=code):
        numerical_environment('query')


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

    monkeypatch.setenv('SOSFUSE2_MLX', 'yes')
    monkeypatch.setattr(radiance_table, 'restored_table', lambda *args, **kw: pytest.fail('replayed before the check'))
    with pytest.raises(ValueError, match='E_MLX'):
        tables_from_sources.process_source(tmp_path, 'one', tmp_path / 'source.npz', io.BytesIO(b'x'), {}, SimpleNamespace(),
                                           print)
    assert not (tmp_path / 'out').exists()  # refused before the output folder or any existing output was touched
