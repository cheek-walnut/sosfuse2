"""Default repeat tolerance and opt-in deterministic compile identity."""

import numpy as np
import pytest
from sosfuse2.checks import reference_checks
from sosfuse2.backends import compile_cache
from sosfuse2.backends.transport_settings import Transport


def test_mode_and_cache_key():
    default = Transport.from_environment({})
    assert default.deterministic is False
    off = compile_cache.cache_key('test', {}, 128, transport=default)
    enabled = Transport.from_environment({'SOSFUSE2_DETERMINISTIC': '1'})
    assert enabled.deterministic is True
    assert compile_cache.cache_key('test', {}, 128, transport=enabled) != off
    with pytest.raises(ValueError, match='E_DETERMINISTIC'):
        Transport.from_environment({'SOSFUSE2_DETERMINISTIC': 'true'})


def test_repeat_modes(monkeypatch):
    a = dict(radiance=np.ones((2, 3)), source=np.ones((2, 3)))
    b = {k: v * (1 + 5e-6) for k, v in a.items()}
    monkeypatch.setenv('SOSFUSE2_DETERMINISTIC', '0')
    r = reference_checks.repeat_run(a, b)
    assert r['pass_'] and 0 < r['repeat_max_rel'] < 1e-5
    monkeypatch.setenv('SOSFUSE2_DETERMINISTIC', '1')
    assert reference_checks.repeat_run(a, b)['pass_'] and not reference_checks.repeat_run(a, b)['outputs_equal']
    assert reference_checks.repeat_run(a, a)['pass_']


@pytest.mark.parametrize('value', [1e-4, np.nan, np.inf])
def test_repeat_rejects_bad_values(value):
    assert not reference_checks.repeat_arrays(np.array([value]), np.zeros(1))['pass_']


def test_repeat_rejects_layout():
    assert not reference_checks.repeat_arrays(np.ones(2), np.ones((1, 2)))['pass_']
    assert not reference_checks.repeat_arrays(np.ones(2, 'f4'), np.ones(2, 'f8'))['pass_']


def test_repeat_rejects_empty_samples():
    for data in ({'radiance': np.empty(0), 'source': np.empty(0)},
                 {'radiance': np.ones(1), 'source': np.empty(0)}):
        result = reference_checks.repeat_run(data, data)
        assert not result['pass_']
        assert result['comparisons']['source']['reason'].startswith('E_REPEAT_EMPTY')


def test_solve_history_is_diagnostic_by_default(monkeypatch):
    a = dict(
        radiance=np.ones((2, 3)),
        source=np.ones((2, 3)),
        table=np.ones(3),
        solve_source=np.ones(3),
        solve=dict(evaluations=4, source_solve_sha256='cold'),
    )
    b = dict(a, solve=dict(evaluations=5, source_solve_sha256='warm'))
    monkeypatch.setenv('SOSFUSE2_DETERMINISTIC', '0')
    r = reference_checks.repeat_run(a, b)
    assert r['pass_'] and r['evaluations_warning'] == 'W_REPEAT_EVALUATIONS_DIFFER'
    assert r['source_solve'] == ['cold', 'warm']
    monkeypatch.setenv('SOSFUSE2_DETERMINISTIC', '1')
    assert reference_checks.repeat_run(a, b)['pass_'] and not reference_checks.repeat_run(a, b)['outputs_equal']
