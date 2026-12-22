"""E6/G-H record path: pass is judged against fixtures/selftest_ref_simpson.npz (1e-5), the old
references only appear as historical_delta, and the old CPU-engine fixture stays as it was.
Run: python -m pytest -q src/sosfuse2/tests/test_selftest_record.py"""

import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from sosfuse2.solve.solver_settings import SolverSettings
from sosfuse2.checks import reference_checks, reference_runs, testkit, validate as v

from sosfuse2.checks.numerical_checks import within_tol

# Only cases that read the old CPU-engine fixture need research data; the pinned-record check below always runs.
needs_legacy = pytest.mark.skipif(
    not v.legacy_available(),
    reason='legacy reference requires an upstream checkout (SOSFUSE2_SKY_SOS_ROOT) with the deploy-copied fixture',
)


def synthetic_o4():
    """True when this session's O4 asset is the synthetic test fixture (testkit.synthetic_o4, written by conftest)."""
    from sosfuse2.atmosphere import minor_absorbers

    try:
        note = json.loads(minor_absorbers.o4_path().read_text()).get('source', {}).get('note', '')
    except (OSError, ValueError):
        return False
    return 'SYNTHETIC' in note


@pytest.fixture(scope='module')
def computed(tmp_path_factory):
    """One NumPy reduced selftest (about 7 s); each test re-judges a copy of it. The record holds values computed with the
    real O4 asset (HITRAN 2024 CIA, prepare_minor_absorbers); under the conftest's synthetic O4 the recomputed values
    differ from it (about 1.3e-2), so the value tests skip instead of judging another physics."""
    if synthetic_o4():
        pytest.skip(
            'record made with the real O4 asset (HITRAN 2024 CIA); this session uses the synthetic O4 test fixture'
        )
    return v.reduced_values(tmp_path_factory.mktemp('reduced'), 'numpy', 128, SolverSettings())


def judge(tmp_path, monkeypatch, computed):
    monkeypatch.setattr(v, 'reduced_values', lambda *a: copy.deepcopy(computed))
    report, _ = v.reduced(tmp_path, 'numpy', 128, SolverSettings())
    return report


def test_record_is_pinned_with_decision_and_provenance():
    digest = hashlib.sha256(v.RECORD.read_bytes()).hexdigest()
    assert digest == v.RECORD_SHA256
    meta = json.loads(v.RECORD_META.read_text())
    assert v.paths.SRC / meta['record']['file'] == v.RECORD
    assert meta.keys().isdisjoint(
        {'generated_utc', 'env', 'platform', 'worktree_changes_vs_commit', 'generated_commit'}
    )  # numerical_sha256 identifies the source files
    sources = meta['numerical_sha256']
    assert isinstance(sources, dict) and sources
    for name, sha in sources.items():
        assert name.endswith(('.py', '.c', '.cu', '.cuh', '.cpp', '.h', '.metal', '.json')) and isinstance(sha, str), name
        assert len(sha) == 64 and set(sha) <= set('0123456789abcdef'), name
    assert set(meta['previous']) == {'sha256'}  # the earlier record is named by its SHA-256 only
    rec = v.load_record()
    assert meta['decision'] == rec['record']['decision'] == v.DECISION == 'b2-s2-gatev2-20261105'
    settings = rec['record']['settings']['selftest']
    identity = v.record_identity(rec, 'selftest', settings, {})
    assert identity['pass_'] and identity['decision'] == meta['decision']
    assert identity['record_id'] == 'selftest-record-2'
    rec['record']['decision'] = identity['record_id']
    changed = v.record_identity(rec, 'selftest', settings, {})
    assert changed['mismatch'] == ['decision'] and changed['record_id'] is None
    rec['record']['decision'], rec['sha_ok'] = v.DECISION, False
    changed = v.record_identity(rec, 'selftest', settings, {})
    assert changed['mismatch'] == ['sha256'] and changed['record_id'] is None
    assert meta['record']['sha256'] == digest and meta['numerical_files_equal_commit'] is True
    assert meta['numpy'] and meta['command']['argv']
    for key in ('selftest_radiance', 'full_35_single', 'full_35_multiple', 'spectral_15_first', 'spectral_15_multiple'):
        assert np.isfinite(rec['arrays'][key]).all() and meta['record']['arrays'][key]['sha256'] == reference_checks.sha(
            rec['arrays'][key]
        )


@needs_legacy
def test_pass_uses_record_and_old_fixture_delta_is_informational(tmp_path, monkeypatch, computed):
    report = judge(tmp_path, monkeypatch, computed)
    assert report['pass_'] and report['identity_match'] and report['record']['mismatch'] == []
    assert report['max_relative'] <= 1e-5
    h = report['historical_delta']
    assert h['blocking'] is False and h['max_relative'] > 1e-3  # Simpson prefix vs the old CPU engine (5.39e-2 at HEAD)
    with np.load(tmp_path / 'selftest_values.npz') as z:  # saved: record (pass) and old fixture (history) side by side
        assert np.array_equal(z['record'], v.load_record()['arrays']['selftest_radiance'])
        assert within_tol(z['reference'], v.legacy_selftest()['radiance'])


@needs_legacy
def test_record_sha_mismatch_fails(tmp_path, monkeypatch, computed):
    monkeypatch.setattr(v, 'RECORD_SHA256', '0' * 64)
    report = judge(tmp_path, monkeypatch, computed)
    assert not report['pass_'] and not report['identity_match'] and report['record']['mismatch'] == ['sha256']
    assert report['max_relative'] <= 1e-5  # values agree; the identity alone fails it


@needs_legacy
def test_record_values_decide_and_old_fixture_does_not(tmp_path, monkeypatch, computed):
    rec = v.load_record()
    arrays = dict(rec['arrays'], contract=np.asarray(json.dumps(rec['record'], sort_keys=True)))
    # (a) record moved by 2e-5 (sha re-pinned to the altered file): fails on the value
    bad = tmp_path / 'record_moved.npz'
    np.savez(bad, **dict(arrays, selftest_radiance=arrays['selftest_radiance'] * (1 + 2e-5)))
    monkeypatch.setattr(v, 'RECORD', bad)
    monkeypatch.setattr(v, 'RECORD_SHA256', hashlib.sha256(bad.read_bytes()).hexdigest())
    (tmp_path / 'a').mkdir()
    report = judge(tmp_path / 'a', monkeypatch, computed)
    assert report['identity_match'] and not report['pass_'] and report['max_relative'] > 1e-5
    monkeypatch.undo()
    # (b) old fixture values replaced (its identity and delta change): the verdict does not
    fake = copy.deepcopy(computed)
    fake['legacy']['radiance'] = fake['legacy']['radiance'] * 3.0
    report = judge(tmp_path, monkeypatch, fake)
    assert report['pass_'] and report['historical_delta']['max_relative'] > 0.5


@needs_legacy
def test_reference_checks_historical_reports_delta_and_old_engine_fixture_unchanged(tmp_path, monkeypatch):
    def child(cmd, log, env, cwd=None, timeout=None):
        d = Path(cmd[cmd.index('--out') + 1])
        d.mkdir(parents=True)
        (d / 'historical.json').write_text(
            json.dumps(
                dict(
                    pass_=True,
                    max_relative=1.4e-6,
                    identity_match=True,
                    record=dict(mismatch=[]),
                    historical_delta=dict(blocking=False, max_relative=5.39e-2),
                )
            )
        )
        return 0, [], None

    monkeypatch.setattr(reference_runs, 'child', child)
    g = reference_checks.historical(tmp_path, environ=os.environ)
    assert g['pass_'] and g['code'] is None and g['historical_delta'] == dict(blocking=False, max_relative=5.39e-2)
    # The historical selftest keeps the old fixture.
    assert (
        hashlib.sha256(v.LEGACY.read_bytes()).hexdigest()
        == v.LEGACY_SHA256
        == 'a48688cdc86bf6cb88950944840b88bc846a813864a54ad4672c9ee034ef03be'
    )
    boot = testkit.sky_sos('rig/bootstrap_v3.sh').read_text().splitlines()
    assert (
        boot[84]
        == 'run_step selftest_reference "$PYTHON" -B rig/run_state.py --id normal --selftest --work-root "$work_root/reference_check" --threads 4'
    )
    v3_text = testkit.sky_sos('rig/run_state_v3.py').read_text()
    assert "np.load(HERE/'selftest_ref.npz')" in v3_text
    assert 'selftest_ref_simpson' not in testkit.sky_sos('rig/run_state.py').read_text() + v3_text


@pytest.mark.parametrize('mode', ['--selftest', '--validate-mac'])
def test_diagnostic_rejects_density_conflicts(tmp_path, monkeypatch, mode):
    import sys
    from types import SimpleNamespace

    # The module sets thread defaults when it is imported and main() sets cache paths under tmp_path; both are meant
    # for its own process, so the test puts the environment back instead of passing them to later tests.
    saved = dict(os.environ)
    try:
        from sosfuse2.checks import solver_diagnostics as diagnostics

        monkeypatch.setenv('SOSFUSE2_WORK_ROOT', str(tmp_path))
        monkeypatch.setattr(diagnostics.threading, 'Thread', lambda **kw: SimpleNamespace(start=lambda: None))
        monkeypatch.setattr(sys, 'argv', ['diagnostics', mode, '--density-profile', 'usstd76', '--ozone-profile', 'usstd76', '--rayleigh-column', 'usstd'])
        with pytest.raises(ValueError, match='E_PROFILE_VALIDATION'):
            diagnostics.main()
        monkeypatch.setattr(sys, 'argv', ['diagnostics', mode, '--density-profile', 'exp8'])
        with pytest.raises(ValueError, match='E_DENSITY_PARTIAL'):
            diagnostics.main()
    finally:
        os.environ.clear()
        os.environ.update(saved)


def test_diagnostic_uses_solver_shape_and_allocates_the_seed_only_for_apply(tmp_path):
    from types import SimpleNamespace as NS

    from sosfuse2.checks import solver_diagnostics as diagnostics

    solve_args = NS(solve=True, states=None, max_eval=7, tolerance=.005)
    solver = NS(solve=lambda limit, tolerance: (limit, tolerance))
    # The solve path needs no second source allocation outside the solver.
    assert diagnostics._exercise(solver, solve_args, tmp_path) == (7, .005)

    solver.xp = np
    solver.s = NS(geo=NS(ns=2), W=3, kernel=NS(K=325), strato={})
    solver.apply = lambda source: source + 1
    field, stats = diagnostics._exercise(solver, NS(solve=False, states=None, iterate=True), tmp_path)
    assert field.shape == (2, 10 + 2 * 325, 3) and field.dtype == np.float32
    assert stats == {'evaluations': 1}
    np.testing.assert_array_equal(field, 1.)


@pytest.mark.parametrize('interrupt', [False, True])
def test_prefix_sweep_restores_the_kernel_and_records_completed_runs(tmp_path, interrupt):
    from types import SimpleNamespace as NS

    from sosfuse2.checks import solver_diagnostics as diagnostics

    kernel = NS(block_size=128, cuda_events=[], attributes={'1': {}}, sync=lambda: None)
    state = NS(W=1, geo=NS(chi=[0., .5]))
    field = np.ones((3, 1))
    calls = []

    def launch(bundle, s, source, *, phase, boundary, timed=False):
        assert s is state and source is field and phase == 0
        np.testing.assert_array_equal(boundary, [5., 9.])
        calls.append((kernel.block_size, bundle.rays, timed))
        if interrupt and kernel.block_size == 64:
            raise RuntimeError('interrupted sweep')
        if timed:
            kernel.cuda_events.append(.125)

    kernel.launch = launch
    geometry = NS(
        bundle=NS(rays=19),
        evaluate=lambda *a, **kw: (None, np.array([4., 7.])),
        prefix=lambda n: NS(rays=n, cells=3, bytes=4 * n),
    )
    solver = NS(geometry=geometry, s=state, first_flux=np.array([1., 2., 3.]), kernel=kernel)
    args = NS(block_sizes='32,64', ray_counts='4,full', repeats=2)
    if interrupt:
        with pytest.raises(RuntimeError, match='interrupted sweep'):
            diagnostics._benchmark_prefixes(solver, field, args, tmp_path)
    else:
        diagnostics._benchmark_prefixes(solver, field, args, tmp_path)
    assert kernel.block_size == 128
    progress = json.loads((tmp_path / 'benchmark_progress.json').read_text())
    completed = [(32, 4), (32, 19)] if interrupt else [(32, 4), (32, 19), (64, 4), (64, 19)]
    assert [(r['block_size'], r['rays']) for r in progress] == completed
    assert all(r['CUDA_seconds'] == [.125, .125] and len(r['wall_seconds']) == 2 for r in progress)
    expected = [(b, n, timed) for b, n in completed for timed in (False, True, True)]
    assert calls == expected + ([(64, 4, False)] if interrupt else [])
