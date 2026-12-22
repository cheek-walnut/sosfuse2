"""reference_checks.py without a GPU: synthetic fixture runs (--reuse) against a temporary baseline directory.
Run: python -m pytest -q src/sosfuse2/tests/test_reference_checks.py"""

import json
import os
import shutil
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sosfuse2.checks import reference_bless, reference_checks, reference_gf, reference_runs, reference_store, testkit  # noqa: E402

REAL = reference_store.REFERENCE_DATA
K, H, D, W = 4, 4, 15, 15


def opts(stage1):
    fast = 'FASTMATH' in stage1
    return [
        [
            '-std=c++17',
            '--fmad=true' if 'FMAD' in stage1 else '--fmad=false',
            f'--prec-div={str(not fast).lower()}',
            f'--prec-sqrt={str(not fast).lower()}',
            '-DFW=15',
        ]
        + (['-DSOSFUSE2_FASTMATH'] if fast else [])
    ]


def data(seed, rel=0.0):
    rng = np.random.default_rng(seed)
    rad = rng.uniform(1, 2, (K, H, D, W, 1))
    src = rng.uniform(-1, 1, (K, 6, 5, W)).astype('f4')
    return (
        rad * (1 + rel * rng.uniform(-1, 1, rad.shape)),
        src * np.float32(1 + rel),
        rng.uniform(1, 2, (H, 4, 6, W)).astype('f4'),
    )


def write_run(root, fx, rad, src, table, cc='8.6', evaluations=7, converged=True, options=None, stage1=None):
    F = json.loads((REAL / 'fixtures.json').read_text())
    want = reference_checks.expected_config(F, fx)
    d = root / fx
    d.mkdir(parents=True)
    s1 = want['stage1'] if stage1 is None else stage1
    np.savez(d / 'fixed.npz', radiance=rad, source=src)
    np.savez(d / 'solve.npz', table=table, source=src[-1])
    meta = dict(
        kind='fixed',
        fixture=fx,
        backend='cupy',
        device=dict(profile='split', cc=cc, nvrtc='12.9'),
        numpy='2.5.3',
        config=dict(
            flags=want['flags'],
            stage1=s1,
            async_=want['async_'],
            L=16,
            block=want['block'],
            options=options or opts(s1),
        ),
        host_inputs_sha256='h',
        launch=dict(max_seconds=0.01, launches=3),
        env={},
    )
    (d / 'fixed.json').write_text(json.dumps(meta))
    (d / 'solve.json').write_text(
        json.dumps(
            dict(
                rc=0,
                reason=None,
                evaluations=evaluations,
                converged=converged,
                source_solve_sha256='s' + str(evaluations),
                flags=want['flags'],
                block=want['block'],
                launch_max_seconds=0.02,
            )
        )
    )


def runs(root, cc='8.6', s2_evals=7, rel_s2=2e-6, **kw):
    g, gn = data(1), data(2)
    for fx, (rad, src, table) in (('FX-C3', g), ('FX-N', gn)):
        write_run(root, fx, rad * (1 + 1e-5), src, table, cc=cc, **kw.get(fx, {}))
    rad, src, table = g
    write_run(
        root,
        'FX-S2',
        rad * (1 + 1e-5) * (1 + rel_s2),
        src,
        table * np.float32(1 + rel_s2),
        cc=cc,
        evaluations=s2_evals,
        **kw.get('FX-S2', {}),
    )
    ra, sa, ta = data(3)
    write_run(root, 'FX-A', ra, sa, ta, cc=cc, **kw.get('FX-A', {}))
    rp, sp, tp = data(4)  # FX-AP (A′, P2): its own NumPy golden data(4)
    write_run(root, 'FX-AP', rp * (1 + 1e-5), sp, tp, cc=cc, **kw.get('FX-AP', {}))
    return root


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Reference directory: fixtures copy, NumPy golden, canonical CUDA baselines from runs(), anchors from those runs."""
    g = tmp_path / 'reference_checks'
    (g / 'baselines/numpy').mkdir(parents=True)
    shutil.copy(REAL / 'fixtures.json', g)
    monkeypatch.setattr(reference_store, 'REFERENCE_DATA', g)
    monkeypatch.setattr(reference_checks, 'source_checkout', lambda: True)  # the temporary home stands in for a checkout
    monkeypatch.setattr(
        reference_store, 'RECORDS', None
    )  # main() sets it per call and restores it; a stale value must not leak between tests
    M = dict(schema=1, golden={}, cuda={}, gf=None)
    for name, seed in (('FX-C3', 1), ('FX-N', 2), ('FX-AP', 4)):
        rad, src, _ = data(seed)
        np.savez(g / f'baselines/numpy/{name}.npz', radiance=rad, source=src[-1])
        M['golden'][name] = dict(
            file=f'numpy/{name}.npz', sha256=reference_checks.file_sha(g / f'baselines/numpy/{name}.npz'), outputs={}
        )
    base = runs(tmp_path / 'base')
    F = reference_checks.load_fixtures()
    loaded = {fx: reference_checks.load_run(base, fx) for fx in F['fixtures']}
    for fx, r in loaded.items():
        key, fields = reference_checks.toolkey(r['meta'])
        (g / 'baselines' / key).mkdir(exist_ok=True)
        np.savez(g / f'baselines/{key}/{fx}.npz', fixed_radiance=r['radiance'], solve_table=r['table'])
        M['cuda'][fx] = [
            dict(
                toolkey=key,
                file=f'{key}/{fx}.npz',
                sha256=reference_checks.file_sha(g / f'baselines/{key}/{fx}.npz'),
                outputs=reference_checks.pinned_hashes(r),
                canonical=True,
            )
        ]
    (g / 'baselines/manifest.json').write_text(json.dumps(M))
    golden = reference_checks.golden_set(M, ['FX-C3', 'FX-N', 'FX-AP'])
    (g / 'anchors.json').write_text(json.dumps(dict(anchors=reference_checks.pairs(F, loaded, golden))))
    return tmp_path


def run_checks(tmp, reuse, *extra):
    out = tmp / ('out' + str(len(list(tmp.glob('out*')))))
    rc = reference_checks.main(['--all', '--reuse', str(reuse), '--out', str(out), '--no-historical', '--no-persistent', *extra])
    return rc, json.loads((out / 'reference_checks.json').read_text())


def test_bytes_signed_zero_nan_dtype_shape():
    a = np.array([0.0, 1.0], 'f4')
    assert reference_checks.regress({'x': reference_checks.sha(a)}, {'x': reference_checks.sha(a.copy())})['pass_']
    nan2 = np.array([np.nan, 1.0], 'f4')
    nan2.view('u4')[0] ^= 1
    for b in (np.array([-0.0, 1.0], 'f4'), np.array([np.nan, 1.0], 'f4'), a.astype('f8'), a.reshape(1, 2)):
        assert not reference_checks.regress({'x': reference_checks.sha(a)}, {'x': reference_checks.sha(b)})['pass_']
    assert reference_checks.sha(np.array([np.nan], 'f4')) != reference_checks.sha(nan2[:1])


def test_tolerance_rtol_atol_boundaries():
    r = np.array([1.0, 2.0])
    assert (
        reference_checks.tolerance(r * (1 + 0.999e-3), r, 0.0)['pass_'] and not reference_checks.tolerance(r * (1 + 1.001e-3), r, 0.0)['pass_']
    )
    assert not reference_checks.tolerance(r + 0.0021, r, 0.0)['pass_'] and reference_checks.tolerance(r + 0.0021, r, 0.0011)['pass_']
    bad = reference_checks.tolerance(np.array([1.0, np.nan]), r, 1.0)
    assert not bad['pass_'] and bad['finite'] is False
    assert not reference_checks.tolerance(r[:1], r, 0.0)['pass_']


def test_ratchet_statistics_and_limits():
    ref = np.array([[[1.0, 1e-6, 2.0]]])
    cand = ref * np.array([1 + 1e-5, 1 + 1e-2, 1 - 2e-5])
    st = reference_checks.ratchet_stats(cand, ref, np.ones((2, 3)), np.ones((2, 3)), [-6.0])
    assert st['S_max']['-6'] == pytest.approx(1e-2) and st['S_rms']['-6'] == pytest.approx(np.sqrt((1e-10 + 4e-10) / 2))
    assert st['S_src'] == 0.0 and reference_checks.l2_by_wavelength(np.ones((2, 1)), np.zeros((2, 1)))[0] == np.inf
    anchors = {'p': dict(S_max={'-6': 1e-5}, S_src=0.0)}
    ok, rows = reference_checks.ratchet_check({'p': dict(S_max={'-6': 3e-5}, S_src=1e-6)}, anchors)
    assert ok
    for bad in (
        dict(S_max={'-6': 3.1e-5}, S_src=0.0),
        dict(S_max={'-6': 0.0}, S_src=1.1e-6),
        dict(S_max={'-6': np.nan}, S_src=0.0),
    ):
        assert not reference_checks.ratchet_check({'p': bad}, anchors)[0]


def test_pass_cross_mode_and_negative_controls(home):
    rc, g = run_checks(home, runs(home / 'same'))
    assert rc == 0 and g['checks']['R']['FX-C3']['mode'] == 'same-toolkey', g.get('error')
    rc, g = run_checks(
        home, runs(home / 'other_gpu', cc='8.9', rel_s2=3e-6)
    )  # new toolkey, different bytes: recorded only
    assert rc == 0 and g['checks']['R']['FX-S2']['result'] == 'differs' and g['checks']['R']['FX-S2']['blocking'] is False
    rc, g = run_checks(home, home / 'same', '--inject', 'bytes')
    assert rc == 0 and g['checks']['R']['FX-C3']['blocking'] is False
    rc, g = run_checks(home, home / 'same', '--inject', 'golden')
    assert (rc, g['code']) == (1, 'E_CHECK_RATCHET') and g['checks']['P']['FX-C3']['pass_'] is True


def test_albedo_fixture_uses_fixed_cuda_tolerance(home):
    # FX-A (albedo 0.3): fixed canonical CUDA tolerance protects its boundary term; no G-P.
    F = reference_checks.load_fixtures()
    assert (
        reference_checks.fixture_state(F, 'FX-A')['parameters']['albedo'] == 0.3
        and reference_checks.fixture_state(F, 'FX-C3')['parameters']['albedo'] == 0.0
    )
    assert reference_checks.fixture_state(F, 'FX-A', solve=True)['parameters']['albedo'] == 0.3 and reference_checks.goldens(F, ['FX-A']) == []
    rc, g = run_checks(home, home / 'same' if (home / 'same').exists() else runs(home / 'same'))
    assert rc == 0 and 'FX-A' not in g['checks']['P'] and g['checks']['R']['FX-A']['pass_'], g.get('error')
    a = runs(home / 'albedo_changed')
    r = np.load(a / 'FX-A/fixed.npz')
    rad = r['radiance'].copy()
    rad.reshape(-1)[0] *= 1 + 1e-7
    np.savez(a / 'FX-A/fixed.npz', radiance=rad, source=r['source'])
    rc, g = run_checks(home, a)
    assert rc == 0 and g['checks']['R']['FX-A']['pass_'] is False and g['checks']['CUDA']['FX-A']['pass_']


def test_albedo_fixture_cross_gpu_is_tolerance_checked(home):
    # Another toolkey: old fixtures record bytes only, FX-A (no golden) must stay within rtol 1e-3 of its canonical run.
    rc, g = run_checks(home, runs(home / 'other', cc='8.9', **{'FX-A': {}}))
    assert rc == 0 and g['checks']['R']['FX-A']['mode'] == 'cross' and g['checks']['CUDA']['FX-A']['code'] is None, g.get(
        'error'
    )
    a = runs(home / 'other_bad', cc='8.9')
    r = np.load(a / 'FX-A/fixed.npz')
    rad = r['radiance'].copy()
    rad.reshape(-1)[0] *= 1 + 2e-3
    np.savez(a / 'FX-A/fixed.npz', radiance=rad, source=r['source'])
    rc, g = run_checks(home, a)
    assert (rc, g['code']) == (1, 'E_CHECK_CROSS_TOL') and g['checks']['R']['FX-C3']['blocking'] is False


def test_missing_anchor_is_a_config_error(home):
    (reference_store.REFERENCE_DATA / 'anchors.json').unlink()
    rc, g = run_checks(home, runs(home / 'r'))
    assert (rc, g['code']) == (2, 'E_CHECK_ANCHOR_MISSING')


def test_anchor_above_stop_is_refused(home, monkeypatch):
    (reference_store.REFERENCE_DATA / 'anchors.json').unlink()
    bad = runs(home / 'bad')
    for fx in ('FX-C3', 'FX-S2'):
        z = dict(np.load(bad / fx / 'fixed.npz'))
        z['radiance'] = z['radiance'] * (1 + 5e-4)
        np.savez(bad / fx / 'fixed.npz', **z)
    F = reference_checks.load_fixtures()
    monkeypatch.setattr(reference_bless, 'run_all', lambda F_, names, *a, **k: {fx: reference_checks.load_run(bad, fx) for fx in names})
    args = reference_checks.argparse.Namespace(
        out=home / 'b',
        staged=None,
        measure_anchors=True,
        decision='test-anchor-measurement',
        atol=0.0,
        canonical=True,
        reason='t',
    )
    report = dict(fixtures={}, checks={}, code=None)
    assert reference_checks.bless(F, list(F['fixtures']), args, report) is False and report['code'] == 'E_CHECK_ANCHOR_HIGH'
    assert not (reference_store.REFERENCE_DATA / 'anchors.json').exists() and 'FX-C3|golden' in report['anchor_high']


def test_tampered_baseline_is_a_config_error(home):
    M = json.loads((reference_store.REFERENCE_DATA / 'baselines/manifest.json').read_text())
    with (reference_store.REFERENCE_DATA / 'baselines' / M['cuda']['FX-N'][0]['file']).open('ab') as f:
        f.write(b'x')
    rc, g = run_checks(home, runs(home / 'r'))
    assert (rc, g['code']) == (2, 'E_CHECK_MANIFEST_SHA')


def test_requested_vs_measured_controls_exit_2(home):
    bad = opts([])
    bad[0][1] = '--fmad=true'  # exact fixture compiled with FMA contraction
    rc, g = run_checks(home, runs(home / 'o', **{'FX-C3': dict(options=bad)}))
    assert (rc, g['code']) == (2, 'E_CHECK_CONFIG')
    rc, g = run_checks(home, runs(home / 's', **{'FX-N': dict(stage1=['FMAD'])}))
    assert (rc, g['code']) == (2, 'E_CHECK_CONFIG')


def test_more_s2_iterations_rejected(home):
    rc, g = run_checks(home, runs(home / 'r', s2_evals=8))
    a = g['checks']['A']['FX-S2']
    assert rc == 1 and (a['code'], a['evaluations']) == ('E_CHECK_APPROX_ITER', [8, 7])


def test_exception_keeps_check_json_and_exit_2(home):
    rc, g = run_checks(home, runs(home / 'r'), '--inject', 'raise')
    assert (rc, g['code']) == (2, 'E_CHECK_EXCEPTION') and 'injected' in g['error'] and g['traceback']


def test_injected_or_reused_runs_cannot_bless(home):
    rc = reference_checks.main(['--bless', '--inject', 'bytes', '--out', str(home / 'b')])
    g = json.loads((home / 'b/reference_checks.json').read_text())
    assert (rc, g['code']) == (2, 'E_CHECK_CONFIG')


def test_reference_checks_flags_exception_writes_json(tmp_path, monkeypatch):
    from sosfuse2.checks import kernel_diagnostics

    def boom(*a, **k):
        raise RuntimeError('no GPU')

    monkeypatch.setattr(kernel_diagnostics, 'controls', lambda *a, **k: [])  # no os.environ writes in-process
    monkeypatch.setattr(kernel_diagnostics, 'reduced', boom)
    monkeypatch.setattr(sys, 'argv', ['g', '--out', str(tmp_path / 'a')])
    assert kernel_diagnostics.main() == 2 and json.loads((tmp_path / 'a/reference_checks.json').read_text())['code'] == 'E_CHECK_EXCEPTION'
    monkeypatch.setattr(kernel_diagnostics, 'reduced', lambda *a: (dict(pass_=True), None))
    monkeypatch.setattr(kernel_diagnostics, 'evaluate', boom)
    monkeypatch.setattr(sys, 'argv', ['g', '--out', str(tmp_path / 'b')])
    assert kernel_diagnostics.main() == 2  # was KeyError 'pass' (checks/kernel_diagnostics.py)
    g = json.loads((tmp_path / 'b/reference_checks.json').read_text())
    assert g['pass'] is False and g['exact']['C3']['code'] == 'E_CHECK_EXCEPTION'


def test_boundary_ftz_numpy_matches_cuda_rule():
    """G-B: production reference.sun_columns lit at the FTZ boundary = the CUDA -ftz table
    (-FLT_MIN 0, -min subnormal 1, -0 1, +0 1, +min subnormal 1, +FLT_MIN 1)."""
    from sosfuse2.backends import numpy_reference as ref
    from sosfuse2.backends.arithmetic import F, R

    tiny = np.finfo('f4').tiny
    sub = np.nextafter(F(0), F(1))
    top = np.nextafter(tiny, F(0))  # top = largest subnormal
    v = np.array([-tiny, -sub, -0.0, 0.0, sub, tiny, -top, top, -np.nextafter(tiny, F(1)), np.nan], 'f4')
    c = {'sun_h': np.array([0, 80], 'f4'), 'sun_col': np.ones((2, 2, 5), 'f4')}
    q = {
        'h': np.zeros(len(v), 'f4'),
        'r_DS': (np.full(len(v), R, 'f4'), np.zeros(len(v), 'f4')),
        'qz_DS': (v * R, np.zeros(len(v), 'f4')),
    }
    assert ref.sun_columns(q, c)[1].tolist() == [False, True, True, True, True, True, True, True, False, False]
    pair = lambda h, l: float(ref.ftz_value((np.array([h], 'f4'), np.array([l], 'f4')))[0])  # noqa: E731
    # DS hi/lo: an FTZ build drops the subnormal lo first, so (-FLT_MIN, +min sub) stays -FLT_MIN (lit false, as CUDA).
    assert (pair(-tiny, sub), pair(sub, 0.0), pair(tiny, -sub), pair(-0.0, 0.0)) == (
        -float(tiny),
        0.0,
        float(tiny),
        0.0,
    )
    assert np.isnan(pair(np.nan, 0.0))


def _log_blend_corners(traces, weights):
    """Exercise the reference's corner moments and scale, retaining its linear tensor accumulation."""
    from sosfuse2.backends import numpy_reference as ref

    traces, weights = np.broadcast_arrays(np.asarray(traces, 'f4'), np.asarray(weights, 'f4'))
    traces = traces.reshape(-1, 4)
    weights = weights.reshape(-1, 4)
    val = np.zeros((len(traces), 1, 4), 'f4')
    logs = np.zeros((len(traces), 1), 'f4')
    wg = np.zeros_like(logs)
    am = np.zeros_like(logs)
    for corner in range(4):
        tensor = np.zeros_like(val)
        tensor[:, 0, 0] = traces[:, corner]
        with np.errstate(invalid='ignore'):  # val intentionally retains 0*NaN, just as transport does
            val += weights[:, corner, None, None] * tensor
        ref.trace_accumulate(traces[:, corner, None], weights[:, corner, None], logs, wg, am)
    return val, ref.trace_scale(val, logs, wg, am), ref.trace_scale(np.ones_like(val), logs, wg, am)[:, 0, 0]


@pytest.mark.parametrize('pair', [(1.0, 9.0), (1e-2, 1e-5), (1e-2, 1e-8), (1.0, 1e-30)])
@pytest.mark.parametrize('axis', ['ac', 'ah'])
def test_log_blend_continuity(pair, axis):
    """Bad-corner weight b changes the result continuously on both bilinear axes, even at an exact grid node."""
    b = np.array([0.0, np.nextafter(np.float32(0), np.float32(1)), 1.4e-6, 1.4e-5, 1e-3, 0.3, 1 - 1.4e-5, 1.0], 'f4')
    weights = np.stack([0.5 * (1 - b), 0.5 * b, 0.5 * (1 - b), 0.5 * b], axis=-1)
    traces = np.array([pair[0], 0.0, pair[1], 0.0], 'f4')
    if axis == 'ah':
        weights = weights[:, [0, 2, 1, 3]]
        traces = traces[[0, 2, 1, 3]]
    val, result, scale = _log_blend_corners(traces, weights)
    assert np.isfinite(result).all() and np.isfinite(scale).all()
    assert (scale <= 1 + 1e-5).all()
    # Near the node (b <= 1e-3) the result itself moves by O(b). Over the whole sweep the log of the scale moves by
    # b*ln(A/G) <= 69*b; the result may move far for large b, since b -> 1 is the linear limit by design.
    small = b <= 1e-3
    relative = np.abs(result[:, 0, 0].astype('f8') / result[0, 0, 0] - 1)
    assert (relative[small] <= 50 * b[small].astype('f8')).all(), (b, relative)
    log_step = np.abs(np.log(scale.astype('f8')) - np.log(np.float64(scale[0])))
    assert (log_step <= 69 * b.astype('f8') + 1e-5).all(), (b, log_step)
    assert scale[-1] == 1 and np.array_equal(result[-1], val[-1])
    if pair == (1.0, 9.0):
        assert result[0, 0, 0] == pytest.approx(3.0, rel=1e-6)
    # All-good stencils must recover the original geometric/linear trace ratio without a special branch.
    good = np.array([pair[0], pair[0], pair[1], pair[1]], 'f4')
    if axis == 'ah':
        good = good[[0, 2, 1, 3]]
    val, result, scale = _log_blend_corners(good, weights)
    logs = np.sum(weights.astype('f8') * np.log(good.astype('f8')), axis=1)
    expected = np.exp(logs) / ((val[:, 0, 0] + val[:, 0, 1]) + val[:, 0, 2])
    np.testing.assert_allclose(scale, expected, rtol=1e-5)
    assert np.isfinite(result).all() and (scale <= 1 + 1e-5).all()


@pytest.mark.parametrize(
    'traces,weights',
    [
        ([0.0, 0.0, 0.0, 0.0], [0.25] * 4),
        ([-1.0, -2.0, -3.0, -4.0], [0.25] * 4),
        ([np.nextafter(np.float32(0), np.float32(1)), 0.0, -1.0, 0.0], [0.25] * 4),
        ([1.0, 9.0, -2.0, 0.0], [0.25] * 4),
        ([1.0, 9.0, np.nan, 0.0], [0.25] * 4),
        ([1.0, 9.0, np.nan, 0.0], [0.5, 0.5, 0.0, 0.0]),
        ([np.nan] * 4, [0.25] * 4),
        ([np.finfo('f4').tiny, 0.0, 0.0, 0.0], [0.25] * 4),
    ],
)
def test_log_blend_adversarial(traces, weights):
    """Invalid and subnormal traces cannot poison the scale; only the original val may propagate NaN."""
    from sosfuse2.backends import numpy_reference as ref

    with np.errstate(invalid='raise', divide='raise', over='raise'):
        val, result, scale = _log_blend_corners(traces, weights)
    assert np.isfinite(scale).all() and (scale <= 1 + 1e-5).all()
    np.testing.assert_array_equal(np.isnan(result), np.isnan(val))
    assert np.isfinite(result[~np.isnan(val)]).all()
    tr = np.asarray(traces, 'f8')
    w = np.asarray(weights, 'f8')
    good = tr >= ref.TRACE_MIN
    wg = w[good].sum()
    am = (w[good] * tr[good]).sum()
    expected = (
        np.exp(np.sum(w[good] * np.log(tr[good])) - wg * np.log(am / wg)) if wg > 0 and am >= ref.TRACE_MIN else 1.0
    )
    np.testing.assert_allclose(scale, expected, rtol=1e-5)


@pytest.mark.parametrize('perturbation', ['atan2-bit0', 'on-grid'])
def test_log_blend_removes_one_ulp_sensitivity(tmp_path, monkeypatch, perturbation):
    """The log-space blend keeps FX-N radiance at -9/-12 deg within 2e-4 under bit-selected or exact-grid +1 ULP perturbations."""
    from sosfuse2.backends import numpy_reference as ref

    F = reference_checks.load_fixtures()
    env = reference_checks.fixture_env(F, 'FX-N')
    for k in ('SOSFUSE2_KERNEL_FLAGS', 'SOSFUSE2_BLOCK_SIZE', 'SOSFUSE2_STRATO_ASYNC') + tuple(
        'SOSFUSE2_' + f for f in reference_checks.STAGE1
    ):
        monkeypatch.setenv(k, env[k])
    for k in ('COLUMN', 'SUN', 'GROUND', 'GEOMETRY'):
        monkeypatch.setenv(f'SOSFUSE2_{k}_WORKERS', '2')
    monkeypatch.delenv('STRATO_ATTACH_CACHE', raising=False)
    # reference_checks.worker sets this default in its own process; setenv makes teardown remove it again.
    monkeypatch.setenv('SOSFUSE2_KSPLIT_FALLBACK', os.environ.get('SOSFUSE2_KSPLIT_FALLBACK', '0'))
    reference_checks.worker('fixed', 'FX-N', tmp_path / 'base', 'numpy')

    class Ulp:
        def __init__(self, mask=None):
            self.mask = mask

        def __getattr__(self, name):
            return getattr(np, name)

        def arctan2(self, y, x):
            a = np.arctan2(y, x)
            mask = (np.asarray(y, 'f4').view('u4') & 1).astype(bool) if self.mask is None else self.mask
            return np.where(mask, np.nextafter(a, np.float32(np.inf)), a)

    changed = 0
    if perturbation == 'atan2-bit0':
        monkeypatch.setattr(ref, 'np', Ulp())
    else:
        original_sample = ref.sample

        def on_grid(*args, **kwargs):
            nonlocal changed
            q = original_sample(*args, **kwargs)
            mask = (q['sw'][:, 1] == 0) & (q['sw'][:, 3] == 0)  # exactly ac == 0, including ah endpoints
            if mask.any():
                with monkeypatch.context() as m:
                    m.setattr(ref, 'np', Ulp(mask))
                    perturbed = original_sample(*args, **kwargs)
                changed += np.count_nonzero(q['valid'] & mask & np.any(perturbed['sw'] != q['sw'], axis=1))
                return perturbed
            return q

        monkeypatch.setattr(ref, 'sample', on_grid)
    reference_checks.worker('fixed', 'FX-N', tmp_path / 'ulp', 'numpy')
    if perturbation == 'on-grid':
        assert changed > 0, 'no valid on-grid sample was perturbed'
    a, b = (np.load(tmp_path / d / 'fixed.npz')['radiance'] for d in ('ulp', 'base'))
    st = reference_checks.ratchet_stats(a[-1], b[-1], np.zeros((1, 1)), np.zeros((1, 1)), F['observer_solar_deg'])
    assert max(st['S_max']['-9'], st['S_max']['-12']) <= 2e-4, st


def test_chunked_source_solve_meta():
    """BM45 (45 wavelengths): jobs.run_state writes one source_solve per FW=15 chunk; a single chunk keeps the dict form."""
    one = dict(evaluations=8, converged=[True] * 15)
    many = [
        dict(evaluations=8, converged=[True] * 15),
        dict(evaluations=9, converged=[True] * 15),
        dict(evaluations=7, converged=[True, False]),
    ]
    assert reference_checks.solve_evaluations(one) == 8 and reference_checks.solve_converged(one)
    assert (
        reference_checks.solve_evaluations(many) == [8, 9, 7]
        and not reference_checks.solve_converged(many[:3])
        and reference_checks.solve_converged(many[:2])
    )
    assert not reference_checks.more_iterations(8, 8) and reference_checks.more_iterations(9, 8)
    assert (
        not reference_checks.more_iterations([8, 9], [8, 9])
        and reference_checks.more_iterations([8, 10], [9, 9])
        and reference_checks.more_iterations([8], [8, 9])
    )


@pytest.mark.parametrize('cc', ['8.6', '8.9'])
def test_automatic_bless_cannot_move_fixed_baseline(home, monkeypatch, cc):
    F = reference_checks.load_fixtures()
    base = runs(home / 'drift', cc=cc)
    loaded = {'FX-A': reference_checks.load_run(base, 'FX-A')}
    loaded['FX-A']['meta']['device'].update(gpu='test device', free=1234)
    original = loaded['FX-A']['radiance'].copy()
    monkeypatch.setattr(reference_bless, 'run_all', lambda *a, **k: loaded)
    args = NS(
        out=home / 'b',
        staged=None,
        measure_anchors=False,
        decision=None,
        atol=0.0,
        canonical=False,
        reason='drift test',
    )
    fixed = reference_checks.manifest()
    canonical = fixed['cuda']['FX-A'][0]
    fixed_sha = reference_checks.file_sha(reference_store.REFERENCE_DATA / 'baselines' / canonical['file'])
    passed = []
    for n in range(1, 101):
        loaded['FX-A']['radiance'] = original * 1.0005**n
        report = dict(fixtures={}, checks={})
        passed.append(reference_checks.bless(F, ['FX-A'], args, report))
        if not passed[-1]:
            assert report['checks']['CUDA']['FX-A']['code'] == 'E_CHECK_CROSS_TOL'
    assert passed[0] and not any(passed[1:])
    current = reference_checks.manifest()
    assert current['cuda'] == fixed['cuda'] and current['golden'] == fixed['golden']
    assert reference_checks.file_sha(reference_store.REFERENCE_DATA / 'baselines' / canonical['file']) == fixed_sha
    entry, = current['records']['cuda']['FX-A'].values()
    assert 'recorded_utc' not in entry
    assert entry['metadata']['device'] == {'profile': 'split', 'cc': cc, 'nvrtc': '12.9'}


def test_required_ratchet_pair_missing(home):
    F = reference_checks.load_fixtures()
    loaded = {'FX-S2': reference_checks.load_run(runs(home / 'partial'), 'FX-S2')}
    with pytest.raises(reference_checks.CheckError, match='E_CHECK_RATCHET_MISSING'):
        reference_checks.pairs(F, loaded, {})
    rc, report = run_checks(home, home / 'partial', '--fixtures', 'FX-S2')
    assert rc == 2 and report['code'] == 'E_CHECK_RATCHET_MISSING'


@pytest.mark.parametrize(
    'delta,decision,expected', [(5e-4, None, True), (2e-3, 'approved-id', False), (2e-3, None, False)]
)
def test_gf_fixed_tolerance_and_decision_no_bypass(home, monkeypatch, delta, decision, expected):
    testkit.sky_sos(
        'rig/bake/bake_run.py'
    )  # G-F loads the upstream bake template (research consumer): skip without the checkout
    F = reference_checks.load_fixtures()
    sid = F['state']['id']
    out = home / 'gf_test'
    ref = home / 'reference.npz'
    radiance = np.ones((2, 3, 1, 1))
    coords = {k: np.arange(n) for k, n in zip(reference_checks.TABLE_AXES, radiance.shape)}
    np.savez(ref, radiance=radiance, **coords)
    M = reference_checks.manifest()
    M['gf'] = dict(radiance_sha256=reference_checks.sha(radiance), reference=str(ref))
    reference_checks.jdump(reference_store.REFERENCE_DATA / 'baselines/manifest.json', M)

    def fake_child(*a, **kw):
        work = out / 'gf/work'
        d = work / 'out' / sid
        d.mkdir(parents=True, exist_ok=True)
        t = work / 'tmp' / sid
        t.mkdir(parents=True, exist_ok=True)
        np.savez(d / 'table.npz', radiance=radiance * (1 + delta), **coords)
        np.savez(t / 'source.npz', source=np.ones((2, 3)))
        reference_checks.jdump(d / 'meta.json', dict(source_solve=dict(evaluations=3, converged=[True]), kernel={}))
        logs = work / 'logs' / 'fake'
        logs.mkdir(parents=True, exist_ok=True)
        (logs / 'worker.log').write_text(json.dumps(dict(event='PHASE', phase='attach_cache', result='hit')) + '\n')
        reference_checks.jdump(work / 'pipeline_summary.json', dict(logs=str(logs)))
        return 0, [], None

    monkeypatch.setattr(reference_gf, 'child', fake_child)
    report = dict(checks={})
    args = NS(out=out, reference=ref, decision=decision, reason='test')
    assert reference_checks.gf(args, F, report) == expected
    assert report['checks']['F']['pass_'] == expected
    assert report['checks']['F']['change']['pass_'] == expected
    assert all(row['attach'] == ['hit'] for row in report['checks']['F']['runs'].values())
    assert reference_checks.manifest()['gf'] == M['gf']
    if not expected:
        assert report['checks']['F']['code'] == 'E_CHECK_GF_TOL'


def test_main_restores_records_and_checks_writable_baselines(home, monkeypatch):
    """RECORDS is per call (restored after main), and a bless mode on read-only package baselines is E_CHECK_CONFIG."""
    assert reference_store.RECORDS is None
    run_checks(home, runs(home / 'r'))
    assert reference_store.RECORDS is None
    monkeypatch.setattr(reference_checks.os, 'access', lambda path, mode: False)
    rc = reference_checks.main(['--bless-numpy', '--out', str(home / 'ro')])
    g = json.loads((home / 'ro/reference_checks.json').read_text())
    assert (rc, g['code']) == (2, 'E_CHECK_CONFIG') and 'not writable' in g['error']
    assert reference_store.RECORDS is None


def test_commit_and_portable_reference(monkeypatch, tmp_path):
    """The recorded commit is CHECK_SOURCE_COMMIT or the package's own; a reference path never records a host path."""
    from sosfuse2.foundation import content_identity

    monkeypatch.setattr(content_identity, 'package_info', lambda: dict(package_version='9.9.9', package_commit='feedface'))
    monkeypatch.delenv('GATE_SOURCE_COMMIT', raising=False)
    monkeypatch.delenv('CHECK_SOURCE_COMMIT', raising=False)
    assert reference_checks.commit() == 'feedface'
    monkeypatch.setenv('GATE_SOURCE_COMMIT', 'abcd')
    assert reference_checks.commit() == 'abcd'
    monkeypatch.setenv('CHECK_SOURCE_COMMIT', 'cafe')
    assert reference_checks.commit() == 'cafe'
    monkeypatch.setenv('HOME', str(tmp_path))
    assert reference_checks.portable(tmp_path / 'a/b.npz') == 'b.npz' and reference_checks.portable('~/a/b.npz') == 'b.npz'
    assert reference_checks.portable('/somewhere/else/table.npz') == 'table.npz'


def test_record_paths_follow_records_or_the_package(tmp_path, monkeypatch):
    """reference_checks.record(): RECORDS set -> every execution record under it; RECORDS None (bless modes) -> the package's own files."""
    pkg = tmp_path / 'reference_checks'
    records = tmp_path / 'records'
    monkeypatch.setattr(reference_store, 'REFERENCE_DATA', pkg)
    wanted = ('baselines/manifest.json', 'baselines/BASELINE_LOG.md', 'anchors.json')
    monkeypatch.setattr(reference_store, 'RECORDS', records)
    assert [reference_checks.record(r) for r in wanted] == [
        records / 'manifest.json',
        records / 'BASELINE_LOG.md',
        records / 'anchors.json',
    ]
    monkeypatch.setattr(reference_store, 'RECORDS', None)
    assert [reference_checks.record(r) for r in wanted] == [pkg / r for r in wanted]
    assert not any(p.is_file() for p in tmp_path.rglob('*'))  # paths only: no record file was written


def test_split_profile_matches_recorded_baseline_key():
    meta = dict(
        device=dict(profile='split', cc='8.6', nvrtc='12.9'),
        config=dict(flags=['STRATO'], stage1=[], async_=False, L=16, block=256),
    )
    assert reference_checks.toolkey(meta)[0] == '7de21e0b57f543b1'  # the folder of the FX-C3, FX-A and FX-AP baselines


def test_gf_template_import_error_is_coded(home, monkeypatch, tmp_path):
    """A bake template that fails at import (an import of a renamed module) is E_CHECK_TEMPLATE with the reason."""
    sky = tmp_path / 'sky'
    (sky / 'rig/bake').mkdir(parents=True)
    (sky / 'rig/bake/bake_run.py').write_text('from sosfuse2 import no_such_module_for_this_test\n')
    monkeypatch.setenv('SOSFUSE2_SKY_SOS_ROOT', str(sky))
    ref = home / 'reference.npz'
    np.savez(ref, radiance=np.ones((2, 3)))
    args = NS(out=home / 'gf_test', reference=ref, decision=None, reason='test')
    with pytest.raises(reference_checks.CheckError, match='ImportError') as caught:
        reference_checks.gf(args, reference_checks.load_fixtures(), dict(checks={}))
    assert caught.value.code == 'E_CHECK_TEMPLATE'


def bless_arguments(home):
    return NS(out=home / 'b', staged=home / 'staged', measure_anchors=False, decision=None, atol=0.0,
                   canonical=False, reason='staged input test')


@pytest.mark.parametrize('change, message', [('numpy', 'is a numpy run'), ('no solve', 'has no solve.json')])
def test_bless_refuses_staged_runs_that_compare_nothing(home, monkeypatch, change, message):
    """A stored NumPy result skips the CUDA and golden comparisons, and two runs without solve.json compare no solve."""
    F = reference_checks.load_fixtures()
    base = runs(home / 'staged_runs')

    def load(*a, **k):
        r = reference_checks.load_run(base, 'FX-A')
        r['meta']['code_identity'] = reference_checks.code_identity()
        if change == 'numpy':
            r['meta']['backend'] = 'numpy'
        else:
            del r['solve']
        return {'FX-A': r}

    monkeypatch.setattr(reference_bless, 'run_all', load)
    before = reference_checks.manifest()
    with pytest.raises(reference_checks.CheckError, match=message) as stop:
        reference_checks.bless(F, ['FX-A'], bless_arguments(home), dict(fixtures={}, checks={}))
    assert stop.value.code == 'E_CHECK_CONFIG' and reference_checks.manifest() == before


def test_reused_all_lists_the_checks_it_does_not_run(home):
    out = home / 'out_all_reuse'
    rc = reference_checks.main(['--all', '--reuse', str(runs(home / 'same_all')), '--out', str(out)])
    g = json.loads((out / 'reference_checks.json').read_text())
    assert rc == 0 and g['not_run'] == {'H': '--reuse', 'PS': '--reuse'} and 'H' not in g['checks']


def test_reused_run_with_a_failed_solve_fails_the_check(home):
    fixture = home / 'base/FX-A'
    solve = json.loads((fixture / 'solve.json').read_text())
    reference_checks.jdump(fixture / 'solve.json', dict(solve, rc=1, reason='E_TEST_SOLVE'))

    rc, report = run_checks(home, fixture.parent, '--fixtures', 'FX-A')
    assert rc != 0
    assert report['checks']['solve']['FX-A'] == dict(pass_=False, code='E_CHECK_SOLVE', reason='E_TEST_SOLVE')


def test_reused_numpy_run_cannot_pass_a_cuda_only_fixture(home):
    fixture = home / 'base/FX-A'
    meta = json.loads((fixture / 'fixed.json').read_text())
    reference_checks.jdump(fixture / 'fixed.json', dict(meta, backend='numpy'))
    (fixture / 'solve.json').unlink()

    rc, report = run_checks(home, fixture.parent, '--fixtures', 'FX-A')
    assert (rc, report['code']) == (2, 'E_CHECK_CONFIG')
    assert 'FX-A' in report['error'] and 'numpy' in report['error']


@pytest.mark.parametrize('failure', ['failed-solve', 'missing-solve', 'table', 'source'])
def test_stage_requires_solve_samples_from_both_runs(tmp_path, monkeypatch, failure):
    def write_fixture(F, fx, d, *args):
        rad, src, table = data(3)
        write_run(d.parent, fx, rad, src, table)
        if failure == 'failed-solve':
            reference_checks.jdump(d / 'solve.json', {'rc': 1, 'reason': 'E_TEST_SOLVE'})
        elif failure == 'missing-solve':
            (d / 'solve.json').unlink()
        else:
            arrays = {'table': table, 'source': src[-1]}
            arrays[failure] = arrays[failure][:0]
            np.savez(d / 'solve.npz', **arrays)

    monkeypatch.setattr(reference_runs, 'run_fixture', write_fixture)
    rc = reference_checks.main(['--stage', '--fixtures', 'FX-A', '--out', str(tmp_path), '--no-historical', '--no-persistent'])
    report = json.loads((tmp_path / 'reference_checks.json').read_text())
    assert (rc, report['code']) == (2, 'E_CHECK_SOLVE')
    detail = {'failed-solve': 'E_TEST_SOLVE', 'missing-solve': 'solve.json'}.get(failure, failure)
    assert 'run1/FX-A' in report['error'] and detail in report['error']


@pytest.mark.parametrize('mode,delta,expected', [('1', 5e-6, 0), ('0', 5e-6, 0), ('1', 0.0, 0), ('1', 2e-5, 1)])
def test_stage_uses_numerical_tolerance_in_both_modes(tmp_path, monkeypatch, mode, delta, expected):
    def write_fixture(F, fx, d, *args):
        rad, src, table = data(3)
        if d.parent.name == 'run3':
            rad *= 1 + delta
        write_run(d.parent, fx, rad, src, table)

    monkeypatch.setenv('SOSFUSE2_DETERMINISTIC', mode)
    monkeypatch.setattr(reference_runs, 'run_fixture', write_fixture)
    rc = reference_checks.main([
        '--stage', '--fixtures', 'FX-A', '--out', str(tmp_path), '--runs', '3', '--no-historical', '--no-persistent',
    ])
    report = json.loads((tmp_path / 'reference_checks.json').read_text())
    first, last = report['determinism']['FX-A']
    assert first['outputs_equal'] and last['outputs_equal'] == (delta == 0)
    assert last['pass_'] == (expected == 0)
    assert (rc, report['code']) == (expected, 'E_CHECK_DETERMINISM' if expected else None)


def test_bless_checks_second_run_against_fixed_reference(home, monkeypatch):
    def write_fixture(F, fx, d, *args):
        rad, src, table = data(3)
        delta = {'run1': 0.000996, 'run2': 0.001004}[d.parent.name]
        write_run(d.parent, fx, rad * (1 + delta), src, table)

    monkeypatch.setattr(reference_runs, 'run_fixture', write_fixture)
    before = reference_checks.manifest()
    out = home / 'bless'
    rc = reference_checks.main(['--bless', '--fixtures', 'FX-A', '--out', str(out)])
    report = json.loads((out / 'reference_checks.json').read_text())
    assert report['determinism']['FX-A']['pass_']
    assert (rc, report['code']) == (1, 'E_CHECK_CROSS_TOL')
    assert report['checks']['CUDA']['FX-A']['pass_']
    assert not report['run2']['checks']['CUDA']['FX-A']['pass_']
    assert reference_checks.manifest() == before and not (reference_store.REFERENCE_DATA / 'baselines/BASELINE_LOG.md').exists()


def test_failed_solve_child_always_has_a_reason():
    tail = ['Traceback (most recent call last):', 'ImportError: libexample.so.1: cannot open shared object file', '']
    assert reference_checks.child_reason(1, None, tail) == 'E_CHECK_CHILD: rc 1: ImportError: libexample.so.1: cannot open shared object file'
    assert reference_checks.child_reason(-9, None, []) == 'E_CHECK_CHILD: rc -9, empty log'
    assert reference_checks.child_reason(1, 'E_VRAM_FREE', tail) == 'E_VRAM_FREE'
    assert reference_checks.child_reason(0, None, tail) is None


@pytest.mark.parametrize('mode', ['--bless', '--bless-numpy', '--record-baselines'])
def test_baseline_updates_refuse_installed_package(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(reference_checks, 'source_checkout', lambda: False)
    monkeypatch.setattr(reference_checks, 'baselines_writable', lambda: True)
    args = [mode, '--out', str(tmp_path / 'out')]
    if mode == '--record-baselines':
        args.insert(0, '--all')
    assert reference_checks.main(args) == 2
    assert json.loads((tmp_path / 'out/reference_checks.json').read_text())['code'] == 'E_CHECK_CONFIG'


@pytest.mark.parametrize('selection', ['FX-A', 'FX-N', 'all'])
def test_complete_anchor_measurement(home, monkeypatch, selection):
    F = reference_checks.load_fixtures()
    args = bless_arguments(home)
    args.staged, args.measure_anchors, args.decision = None, True, 'approved'
    monkeypatch.setattr(reference_bless, 'run_all', lambda f, names, *a, **kw: {n: reference_checks.load_run(home / 'base', n) for n in names})
    report = dict(fixtures={}, checks={})
    path = reference_store.REFERENCE_DATA / 'anchors.json'
    original = json.loads(path.read_text())
    if selection == 'all':
        assert reference_checks.bless(F, list(F['fixtures']), args, report)
        assert set(json.loads(path.read_text())['anchors']) == set(original['anchors'])
    else:
        with pytest.raises(reference_checks.CheckError) as error:
            reference_checks.bless(F, [selection], args, report)
        assert error.value.code == 'E_CHECK_CONFIG'
        assert json.loads(path.read_text()) == original


@pytest.mark.parametrize('state', ['selected', 'missing', 'corrupt', 'mlx'])
def test_selected_numpy_files(home, monkeypatch, state):
    F = reference_checks.load_fixtures()
    monkeypatch.setenv('SOSFUSE2_MLX', '1')
    seen = []

    def child(cmd, log, env):
        seen.append((cmd[cmd.index('--fixture') + 1], env.get('SOSFUSE2_MLX')))
        fx = seen[-1][0]
        r = reference_checks.load_run(home / 'base', fx)
        reference_checks.jdump(log.parent / 'fixed.json', dict(r['meta'], backend='numpy'))
        rad, src, _ = data({'FX-N': 2, 'FX-C3': 1, 'FX-AP': 4}[fx])
        np.savez(log.parent / 'fixed.npz', radiance=rad, source=src)
        return 0, [], None

    monkeypatch.setattr(reference_runs, 'child', child)
    e6 = home / 'e6.json'
    reference_checks.jdump(e6, {'backend': 'numpy', 'pass': True, 'full_35': {'pass_': True}, 'spectral_15': {'pass_': True}})
    M = reference_checks.manifest()
    for entry in M['golden'].values():
        entry['outputs'] = {k: reference_checks.sha(v) for k, v in reference_checks.baseline_npz(entry['file'], entry['sha256']).items()}
    reference_checks.jdump(reference_store.REFERENCE_DATA / 'baselines/manifest.json', M)
    path = reference_store.REFERENCE_DATA / 'baselines/numpy/FX-N.npz'
    args = NS(out=home, e6=e6, decision=None)
    report = dict(selected=['FX-N'])
    if state in ('missing', 'corrupt'):
        if state == 'missing':
            path.unlink()
        else:
            path.write_bytes(b'bad')
        with pytest.raises(reference_checks.CheckError) as error:
            reference_checks.bless_numpy(F, args, report)
        assert error.value.code == ('E_CHECK_BASELINE_MISSING' if state == 'missing' else 'E_CHECK_MANIFEST_SHA')
    else:
        assert reference_checks.bless_numpy(F, args, report)
        if state == 'mlx':
            assert all(value == '0' for _, value in seen)
        assert [fx for fx, _ in seen] == ['FX-N']
        assert list(report['golden']) == ['FX-N']


@pytest.mark.parametrize('fx', ['FX-N', 'FX-C3'])
def test_cuda_comparison_backend(home, fx):
    path = home / 'base' / fx / 'fixed.json'
    reference_checks.jdump(path, dict(json.loads(path.read_text()), backend='numpy'))
    rc, report = run_checks(home, home / 'base', '--fixtures', fx)
    assert (rc, report['code']) == (2, 'E_CHECK_CONFIG')


@pytest.mark.parametrize('kind', ['source', 'radiance'])
def test_unflattened_shapes(kind):
    a = np.ones((2, 3, 4))
    with pytest.raises(reference_checks.CheckError) as error:
        if kind == 'source':
            reference_checks.l2_by_wavelength(a, a.transpose(1, 0, 2))
        else:
            reference_checks.elevation_stats(a[:, :1], a, [1, 2])
    assert error.value.code == 'E_CHECK_CONFIG'


@pytest.mark.parametrize('fixed,solve', [(4, 3), (3, 4)])
def test_all_stage_times(home, monkeypatch, fixed, solve):
    def group(F, names, folder, *args):
        r = reference_checks.load_run(home / 'base', 'FX-N')
        if folder.name == 'run2':
            r['meta']['launch']['max_seconds'] = fixed
        if folder.name == 'run3':
            r['solve']['launch_max_seconds'] = solve
        return {'FX-N': r}

    monkeypatch.setattr(reference_bless, 'run_all', group)
    assert reference_checks.main(['--stage', '--runs', '3', '--out', str(home), '--fixtures', 'FX-N',
                      '--no-historical', '--no-persistent']) == 0
    assert json.loads((home / 'reference_checks.json').read_text())['max_launch_seconds'] == max(fixed, solve)


@pytest.mark.parametrize('mode', ['historical', 'gf'])
@pytest.mark.parametrize('tail,code,want', [(['detail'], None, 'detail'), ([], None, 'empty log'), ([], 'E_TEST', 'E_TEST')])
def test_child_log_reason(home, monkeypatch, mode, tail, code, want):
    for module in (reference_runs, reference_gf):
        monkeypatch.setattr(module, 'child', lambda *a, **kw: (1, tail, code))
    template = home / 'bake.py'
    template.write_text('def common(p): return []')
    monkeypatch.setattr(reference_gf, 'bake_template_path', lambda: template)
    ref = home / 'ref.npz'
    np.savez(ref, radiance=np.ones((1,) * 4), **{k: [1] for k in reference_checks.TABLE_AXES})
    with pytest.raises(reference_checks.CheckError, match=want) as error:
        if mode == 'gf':
            reference_checks.gf(NS(out=home, reference=ref, decision='initial'), reference_checks.load_fixtures(), {})
        else:
            reference_checks.historical(home)
    assert error.value.code == 'E_CHECK_WORKER'


@pytest.mark.parametrize('initial', [None, '1'])
def test_fallback_environment(home, monkeypatch, initial):
    key = 'SOSFUSE2_KSPLIT_FALLBACK'
    monkeypatch.setenv(key, '1')
    if initial is None:
        monkeypatch.delenv(key)
    for extra, expected in [([], 0), (['--inject', 'raise'], 2)]:
        assert run_checks(home, home / 'base', *extra)[0] == expected
        assert os.environ.get(key) == initial


@pytest.mark.parametrize('missing', ['FX-C3', 'FX-S2', 'both'])
@pytest.mark.parametrize('failed', [True, False])
def test_paired_solve_required(home, missing, failed):
    for fx in ('FX-C3', 'FX-S2'):
        path = home / 'base' / fx / 'solve.json'
        if missing in (fx, 'both'):
            path.unlink()
        elif failed:
            reference_checks.jdump(path, dict(rc=1, reason='failed'))
    rc, report = run_checks(home, home / 'base', '--fixtures', 'FX-C3,FX-S2')
    assert rc == 1
    assert report['checks']['A']['FX-S2']['code'] == 'E_CHECK_SOLVE'


def test_verified_snapshot(home, monkeypatch):
    entry = reference_checks.manifest()['golden']['FX-N']
    path = reference_store.REFERENCE_DATA / 'baselines' / entry['file']
    read = type(path).read_bytes

    def replace(p):
        data = read(p)
        if p == path:
            np.savez(p, radiance=[0])
        return data

    monkeypatch.setattr(type(path), 'read_bytes', replace)
    values = reference_checks.baseline_npz(entry['file'], entry['sha256'])
    np.testing.assert_allclose(values['radiance'], data(2)[0], rtol=1e-3)
