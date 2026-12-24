"""Run the check fixtures in child processes and load what they wrote. Verdicts across runs are reference_compare's."""

import hashlib, json, os, re, subprocess, sys
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from ..foundation import paths, content_identity, dependencies
from . import reference_store
from .reference_store import (
    CONTROLS,
    CheckError,
    file_sha,
    fixture_env,
    fixture_execution,
    write_run_file,
    fixture_reduced,
    fixture_settings,
    fixture_state,
    jdump,
    load_fixtures,
    report_json,
    sha,
    state_id,
)

PS_TESTS = ('test_1_parity', 'test_2_no_state_mixing', 'test_5_interleaving')


def digest(x, h=None):
    """Input fingerprint of host-prepared geometry/constants (dicts in key order, arrays by bytes)."""
    top = h is None
    h = h or hashlib.sha256()
    if isinstance(x, dict):
        for k in sorted(x, key=str):
            h.update(str(k).encode())
            digest(x[k], h)
    elif isinstance(x, (list, tuple)):
        for v in x:
            digest(v, h)
    elif isinstance(x, np.ndarray) or type(x).__module__.startswith('numpy'):
        h.update(sha(np.asarray(x)).encode())
    elif isinstance(x, (int, float, str, bool, type(None))):
        h.update(repr(x).encode())
    else:
        h.update(type(x).__name__.encode())
    return h.hexdigest() if top else None


def numeric(v):
    if isinstance(v, dict):
        return {k: numeric(x) for k, x in v.items() if 'seconds' not in k}
    if isinstance(v, list):
        return [numeric(x) for x in v]
    return v


def code_identity():
    """Calculation identity of fixture inputs; staged runs must match before blessing."""
    from sosfuse2.atmosphere import density
    from sosfuse2.foundation.content_identity import package_hashes

    # Production source identities exclude comments and docstrings. Fixture/config JSON excludes notes;
    # numerical assets retain byte hashes. The check implementation itself is excluded.
    try:
        hashes = package_hashes()
    except RuntimeError as e:
        raise CheckError('E_PACKAGE_FILE_MISSING', str(e)) from e
    for name in dependencies.files('check_exclude'):
        hashes.pop('sosfuse2/' + name, None)
    extra = [reference_store.REFERENCE_DATA / name.removeprefix('checks/reference_data/') for name in dependencies.files('check_fixture')]
    extra.extend(paths.CONFIGS / name.removeprefix('backends/configs/') for name in dependencies.files('check_config'))
    missing = [paths.rel(p) for p in extra if not p.is_file()]
    if missing:
        raise CheckError('E_PACKAGE_FILE_MISSING', f'baseline identity inputs absent from the package: {missing}')
    hashes.update({paths.rel(p): content_identity.file_sha(p, kind='json') for p in extra})
    hashes[density.ASSET_KEY] = file_sha(density.asset_path())  # ozone q (ozone_profile usstd76), logical key
    return hashlib.sha256(json.dumps(sorted(hashes.items())).encode()).hexdigest()


# ---------------------------------------------------------------- worker (subprocess; only it imports sosfuse2.*)


def worker(kind, fx, out, backend, environ, execution):
    from sosfuse2.jobs import run_state as v3
    from sosfuse2.backends.compile_cache import configure
    from sosfuse2.solve.solver_settings import SolverSettings

    env = dict(environ)
    env.pop('STRATO_ATTACH_CACHE', None)  # cold attach inside every fixture run
    solver_settings = SolverSettings.resolve(execution, env)
    F = load_fixtures()
    out.mkdir(parents=True, exist_ok=True)
    block = solver_settings.block_size
    if backend == 'cupy':
        configure(out / 'nvrtc_cache', 'cupy', block, device=solver_settings.device, transport=solver_settings.transport)
        os.environ['CUDA_CACHE_PATH'] = str(out / 'cuda_driver_cache')
    if kind == 'historical':
        from sosfuse2.checks.validate import reduced

        report, _ = reduced(out, backend, block, solver_settings)
        jdump(out / 'historical.json', report_json(report))
        return 0
    from sosfuse2.solve.source_iteration import Solver
    from sosfuse2.solve.endpoint_cells import TransientGeometry
    from sosfuse2.atmosphere.stratosphere import source_size

    settings = fixture_settings(F, fx)
    (out / 'settings.json').write_text(json.dumps(settings))
    cfg = v3.settings_for(
        NS(reduced=fixture_reduced(settings), settings_json=out / 'settings.json'),
        settings=solver_settings,
    )
    state = v3.effective_state(fixture_state(F, fx), NS())
    cfg = v3.resolve_settings(cfg, state)  # A′ fixtures: FX-AP
    el, az = (np.asarray(F['directions'][n], float) for n in ('elevation_deg', 'azimuth_deg'))
    # The kernel specializes to 1 or 15 wavelengths: n-wavelength fixtures (band BM45, 45) run FW=15 chunks like
    # run_state (last chunk padded, padding dropped); a single chunk keeps the paths and meta of the 15-wavelength check.
    wl = np.asarray(cfg['wavelengths_nm'])
    chunks = [wl] if len(wl) in (1, 15) else [wl[i : i + 15] for i in range(0, len(wl), 15)]
    sources, radiance, host_inputs, launch_max, launches = (
        [[] for _ in range(F['applies'])],
        [[] for _ in range(F['applies'])],
        [],
        0.0,
        [],
    )
    for index, chunk in enumerate(chunks):
        count = len(chunk)
        padded = (
            chunk
            if count == 15 or (count == 1 and len(chunks) == 1)
            else np.r_[chunk, np.repeat(chunk[-1], 15 - count)]
        )
        s, scope = v3.create_configured(
            out / ('prepare' if len(chunks) == 1 else f'prepare_{index}'),
            cfg,
            padded,
            backend,
            state,
            block,
            geometry_cache=out / 'geometry_cache',
            settings=solver_settings,
        )  # host sidecars cold and private per run
        geometry = TransientGeometry(s, scope)
        solver = Solver(s, geometry)
        k = s.kernel
        field = k.xp.zeros((s.geo.ns, source_size(s), s.W), 'f4')
        for i in range(F['applies']):
            field = solver.apply(field)
            host = k.host(field)
            sources[i].append(host[..., :count])
            full = np.zeros((*host.shape[:2], 2 * s.W), 'f4')
            full[..., ::2] = host
            r = np.stack(
                [
                    (s.query(h, el, az, full, True) + s.query(h, el, az, full, False))[..., ::2]
                    for h in F['observer_solar_deg']
                ]
            )
            radiance[i].append(r[..., :count, :])  # (solar, direction, wavelength, 1)
        nq = sorted({g['nq'] for g in geometry.groups.values()})
        host_inputs.append(
            dict(
                groups={str(c): geometry.groups[c] for c in sorted(geometry.groups)},
                constants={str(n): k.setup(s, n) for n in nq},
                h=s.geo.h,
                chi=s.geo.chi,
            )
        )
        launch_max = max(
            launch_max,
            getattr(k.budget, 'launch_log', {}).get('max_seconds', 0.0),
            k.metrics.get('strato_micro_max_seconds', 0.0),
        )
        launches.append(getattr(k.budget, 'launch_log', {}).get('launches'))
    sources = [np.concatenate(c, axis=-1) for c in sources]
    radiance = [np.concatenate(c, axis=-2) for c in radiance]
    device = dict(profile=k.budget.device_profile()[0])
    if backend == 'cupy':
        import cupy

        p = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.runtime.getDevice())
        name = p['name'].decode() if isinstance(p['name'], bytes) else str(p['name'])
        device.update(
            cc=f"{p['major']}.{p['minor']}",
            nvrtc='.'.join(map(str, cupy.cuda.nvrtc.getVersion())),
            gpu=name,
            driver=cupy.cuda.runtime.driverGetVersion(),
            runtime=cupy.cuda.runtime.runtimeGetVersion(),
            cupy=cupy.__version__,
        )
    meta = dict(
        kind=kind,
        fixture=fx,
        backend=backend,
        device=device,
        numpy=np.__version__,
        code_identity=code_identity(),
        config=dict(
            deterministic=k.deterministic,
            flags=sorted(k.flags),
            stage1=list(k.stage1_flags()) if backend == 'cupy' else [],
            async_=env['SOSFUSE2_STRATO_ASYNC'] == '1',
            L=k.L,
            block=k.block_size,
            profile_n=k.profile_n,
            domain=k.domain.identity(),
            options=[list(o) for _, o in getattr(k, 'raw_options', {}).values()],
        ),
        spectral=cfg.get('spectral'),  # the resolved block (FX-AP: A′), check_config
        host_inputs_sha256=digest(host_inputs[0] if len(chunks) == 1 else host_inputs),
        launch=dict(max_seconds=launch_max, launches=launches[0] if len(chunks) == 1 else launches),
        env={n: v for n, v in env.items() if n.startswith('SOSFUSE2_')},
        execution=execution,
    )
    np.savez(out / 'fixed.npz', radiance=np.stack(radiance), source=np.stack(sources))
    jdump(out / 'fixed.json', meta)
    return 0


def child(cmd, log, env, cwd=paths.SRC, timeout=3600):
    """Share the parent process group so stopping a reference run also stops its child. Send TERM then KILL on timeout or error."""
    with Path(log).open('w') as f:
        p = subprocess.Popen(cmd, cwd=str(cwd), env=paths.child_env(env), stdout=f, stderr=subprocess.STDOUT)
        try:
            rc = p.wait(timeout=timeout)
        except BaseException:
            p.terminate()
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            raise
    tail = Path(log).read_text(errors='replace').splitlines()[-40:]
    return rc, tail, (re.findall(r'\bE_[A-Z][A-Z0-9_]+', '\n'.join(tail)) or [None])[-1]


def child_reason(rc, reason, tail):
    """The reason of a solve child for solve.json. A failed child without a summary reason and without an E_ code in
    its log (a missing library, a signal) keeps the last line of the log, so the report never shows a failure with no
    reason."""
    if not rc or reason:
        return reason
    last = next((line.strip() for line in reversed(tail) if line.strip()), '')
    return f'E_CHECK_CHILD: rc {rc}: {last[:300]}' if last else f'E_CHECK_CHILD: rc {rc}, empty log'


def log_launch(paths):
    m = 0.0
    for p in paths:
        for line in Path(p).read_text(errors='replace').splitlines():
            if line.startswith(('STRATO_ROUNDS ', 'LAUNCH_REPORT ')):
                m = max(m, json.loads(line.split(' ', 1)[1]).get('max_seconds', 0.0))
    return m


def run_fixture(F, fx, d, backend, solve, base, execution):
    """Run fixed applies, then a CuPy solve on the reduced or extended fixture grid."""
    d.mkdir(parents=True, exist_ok=True)
    env = fixture_env(F, fx, base)
    values = fixture_execution(F, fx, execution)
    if backend == 'numpy':
        values['mlx'] = False
    write_run_file(d / 'execution.json', values)
    rc, tail, code = child(
        [
            sys.executable,
            '-B',
            '-m',
            'sosfuse2.checks.reference_checks',
            '--worker',
            'fixed',
            '--fixture',
            fx,
            '--backend',
            backend,
            '--out',
            str(d),
            '--settings-json',
            str(d / 'execution.json'),
        ],
        d / 'fixed.log',
        env,
    )
    if rc:
        raise CheckError('E_CHECK_WORKER', f'{fx} fixed rc={rc} last={code} tail={tail[-3:]}')
    if not solve:
        return
    sid = state_id(fx)
    w = d / 'solve'
    (d / 'states.json').write_text(json.dumps(dict(states=[fixture_state(F, fx, solve=True)])))
    settings = fixture_settings(F, fx)
    write_run_file(d / 'settings.json', values, settings)
    cmd = [
        *paths.module_command('jobs.pipeline'),
        '--states',
        str(d / 'states.json'),
        '--ids',
        sid,
        '--work-root',
        str(w),
        '--workers',
        '1',
        '--threads',
        '1',
        '--backend',
        'cupy',
        *(['--reduced'] if fixture_reduced(settings) else []),
        '--settings-json',
        str(d / 'settings.json'),
        '--gpu-lock',
        str(w / 'gpu.lock'),
        '--geometry-cache',
        str(w / 'geometry'),
    ]
    rc, tail, code = child(cmd, d / 'solve.log', env)
    row = {}
    try:
        row = json.loads((w / 'pipeline_summary.json').read_text())['states'][0]
    except (OSError, ValueError, KeyError, IndexError):
        pass
    meta = dict(rc=rc, reason=child_reason(rc, row.get('reason') or code, tail))
    if rc == 0:
        m = json.loads((w / 'out' / sid / 'meta.json').read_text())
        solve_ = m['source_solve']
        with np.load(w / 'out' / sid / 'table.npz') as t, np.load(w / 'tmp' / sid / 'source.npz') as s:
            np.savez(d / 'solve.npz', table=t['radiance'], source=s['source'])
        meta.update(
            evaluations=solve_evaluations(solve_),
            converged=solve_converged(solve_),
            source_solve_sha256=hashlib.sha256(json.dumps(numeric(solve_), sort_keys=True).encode()).hexdigest(),
            flags=sorted(m['kernel']['effective_flags']),
            block=m['kernel']['block_size'],
            spectral=(m.get('settings') or {}).get('spectral'),
            launch_max_seconds=max(
                (m['kernel'].get('launch') or {}).get('max_seconds', 0.0), log_launch([Path(row['log'])])
            ),
        )
    jdump(d / 'solve.json', meta)


def solve_evaluations(ss):
    """meta source_solve is one dict (1 or 15 wavelengths) or one per FW=15 chunk (n-wavelength, run_state): int or list."""
    return ss['evaluations'] if isinstance(ss, dict) else [c['evaluations'] for c in ss]


def solve_converged(ss):
    return all(all(c['converged']) for c in ([ss] if isinstance(ss, dict) else ss))


def load_run(d, fx):
    d = Path(d) / fx
    r = dict(meta=json.loads((d / 'fixed.json').read_text()))
    with np.load(d / 'fixed.npz') as z:
        r['radiance'], r['source'] = z['radiance'], z['source']
    if (d / 'solve.json').is_file():
        r['solve'] = json.loads((d / 'solve.json').read_text())
        if r['solve']['rc'] == 0:
            with np.load(d / 'solve.npz') as z:
                r['table'], r['solve_source'] = z['table'], z['source']
    return r


def run_all(F, names, out, backend, solve, base, execution, reuse=None):
    if reuse is None:
        for fx in names:
            run_fixture(F, fx, out / fx, backend, solve, base, execution)
    return {fx: load_run(reuse or out, fx) for fx in names}


def historical(out, environ, execution):
    """G-H: cupy reduced selftest vs the record checks/fixtures/selftest_ref_simpson.npz (1e-5);
    the old CPU-engine fixture is only the informational historical_delta (validate.reduced)."""
    if not (paths.FIXTURES / 'selftest_ref_simpson.npz').is_file():
        raise CheckError('E_CHECK_CONFIG', 'checks/fixtures/selftest_ref_simpson.npz (G-H record) missing')
    # the old CPU-engine fixture (outside git) is optional: without it the informational historical_delta is omitted
    F = load_fixtures()
    out.mkdir(parents=True, exist_ok=True)
    write_run_file(out / 'historical.execution.json', fixture_execution(F, 'FX-N', execution))
    rc, tail, code = child(
        [
            sys.executable,
            '-B',
            '-m',
            'sosfuse2.checks.reference_checks',
            '--worker',
            'historical',
            '--fixture',
            'FX-N',
            '--backend',
            'cupy',
            '--out',
            str(out / 'historical'),
            '--settings-json',
            str(out / 'historical.execution.json'),
        ],
        out / 'historical.log',
        fixture_env(F, 'FX-N', environ),
    )
    if rc:
        raise CheckError('E_CHECK_WORKER', f'historical rc={rc} last={child_reason(rc, code, tail)}')
    r = json.loads((out / 'historical/historical.json').read_text())
    return dict(
        pass_=bool(r['pass_']),
        max_relative=r['max_relative'],
        identity_match=r['identity_match'],
        record=r.get('record'),
        historical_delta=r.get('historical_delta'),
        code=None if r['pass_'] else 'E_CHECK_HISTORICAL',
    )


def persistent(out, environ, execution):
    out.mkdir(parents=True, exist_ok=True)
    values = out / 'persistent.execution.json'
    write_run_file(values, {name: value for name, value in execution.items() if name not in CONTROLS})
    env = dict(environ)
    env.pop('SOSFUSE2_STRATO_ASYNC', None)
    env.update(PERSISTENT_TEST_EXECUTION=str(values), PERSISTENT_TEST_BACKEND='cupy', PERSISTENT_TEST_DEADLINE='900', PYTHONDONTWRITEBYTECODE='1')
    runner = '''
import sys
import unittest

suite = unittest.defaultTestLoader.loadTestsFromNames(sys.argv[1:])
result = unittest.TextTestRunner(verbosity=2).run(suite)
for test, reason in result.skipped:
    print(f'SKIP {test}: {reason}')
sys.exit(not (result.wasSuccessful() and result.testsRun == len(sys.argv) - 1 and not result.skipped))
'''
    cmd = [sys.executable, '-B', '-c', runner] + [
        f'sosfuse2.tests.test_pipeline_persistent.PersistentTests.{t}' for t in PS_TESTS
    ]
    rc, tail, _ = child(cmd, out / 'persistent.log', env, cwd=paths.SRC, timeout=1800)
    return dict(pass_=rc == 0, rc=rc, tail=tail[-6:], code=None if rc == 0 else 'E_CHECK_PERSISTENT')
