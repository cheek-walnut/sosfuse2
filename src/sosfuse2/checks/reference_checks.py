"""sosfuse2 numerical checks v2. python -m sosfuse2.checks.reference_checks ...

G-R CUDA bytes (informational), G-P CUDA vs NumPy golden (rtol 1e-3 + atol), G-T ratchet against fixed anchors, G-A S2
vs same-run exact, G-H reduced selftest vs record (old fixture delta informational), G-PS persistent test, G-F full-grid cold/warm (--gf, against the fixed reference table).
Exit 0 pass, 1 numerical failure, 2 configuration/environment/exception; out/reference_checks.json is always written.
Run the CUDA checks with <python> -B -m sosfuse2.checks.reference_checks --all --out DIR.
"""

import argparse, hashlib, json, os, sys, traceback
from pathlib import Path
import numpy as np
from ..backends.flags_env import add_execution_file, read_execution
from ..foundation import paths, content_identity, dependencies
from . import reference_store

# Names that tests, tools and upstream bake scripts reach through this module stay importable here. The fixed data
# directory and the record destination live in reference_store only: patch them there.
from .reference_bless import bless, bless_numpy, stage
from .reference_compare import (
    LEGACY_PROFILE_N as LEGACY_PROFILE_N,
    RATCHET_FACTOR,
    RATCHET_FLOOR,
    RTOL,
    TABLE_AXES as TABLE_AXES,
    check_config as check_config,
    differing_axes as differing_axes,
    elevation_stats as elevation_stats,
    evaluate,
    expected_config as expected_config,
    first_code,
    l2_by_wavelength as l2_by_wavelength,
    more_iterations as more_iterations,
    ozone_mismatch as ozone_mismatch,
    pairs as pairs,
    pinned_hashes as pinned_hashes,
    ratchet_check as ratchet_check,
    ratchet_stats as ratchet_stats,
    regress as regress,
    repeat_arrays as repeat_arrays,
    repeat_run as repeat_run,
    table_axes as table_axes,
    tolerance as tolerance,
    toolkey as toolkey,
)
from .reference_gf import first_state as first_state, gf, plan_check as plan_check
from .reference_runs import (
    child as child,
    child_reason as child_reason,
    code_identity as code_identity,
    historical,
    load_run as load_run,
    persistent,
    run_all,
    run_fixture as run_fixture,
    solve_converged as solve_converged,
    solve_evaluations as solve_evaluations,
    worker,
)
from .reference_store import (
    CONTROLS as CONTROLS,
    STAGE1 as STAGE1,
    CheckError,
    baseline_npz as baseline_npz,
    baselines_writable,
    commit,
    file_sha as file_sha,
    fixture_env as fixture_env,
    fixture_execution as fixture_execution,
    fixture_reduced as fixture_reduced,
    fixture_settings as fixture_settings,
    fixture_state as fixture_state,
    golden_set,
    goldens,
    jdump,
    load_anchors,
    load_fixtures,
    manifest,
    portable as portable,
    record as record,
    recording,
    report_json,
    sha as sha,
    utc,
)


def check_sha():
    """One hash of the modules that make up the check (the report's 'reference_checks.py' entry)."""
    parts = ''.join(content_identity.file_sha(paths.PKG / name) for name in dependencies.files('check_exclude'))
    return hashlib.sha256(parts.encode()).hexdigest()


def selected(F, args):
    if args.flagsets is not None:
        sets = set(args.flagsets.split(','))
        unknown = sets - {v['config'] for v in F['fixtures'].values()}
        if unknown:
            raise CheckError('E_CHECK_CONFIG', 'unknown flagsets: ' + ','.join(sorted(unknown)))
        names = [fx for fx, v in F['fixtures'].items() if v['config'] in sets]
    else:
        names = list(args.fixtures.split(',') if args.fixtures is not None else F['fixtures'])
        unknown = set(names) - set(F['fixtures'])
        if unknown:
            raise CheckError('E_CHECK_CONFIG', 'unknown fixtures: ' + ','.join(sorted(unknown)))
    if not names:
        raise CheckError('E_CHECK_CONFIG', 'no fixtures selected')
    return names


def inject(kind, runs, golden, F, anchors):
    """Negative controls. An injected run is never blessed."""
    if kind == 'bytes':
        runs['FX-C3']['radiance'].reshape(-1).view(np.uint8)[0] ^= 1  # lowest mantissa bit of one element
    elif kind == 'golden':
        g = golden['FX-C3']['radiance']
        h = list(F['observer_solar_deg']).index(-6)
        last = g[-1, h]
        a = anchors.get('FX-C3|golden', {}).get('S_max', {}).get('-6', 0.0)
        delta = (max(RATCHET_FACTOR * a, RATCHET_FLOOR) + RTOL) / 2  # above the ratchet, below G-P's 1e-3
        i = np.unravel_index(int(np.argmax(np.abs(last))), last.shape)
        last[i] = last[i] * (1 + delta)
    elif kind == 'raise':
        raise RuntimeError('injected exception (negative control)')


def dispatch(args, report, *, environ):
    F = load_fixtures()
    names = selected(F, args)
    M = manifest()
    report['selected'] = names
    if args.inject == 'raise':
        inject('raise', None, None, F, None)
    if args.bless_numpy:
        return bless_numpy(F, args, report, environ=environ)
    if args.bless:
        if args.inject or args.reuse:
            raise CheckError('E_CHECK_CONFIG', 'an injected or reused run cannot be blessed')
        return bless(F, names, args, report, environ=environ)
    if args.stage:
        if args.runs < 2:
            raise CheckError('E_CHECK_CONFIG', '--stage requires --runs >= 2')
        return stage(F, names, args, report, environ=environ)
    if args.gf:
        return gf(args, F, report, environ=environ)
    golden = golden_set(M, goldens(F, names))
    anchors = load_anchors()
    runs = run_all(F, names, args.out, 'cupy', True, environ, args.execution, reuse=args.reuse)
    if args.inject:
        inject(args.inject, runs, golden, F, anchors)
    ok = evaluate(F, runs, golden, M, anchors, args.atol, report)
    if args.all and not args.reuse:
        if not args.no_historical:
            report['checks']['H'] = historical(args.out, environ, args.execution)
            ok &= report['checks']['H']['pass_']
        if not args.no_persistent:
            report['checks']['PS'] = persistent(args.out, environ, args.execution)
            ok &= report['checks']['PS']['pass_']
    elif args.all:
        # H and PS run a solve of their own, so a reused output has nothing for them; the report says so.
        report['not_run'] = dict(H='--reuse', PS='--reuse')
    return ok


def source_checkout():
    root = paths.PKG.parent.parent
    return (root / 'pyproject.toml').is_file() and (root / '.git').exists()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    for m in ('all', 'precheck', 'stage', 'bless', 'bless_numpy', 'gf'):
        mode.add_argument('--' + m.replace('_', '-'), action='store_true')
    mode.add_argument('--worker', choices=('fixed', 'historical'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--fixture')
    p.add_argument('--backend', choices=('cupy', 'numpy'), default='cupy')
    p.add_argument('--fixtures', help='comma list (default all)')
    p.add_argument('--flagsets', help='precheck: plan flag sets, e.g. C3,C3_nostrato')
    p.add_argument(
        '--reuse', type=Path, help='compare stored fixture outputs instead of running them (negative controls); with --all, H and PS are not '
        'run and the report lists them under not_run'
    )
    p.add_argument('--staged', type=Path, help='--bless from a --stage output (run1, run2) made by identical code')
    p.add_argument(
        '--runs', type=int, default=2, help='--stage: fresh runs compared at rtol 1e-5'
    )
    p.add_argument('--inject', choices=('bytes', 'golden', 'raise'))
    p.add_argument('--atol', type=float, default=0.0)
    p.add_argument('--measure-anchors', action='store_true')
    p.add_argument('--decision')
    p.add_argument('--canonical', action='store_true')
    p.add_argument('--reason', default='')
    p.add_argument('--e6', type=Path)
    p.add_argument('--reference', type=Path)
    p.add_argument('--no-historical', action='store_true')
    p.add_argument('--no-persistent', action='store_true')
    p.add_argument(
        '--record-baselines',
        action='store_true',
        help='write manifest/anchors/log updates into the package (maintenance in a writable checkout); default: <out>/records',
    )
    add_execution_file(p)
    args = p.parse_args(argv)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    environ = dict(os.environ)
    with recording(None if (args.bless or args.bless_numpy or args.record_baselines) else args.out / 'records'):
        return run_main(args, argv, environ)


def read_values(args, environ):
    """The execution values of the checks. A split that does not fit is an error here unless the caller allows it."""
    return dict(dict(ksplit_fallback=False), **read_execution(args, environ).values)


def run_main(args, argv, environ):
    valid_atol = np.isfinite(args.atol) and args.atol >= 0
    if args.worker and valid_atol:
        return worker(args.worker, args.fixture, args.out, args.backend, environ=environ, execution=read_values(args, environ))
    report = dict(
        schema=2,
        utc=utc(),
        commit=commit(environ),
        argv=sys.argv[1:] if argv is None else list(argv),
        injected=args.inject,
        reused=str(args.reuse) if args.reuse else None,
        rtol=RTOL,
        atol=args.atol,
        fixtures={},
        checks={},
        code=None,
        # Keep the recorded names and hash the assembled CUDA source, and the check modules, as one unit each.
        code_sha256={'kernel.cu': content_identity.kernel_sha(), 'reference_checks.py': check_sha()} | {
            name: content_identity.file_sha(paths.PKG / path)
            for name, path in (
                ('fused.py', 'solve/source_solver.py'),
                ('ksplit.py', 'solve/ksplit.py'),
                ('reference.py', 'backends/numpy_reference.py'),
                ('source_iteration.py', 'solve/source_iteration.py'),
            )
        },
        env={k: v for k, v in environ.items() if k.startswith(('SOSFUSE2_', 'CUDA_VISIBLE'))},
    )
    try:
        if not valid_atol:
            raise CheckError('E_CHECK_CONFIG', '--atol must be finite and nonnegative')
        try:
            args.execution = report['execution'] = read_values(args, environ)
        except (OSError, ValueError) as e:
            code, _, detail = str(e).partition(': ')
            raise CheckError(*((code, detail) if code.startswith('E_') else ('E_RUN_FILE', str(e)))) from e
        report['deterministic'] = args.execution.get('deterministic', False)
        if reference_store.RECORDS is None and not source_checkout():
            raise CheckError('E_CHECK_CONFIG', 'baseline updates require a source checkout')
        if (
            reference_store.RECORDS is None and not baselines_writable()
        ):  # --bless/--bless-numpy/--record-baselines write the package's own files
            raise CheckError(
                'E_CHECK_CONFIG',
                f'package baselines not writable: {reference_store.REFERENCE_DATA / "baselines"} (use a writable checkout, or drop --bless/--bless-numpy/--record-baselines)',
            )
        ok = dispatch(args, report, environ=environ)
        report['code'] = report['code'] or first_code(report['checks'])
        rc = 0 if ok else 1
    except CheckError as e:
        report.update(code=e.code, error=str(e))
        rc = 2
    except Exception as e:  # noqa: BLE001 - reason preserved, exit 2
        report.update(
            code='E_CHECK_EXCEPTION', error=f'{type(e).__name__}: {e}', traceback=traceback.format_exc()[-4000:]
        )
        rc = 2
    report['exit'] = rc
    jdump(args.out / 'reference_checks.json', report_json(report))
    print(
        'CHECK '
        + json.dumps(
            dict(
                exit=rc,
                code=report['code'],
                error=report.get('error'),
                max_launch_seconds=report.get('max_launch_seconds'),
            )
        ),
        flush=True,
    )
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
