"""Everything about the fixed G-F reference table: the cold/warm full-grid check and the remote bake hooks."""

import copy, hashlib, importlib.util, json, shutil
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from ..backends.flags import parse_deterministic
from ..foundation import paths, content_identity
from .reference_compare import differing_axes, elevation_stats, repeat_arrays, table_axes, tolerance
from .reference_runs import child, child_reason, log_launch, numeric, solve_evaluations
from .reference_store import (
    CheckError,
    commit,
    fixture_env,
    jdump,
    load_fixtures,
    log_line,
    manifest,
    portable,
    record,
    sha,
)


def bake_template_path():
    sky = paths.sky_sos_root()
    template = sky / 'rig/bake/bake_run.py' if sky is not None else None
    if template is None or not template.is_file():
        raise CheckError('E_CHECK_CONFIG', 'G-F needs the upstream bake template: set SOSFUSE2_SKY_SOS_ROOT')
    return template


def gf(args, F, report, *, environ=None, deterministic=None):
    """Product state on the full grid with bake common() arguments and one cache root: cold, then warm."""
    M = manifest()
    fixed = M.get('gf') or {}
    reference = args.reference
    if reference is not None:
        reference = Path(reference).expanduser()
    if reference is None or not reference.is_file():
        raise CheckError(
            'E_CHECK_BASELINE_MISSING',
            f'G-F needs --reference to an existing fixed table; expected {portable(fixed.get("reference") or "unset")} '
            f'radiance {(fixed.get("radiance_sha256") or "unset")[:16]}; supplied {reference}',
        )
    spec = importlib.util.spec_from_file_location('bake_run', bake_template_path())
    br = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(br)
    except Exception as exc:  # noqa: BLE001 - e.g. a template that still imports a renamed module
        raise CheckError(
            'E_CHECK_TEMPLATE', f'G-F could not load the upstream bake template: {type(exc).__name__}: {exc}'
        ) from exc
    root = args.out / 'gf'
    P = NS(plan=root / 'plan', work=root / 'work')
    if P.work.exists():
        raise CheckError('E_CHECK_CONFIG', f'{P.work} exists: the cold run needs fresh caches')
    P.plan.mkdir(parents=True, exist_ok=True)
    st = copy.deepcopy(F['state'])
    sid = st['id']
    (P.plan / 'states.json').write_text(json.dumps(dict(states=[st])))
    (P.plan / 'settings.json').write_text('{}')
    env = fixture_env(F, 'FX-C3', environ)
    env.update(STRATO_ATTACH_CACHE=str(P.work / 'cache/attach'), SOSFUSE2_COMPILE_CACHE=str(root / 'cache_compile'))
    with np.load(reference) as z:
        ref_array = z['radiance']
        ref_axes = table_axes(z)
    ref = sha(ref_array)
    if fixed.get('radiance_sha256') and fixed['radiance_sha256'] != ref:
        raise CheckError('E_CHECK_MANIFEST_SHA', 'reference radiance is not the manifest gf table')
    if not fixed and not args.decision:
        raise CheckError('E_CHECK_CONFIG', 'initial G-F reference requires --decision')
    rows = {}
    for label in ('cold', 'warm'):
        cmd = [
            *paths.module_command('jobs.pipeline'),
            '--ids',
            sid,
            *br.common(P),
            '--persistent',
            '--workers',
            '1',
            '--gpu-active',
            '1',
        ]
        rc, tail, code = child(cmd, root / f'{label}.log', env, timeout=1800)
        if rc:
            raise CheckError('E_CHECK_WORKER', f'G-F {label} rc={rc} last={child_reason(rc, code, tail)}')
        keep = root / label
        keep.mkdir()
        for p in (
            P.work / 'out' / sid / 'table.npz',
            P.work / 'out' / sid / 'meta.json',
            P.work / 'tmp' / sid / 'source.npz',
        ):
            shutil.copy2(p, keep / p.name)
        summary = json.loads((P.work / 'pipeline_summary.json').read_text())
        logs = sorted(Path(summary['logs']).glob('*.log'))
        m = json.loads((keep / 'meta.json').read_text())
        ev = [
            json.loads(x)
            for p in logs
            for x in p.read_text(errors='replace').splitlines()
            if x.startswith('{"event": "PHASE"')
        ]
        with np.load(keep / 'table.npz') as t, np.load(keep / 'source.npz') as s:
            rows[label] = dict(
                radiance=sha(t['radiance']),
                source=sha(s['source']),
                evaluations=solve_evaluations(m['source_solve']),
                source_solve=hashlib.sha256(
                    json.dumps(numeric(m['source_solve']), sort_keys=True).encode()
                ).hexdigest(),
                launch_max_seconds=max((m['kernel'].get('launch') or {}).get('max_seconds', 0.0), log_launch(logs)),
                attach=[e.get('result') for e in ev if e.get('phase') == 'attach_cache'],
                geometry=[e.get('cache') for e in ev if e.get('phase') == 'geometry_done'],
                column_cache=sorted(
                    {f"{e.get('kind')}|{e.get('result')}" for e in ev if e.get('phase') == 'column_cache'}
                ),
                host_cache=sorted({f"{e.get('kind')}|{e.get('result')}" for e in ev if e.get('phase') == 'host_cache'}),
            )
    c, w = rows['cold'], rows['warm']
    mode = parse_deterministic((environ or {}).get('SOSFUSE2_DETERMINISTIC', '0')) if deterministic is None else deterministic
    comparisons = {}
    for filename, key in (('table.npz', 'radiance'), ('source.npz', 'source')):
        with np.load(root / 'cold' / filename) as a, np.load(root / 'warm' / filename) as b:
            comparisons[key] = repeat_arrays(a[key], b[key])
            if key == 'radiance':
                for label, table in (('cold', a), ('warm', b)):
                    axes = differing_axes(table_axes(table), ref_axes, table[key].shape, ref_array.shape)
                    comparisons[label + '_axes'] = dict(pass_=not axes, differing=axes, max_rel=None)
    same = all(v['pass_'] for v in comparisons.values())
    repeat_max = max((v['max_rel'] for v in comparisons.values() if v['max_rel'] is not None), default=0.0)
    report.update(deterministic=mode, repeat_max_rel=repeat_max)
    with np.load(root / 'cold/table.npz') as t:
        change = tolerance(t['radiance'], ref_array, 0.0)
    good = same and change['pass_']  # --decision cannot waive numerical failure
    report['checks']['F'] = dict(
        pass_=good,
        reference=portable(reference),
        reference_radiance=ref,
        runs=rows,
        change=change,
        bytes_identical=c['radiance'] == ref,
        deterministic=mode,
        repeat_max_rel=repeat_max,
        repeat_comparisons=comparisons,
        evaluations_warning=None if c['evaluations'] == w['evaluations'] else 'W_GF_EVALUATIONS_DIFFER',
        code=None if good else 'E_CHECK_GF_REPEAT_TOL' if not same else 'E_CHECK_GF_TOL',
    )
    report['max_launch_seconds'] = max(
        report.get('max_launch_seconds', 0.0), c['launch_max_seconds'], w['launch_max_seconds']
    )
    if good:
        if not fixed:
            M['gf'] = dict(
                state=sid,
                radiance_sha256=ref,
                reference=portable(reference),
                commit=commit(environ),
                decision=args.decision,
            )
        M.setdefault('records', {})['gf'] = dict(
            outputs=c, comparison=report['checks']['F'], commit=commit(environ)
        )
        jdump(record('baselines/manifest.json'), M)
        log_line(f'gf run {sid} radiance {c["radiance"][:16]}; fixed {ref[:16]}; reason: {args.reason}')
    return good


# ---------------------------------------------------------------- remote bake hooks


def plan_check(order, states, settings, reference):
    """Before MPS/precompile: the first state is the product fixture state, settings {} and the fixed G-F reference table."""
    F = load_fixtures()
    M = manifest()
    want = F['state']['id']
    bad = []
    if not order or order[0] != want:
        bad.append(f'first state {order[:1]} != product {want}')
    elif {k: v for k, v in content_identity.state_identity(states.get(want, {})).items() if k != 'runnable'} != {
        k: v for k, v in content_identity.state_identity(F['state']).items() if k != 'runnable'
    }:
        bad.append('product state definition differs from checks/reference_data/fixtures.json')
    if settings != {}:
        bad.append('settings.json must be {} (the reference table uses code defaults)')
    ref = (M.get('gf') or {}).get('radiance_sha256')
    if not ref:
        bad.append('manifest gf.radiance_sha256 missing')
    elif not Path(reference).is_file():
        bad.append(f'{reference} missing (fixed G-F reference table)')
    else:
        with np.load(reference) as z:
            if sha(z['radiance']) != ref:
                bad.append('reference radiance sha256 differs from manifest gf')
    if bad:
        raise SystemExit('E_CHECK_FIRST_STATE: ' + '; '.join(bad))


def first_state(table, reference, atol=0.0):
    """After the first state: radiance vs the fixed G-F reference table, rtol 1e-3 + atol; S_max/S_rms per elevation recorded."""
    with np.load(table) as a, np.load(reference) as b:
        x, r = a['radiance'], b['radiance']
        coords = table_axes(b)
        bad = differing_axes(table_axes(a), coords, x.shape, r.shape)
    t = tolerance(x, r, atol)
    if bad:
        t.update(pass_=False, differing_axes=bad)
    st = elevation_stats(x, r, coords['solar_elevation_deg']) if not bad else {}
    return dict(
        pass_=t['pass_'],
        tolerance=t,
        S_max=st.get('S_max'),
        S_rms=st.get('S_rms'),
        shape=list(x.shape),
        code=None if t['pass_'] else 'E_CHECK_FIRST_STATE',
    )
