"""Approval: stage repeat runs, then record passing runs, anchors and NumPy goldens (--stage, --bless, --bless-numpy)."""

import json, os
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
from ..backends.flags import parse_deterministic
from . import reference_store
from .reference_compare import (
    ANCHOR_STOP,
    check_config,
    evaluate,
    first_code,
    flat,
    pairs,
    pinned_hashes,
    repeat_run,
    toolkey,
)
from .reference_runs import code_identity, historical, persistent, run_all
from .reference_store import (
    CheckError,
    baseline_npz,
    commit,
    file_sha,
    golden_set,
    goldens,
    jdump,
    load_anchors,
    log_line,
    manifest,
    record,
    sha,
)


def stage(F, names, args, report, *, environ=None, deterministic=None):
    """Fresh runs for a later --bless --staged (no golden needed): complete solves, repeated at rtol 1e-5."""
    det = parse_deterministic((environ or {}).get('SOSFUSE2_DETERMINISTIC', '0')) if deterministic is None else deterministic
    rs = []
    for i in range(1, args.runs + 1):
        label = f'run{i}'
        group = run_all(F, names, args.out / label, 'cupy', True, environ)
        for fx, r in group.items():
            solve = r.get('solve')
            if solve is None:
                raise CheckError('E_CHECK_SOLVE', f'{label}/{fx}: missing solve.json')
            if solve['rc'] != 0:
                reason = solve.get('reason') or 'no solve reason recorded'
                raise CheckError('E_CHECK_SOLVE', f'{label}/{fx}: rc={solve["rc"]}, {reason}')
            for field in ('table', 'solve_source'):
                if field not in r or r[field].size == 0:
                    raise CheckError('E_CHECK_SOLVE', f'{label}/{fx}: no {field} samples')
        rs.append(group)
    a = rs[0]
    report['determinism'] = {fx: [repeat_run(a[fx], r[fx], deterministic=det) for r in rs[1:]] for fx in names}
    report['repeat_max_rel'] = max(
        (v['repeat_max_rel'] for rows in report['determinism'].values() for v in rows), default=0.0
    )
    ok = all(
        v['pass_']
        for rows in report['determinism'].values() for v in rows
    )
    report['fixtures'] = {}
    for fx in names:
        key, fields = toolkey(a[fx]['meta'])
        report['fixtures'][fx] = dict(
            toolkey=key, toolkey_fields=fields,
            outputs=pinned_hashes(a[fx]), solve=a[fx].get('solve'), meta=a[fx]['meta'],
        )
    report['max_launch_seconds'] = max(
        [r['meta']['launch']['max_seconds'] for group in rs for r in group.values()]
        + [(r.get('solve') or {}).get('launch_max_seconds') or 0.0 for group in rs for r in group.values()]
    )
    if not ok:
        report['code'] = 'E_CHECK_DETERMINISM'
    if not args.no_historical:
        report['checks']['H'] = historical(args.out, environ=environ)
        ok &= report['checks']['H']['pass_']
    if not args.no_persistent:
        report['checks']['PS'] = persistent(args.out, environ=environ)
        ok &= report['checks']['PS']['pass_']
    return ok


def bless(F, names, args, report, *, environ=None, deterministic=None):
    """Two repeat runs passing fixed numerical checks update execution records only."""
    det = parse_deterministic((environ or {}).get('SOSFUSE2_DETERMINISTIC', '0')) if deterministic is None else deterministic
    base = args.staged or args.out
    runs = run_all(F, names, base / 'run1', 'cupy', True, environ, reuse=args.staged and base / 'run1')
    again = run_all(F, names, base / 'run2', 'cupy', True, environ, reuse=args.staged and base / 'run2')
    if args.staged and any(
        r['meta'].get('code_identity') != code_identity() for r in (*runs.values(), *again.values())
    ):
        raise CheckError(
            'E_CHECK_CONFIG',
            f'staged runs in {base} have missing or mismatched code_identity; '
            'stage again with the current identity rules',
        )
    for label, group in (('run1', runs), ('run2', again)):
        for fx, r in group.items():
            # A record of CUDA runs needs CUDA runs with their solve: a stored NumPy result skips the CUDA and golden
            # comparisons, and two runs without solve.json compare no solve at all.
            if r['meta'].get('backend') != 'cupy':
                raise CheckError('E_CHECK_CONFIG', f'{label}/{fx} is a {r["meta"].get("backend")} run; --bless records CUDA runs')
            if 'solve' not in r:
                raise CheckError('E_CHECK_CONFIG', f'{label}/{fx} has no solve.json; --bless needs the solve of both runs')
    report['staged'] = str(args.staged) if args.staged else None
    report['determinism'] = {fx: repeat_run(runs[fx], again[fx], deterministic=det) for fx in names}
    report['repeat_max_rel'] = max((v['repeat_max_rel'] for v in report['determinism'].values()), default=0.0)
    if not all(v['pass_'] for v in report['determinism'].values()):
        report['code'] = 'E_CHECK_DETERMINISM'
        return False
    M = manifest()
    golden = golden_set(M, goldens(F, names))
    doc = None
    if args.measure_anchors:
        if not args.decision:
            raise CheckError('E_CHECK_CONFIG', 'measuring fixed anchors needs --decision <decision ID>')
        if any(ref != 'golden' and ref not in runs for _, ref in F['ratchet_pairs']):
            raise CheckError('E_CHECK_CONFIG', 'measuring anchors requires all reference runs')
        values = pairs(F, runs, golden)
        if set(values) != {f'{cand}|{ref}' for cand, ref in F['ratchet_pairs']}:
            raise CheckError('E_CHECK_CONFIG', 'measuring anchors requires all ratchet pairs')
        high = {p: n for p, st in values.items() for n, v in flat(st) if not v <= ANCHOR_STOP}
        report['anchors_measured'] = values
        if high:
            report.update(code='E_CHECK_ANCHOR_HIGH', anchor_high=high)
            return False
        anchors = values
        doc = dict(
            schema=1,
            anchors=values,
            rule='block if S > max(3*anchor, 1e-6); raise only with a decision ID',
        )
    else:
        anchors = load_anchors()
    if not evaluate(F, runs, golden, M, anchors, args.atol, report, regress_=False):
        return False
    second = report['run2'] = {'fixtures': {}, 'checks': {}}
    if not evaluate(F, again, golden, M, anchors, args.atol, second, regress_=False):
        report['code'] = first_code(second['checks'])
        return False
    if args.canonical:
        raise CheckError(
            'E_CHECK_CONFIG',
            '--bless records runs only; fixed canonical replacement needs a separate reviewed update',
        )
    for fx in names:
        key, fields = toolkey(runs[fx]['meta'])
        out = pinned_hashes(runs[fx])
        device = runs[fx]['meta']['device']
        versions = {k: device[k] for k in ('cc', 'nvrtc', 'driver', 'runtime', 'cupy') if k in device}
        entry = dict(
            toolkey=key,
            toolkey_fields=fields,
            outputs=out,
            commit=commit(environ),
            pass_=True,
            comparisons={n: g.get(fx) for n, g in report['checks'].items() if n != 'T' and isinstance(g, dict)},
            ratchet={p: v for p, v in report['checks'].get('T', {}).get('pairs', {}).items() if p.startswith(fx + '|')},
            metadata=dict(
                device=dict(profile=fields['profile'], **versions),
                numpy=runs[fx]['meta']['numpy'],
                host_inputs=runs[fx]['meta']['host_inputs_sha256'],
            ),
        )
        M.setdefault('records', {}).setdefault('cuda', {}).setdefault(fx, {})[key] = entry
        log_line(f'cuda run {fx} {key} commit {entry["commit"]}; reason: {args.reason}')
    jdump(record('baselines/manifest.json'), M)
    if doc:
        jdump(record('anchors.json'), doc)
        log_line(f'anchors measured commit {commit(environ)}; decision: {args.decision}')
    return True


def bless_numpy(F, args, report, *, environ=None):
    """Mac golden: E6 validate-mac PASS first; unchanged arrays keep their files."""
    try:
        e6 = json.loads(Path(args.e6).read_text()) if args.e6 else {}
    except (OSError, ValueError) as exc:
        raise CheckError('E_CHECK_CONFIG', f'cannot read --e6 ({type(exc).__name__})') from exc
    if not isinstance(e6, dict) or e6.get('backend') != 'numpy':
        raise CheckError('E_CHECK_CONFIG', 'E6 backend must be numpy')
    if e6.get('pass') is not True:
        raise CheckError('E_CHECK_CONFIG', 'E6 pass must be true')
    for key in ('full_35', 'spectral_15'):
        if not isinstance(e6.get(key), dict) or e6[key].get('pass_') is not True:
            raise CheckError('E_CHECK_CONFIG', f'E6 {key}.pass_ must be true')
    names = goldens(F, report['selected'])
    runs = run_all(F, names, args.out / 'numpy', 'numpy', False, environ)
    M = manifest()
    (reference_store.REFERENCE_DATA / 'baselines/numpy').mkdir(parents=True, exist_ok=True)
    report['golden'] = {}
    for fx in names:
        check_config(F, fx, runs[fx]['meta'])
        r = runs[fx]
        out = dict(radiance=sha(r['radiance']), source=sha(r['source'][-1]))
        old = M['golden'].get(fx)
        same = bool(old and old['outputs'] == out)
        report['golden'][fx] = dict(outputs=out, same_as_previous=same)
        if same:
            baseline_npz(old['file'], old['sha256'])
            continue
        if not args.decision:
            raise CheckError('E_CHECK_CONFIG', f'{fx}: changing fixed golden requires --decision')
        folder = reference_store.REFERENCE_DATA / 'baselines/numpy'
        with NamedTemporaryFile(dir=folder, suffix='.npz', delete=False) as stream:
            tmp = Path(stream.name)
            try:
                np.savez_compressed(stream, radiance=r['radiance'], source=r['source'][-1])
                stream.close()
                digest = file_sha(tmp)
                target = folder / f'{fx}-{digest}.npz'
                if target.exists():
                    if file_sha(target) != digest:
                        raise CheckError('E_CHECK_MANIFEST_SHA', target.name)
                else:
                    tmp.chmod(0o644)
                    os.replace(tmp, target)
            finally:
                tmp.unlink(missing_ok=True)
        M['golden'][fx] = dict(
            file=f'numpy/{target.name}',
            sha256=digest,
            outputs=out,
            commit=commit(environ),
            numpy=np.__version__,
            e6=dict(sha256=file_sha(args.e6), pass_=True),
            host_inputs=r['meta']['host_inputs_sha256'],
        )
        if old:
            M.setdefault('golden_history', {}).setdefault(fx, []).append(dict(previous=old['file'], sha256=old['sha256']))
        log_line(
            f'numpy golden {fx} commit {M["golden"][fx]["commit"]}: {"new" if not old else "CHANGED"}; reason: {args.reason}'
        )
    jdump(record('baselines/manifest.json'), M)
    return True
