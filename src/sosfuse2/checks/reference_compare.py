"""Verdicts on loaded runs: kernel config, toolkey, tolerances, repeat, ratchet and approximation checks."""

import hashlib, json
import numpy as np
from ..backends.flags import deterministic
from ..outputs.table_files import TABLE_AXES
from .reference_store import STAGE1, CheckError, baseline_npz, config, fixture_settings, fixture_state, sha

RTOL, RATCHET_FACTOR, RATCHET_FLOOR, ANCHOR_STOP = 1e-3, 3.0, 1e-6, 3e-4
LEGACY_PROFILE_N = 161


def expected_config(F, fx):
    spec = F['fixtures'][fx]
    c = config(spec['config'])
    from ..backends.flags import resolve_config

    flags = list(resolve_config(set(c['kernel_flags']) | ({'STRATO'} if spec['stratosphere'] else set())).flags)
    from ..solve.configuration import execution_domain

    domain = execution_domain(fixture_settings(F, fx), fixture_state(F, fx))

    return dict(
        flags=flags,
        stage1=[f for f in STAGE1 if spec['stage1'][f]],
        async_=bool(spec['async']),
        L=F['L'],
        block=c['block_size'],
        profile_n=domain.n,
        domain=domain.identity(),
    )


def ozone_mismatch(F, fx, spectral):
    """P2: the ozone treatment a fixture asks for (fixture_settings) vs the spectral block a run consumed; '' when they agree.
    Only runs that record their block are judged (records from before P2 carry none)."""
    asked = fixture_settings(F, fx).get('ozone_temperature', '233K')
    used = (spectral or {}).get('ozone_temperature', '233K')
    if asked == used and (used != 'profile_mean' or isinstance(spectral.get('ozone_profile'), dict)):
        return ''
    return f"ozone_temperature requested {asked} measured {used} (q {(spectral or {}).get('ozone_profile')})"


def check_config(F, fx, meta):
    """Requested fixture controls vs what the worker measured, including the NVRTC options it compiled."""
    want = expected_config(F, fx)
    got = meta['config']
    bad = []
    for k in ('flags', 'L', 'block') + (('stage1', 'async_') if meta['backend'] == 'cupy' else ()):
        if got[k] != want[k]:
            bad.append(f'{k} requested {want[k]} measured {got[k]}')
    # ②b: PROFILE node count (records from before ②b carry none: 161)
    if got.get('profile_n', LEGACY_PROFILE_N) != want['profile_n']:
        bad.append(f"profile_n requested {want['profile_n']} measured {got.get('profile_n', LEGACY_PROFILE_N)}")
    from ..foundation.top import Domain

    observed_domain = got.get('domain')
    if 'domain' not in got:
        from ..atmosphere.density import STEP_OF_N

        profile_n = got.get('profile_n', LEGACY_PROFILE_N)
        step = STEP_OF_N.get(profile_n) if type(profile_n) is int else None
        if step is not None:
            observed_domain = Domain(step_km=step).identity()
    if observed_domain != want['domain']:
        bad.append(f"domain requested {want['domain']} measured {observed_domain}")
    if 'spectral' in meta and (why := ozone_mismatch(F, fx, meta['spectral'])):
        bad.append(why)
    if meta['backend'] == 'cupy':
        if not got['options']:
            bad.append('no NVRTC options recorded')
        s1 = set(want['stage1'])
        for o in got['options']:
            if 'domain' in got:
                d = want['domain']
                domain = Domain(d['top_km'], d['step_km'], tuple(d['upper_heights_km']), d['upper_air'])
                if any(value not in o for value in domain.defines()):
                    bad.append(f'NVRTC options disagree with requested domain: {o}')
            seen = dict(
                fmad='--fmad=true' in o,
                div='--prec-div=false' in o,
                sqrt='--prec-sqrt=false' in o,
                fast='-DSOSFUSE2_FASTMATH' in o,
            )
            need = dict(fmad='FMAD' in s1, div='FASTMATH' in s1, sqrt='FASTMATH' in s1, fast='FASTMATH' in s1)
            if seen != need:
                bad.append(f'NVRTC options {o} disagree with stage1 {sorted(s1)}')
                break
    if bad:
        raise CheckError('E_CHECK_CONFIG', f'{fx}: ' + '; '.join(bad))


def toolkey(meta):
    from ..backends.flags import resolve_config
    from ..foundation.top import Domain

    c = meta['config']
    fields = dict(
        cc=meta['device'].get('cc'),
        nvrtc=meta['device'].get('nvrtc'),
        profile=meta['device'].get('profile'),
        flags=list(resolve_config(c['flags']).flags),
        stage1=c['stage1'],
        async_=c['async_'],
        L=c['L'],
        block=c['block'],
    )
    # The execution domain joins the toolkey only above the default boundary, so every default-boundary toolkey is unchanged.
    domain = c.get('domain', Domain().identity())
    if domain['top_km'] != Domain().top_km:
        fields['domain'] = domain
    # ②b: N joins the toolkey only off the default, so every 0.5 km toolkey (and its recorded baselines) is unchanged.
    if c.get('profile_n', LEGACY_PROFILE_N) != LEGACY_PROFILE_N:
        fields['profile_n'] = c['profile_n']
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16], fields


def more_iterations(a, e):
    """G-A: the approximate path needs more evaluations than the exact one (per chunk for chunked solves)."""
    return a > e if isinstance(a, int) else len(a) != len(e) or any(x > y for x, y in zip(a, e))


def pinned_hashes(r):
    """name -> byte sha of everything G-R pins (② every apply, ① table/source/numeric solve history)."""
    o = {f'fixed.radiance.{i}': sha(x) for i, x in enumerate(r['radiance'])}
    o.update({f'fixed.source.{i}': sha(x) for i, x in enumerate(r['source'])})
    if 'table' in r:
        o.update(
            {
                'solve.table': sha(r['table']),
                'solve.source': sha(r['solve_source']),
                'solve.source_solve': r['solve']['source_solve_sha256'],
            }
        )
    return o


def repeat_arrays(a, b, rtol=1e-5):
    """Repeat comparison with exact layout and finite values; zeros have no absolute allowance."""
    a, b = np.asarray(a), np.asarray(b)
    if a.size == 0 or b.size == 0:
        return dict(pass_=False, max_rel=None, reason='E_REPEAT_EMPTY: no samples')
    if a.shape != b.shape or a.dtype != b.dtype:
        return dict(pass_=False, max_rel=None, reason='layout')
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return dict(pass_=False, max_rel=None, reason='nonfinite')
    delta = np.abs(a.astype('f8') - b.astype('f8'))
    denom = np.abs(b.astype('f8'))
    rel = np.divide(delta, denom, out=np.where(delta == 0, 0.0, np.inf), where=denom != 0)
    return dict(pass_=bool(np.all(delta <= rtol * denom)), max_rel=float(np.max(rel, initial=0.0)))


def repeat_run(a, b):
    mode = deterministic()
    fields = ('radiance', 'source', 'table', 'solve_source')
    comparisons = {
        k: repeat_arrays(a[k], b[k]) if k in a and k in b else dict(pass_=False, max_rel=None, reason='missing')
        for k in fields
        if k in a or k in b
    }
    same = pinned_hashes(a) == pinned_hashes(b)
    maxima = [v['max_rel'] for v in comparisons.values() if v['max_rel'] is not None]
    evaluations = [(r.get('solve') or {}).get('evaluations') for r in (a, b)]
    histories = [(r.get('solve') or {}).get('source_solve_sha256') for r in (a, b)]
    return dict(
        pass_=all(v['pass_'] for v in comparisons.values()),
        deterministic=mode,
        repeat_max_rel=max(maxima, default=0.0),
        comparisons=comparisons,
        outputs_equal=same,
        evaluations=evaluations,
        source_solve=histories,
        evaluations_warning=None if evaluations[0] == evaluations[1] else 'W_REPEAT_EVALUATIONS_DIFFER',
    )


# ---------------------------------------------------------------- comparisons (pure)


def regress(base_out, run_out, base_rad=None, run_rad=None):
    names = sorted(set(base_out) | set(run_out))
    diff = [n for n in names if base_out.get(n) != run_out.get(n)]
    row = dict(pass_=not diff, compared=len(names), differing=diff[:12])
    if diff and base_rad is not None and run_rad is not None:
        t = tolerance(run_rad, base_rad, 0.0)
        row.update(first=diff[0], radiance_max_abs=t['max_abs'], radiance_max_rel=t['max_rel'], worst=t['worst'])
    return row


def table_axes(table):
    return {name: table[name] for name in TABLE_AXES if name in table}


def differing_axes(actual, reference, shape, ref_shape):
    bad = []
    for i, name in enumerate(TABLE_AXES):
        a, b = actual.get(name), reference.get(name)
        if (len(shape) != 4 or len(ref_shape) != 4 or a is None or b is None
                or a.dtype.kind not in 'fiu' or b.dtype.kind not in 'fiu'
                or a.shape != (shape[i],) or b.shape != (ref_shape[i],)
                or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.array_equal(a, b)):
            bad.append(name)
    return bad


def tolerance(actual, ref, atol):
    a, r = np.asarray(actual, 'f8'), np.asarray(ref, 'f8')
    if a.shape != r.shape:
        return dict(pass_=False, reason=f'shape {a.shape} vs {r.shape}', max_abs=None, max_rel=None, worst=None)
    d = np.abs(a - r)
    bound = RTOL * np.abs(r) + atol
    excess = d - bound
    finite = bool(np.isfinite(a).all() and np.isfinite(r).all())
    normalized = np.divide(d, bound, out=np.where(d == 0, 0.0, np.inf), where=bound > 0)
    i = np.unravel_index(int(np.nanargmax(np.where(np.isnan(excess), np.inf, excess))), d.shape) if d.size else ()
    return dict(
        pass_=finite and bool((excess <= 0).all()),
        finite=finite,
        E_inf=float(normalized.max(initial=0.0)) if finite else float('inf'),
        max_abs=float(np.nanmax(d)) if d.size else 0.0,
        max_rel=float(np.nanmax(d / np.maximum(np.abs(r), 1e-30))) if d.size else 0.0,
        worst=[int(x) for x in i],
        minimum_atol_required=float(np.nanmax(np.maximum(d - RTOL * np.abs(r), 0))) if d.size else 0.0,
        rtol=RTOL,
        atol=atol,
    )


def l2_by_wavelength(c, r):
    if c.shape != r.shape:
        raise CheckError('E_CHECK_CONFIG', f'source shape {c.shape} vs {r.shape}')
    c, r = np.asarray(c, 'f8').reshape(-1, c.shape[-1]), np.asarray(r, 'f8').reshape(-1, r.shape[-1])
    dl, rl = np.linalg.norm(c - r, axis=0), np.linalg.norm(r, axis=0)
    return np.divide(dl, rl, out=np.where(dl == 0, 0.0, np.inf), where=rl > 0)


def elevation_stats(c_rad, r_rad, hs):
    """S_max = validate.relative per elevation; S_rms over elements with |I_ref| >= 1e-3 max|I_ref| of that elevation."""
    if c_rad.shape != r_rad.shape:
        raise CheckError('E_CHECK_CONFIG', f'radiance shape {c_rad.shape} vs {r_rad.shape}')
    out = dict(S_max={}, S_rms={})
    for i, h in enumerate(hs):
        c, r = np.asarray(c_rad[i], 'f8'), np.asarray(r_rad[i], 'f8')
        rel = np.abs(c - r) / np.maximum(np.abs(r), 1e-30)
        m = np.abs(r) >= 1e-3 * np.abs(r).max()
        key = f'{float(h):g}'
        out['S_max'][key] = float(rel.max())
        out['S_rms'][key] = float(np.sqrt(np.mean(rel[m] ** 2)))
    return out


def ratchet_stats(c_rad, r_rad, c_src, r_src, hs):
    out = elevation_stats(c_rad, r_rad, hs)
    out['S_src'] = float(l2_by_wavelength(c_src, r_src).max())  # last source, max over wavelengths
    return out


def flat(stats):
    for name, v in stats.items():
        if isinstance(v, dict):
            for h, x in v.items():
                yield f'{name}[{h}]', x
        else:
            yield name, v


def ratchet_check(values, anchors):
    rows, ok = {}, True
    for pair, st in values.items():
        if pair not in anchors:
            raise CheckError('E_CHECK_ANCHOR_MISSING', f'no anchor for {pair}')
        a = dict(flat(anchors[pair]))
        rows[pair] = {}
        for name, v in flat(st):
            if name not in a:
                raise CheckError('E_CHECK_ANCHOR_MISSING', f'{pair} {name}')
            limit = max(RATCHET_FACTOR * a[name], RATCHET_FLOOR)
            good = bool(v <= limit)
            rows[pair][name] = dict(value=v, anchor=a[name], limit=limit, pass_=good)
            ok &= good
    return ok, rows


def pairs(F, runs, golden):
    """Ratchet data: K-th apply radiance and last source per pair present in this run."""
    got = {}
    for cand, ref in F['ratchet_pairs']:
        if cand not in runs:
            continue
        if ref == 'golden':
            R = golden.get(F['fixtures'][cand]['golden'])
        else:
            R = runs.get(ref) and dict(radiance=runs[ref]['radiance'], source=runs[ref]['source'][-1])
        if R is None:
            raise CheckError('E_CHECK_RATCHET_MISSING', f'{cand}|{ref}: required reference absent')
        got[f'{cand}|{ref}'] = ratchet_stats(
            runs[cand]['radiance'][-1],
            R['radiance'][-1],
            runs[cand]['source'][-1],
            R['source'] if R['source'].ndim == 3 else R['source'][-1],
            F['observer_solar_deg'],
        )
    return got


# ---------------------------------------------------------------- checks


def _check_fixed_cuda(fx, r, canonical, atol):
    if len(canonical) != 1:
        raise CheckError('E_CHECK_BASELINE_MISSING', f'{fx}: exactly one fixed canonical CUDA baseline required')
    e = canonical[0]
    b = baseline_npz(e['file'], e['sha256'])
    tol = dict(fixed=tolerance(r['radiance'], b['fixed_radiance'], atol))
    if 'table' in r:
        tol['table'] = tolerance(r['table'], b['solve_table'], atol)
    good = all(t['pass_'] for t in tol.values())
    return dict(
        pass_=good, blocking=True, tolerance=tol, baseline=e['file'], code=None if good else 'E_CHECK_CROSS_TOL'
    )


def _check_regression(fx, r, key, same, canonical):
    e = (same or canonical or [None])[0]
    if e is None:
        raise CheckError(
            'E_CHECK_BASELINE_MISSING', f'{fx}: no CUDA baseline for toolkey {key} and no canonical one'
        )
    b = baseline_npz(e['file'], e['sha256'])
    row = regress(e['outputs'], pinned_hashes(r), b['fixed_radiance'], r['radiance'])
    deltas = dict(radiance=tolerance(r['radiance'], b['fixed_radiance'], 0.0))
    if 'table' in r and 'solve_table' in b:
        deltas['table'] = tolerance(r['table'], b['solve_table'], 0.0)
    row.update(
        mode='same-toolkey' if same else 'cross',
        baseline_toolkey=e['toolkey'],
        blocking=False,
        result='identical' if row['pass_'] else 'differs',
        differences=deltas,
        max_abs=max((d['max_abs'] for d in deltas.values() if d['max_abs'] is not None), default=None),
        max_rel=max((d['max_rel'] for d in deltas.values() if d['max_rel'] is not None), default=None),
        code=None if row['pass_'] else 'E_CHECK_REGRESS_BYTES',
    )
    return row


def _check_physics(r, golden, atol, blocking):
    rad = tolerance(r['radiance'], golden['radiance'], atol)
    l2 = l2_by_wavelength(r['source'][-1], golden['source'])
    good = rad['pass_'] and bool(np.all(l2 <= RTOL))
    return dict(
        radiance=rad,
        source_l2_max=float(l2.max()),
        pass_=good,
        blocking=blocking,
        code=None if good else 'E_CHECK_NONFINITE' if not rad.get('finite', True) else 'E_CHECK_PHYSICS_TOL',
    )


def _check_approximation(r, reference, exact, atol, fx, ref):
    row = dict(exact_check_passed=bool(exact), fixed=tolerance(r['radiance'], reference['radiance'], atol))
    good = bool(exact) and row['fixed']['pass_']
    code = None if good else 'E_CHECK_APPROX_TOL'
    if 'solve' not in r or 'solve' not in reference:
        good, code = False, 'E_CHECK_SOLVE'
        row['reason'] = 'missing solve.json for ' + ', '.join(
            name for name, run in ((fx, r), (ref, reference)) if 'solve' not in run
        )
    else:
        a, e = r['solve'], reference['solve']
        if a['rc'] or e['rc']:
            good, code = False, 'E_CHECK_APPROX_ITER' if 'CONVERGED' in str(a.get('reason')) else 'E_CHECK_SOLVE'
        else:
            row.update(
                table=tolerance(r['table'], reference['table'], atol),
                evaluations=[a['evaluations'], e['evaluations']],
            )
            if not row['table']['pass_']:
                good, code = False, 'E_CHECK_APPROX_TOL'
            elif more_iterations(a['evaluations'], e['evaluations']) or not a['converged']:
                good, code = False, 'E_CHECK_APPROX_ITER'
    row.update(pass_=good, code=code)
    return row


def evaluate(F, runs, golden, M, anchors, atol, report, regress_=True):
    """G-R/G-P/G-T/G-A on loaded runs; fills report['fixtures'] and report['checks']; returns ok."""
    G = report['checks']
    ok = True
    keys = {}
    for fx, r in runs.items():
        check_config(F, fx, r['meta'])
        s = r.get('solve')
        if s and s['rc'] == 0:
            want = expected_config(F, fx)
            if s['flags'] != want['flags'] or s['block'] != want['block']:
                raise CheckError('E_CHECK_CONFIG', f'{fx} solve kernel {s["flags"]}/{s["block"]}')
            if 'spectral' in s and (why := ozone_mismatch(F, fx, s['spectral'])):
                raise CheckError('E_CHECK_CONFIG', f'{fx} solve: {why}')
        keys[fx], fields = toolkey(r['meta'])
        report['fixtures'][fx] = dict(
            toolkey=keys[fx], toolkey_fields=fields, meta=r['meta'], solve=s, outputs=pinned_hashes(r)
        )
    G['R'], G['CUDA'] = {}, {}
    for fx, r in runs.items():
        if r['meta']['backend'] != 'cupy':
            raise CheckError(
                'E_CHECK_CONFIG', f'{fx}: the fixed CUDA comparison requires cupy, got {r["meta"]["backend"]}'
            )
        entries = M['cuda'].get(fx, [])
        same = [e for e in entries if e['toolkey'] == keys[fx]]
        canonical = [e for e in entries if e.get('canonical')]
        # A numerical reference is never selected from the mutable execution records.
        if F['fixtures'][fx]['golden'] is None:
            row = _check_fixed_cuda(fx, r, canonical, atol)
            G['CUDA'][fx] = row
            ok &= row['pass_']
        if regress_:
            G['R'][fx] = _check_regression(fx, r, keys[fx], same, canonical)
    G['P'] = {}
    for fx, r in runs.items():
        g = golden.get(F['fixtures'][fx]['golden'])
        if g is None:
            continue
        blocking = F['fixtures'][fx].get('physics_blocking', True)
        row = _check_physics(r, g, atol, blocking)
        G['P'][fx] = row
        if blocking:
            ok &= row['pass_']
    values = pairs(F, runs, golden)
    if values:
        good, rows = ratchet_check(values, anchors)
        G['T'] = dict(pass_=good, pairs=rows, code=None if good else 'E_CHECK_RATCHET')
        ok &= good
    for fx, r in runs.items():
        ref = F['fixtures'][fx].get('approximates')
        if not ref or ref not in runs:
            continue
        exact = G['P'].get(ref, {}).get('pass_') is True or G['CUDA'].get(ref, {}).get('pass_') is True
        row = _check_approximation(r, runs[ref], exact, atol, fx, ref)
        G.setdefault('A', {})[fx] = row
        ok &= row['pass_']
    for fx, r in runs.items():
        s = r.get('solve')
        if s and s['rc'] and not F['fixtures'][fx].get('approximates'):
            G.setdefault('solve', {})[fx] = dict(pass_=False, code='E_CHECK_SOLVE', reason=s.get('reason'))
            ok = False
    report['max_launch_seconds'] = max(
        [report.get('max_launch_seconds', 0.0)]
        + [r['meta']['launch']['max_seconds'] or 0.0 for r in runs.values()]
        + [(r.get('solve') or {}).get('launch_max_seconds') or 0.0 for r in runs.values()]
    )
    return ok


def first_code(G):
    for row in G.values():
        rows = row.values() if isinstance(row, dict) and 'pass_' not in row else [row]
        for x in rows:
            if isinstance(x, dict) and x.get('code') and x.get('blocking', True):
                return x['code']
    return None
