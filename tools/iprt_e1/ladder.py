"""Run one engine-only convergence rung, or compare completed rungs in percent of base I."""

import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np

from case_stokes import ANGLES, DAY_ANGLES, DAY_STEPS_DEG, UNDECIDED, engine_cells, verify_output
from e1_default import HERE, run

S0 = dict(h_refine='b2a3', chi_step_deg=.25, path_n=6, query_n=16, nmu=12, nphi=16, anderson_tol=.0002)
P = dict(S0, chi_step_deg=.125)
H = dict(P, h_refine='b4a6', upper_heights_km=list(range(85, 121, 5)))
D = dict(S0, chi_step_deg=.5)
REGISTERED = json.loads((HERE / 'default_settings.json').read_text())
DAY_STEPS = {f'day{step:g}': step for step in DAY_STEPS_DEG}
DAY_PAIRS = list(zip(list(DAY_STEPS)[:-1], list(DAY_STEPS)[1:]))
# E1 takes one daytime spacing for all daytime angles; E2 takes one per angle (see Validation).
PER_ANGLE = {'e2'}
SETTINGS = dict(S0=S0, P=P, H=H, X=dict(P, chi_refine_deg=[[88, 100]]), B=dict(S0, path_n=12),
                C32=dict(S0, query_n=32), C64=dict(S0, query_n=64),
                Dbase=D, Dfine=dict(D, nmu=24, nphi=32), low=P,
                registered=REGISTERED, tight=dict(REGISTERED, anderson_tol=.00005))
SETTINGS.update({rung: dict(REGISTERED, chi_day_step_deg=step) for rung, step in DAY_STEPS.items()})
PAIRS = [('P', 'H'), ('P', 'X'), ('S0', 'B'), ('S0', 'C32'), ('C32', 'C64'),
         ('Dbase', 'Dfine'), ('P', 'low')]


def measure(base, fine, intensity):
    r = 100 * np.abs(fine - base) / intensity[:, None]
    if not np.isfinite(r).all():
        raise ValueError('E_LADDER_VALUE: nonfinite residual')
    p95, maximum = np.percentile(r, 95, axis=0), np.max(r, axis=0)
    return {k: dict(p95=p, maximum=m, passed=bool(p <= .05 and m <= .10))
            for k, p, m in zip('IQU', p95, maximum, strict=True)}


def compare_angles(root, case, a, b, sza):
    records, files = {}, {a: {}, b: {}}
    for label in (a, b):
        record = verify_output(root / label, case, sza, data=files[label])
        config = record.get('config', {})
        if record.get('settings') != SETTINGS[label] or (
                label in DAY_STEPS and config.get('chi_day_step_deg') != DAY_STEPS[label]):
            raise ValueError(f'E_LADDER_GRID: {label} settings differ from the registered rung')
        # Only the low rung adds the 0-80 degree window; P has the same settings, so its grid tells them apart.
        has_low = [0., 80.] in config.get('chi_refine_deg', [])
        if label == 'low' and not has_low:
            raise ValueError('E_LADDER_GRID: low lacks the 0-80 degree chi midpoints')
        if label != 'low' and has_low:
            raise ValueError(f'E_LADDER_GRID: {label} has the 0-80 degree chi midpoints of the low rung')
        records[label] = record
    for label in {'C32', 'C64'} & {a, b}:
        # Reuse the S0 record already read, so the source check and the scored bytes come from one read.
        s0 = records.get('S0') or verify_output(root / 'S0', case, sza)
        sources = s0.get('source_by_sza')
        expected = sources.get(str(sza)) if isinstance(sources, dict) else None
        solve = records[label].get('solve')
        reused = solve.get('reused_source_sha256') if isinstance(solve, dict) else None
        if expected is None or reused != expected:
            raise ValueError(f'E_LADDER_SOURCE: {label} did not query the source recorded by S0')
    base, fine = [engine_cells(root / label, sza, files[label]) for label in (a, b)]
    intensity = base[:, 0]
    rows = dict(total=measure(base, fine, intensity))
    if b == 'tight':
        name = f'stokes{sza}.npz'
        with np.load(io.BytesIO(files[a][name])) as left, np.load(io.BytesIO(files[b][name])) as right:
            for order in ('first', 'multiple'):
                rows[order] = measure(left[order], right[order], intensity)
    return rows


def compare(root, case):
    results = []
    pairs = PAIRS + DAY_PAIRS + ([('registered', 'tight')] if case == 'e2' else [])
    passed = True
    day_status = {}
    for a, b in pairs:
        szas = DAY_ANGLES if b in DAY_STEPS or b == 'low' else (87, 90) if b == 'tight' else ANGLES[case]
        statuses = []
        for sza in szas:
            try:
                rows = compare_angles(root, case, a, b, sza)
            except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
                if b not in DAY_STEPS:  # day pairs are settled by the first passing pair below
                    passed = False
                statuses.append('UNDECIDED')
                results.append(dict(base=a, fine=b, sza=sza, status='UNDECIDED', reason=f'{type(exc).__name__}: {exc}'))
                continue
            ok = all(c['passed'] for stats in rows.values() for c in stats.values())
            status = 'PASS' if ok else 'FAIL'
            statuses.append(status)
            results.append(dict(base=a, fine=b, sza=sza, status=status, scores=rows))
            if b not in DAY_STEPS and b != 'low':
                passed &= ok
        if b in DAY_STEPS:
            day_status[a] = merged(statuses)
    candidate = first_passing(day_status)
    by_sza, measured_fail = {}, {}
    for sza in DAY_ANGLES:
        rows = {r['base']: r['status'] for r in results if r['fine'] in DAY_STEPS and r['sza'] == sza}
        by_sza[sza] = first_passing({a: rows[a] for a, _ in DAY_PAIRS})
        measured_fail[sza] = all(rows[a] == 'FAIL' for a, _ in DAY_PAIRS)
    if case in PER_ANGLE:
        # Per-angle rule: an angle without a passing pair is recorded as undecided, as registered,
        # only when every one of its pairs was measured and failed; an unmeasured pair leaves it open.
        day_ok = all(by_sza[s] is not None or (s in UNDECIDED.get(case, ()) and measured_fail[s])
                     for s in DAY_ANGLES)
    else:
        day_ok = candidate is not None
    return dict(case=case, passed=passed and day_ok, day_rule='per_angle' if case in PER_ANGLE else 'common',
                day_candidate_step_deg=candidate, day_candidate_by_sza=by_sza,
                day_pair_status=day_status, results=results)


def merged(statuses):
    return 'FAIL' if 'FAIL' in statuses else 'UNDECIDED' if 'UNDECIDED' in statuses else 'PASS'


def first_passing(status):
    """Coarser spacing of the first pair that passes; None when a pair is unmeasured first or none passes."""
    for a, _ in DAY_PAIRS:
        if status[a] != 'FAIL':
            return DAY_STEPS[a] if status[a] == 'PASS' else None
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('case', choices=ANGLES)
    p.add_argument('rung', choices=[*SETTINGS, 'compare'])
    p.add_argument('--out', required=True, type=Path, help='separate root per case')
    a = p.parse_args()
    if a.rung == 'compare':
        result = compare(a.out, a.case)
        print(json.dumps(result, indent=1, allow_nan=False))
        return 0 if result['passed'] else 2
    out = a.out / a.rung
    out.mkdir(parents=True, exist_ok=True)
    settings = out / 'settings.json'
    settings.write_text(json.dumps(SETTINGS[a.rung], indent=1) + '\n')
    source = a.out / 'S0' / 'source.npz' if a.rung in ('C32', 'C64') else None
    selected = DAY_ANGLES if a.rung in DAY_STEPS or a.rung == 'low' else (87, 90) if a.rung == 'tight' else ANGLES[a.case]
    with TemporaryDirectory(prefix='prepare-', dir=out) as work:
        run(out, settings, Path(work), source, case=a.case, szas=selected, diagnostic_low_chi=a.rung == 'low')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
