"""IPRT E1 and E2 with the default source iteration on 49 spherical shells.

run --case e1|e2 --out DIR [--settings JSON] [--work DIR] [--source NPZ] [--sza DEG ...]
reads the SHA-256-checked optical-depth tables, solves separate day and twilight sources on CUDA and queries
324 ground directions per solar zenith angle. DIR/engine<SZA>.npz contains vza, az, piL, first,
multiple. DIR/stokes<SZA>.npz contains the directions, I,Q,U and the first and multiple orders in
pi L/E0 units. DIR also receives source.npz, solve.json and settings_resolved_input.json. With
--source only query_n may differ. The stored grid, source settings, kernel options and absorbing
profile must match, otherwise the run raises E_E1_SOURCE.
SZA 30, 60 and 80 use DIR/day, --day-settings and optionally --day-source. Twilight uses DIR itself.

judge --out DIR --smartg FILE checks the case's published SHA-256 and scores the selected angles.
At E1 96 degrees the bundled MC supplies I and SMART-G Q,U are informational. An independent
polarization MC CSV supplied with --reference decides Q,U using that CSV's I as denominator.
judge --out DIR --reference mc_sza96.csv reproduces the published E1 intensity-only result from
engine96.npz, checks MC_SHA256 and reports chi-square. E2 accepts the same intensity columns at
93 or 96 degrees and records the unpinned SHA-256. Single-angle MC files default to 96 degrees.
The README gives all three CSV headers and the precision rules. The judge prints JSON and exits
0 for PASS, 1 for FAIL or 2 for UNDECIDED (including missing data, SHA or precision failures).
"""

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from zipfile import BadZipFile
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e1_layered import ANTI, LIMITS, UNIQUE, score  # noqa: E402

EDGES = np.r_[np.arange(26), np.arange(27.5, 50.1, 2.5), np.arange(55, 121, 5)]
TAU_TOTAL = 0.221504345734962
MC_SHA256 = 'f7eb986d609a76af6ea9c50e3b17fa2b68483db20d74a23e67cbdbe55063a864'
MC_SE_MAX = 0.002
SIMULTANEOUS_C = 3.784


def shells(name='tau_rayleigh_450nm_usstd.dat'):
    """(boundaries in km, vertical optical depth per shell) of the official file, surface first."""
    from sosfuse2.atmosphere.iprt import fetch

    optical = np.loadtxt(fetch(name))[::-1]
    edges, tau = optical[:, 0], optical[:-1, 1]
    if optical.shape != (len(EDGES), 2) or not np.array_equal(edges, EDGES) or optical[-1, 1] != 0:
        raise ValueError('E_E1_LAYERS: unexpected shell boundaries')
    return edges, tau


def layer_state(case='e1'):
    """Convert per-shell vertical optical depths to the case wavelength’s scattering and absorption profiles."""
    from sosfuse2.atmosphere import density
    from sosfuse2.atmosphere.rayleigh import coefficient

    wavelength = 450 if case == 'e1' else 320
    edges, tau = shells(f'tau_rayleigh_{wavelength}nm_usstd.dat')
    extra = {}
    if case == 'e2':
        _, absorption = shells('tau_absorption_320nm_usstd.dat')
        if not np.isclose(absorption.sum(), .266941, rtol=2e-6):
            raise ValueError('E_E2_LAYERS: unexpected vertical absorption')
        extra = dict(absorption_km_inv=absorption / np.diff(edges), absorption_wavelength_nm=wavelength)
    state = dict(id=f'iprt_{case}', runnable=True, parameters=dict(
        aod550=0., angstrom=1., ssa=1., scale_height_km=1., g=0., ozone_du=0., albedo=0., stratosphere_tau550=0.,
        no2_du=0., o4=False), density=dict(density_profile='usstd76', ozone_profile='usstd76', rayleigh_column='usstd'))
    return density.with_layers(state, edges_km=edges, air=tau / np.diff(edges) / float(coefficient(wavelength)), **extra)


def configuration(settings, state, folder, case='e1', diagnostic_low_chi=False):
    from sosfuse2.solve.configuration import resolve_settings, settings_for

    raw = dict(settings, wavelengths=1, wavelengths_nm=[450. if case == 'e1' else 320.], spectral_mode='legacy', observer_km=0.,
               solar_elevation_deg=[-3., -6.], top_km=120)
    path = folder / 'settings_resolved_input.json'
    path.write_text(json.dumps(raw, indent=1) + '\n')
    cfg = resolve_settings(settings_for(SimpleNamespace(reduced=False, settings_json=path)), state)
    if diagnostic_low_chi:
        # Private ladder only. Use the actual grid builder; public settings still validate the twilight window.
        windows = cfg.get('chi_refine_deg', [])
        if windows and not isinstance(windows[0], list):
            windows = [windows]
        cfg['chi_refine_deg'] = [*windows, [0., 80.]]
        cfg['nchi'] += 8
    return cfg


def create(settings, out, work, backend='cupy', case='e1', diagnostic_low_chi=False):
    """Solver of the case and its checked inputs (wavelength, depolarization, polarization, column, absorbers)."""
    from sosfuse2.solve.build import create_configured

    state = layer_state(case)
    cfg = configuration(settings, state, out, case, diagnostic_low_chi)
    shared = work / 'shared'
    shared.mkdir(parents=True, exist_ok=True)
    s, scope = create_configured(work / 'prepare', cfg, cfg['wavelengths_nm'], backend, state, geometry_cache=shared)
    lay = s.density_optics['layers']
    column = float(lay['air'] @ np.diff(lay['edges'])) * s.ext[0, 0]
    expected_tau, tolerance = (TAU_TOTAL, 1e-12) if case == 'e1' else (.919556, 2e-6)
    checks = dict(
        wavelength=s.wl.tolist() == [450. if case == 'e1' else 320.],
        depolarization=s.delta == .03, polarized=s.mode == 1,
        absorbers=bool(np.all(s.ext[[1, 3, 4]] == 0) and np.all(s.ext[2] == (case == 'e2')) and np.all(s.asca == 0)),
        stratosphere=getattr(s, 'strato', None) is None,
        column=bool(np.isclose(column, expected_tau, rtol=tolerance, atol=0)),
        top=s.kernel.domain.top_km == 120., shells=len(lay['air']) == 49,
    )
    if not all(checks.values()):
        raise RuntimeError('E_E1_INPUT: ' + ', '.join(k for k, v in checks.items() if not v))
    inputs = dict(checks, rayleigh_tau=column)
    if case == 'e2':
        inputs['absorption_tau'] = float(lay['absorption_km_inv'] @ np.diff(lay['edges']))
    return s, scope, state, cfg, shared, inputs


def source_settings(cfg, s):
    """What a stored source depends on: every setting but the node count of the final observer query, the harmonic
    order, the kernel flags, the compile options of the device profile (FMAD, FASTMATH) and the definitions the
    kernel compiles with besides (deterministic accumulation, the calculation domain). The kernel adds the flag of
    the shells at its first launch; it is recorded either way, so a solver that has not launched yet gives the same
    record."""
    kernel = s.kernel
    record = dict({k: v for k, v in cfg.items() if k != 'query_n'}, L=kernel.L,
                  flags=sorted(set(kernel.flags) | {'LAYERED_AIR'}), stage1=list(kernel.stage1_flags()),
                  definitions=[f'-DSOSFUSE2_DETERMINISTIC={int(kernel.deterministic)}', *kernel.domain.defines()])
    optics = getattr(s, 'density_optics', {})
    if 'absorption_wavelength_nm' in optics:
        from sosfuse2.atmosphere.density import profile_identity
        record['layers'] = profile_identity(optics)['layers']
    return json.dumps(record, sort_keys=True, default=str)


def load_source(path, s, cfg):
    """Source of an earlier run for a new query; E_E1_SOURCE unless it was made with these settings on this grid."""
    from sosfuse2.foundation.harmonics import source_size

    with np.load(path) as stored:
        if not {'source', 'h', 'chi', 'settings'} <= set(stored.files):
            raise ValueError('E_E1_SOURCE: the file does not record the settings that made the source')
        if str(stored['settings']) != source_settings(cfg, s):
            raise ValueError('E_E1_SOURCE: the stored source was made with other settings (only query_n may differ)')
        if not (np.array_equal(stored['h'], s.geo.h) and np.array_equal(stored['chi'], s.geo.chi)):
            raise ValueError('E_E1_SOURCE: the stored source belongs to another height or solar zenith grid')
        host = np.array(stored['source'])
    if host.shape != (s.geo.ns, source_size(s), s.W) or host.dtype != np.float32 or not np.isfinite(host).all():
        raise ValueError(f'E_E1_SOURCE: source array {host.dtype} {host.shape} does not fit this solver')
    return host


def reuse_source(source, s, cfg):
    """Stored source and its record, both from one read of the file, so the hash names the bytes that are queried."""
    raw = source.read_bytes()
    host = load_source(io.BytesIO(raw), s, cfg)
    return host, dict(reused_source=str(source), reused_source_sha256=hashlib.sha256(raw).hexdigest())


def directions():
    vza, az = np.array(UNIQUE, dtype=float).T
    return vza, az


def _same_path(a, b):
    a, b = Path(a), Path(b)
    return a.resolve() == b.resolve() or (a.exists() and b.exists() and os.path.samefile(a, b))


def _output_paths(out, szas):
    out = Path(out)
    paths = [out / 'source.npz', out / 'solve.json', out / 'settings_resolved_input.json']
    for sza in szas:
        paths.extend([out / f'engine{sza}.npz', out / f'stokes{sza}.npz'])
    return paths


def _check_source_conflicts(plans):
    """Verify before any write that no output overwrites an input source of this command.

    Re-querying a run's own source.npz is allowed because writing that file is skipped; any other overlap
    (including across twilight and daytime sub-runs) is refused with E_E1_SOURCE.
    """
    for i, (out, _own_source, szas) in enumerate(plans):
        out_source = Path(out) / 'source.npz'
        outputs = _output_paths(out, szas)
        for j, (_, other_source, _) in enumerate(plans):
            if other_source is None:
                continue
            for target in outputs:
                if not _same_path(other_source, target):
                    continue
                if i == j and target == out_source:
                    continue
                raise ValueError(f'E_E1_SOURCE: output {target} would overwrite input source {other_source}')


def run(out, settings_path, work, source=None, *, case='e1', szas=None, diagnostic_low_chi=False):
    from case_stokes import ANGLES, write_stokes, check_frame

    from sosfuse2.jobs.pipeline_execution import release_device
    from sosfuse2.solve.ray_geometry_cpu import build_cells, ensure_column, host_geometry
    from sosfuse2.solve.source_iteration import Solver

    wanted_szas = szas or ANGLES[case]
    _check_source_conflicts([(out, source, wanted_szas)])
    manifest = out / 'solve.json'
    manifest.write_text(json.dumps(dict(case=case, status='incomplete')) + '\n')
    try:
        settings = json.loads(settings_path.read_text())
        start = perf_counter()
        s, scope, state, cfg, shared, inputs = create(settings, out, work, case=case,
                                                      diagnostic_low_chi=diagnostic_low_chi)
        geometry = None
        if source is None:
            geometry = host_geometry(s, scope, shared, layers=2)
            build_cells(geometry)
            ensure_column(geometry)
            geometry.s = s
            geometry.prepare()
            prepared = perf_counter()
            device_source, info = Solver(s, geometry).solve(max_eval=64, tolerance=cfg['anderson_tol'])
            host = s.kernel.host(device_source)
            del device_source
        else:
            host, info = reuse_source(source, s, cfg)
            prepared = perf_counter()
        solved = perf_counter()
        field = np.zeros((*host.shape[:2], 2 * s.W), 'f4')
        field[..., ::2] = host
        vza, az = directions()
        digests = {}
        check_frame(s, host)
        for sza in wanted_szas:
            first = np.pi * s.query(90 - sza, 90 - vza, az, field, first=True)[:, 0, 0] / s.solar[0]
            multiple = np.pi * s.query(90 - sza, 90 - vza, az, field, first=False)[:, 0, 0] / s.solar[0]
            if not np.isfinite(first + multiple).all() or np.any(first + multiple <= 0):
                raise RuntimeError('E_E1_RADIANCE: non-finite or non-positive radiance')
            path = out / f'engine{sza}.npz'
            np.savez_compressed(path, vza=vza, az=az, piL=first + multiple, first=first, multiple=multiple)
            digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            stokes_path = write_stokes(out, s, host, sza, vza, az, first, multiple)
            digests[stokes_path.name] = hashlib.sha256(stokes_path.read_bytes()).hexdigest()
        source_path = out / 'source.npz'
        if source is not None and _same_path(source, source_path):
            source_sha = info['reused_source_sha256']
        else:
            np.savez_compressed(source_path, source=host, h=s.geo.h, chi=s.geo.chi,
                                settings=np.array(source_settings(cfg, s)))
            source_sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
        log = s.kernel.budget.launch_log
        record = dict(case=case, status='complete', settings=settings, config=cfg, inputs=inputs,
                      grid=[len(s.geo.h), len(s.geo.chi)],
                      query_n=s.geo.query_n, monitor_n=s.geo.monitor_n, flags=list(s.kernel.flags),
                      kernel_kinds=sorted(log.get('by_kind', {})), launch_log=log, metrics=s.kernel.metrics,
                      solve={k: v for k, v in info.items() if k != 'history'}, history=info.get('history'),
                      seconds=dict(prepare=prepared - start, source=solved - prepared, total=perf_counter() - start),
                      source_by_sza={str(sza): source_sha for sza in wanted_szas},
                      sha256=digests, pool_peaks=s.kernel.pool_peaks)
        manifest.write_text(json.dumps(record, indent=1, default=str) + '\n')
    except Exception as exc:
        # Keep the reason of any failure (input, source, radiance or write) for the judge to report.
        reason = f'{type(exc).__name__}: {exc}'
        manifest.write_text(json.dumps(dict(case=case, status='incomplete', reason=reason)) + '\n')
        raise
    release_device(s, geometry)
    print('E1_DEFAULT complete', json.dumps(dict(record['seconds'], grid=record['grid'], sha256=digests)), flush=True)


def run_case(args, szas):
    from case_stokes import ANGLES, DAY_STEPS_DEG

    wanted = szas or ANGLES[args.case]
    work = args.work or args.out / 'work'
    if args.diagnostic_low_chi:
        _check_source_conflicts([(args.out, getattr(args, 'source', None), wanted)])
        run(args.out, args.settings, work, args.source, case=args.case, szas=wanted, diagnostic_low_chi=True)
        return
    twilight = [s for s in wanted if s >= 85]
    day = [s for s in wanted if s < 85]
    twilight_source = getattr(args, 'source', None)
    day_source = getattr(args, 'day_source', None) or (twilight_source if not twilight else None)
    plans = []
    if twilight:
        plans.append((args.out, twilight_source, twilight))
    if day:
        plans.append((args.out / 'day', day_source, day))
    _check_source_conflicts(plans)
    try:
        if day and json.loads(args.day_settings.read_text()).get('chi_day_step_deg') not in DAY_STEPS_DEG:
            raise ValueError('E_IPRT_GRID: day settings need chi_day_step_deg of '
                             + ', '.join(f'{s:g}' for s in DAY_STEPS_DEG))
        if twilight and json.loads(args.settings.read_text()).get('chi_day_step_deg') is not None:
            raise ValueError('E_IPRT_GRID: twilight settings must omit daytime refinement')
    except Exception as exc:
        # A rejected rerun must not leave an earlier complete record for the judge to score as current.
        reason = f'{type(exc).__name__}: {exc}'
        mark = json.dumps(dict(case=args.case, status='incomplete', reason=reason)) + '\n'
        if twilight and args.out.is_dir():
            (args.out / 'solve.json').write_text(mark)
        if day:
            # scoring_source reads out/day when it exists, so create it: a day record left in out is then not scored.
            (args.out / 'day').mkdir(parents=True, exist_ok=True)
            (args.out / 'day' / 'solve.json').write_text(mark)
        raise
    if twilight and (args.out / 'day' / 'solve.json').is_file() and day:
        # The day run comes second; until it starts, an earlier day record must not be scored as part of this run.
        (args.out / 'day' / 'solve.json').write_text(
            json.dumps(dict(case=args.case, status='incomplete', reason='the twilight run has not finished')) + '\n'
        )
    if twilight:
        run(args.out, args.settings, work, twilight_source, case=args.case, szas=twilight)
    if day:
        day_out = args.out / 'day'
        day_out.mkdir(parents=True, exist_ok=True)
        run(day_out, args.day_settings, work / 'day', day_source, case=args.case, szas=day)


def load_engine(path, raw=None):
    """piL of one output file in the order of UNIQUE; E_E1_OUTPUT when a direction is missing, repeated or not finite.
    `raw` are the file's bytes when they have already been read (and hashed); otherwise the file is read here."""
    with np.load(path if raw is None else io.BytesIO(raw)) as data:
        if not {'vza', 'az', 'piL'} <= set(data.files):
            raise ValueError(f'E_E1_OUTPUT: {path.name} needs vza, az and piL')
        vza, az = np.asarray(data['vza']), np.asarray(data['az'])
        values = np.asarray(data['piL'], float)
        if vza.ndim != 1 or az.ndim != 1 or values.ndim != 1 or not (len(vza) == len(az) == len(values)):
            raise ValueError(f'E_E1_OUTPUT: {path.name} needs equally sized one-dimensional vza, az and piL')
        keys = list(zip(vza.tolist(), az.tolist()))
    table = dict(zip(keys, values))
    wanted = [(float(v), float(a)) for v, a in UNIQUE]
    if len(keys) != 324 or len(table) != 324 or set(table) != set(wanted) or int(ANTI.sum()) != 24:
        raise ValueError(f'E_E1_OUTPUT: {path.name} must hold the 324 directions of the case once each')
    out = np.array([table[k] for k in wanted])
    if not np.isfinite(out).all() or np.any(out <= 0):
        raise ValueError(f'E_E1_OUTPUT: {path.name} has non-finite or non-positive radiance')
    return out


MC_I_COLUMNS = ('pi_l_over_e0', 'se_pi_l_over_e0')
MC_QU_COLUMNS = ('pi_q_over_e0', 'se_pi_q_over_e0', 'pi_u_over_e0', 'se_pi_u_over_e0',
                 'pi_i_over_e0', 'se_pi_i_over_e0')


def text_file(source):
    """A CSV file at a path, or the same file from bytes already read (and hashed)."""
    return io.StringIO(source.decode(), newline='') if isinstance(source, bytes) else source.open(newline='')


def mc_columns(path, columns):
    """Read the named quantities in registered direction order; `path` is the CSV file's path or its bytes."""
    with text_file(path) as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['vza_deg', 'vaa_deg', *columns]:
            raise ValueError('E_E1_REFERENCE: unexpected MC columns')
        rows = list(reader)
    table = {}
    for row in rows:
        key = (float(row['vza_deg']), float(row['vaa_deg']))
        if key in table:
            raise ValueError('E_E1_REFERENCE: repeated MC direction')
        if None in row:
            raise ValueError('E_E1_REFERENCE: extra MC columns in data row')
        table[key] = [float(row[k]) for k in columns]
    if len(rows) != 324 or set(table) != set(UNIQUE):
        raise ValueError('E_E1_REFERENCE: the 324 MC directions are required once each')
    data = np.asarray([table[k] for k in UNIQUE], dtype=float).T
    if not np.isfinite(data).all():
        raise ValueError('E_E1_REFERENCE: nonfinite MC value or standard error')
    return data


def mc_reference(path):
    """Load intensity and standard errors, checking the registered relative precision."""
    values, se = mc_columns(path, MC_I_COLUMNS)
    if np.any(values <= 0) or np.any(se <= 0) or np.any(se / values > MC_SE_MAX):
        raise ValueError('E_E1_REFERENCE: invalid MC value or relative standard error above 0.20%')
    return values, se


def chi2_sf(x, k):
    """Chi-square upper tail via the regularized incomplete gamma function."""
    if x == 0:
        return 1.0
    a, z = k / 2, x / 2
    factor = math.exp(-z + a * math.log(z) - math.lgamma(a))
    if z < a + 1:
        term = total = 1 / a
        n = a
        while abs(term) > 1e-16 * abs(total):
            n += 1
            term *= z / n
            total += term
        return 1 - total * factor
    b, c, d = z + 1 - a, 1e300, 1 / (z + 1 - a)
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1 / d if d else 1e300
        c = b + an / c if c else b
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-16:
            break
    return factor * h


def judge_mc(out, reference, case='e1', sza=96, snapshot=None):
    """Score intensity only using the 1.13.1 statistics and uncertainty report. The recorded digests and the scores
    come from one read of each file; `snapshot` is the reference's bytes when the caller has already read them."""
    pinned = case == 'e1'
    report = dict(limits_percent=LIMITS, directions=len(UNIQUE), sza=sza, case=case,
                  components=['I'], reference_pinned=pinned, verdict='UNDECIDED')
    try:
        snapshot = reference.read_bytes() if snapshot is None else snapshot
        digest = hashlib.sha256(snapshot).hexdigest()
        report.update(reference_sha256=digest, reference_is_published_file=pinned and digest == MC_SHA256)
        if sza not in ((96,) if pinned else (93, 96)):
            raise ValueError('E_IPRT_REFERENCE: intensity MC requires E1 96 or E2 93/96 degrees')
        if pinned and digest != MC_SHA256:
            raise ValueError('E_E1_REFERENCE: not the published MC file (SHA-256 differs); nothing is scored')
        values, se = mc_reference(snapshot)
        engine_path = out / f'engine{sza}.npz'
        from case_stokes import scoring_source
        files = {}
        if (out / 'solve.json').is_file():
            _, origin = scoring_source(out, case, sza, files=('engine',), data=files)
        else:
            origin = dict(source=None, sha256=None, engine=engine_path.name)
        report['source_by_sza'] = {str(sza): origin}
        engine_bytes = files[engine_path.name] if engine_path.name in files else engine_path.read_bytes()
        report['engine_sha256'] = hashlib.sha256(engine_bytes).hexdigest()
        engine = load_engine(engine_path, engine_bytes)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            r = 100 * (engine / values - 1)
            chi2 = float(np.sum(((engine - values) / se) ** 2))
        if not np.isfinite(r).all() or not math.isfinite(chi2):
            raise ValueError('E_E1_OUTPUT: non-finite comparison statistics')
        result = score(engine, values)
        over = []
        for i in np.flatnonzero(np.abs(r) > LIMITS['maximum']):
            lo = 100 * (engine[i] / (values[i] + SIMULTANEOUS_C * se[i]) - 1)
            hi = 100 * (engine[i] / (values[i] - SIMULTANEOUS_C * se[i]) - 1)
            over.append(dict(vza_vaa=UNIQUE[i], r=float(r[i]), interval=[float(lo), float(hi)],
                             beyond_with_uncertainty=bool(lo > 1 or hi < -1)))
        result.update(chi2=chi2, chi2_dof=len(r), chi2_upper_p=chi2_sf(chi2, len(r)), over_max=over)
        result['worst_signed'] = float(r[np.abs(r).argmax()])
        report.update({str(sza): result, 'verdict': 'PASS' if result['passed'] else 'FAIL'})
    except (OSError, EOFError, KeyError, TypeError, ValueError, UnicodeError, csv.Error, BadZipFile, zlib.error,
            NotImplementedError) as exc:
        report['reason'] = f'E_E1_INPUT: {type(exc).__name__}: {exc}'
    print(json.dumps(report, indent=1, allow_nan=False))
    return dict(PASS=0, FAIL=1, UNDECIDED=2)[report['verdict']]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('step', choices=('run', 'judge'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--settings', type=Path, default=HERE / 'default_settings.json')
    p.add_argument('--day-settings', type=Path, default=HERE / 'day_settings.json', help='settings of the daytime source')
    p.add_argument('--day-source', type=Path, help='existing daytime source.npz to query on the same grid')
    p.add_argument('--work', type=Path, help='preparation and geometry cache folder (run; default DIR/work)')
    p.add_argument('--source', type=Path, help='source.npz of an earlier run on the same grid: query it again (run)')
    p.add_argument('--smartg', type=Path, help='published SMART-G result file for the selected case')
    p.add_argument('--reference', type=Path, help='MC intensity, MC polarization, or multi-angle I,Q,U CSV (see README)')
    p.add_argument('--case', choices=('e1', 'e2'), default='e1')
    p.add_argument('--sza', type=float, nargs='+', help='selected solar zenith angles in degrees')
    p.add_argument('--diagnostic-low-chi', action='store_true', help='insert 0–80 degree midpoints for a ladder run')
    a = p.parse_args()
    if a.sza and any(not 0 <= x <= 180 for x in a.sza):
        p.error('SZA must be between 0 and 180 degrees')
    szas = [int(x) if x.is_integer() else x for x in a.sza] if a.sza else None
    if a.step == 'run':
        a.out.mkdir(parents=True, exist_ok=True)
        run_case(a, szas)
        return 0
    from case_stokes import judge_cases
    return judge_cases(a.out, a.case, a.smartg, a.reference, szas)


if __name__ == '__main__':
    sys.exit(main())
