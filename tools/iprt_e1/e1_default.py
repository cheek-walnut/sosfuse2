"""IPRT phase III case E1 with the default source iteration, the 49 shells given as homogeneous air layers.

  python tools/iprt_e1/e1_default.py run --out DIR [--settings default_settings.json] [--work DIR] [--source NPZ]
  python tools/iprt_e1/e1_default.py judge --out DIR --smartg iprt_phase3_e1.nc
  python tools/iprt_e1/e1_default.py judge --out DIR --reference mc_sza96.csv

`run` needs a CUDA device. It reads the official optical depth file through sosfuse2.atmosphere.iprt, builds the
state with sosfuse2.atmosphere.density.with_layers (120 km top, one wavelength, pure Rayleigh, black surface, observer
at the ground), solves the source once and evaluates pi L / E0 in the 324 directions of the case at SZA 93 and 96 deg.
It writes DIR/engine93.npz and DIR/engine96.npz (keys vza, az, piL, first, multiple), DIR/source.npz,
DIR/solve.json and DIR/settings_resolved_input.json. With --source the solve is skipped: the stored source of an
earlier run is queried again. Only query_n may differ from the settings that made the source; any other difference
stops with E_E1_SOURCE.

`judge` scores SZA 93 deg against the SMART-G result file with the four limits of e1_layered.py and prints one JSON
report. The exit status is 0 for PASS, 1 for FAIL and 2 when the inputs are incomplete (UNDECIDED), which includes a
reference file that is not the published one (SHA-256): nothing is scored then. With --reference it scores SZA 96 deg
against the published backward Monte Carlo cells instead of the stored SMART-G values (docs/VALIDATION.md).
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from zipfile import BadZipFile
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e1_layered import ANTI, LIMITS, SMARTG_SHA256, UNIQUE, score, smartg  # noqa: E402

EDGES = np.r_[np.arange(26), np.arange(27.5, 50.1, 2.5), np.arange(55, 121, 5)]
TAU_TOTAL = 0.221504345734962
SZAS = (93, 96)
MC_SHA256 = 'f7eb986d609a76af6ea9c50e3b17fa2b68483db20d74a23e67cbdbe55063a864'
MC_SE_MAX = 0.002
SIMULTANEOUS_C = 3.784


def shells():
    """(boundaries in km, vertical optical depth per shell) of the official file, surface first."""
    from sosfuse2.atmosphere.iprt import fetch

    optical = np.loadtxt(fetch('tau_rayleigh_450nm_usstd.dat'))[::-1]
    edges, tau = optical[:, 0], optical[:-1, 1]
    if not np.array_equal(edges, EDGES):
        raise ValueError('E_E1_LAYERS: unexpected shell boundaries')
    return edges, tau


def layer_state():
    """Case E1 as an engine state: air per shell = optical depth / thickness / Rayleigh coefficient at 450 nm."""
    from sosfuse2.atmosphere import density
    from sosfuse2.atmosphere.rayleigh import coefficient

    edges, tau = shells()
    state = dict(id='iprt_e1', runnable=True, parameters=dict(
        aod550=0., angstrom=1., ssa=1., scale_height_km=1., g=0., ozone_du=0., albedo=0., stratosphere_tau550=0.,
        no2_du=0., o4=False), density=dict(density_profile='usstd76', ozone_profile='usstd76', rayleigh_column='usstd'))
    return density.with_layers(state, edges_km=edges, air=tau / np.diff(edges) / float(coefficient(450.)))


def configuration(settings, state, folder):
    from sosfuse2.solve.configuration import resolve_settings, settings_for

    raw = dict(settings, wavelengths=1, wavelengths_nm=[450.], spectral_mode='legacy', observer_km=0.,
               solar_elevation_deg=[-3., -6.], top_km=120)
    path = folder / 'settings_resolved_input.json'
    path.write_text(json.dumps(raw, indent=1) + '\n')
    return resolve_settings(settings_for(SimpleNamespace(reduced=False, settings_json=path)), state)


def create(settings, out, work, backend='cupy'):
    """Solver of the case and its checked inputs (wavelength, depolarization, polarization, column, absorbers)."""
    from sosfuse2.solve.build import create_configured

    state = layer_state()
    cfg = configuration(settings, state, out)
    shared = work / 'shared'
    shared.mkdir(parents=True, exist_ok=True)
    s, scope = create_configured(work / 'prepare', cfg, cfg['wavelengths_nm'], backend, state, geometry_cache=shared)
    lay = s.density_optics['layers']
    column = float(lay['air'] @ np.diff(lay['edges'])) * s.ext[0, 0]
    checks = dict(wavelength=s.wl.tolist() == [450.], depolarization=s.delta == .03, polarized=s.mode == 1,
                  absorbers=bool(np.all(s.ext[1:] == 0) and np.all(s.asca == 0)), stratosphere=getattr(s, 'strato', None) is None,
                  column=bool(np.isclose(column, TAU_TOTAL, rtol=1e-12, atol=0)), top=s.kernel.domain.top_km == 120.,
                  shells=len(lay['air']) == 49)
    if not all(checks.values()):
        raise RuntimeError('E_E1_INPUT: ' + ', '.join(k for k, v in checks.items() if not v))
    return s, scope, state, cfg, shared, dict(checks, rayleigh_tau=column)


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


def directions():
    vza, az = np.array(UNIQUE, dtype=float).T
    return vza, az


def run(out, settings_path, work, source=None):
    from sosfuse2.solve.ray_geometry_cpu import build_cells, ensure_column, host_geometry
    from sosfuse2.solve.source_iteration import Solver

    settings = json.loads(settings_path.read_text())
    start = perf_counter()
    s, scope, state, cfg, shared, inputs = create(settings, out, work)
    if source is None:
        geometry = host_geometry(s, scope, shared, layers=2)
        build_cells(geometry)
        ensure_column(geometry)
        geometry.s = s
        geometry.prepare()
        prepared = perf_counter()
        device_source, info = Solver(s, geometry).solve(max_eval=64, tolerance=cfg['anderson_tol'])
        host = s.kernel.host(device_source)
    else:
        host = load_source(source, s, cfg)
        prepared = perf_counter()
        info = dict(reused_source=str(source), reused_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    solved = perf_counter()
    field = np.zeros((*host.shape[:2], 2 * s.W), 'f4')
    field[..., ::2] = host
    vza, az = directions()
    digests = {}
    for sza in SZAS:
        first = np.pi * s.query(90 - sza, 90 - vza, az, field, first=True)[:, 0, 0] / s.solar[0]
        multiple = np.pi * s.query(90 - sza, 90 - vza, az, field, first=False)[:, 0, 0] / s.solar[0]
        if not np.isfinite(first + multiple).all() or np.any(first + multiple <= 0):
            raise RuntimeError('E_E1_RADIANCE: non-finite or non-positive radiance')
        path = out / f'engine{sza}.npz'
        np.savez_compressed(path, vza=vza, az=az, piL=first + multiple, first=first, multiple=multiple)
        digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    np.savez_compressed(out / 'source.npz', source=host, h=s.geo.h, chi=s.geo.chi, settings=np.array(source_settings(cfg, s)))
    log = s.kernel.launch_log
    record = dict(settings=settings, config=cfg, inputs=inputs, grid=[len(s.geo.h), len(s.geo.chi)],
                  query_n=s.geo.query_n, monitor_n=s.geo.monitor_n, flags=list(s.kernel.flags),
                  kernel_kinds=sorted(log.get('by_kind', {})), launch_log=log, metrics=s.kernel.metrics,
                  solve={k: v for k, v in info.items() if k != 'history'}, history=info.get('history'),
                  seconds=dict(prepare=prepared - start, source=solved - prepared, total=perf_counter() - start),
                  sha256=digests, pool_peaks=s.kernel.pool_peaks)
    (out / 'solve.json').write_text(json.dumps(record, indent=1, default=str) + '\n')
    print('E1_DEFAULT complete', json.dumps(dict(record['seconds'], grid=record['grid'], sha256=digests)), flush=True)


def load_engine(path):
    """piL of one output file in the order of UNIQUE; E_E1_OUTPUT when a direction is missing, repeated or not finite."""
    with np.load(path) as data:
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


def judge(out, reference):
    """Report and exit status (0 PASS, 1 FAIL, 2 UNDECIDED) of SZA 93 deg against SMART-G."""
    report = dict(limits_percent=LIMITS, directions=len(UNIQUE), sza=93, verdict='UNDECIDED')
    try:
        digest = hashlib.sha256(reference.read_bytes()).hexdigest()
        report.update(smartg_sha256=digest, smartg_is_published_file=digest == SMARTG_SHA256)
        if digest != SMARTG_SHA256:
            raise ValueError('E_E1_REFERENCE: not the published SMART-G file (SHA-256 differs); nothing is scored')
        engine_path = out / 'engine93.npz'
        report['engine_sha256'] = hashlib.sha256(engine_path.read_bytes()).hexdigest()
        engine = load_engine(engine_path)
        values = np.asarray(smartg(reference, 93), float)
        if values.shape != engine.shape or not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError('E_E1_REFERENCE: the reference needs 324 finite positive values')
        result = score(engine, values)
        report.update({'93': result, 'verdict': 'PASS' if result['passed'] else 'FAIL'})
    except (OSError, KeyError, ValueError, BadZipFile, ImportError, zlib.error, NotImplementedError) as exc:
        report['reason'] = f'E_E1_INPUT: {type(exc).__name__}: {exc}'
    print(json.dumps(report, indent=1, allow_nan=False))
    return dict(PASS=0, FAIL=1, UNDECIDED=2)[report['verdict']]


def mc_reference(path):
    """Load the published 96-degree cells in case order, checking the registered precision requirement."""
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['vza_deg', 'vaa_deg', 'pi_l_over_e0', 'se_pi_l_over_e0']:
            raise ValueError('E_E1_REFERENCE: unexpected MC columns')
        rows = list(reader)
    table = {}
    for row in rows:
        key = (float(row['vza_deg']), float(row['vaa_deg']))
        if key in table:
            raise ValueError('E_E1_REFERENCE: repeated MC direction')
        table[key] = (float(row['pi_l_over_e0']), float(row['se_pi_l_over_e0']))
    if len(rows) != 324 or set(table) != set(UNIQUE):
        raise ValueError('E_E1_REFERENCE: the 324 MC directions are required once each')
    values, se = np.asarray([table[k] for k in UNIQUE], dtype=float).T
    if (not np.isfinite(values).all() or not np.isfinite(se).all() or np.any(values <= 0)
            or np.any(se <= 0) or np.any(se / values > MC_SE_MAX)):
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


def judge_mc(out, reference):
    """Score SZA 96 against the registered MC reference; uncertainty reports do not change the verdict."""
    report = dict(limits_percent=LIMITS, directions=len(UNIQUE), sza=96, verdict='UNDECIDED')
    try:
        digest = hashlib.sha256(reference.read_bytes()).hexdigest()
        report.update(reference_sha256=digest, reference_is_published_file=digest == MC_SHA256)
        if digest != MC_SHA256:
            raise ValueError('E_E1_REFERENCE: not the published MC file (SHA-256 differs); nothing is scored')
        values, se = mc_reference(reference)
        engine_path = out / 'engine96.npz'
        report['engine_sha256'] = hashlib.sha256(engine_path.read_bytes()).hexdigest()
        engine = load_engine(engine_path)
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
        report.update({'96': result, 'verdict': 'PASS' if result['passed'] else 'FAIL'})
    except (OSError, KeyError, TypeError, ValueError, UnicodeError, csv.Error, BadZipFile, zlib.error,
            NotImplementedError) as exc:
        report['reason'] = f'E_E1_INPUT: {type(exc).__name__}: {exc}'
    print(json.dumps(report, indent=1, allow_nan=False))
    return dict(PASS=0, FAIL=1, UNDECIDED=2)[report['verdict']]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('step', choices=('run', 'judge'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--settings', type=Path, default=HERE / 'default_settings.json')
    p.add_argument('--work', type=Path, help='preparation and geometry cache folder (run; default DIR/work)')
    p.add_argument('--source', type=Path, help='source.npz of an earlier run on the same grid: query it again (run)')
    p.add_argument('--smartg', type=Path, help='SMART-G result file of case E1 (judge SZA 93)')
    p.add_argument('--reference', type=Path, help='published MC CSV (judge SZA 96)')
    a = p.parse_args()
    if a.step == 'run':
        a.out.mkdir(parents=True, exist_ok=True)
        run(a.out, a.settings, a.work or a.out / 'work', a.source)
        return 0
    if a.reference is not None and a.smartg is not None:
        p.error('E_E1_INPUT: choose either --smartg or --reference')
    if a.reference is not None:
        return judge_mc(a.out, a.reference)
    if a.smartg is None:
        p.error('E_E1_INPUT: judge needs --smartg or --reference')
    return judge(a.out, a.smartg)


if __name__ == '__main__':
    sys.exit(main())
