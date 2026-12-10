"""Ground-view Stokes output and component scores for the IPRT homogeneous-shell cases."""

import csv
import hashlib
import io
import json
from zipfile import BadZipFile
import zlib

import numpy as np

from e1_layered import ANTI, LIMITS, SMARTG_SHA256, UNIQUE

ANGLES = {'e1': (30, 60, 80, 87, 90, 93, 96), 'e2': (30, 60, 80, 87, 90)}
DAY_ANGLES = (30, 60, 80)
# Daytime chi spacings that run accepts, the ladder refines through and the judge scores.
DAY_STEPS_DEG = (5, 2.5, 1.25, .625, .3125)
# Daytime angles the registered rule left undecided: the judge reports their scores apart from the verdict.
UNDECIDED = {'e2': (80,)}
PUBLISHED = {'e1': SMARTG_SHA256, 'e2': 'f911966a55999a08324bcdc40f6e0dfa2efa9aa56c549926f5b9722e6db0e0b8'}


def query(s, field, sza, views):
    from sosfuse2.outputs.stokes import query_stokes

    values = query_stokes(s, field, [90 - sza], views, table_query=False)[0, :, 0]
    return values * (np.pi / s.solar[0])


def check_frame(s, field):
    # Rayleigh scattering of an unpolarized horizon Sun at signed azimuth +/-50 deg.
    views = np.array([[35., 50.], [35., -50.]])
    first = query(s, np.zeros_like(field), 90, views)
    el, az = np.deg2rad(views).T
    sx, sz, mu = -np.sin(el) * np.cos(az), -np.sin(az), np.cos(el) * np.cos(az)
    mix = (1 - s.delta) / (1 + s.delta / 2)
    denom = 1 + mu**2 + 4 * (1 - mix) / (3 * mix)
    expected = np.column_stack((sz**2 - sx**2, -2 * sx * sz)) / denom[:, None]
    np.testing.assert_allclose(first[:, 1:] / first[:, :1], expected, rtol=1e-3)
    total = query(s, field, 90, views)
    np.testing.assert_allclose(total[0], total[1] * [1, 1, -1], rtol=1e-3, atol=1e-7 * total[0, 0])


def write_stokes(out, s, field, sza, vza, vaa, first_i, multiple_i):
    # IPRT is clockwise. GMC uses the photon-frame transverse axis opposite to this
    # engine's x cross d. Reflect azimuth, then negate U (see the registration).
    views = np.column_stack((90 - vza, -vaa))
    first = query(s, np.zeros_like(field), sza, views)
    total = query(s, field, sza, views)
    first[:, 2] *= -1
    total[:, 2] *= -1
    np.testing.assert_allclose(total[:, 0], first_i + multiple_i, rtol=1e-3)
    np.testing.assert_allclose(first[:, 0], first_i, rtol=1e-3, atol=1e-10 * max(first_i))
    extra = {}
    if sza == 60:
        from sosfuse2.backends.numpy_reference import transport
        from sosfuse2.outputs.stokes import capture_views

        i = UNIQUE.index((60, 0))
        ray, = capture_views(s, 30, views[i:i+1])
        tensor = transport(ray, s.kernel.setup(s, ray['nq']), field, first=True)[0, 0]
        mirror = np.pi * np.array([tensor[0] + tensor[2], tensor[0] - tensor[2], -2 * tensor[3]])
        np.testing.assert_allclose(first[i] / mirror[0], mirror / mirror[0], rtol=1e-3, atol=1e-5)
        extra['forward_numpy_first'] = mirror
    path = out / f'stokes{sza}.npz'
    np.savez_compressed(path, vza=vza, az=vaa, I=total[:, 0], Q=total[:, 1], U=total[:, 2],
                        first=first, multiple=total - first, **extra)
    return path


def cells(vza, vaa, values):
    keys = list(zip(vza, vaa, strict=True))
    if len(keys) != len(UNIQUE) or set(keys) != set(UNIQUE):
        raise ValueError('E_IPRT_CELLS: need each of the 324 directions once')
    order = {k: i for i, k in enumerate(keys)}
    a = np.asarray(values, dtype=float)
    if a.shape != (len(UNIQUE), 3) or not np.isfinite(a).all() or np.any(a[:, 0] <= 0):
        raise ValueError('E_IPRT_STOKES: expected positive I and finite I,Q,U')
    return a[[order[k] for k in UNIQUE]]


def engine_cells(out, sza, data=None):
    """Engine I and the Stokes file's Q,U of one SZA; `data` maps file names to bytes verify_output already hashed."""
    from e1_default import load_engine

    data = data or {}
    engine, stokes = f'engine{sza}.npz', f'stokes{sza}.npz'
    intensity = load_engine(out / engine, data.get(engine))
    with np.load(io.BytesIO(data[stokes]) if stokes in data else out / stokes) as f:
        a = cells(f['vza'], f['az'], np.column_stack([f[k] for k in 'IQU']))
    if not np.allclose(intensity, a[:, 0], rtol=1e-3, atol=0):
        raise ValueError('E_IPRT_STOKES: scalar and meridian-frame intensities differ')
    a[:, 0] = intensity
    return a


def verify_output(out, case, sza, files=('engine', 'stokes'), data=None):
    """The run record of one output folder after checking the hashes of its files. When `data` is a dict, it receives
    the bytes that were hashed, so the caller scores exactly those bytes."""
    record = json.loads((out / 'solve.json').read_text())
    if not isinstance(record, dict):
        raise ValueError('E_IPRT_RUN: solve.json is not a JSON object')
    if record.get('status', 'complete') != 'complete':
        raise ValueError(record.get('reason', 'E_IPRT_RUN: incomplete solve'))
    wl = [450. if case == 'e1' else 320.]
    if record.get('case', case) != case or record['config']['wavelengths_nm'] != wl:
        raise ValueError('E_IPRT_RUN: case or wavelength differs')
    for prefix in files:
        name = f'{prefix}{sza}.npz'
        if name not in record.get('sha256', {}):
            raise ValueError(f'E_IPRT_RUN: {name} is not recorded in solve.json; '
                             'run this folder again with this release')
        raw = (out / name).read_bytes()
        if record['sha256'][name] != hashlib.sha256(raw).hexdigest():
            raise ValueError(f'E_IPRT_RUN: {name} differs from the recorded query')
        if data is not None:
            data[name] = raw
    return record


def scoring_source(out, case, sza, files=('engine', 'stokes'), data=None):
    day = sza < 85
    folder = out / 'day' if day and (out / 'day').is_dir() else out
    record = verify_output(folder, case, sza, files, data)
    step = record['config'].get('chi_day_step_deg')
    if (day and step not in DAY_STEPS_DEG) or (not day and step is not None):
        raise ValueError(f'E_IPRT_GRID: incompatible source for SZA {sza} (chi_day_step_deg={step})')
    path = folder / 'source.npz'
    if 'source_by_sza' in record:
        digest = record['source_by_sza'][str(sza)]
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'E_IPRT_RUN: source differs from the recorded query for SZA {sza}')
    else:
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    return folder, dict(source=str(path.relative_to(out)), sha256=digest, chi_day_step_deg=step)


def read_smartg(path, case, sza):
    """SMART-G I,Q,U cells of one SZA; `path` is the file's path or its bytes."""
    from e1_layered import _open

    with _open(path) as f:
        def axis(name):
            return list(f[f'{case}_{name}'][:])
        indices = [(axis('vza').index(v), axis('vaa').index(a)) for v, a in UNIQUE]
        plane = np.asarray(f[f'radiance_{case}'][axis('zout').index(0), axis('sza').index(sza),
                                                  axis('saa').index(0), :, :, :3])
        return cells(*zip(*UNIQUE), [plane[i, j] for i, j in indices])


def csv_cells(path, sza):
    """I,Q,U cells of one SZA from a Stokes CSV; `path` is the file's path or its bytes."""
    from e1_default import text_file

    with text_file(path) as f:
        reader = csv.DictReader(f)
        if not {'sza_deg', 'vza_deg', 'vaa_deg', 'I', 'Q', 'U'} <= set(reader.fieldnames or ()):
            raise ValueError('E_IPRT_CSV: need sza_deg,vza_deg,vaa_deg,I,Q,U in pi L/E0 units')
        rows = []
        for r in reader:
            if None in r:
                raise ValueError('E_IPRT_CSV: extra columns in data row')
            if float(r['sza_deg']) == sza:
                rows.append(r)
    return cells([float(r['vza_deg']) for r in rows], [float(r['vaa_deg']) for r in rows],
                 [[float(r[k]) for k in 'IQU'] for r in rows])


def statistics(residual, sza):
    ab = np.abs(residual)
    if not np.isfinite(ab).all():
        raise ValueError('E_IPRT_RESIDUAL: nonfinite comparison')
    i = int(ab.argmax())
    stats = dict(mean=float(residual.mean()), p95=float(np.percentile(ab, 95)),
                 maximum=float(ab[i]), anti=float(ab[ANTI].mean()))
    checks = {k: abs(stats[k]) <= limit for k, limit in LIMITS.items()}
    extra = {'forward_60_0': float(residual[UNIQUE.index((60, 0))])} if sza == 60 else {}
    return dict(stats, absolute_mean=abs(stats['mean']), worst_vza_vaa=UNIQUE[i], worst_signed=float(residual[i]),
                checks=checks, passed=all(checks.values()), **extra)


def reference_kind(path):
    from e1_default import MC_I_COLUMNS, MC_QU_COLUMNS, text_file

    with text_file(path) as f:
        header = next(csv.reader(f), [])
    for name, columns in [('intensity', MC_I_COLUMNS), ('polarization', MC_QU_COLUMNS)]:
        if header == ['vza_deg', 'vaa_deg', *columns]:
            return name
    if len(set(header)) == len(header) and {'sza_deg', 'vza_deg', 'vaa_deg', 'I', 'Q', 'U'} <= set(header):
        return 'stokes'
    raise ValueError('E_IPRT_CSV: unrecognized reference header')


def polarization_scores(path, engine, sza):
    from e1_default import MC_QU_COLUMNS, MC_SE_MAX, mc_columns

    q, sq, u, su, intensity, si = mc_columns(path, MC_QU_COLUMNS)
    if np.any(intensity <= 0) or np.any(np.minimum.reduce([sq, su, si]) < 0):
        raise ValueError('E_IPRT_REFERENCE: need positive MC intensity and nonnegative standard errors')
    if np.any(np.maximum(sq, su) / intensity > MC_SE_MAX):
        raise ValueError('E_IPRT_REFERENCE: polarization standard error exceeds 0.20% of MC intensity')
    return {k: statistics(100 * (value - ref) / intensity, sza)
            for k, value, ref in zip('QU', engine[:, 1:].T, (q, u))}


def e1_twilight_scores(engine, smartg, reference, kind, report):
    from e1_default import HERE, MC_SHA256, mc_reference

    scores = polarization_scores(reference, engine, 96) if kind == 'polarization' else {}
    if not smartg:
        if not scores:
            raise ValueError('E_IPRT_REFERENCE: E1 96 Q,U require a polarization MC CSV')
        return scores

    mc = reference if kind == 'intensity' else (HERE / 'mc_sza96.csv').read_bytes()
    digest = hashlib.sha256(mc).hexdigest()
    if digest != MC_SHA256:
        raise ValueError('E_IPRT_REFERENCE: E1 intensity MC SHA-256 differs')
    report['mc_sha256'] = digest
    intensity, _ = mc_reference(mc)
    scores['I'] = statistics(100 * (engine[:, 0] - intensity) / intensity, 96)

    ref = read_smartg(smartg, 'e1', 96)
    residual = 100 * (engine[:, 1:] - ref[:, 1:]) / ref[:, :1]
    report['informational_smartg_96'] = {k: statistics(r, 96) for k, r in zip('QU', residual.T)}
    return scores


def judge_cases(out, case, smartg, reference, szas):
    """Each input file is read once: the digests it reports and the scores come from the same bytes."""
    from e1_default import judge_mc

    report = dict(case=case, verdict='UNDECIDED', limits_percent=LIMITS, angles={}, source_by_sza={})
    try:
        kind = path = None
        if reference:
            path, reference = reference, reference.read_bytes()
            report['reference_sha256'] = hashlib.sha256(reference).hexdigest()
            kind = reference_kind(reference)
            if kind in ('intensity', 'polarization') and not smartg:
                szas = szas or [96]
                if len(szas) != 1:
                    raise ValueError('E_IPRT_REFERENCE: MC CSV describes one SZA')
                if kind == 'intensity':
                    return judge_mc(out, path, case, szas[0], snapshot=reference)
            report['reference_pinned'] = kind == 'intensity' and case == 'e1'
            if kind == 'polarization' and (case != 'e1' or 96 not in (szas or ANGLES[case])):
                raise ValueError('E_IPRT_REFERENCE: polarization MC is for E1 96 degrees')
        if smartg:
            smartg = smartg.read_bytes()
            digest = hashlib.sha256(smartg).hexdigest()
            if digest != PUBLISHED[case]:
                raise ValueError('E_IPRT_REFERENCE: SMART-G SHA-256 differs')
            report['smartg_sha256'] = digest
        if smartg and reference and not (case == 'e1' and 96 in (szas or ANGLES[case])
                                         and kind in ('intensity', 'polarization')):
            raise ValueError('E_IPRT_REFERENCE: use an E1 96 MC CSV alongside SMART-G')
        if not smartg and not reference:
            raise ValueError('E_IPRT_REFERENCE: missing reference')
        passed, decided = True, 0
        for sza in szas or ANGLES[case]:
            files = {}
            folder, origin = scoring_source(out, case, sza, data=files)
            report['source_by_sza'][str(sza)] = origin
            engine = engine_cells(folder, sza, files)
            if case == 'e1' and sza == 96:
                scores = e1_twilight_scores(engine, smartg, reference, kind, report)
            else:
                if reference and not smartg:
                    ref = csv_cells(reference, sza)
                elif smartg and sza in ANGLES[case]:
                    ref = read_smartg(smartg, case, sza)
                else:
                    raise ValueError('E_IPRT_REFERENCE: this SZA needs independent CSV cells')
                residual = 100 * (engine - ref) / ref[:, :1]
                scores = {k: statistics(r, sza) for k, r in zip('IQU', residual.T)}
            if sza in UNDECIDED.get(case, ()):
                report.setdefault('undecided_angles', {})[sza] = scores
                continue
            report['angles'][sza] = scores
            passed &= all(score['passed'] for score in scores.values())
            decided += 1
        if not decided:
            raise ValueError('E_IPRT_DAY_GRID: no decided angle selected; the daytime spacing of '
                             + ', '.join(f'SZA {s}' for s in UNDECIDED.get(case, ())) + ' did not converge')
        report['verdict'] = 'PASS' if passed else 'FAIL'
    except (OSError, EOFError, ImportError, BadZipFile, zlib.error, csv.Error, ValueError, IndexError, KeyError,
            TypeError) as exc:
        report['reason'] = f'{type(exc).__name__}: {exc}'
    print(json.dumps(report, indent=1, allow_nan=False))
    return {'PASS': 0, 'FAIL': 1, 'UNDECIDED': 2}[report['verdict']]
