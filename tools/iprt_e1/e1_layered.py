"""IPRT phase III case E1 with the opt-in homogeneous-shell solver, and its four registered limits against SMART-G.

  python tools/iprt_e1/e1_layered.py run --out DIR            solve on CUDA, write DIR/engine93.npz, engine96.npz, solve.json
  python tools/iprt_e1/e1_layered.py judge --out DIR --smartg iprt_phase3_e1.nc

`run` reads the official 49-shell optical depth file through sosfuse2.atmosphere.iprt (downloaded and checked once) and
the solver settings in settings.json next to this file. `judge` reads the SMART-G result file of case E1 (HDF5-based
NetCDF; needs h5py or netCDF4) and compares pi L / E0 at ground level in 324 directions (VZA 0-89 deg, VAA 0-180 deg in
10 deg steps, the zenith once) with r = engine / SMART-G - 1. The limits, in percent: |mean r| <= 0.20, linear 95th
percentile of |r| <= 0.50, largest |r| <= 1.00, mean |r| over the 24 antisolar horizon directions (VZA >= 78, VAA >= 150)
<= 0.50. See docs/VALIDATION.md, section "IPRT spherical test case E1". The exit status of `judge` is 0 when both
angles meet all four limits, 1 when one does not, and 2 (UNDECIDED, nothing scored) when the SMART-G file is not the
published one (SHA-256).
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
VZA = (0, 9, 18, 26, 34, 41, 48, 54, 60, 65, 70, 74, 78, 81, 84, 86, 88, 89)
UNIQUE = [(v, a) for v in VZA for a in range(0, 181, 10) if v or a == 0]
ANTI = np.array([v >= 78 and a >= 150 for v, a in UNIQUE])
LIMITS = dict(mean=0.20, p95=0.50, maximum=1.00, anti=0.50)
SMARTG_SHA256 = '59e2a36a869ddfc88ea70e9d767d5bbdd578638dbf8895144296480f2d5fb199'


def run(out):
    from sosfuse2.atmosphere.iprt import fetch
    from sosfuse2.solve.layered_observer import query
    from sosfuse2.solve.layered_rayleigh import solve_layers

    settings = json.loads((HERE / 'settings.json').read_text())
    optical = np.loadtxt(fetch('tau_rayleigh_450nm_usstd.dat'))[::-1]
    edges, tau = optical[:, 0], optical[:-1, 1]
    if not np.array_equal(edges, np.r_[np.arange(26), np.arange(27.5, 50.1, 2.5), np.arange(55, 121, 5)]):
        raise ValueError('E_E1_LAYERS: unexpected shell boundaries')
    h, chi = np.array(settings['heights_km']), np.array(settings['sza_grid_deg'])
    start = perf_counter()
    field, meta = solve_layers(edges, tau, h, chi, depolarization=0.03, **settings['source'])
    if not meta['converged']:
        raise RuntimeError(f"E_E1_NOT_CONVERGED: {meta['iterations'][-1]}")
    vza, vaa = np.array(UNIQUE, dtype=float).T
    for sza in (93, 96):
        first, multiple = query(edges, tau, h, chi, field, sza, vza, vaa, depolarization=0.03,
                                observer_km=0., path_order=settings['query_order'])
        np.savez_compressed(out / f'engine{sza}.npz', vza=vza, vaa=vaa, piL=np.pi * (first + multiple),
                            first=np.pi * first, multiple=np.pi * multiple)
    (out / 'solve.json').write_text(json.dumps(dict(source=meta, seconds=perf_counter() - start), indent=1) + '\n')


def _open(source):
    """The SMART-G result file at a path, or the same file from bytes already read."""
    try:
        import h5py
    except ImportError:
        import netCDF4
        if isinstance(source, bytes):
            return netCDF4.Dataset('smartg', 'r', memory=source)
        return netCDF4.Dataset(source, 'r')
    return h5py.File(io.BytesIO(source) if isinstance(source, bytes) else source, 'r')


def smartg(path, sza):
    """pi L / E0 of SMART-G at one solar zenith angle in case order; `path` is the file's path or its bytes."""
    with _open(path) as f:
        angles = [float(x) for x in np.asarray(f['e1_sza'][:])]
        values = np.asarray(f['radiance_e1'][0, angles.index(sza), 0, :, :, 0], dtype=float)
        vza, vaa = (np.asarray(f[name][:], dtype=float) for name in ('e1_vza', 'e1_vaa'))
    table = {(v, a): values[j, k] for j, v in enumerate(vza) for k, a in enumerate(vaa)}
    return np.array([table[float(v), float(a)] for v, a in UNIQUE])


def score(engine, reference):
    r = 100 * (np.asarray(engine) / np.asarray(reference) - 1)
    stats = dict(mean=float(r.mean()), p95=float(np.percentile(np.abs(r), 95, method='linear')),
                 maximum=float(np.abs(r).max()), anti=float(np.abs(r[ANTI]).mean()))
    checks = {name: abs(value) <= LIMITS[name] for name, value in stats.items()}
    return dict(stats, worst_vza_vaa=UNIQUE[int(np.abs(r).argmax())], checks=checks, passed=all(checks.values()))


def _load_engine(path):
    with np.load(path) as data:
        if not {'vza', 'vaa', 'piL'} <= set(data.files):
            raise ValueError(f'E_E1_OUTPUT: {path.name} needs vza, vaa and piL')
        vza, vaa = np.asarray(data['vza'], float), np.asarray(data['vaa'], float)
        values = np.asarray(data['piL'], float)
    if vza.ndim != 1 or vaa.ndim != 1 or values.ndim != 1 or not (len(vza) == len(vaa) == len(values)):
        raise ValueError(f'E_E1_OUTPUT: {path.name} needs equally sized one-dimensional vza, vaa and piL')
    keys = list(zip(vza.tolist(), vaa.tolist()))
    table = dict(zip(keys, values))
    wanted = [(float(v), float(a)) for v, a in UNIQUE]
    if len(keys) != len(wanted) or len(table) != len(wanted) or set(table) != set(wanted):
        raise ValueError(f'E_E1_OUTPUT: {path.name} must hold the {len(wanted)} directions of the case once each')
    return np.array([table[k] for k in wanted])


def judge(out, reference):
    snapshot = reference.read_bytes()  # the digest and both angles are read from these bytes
    digest = hashlib.sha256(snapshot).hexdigest()
    report = dict(limits_percent=LIMITS, directions=len(UNIQUE), smartg_sha256=digest,
                  smartg_is_published_file=digest == SMARTG_SHA256)
    if digest != SMARTG_SHA256:
        # As in e1_default.py: another file is not the registered reference, so nothing is scored.
        report.update(verdict='UNDECIDED',
                      reason='E_E1_REFERENCE: not the published SMART-G file (SHA-256 differs); nothing is scored')
        print(json.dumps(report, indent=1))
        return 2
    for sza in (93, 96):
        report[str(sza)] = score(_load_engine(out / f'engine{sza}.npz'), smartg(snapshot, sza))
    print(json.dumps(report, indent=1))
    return 0 if all(report[s]['passed'] for s in ('93', '96')) else 1


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('step', choices=('run', 'judge'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--smartg', type=Path, help='SMART-G result file of case E1 (judge)')
    a = p.parse_args()
    if a.step == 'run':
        a.out.mkdir(parents=True, exist_ok=True)
        run(a.out)
        return 0
    if a.smartg is None:
        p.error('judge needs --smartg')
    return judge(a.out, a.smartg)


if __name__ == '__main__':
    sys.exit(main())
