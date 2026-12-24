"""Compare the bundled clear_34 state across CUDA devices and arithmetic settings."""

import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

from sosfuse2.atmosphere import spectral
from sosfuse2.backends.device_profile import profiles
from sosfuse2.checks.reference_checks import differing_axes, table_axes
from sosfuse2.outputs.radiance_table import TABLE_AXES


ARMS = ('default', 'repeat', '00', '10', '01', '11')
FILES = ('iprt/tau_absorption_320nm_usstd.dat', 'iprt/tau_rayleigh_450nm_usstd.dat',
         'assets/o4_hitran2024_fine.json')
STATE = 'clear_34'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def installed_wheel(path):
    from sosfuse2 import __version__
    from sosfuse2.foundation import dependencies
    from sosfuse2.foundation.paths import PKG

    if path is None or md.version('sosfuse2') != __version__ or os.environ.get('PYTHONPATH'):
        raise ValueError(f'Supply the installed {__version__} wheel and unset PYTHONPATH')
    with zipfile.ZipFile(path) as archive:
        if f'sosfuse2-{__version__}.dist-info/METADATA' not in archive.namelist():
            raise ValueError('E_WHEEL_VERSION')
        members = [p for p in archive.namelist() if p.startswith('sosfuse2/') and not p.endswith('/')]
        if any(f'sosfuse2/{part}' not in members for part in dependencies.COMPILED_SOURCES):
            raise ValueError('E_WHEEL_CONTENTS')
        for name in members:
            if (PKG.parent / name).read_bytes() != archive.read(name):
                raise ValueError(f'E_WHEEL_INSTALL: {name}')
    return sha(path)


def run(out, inputs, pilot, wheel):
    out.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(('SOSFUSE2_', 'STRATO_'))}
    env.update(SOSFUSE2_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    record = {'state': STATE, 'pilot': pilot, 'inputs': {f: sha(inputs / f) for f in FILES},
              'numpy': np.__version__, 'python': sys.version.split()[0], 'arms': {}}
    if not pilot:
        import cupy as cp

        runtime = cp.cuda.runtime
        gpu = runtime.getDeviceProperties(runtime.getDevice())['name']
        versions = {name: md.version(name) for name in (
            'nvidia-cuda-nvrtc-cu12', 'nvidia-cuda-runtime-cu12', 'nvidia-cublas-cu12',
            'nvidia-cusolver-cu12', 'nvidia-cusparse-cu12', 'nvidia-nvjitlink-cu12')}
        record.update(model=gpu.decode() if isinstance(gpu, bytes) else gpu, wheel=installed_wheel(wheel),
                      cupy=cp.__version__, libraries=versions, runtime=runtime.runtimeGetVersion(),
                      driver=runtime.driverGetVersion())
    for arm in (('default',) if pilot else ARMS):
        target = out / arm
        target.mkdir()
        with tempfile.TemporaryDirectory(dir=target) as scratch:
            work = Path(scratch)
            for name in FILES:
                (work / name).parent.mkdir(exist_ok=True)
                shutil.copyfile(inputs / name, work / name)
            settings = dict(env, SOSFUSE2_WORK_ROOT=str(work), CUPY_CACHE_DIR=str(work / 'cupy'),
                            XDG_CACHE_HOME=str(work / 'cache'), CUDA_CACHE_PATH=str(work / 'driver'),
                            TMPDIR=str(work))
            cmd = [sys.executable, '-B', '-m', 'sosfuse2.jobs.run_state', '--id', STATE, '--work-root', str(work),
                   '--threads', '1', '--backend', 'numpy' if pilot else 'cupy']
            if arm in ('00', '01', '10', '11'):
                execution = dict(fmad=arm[0] == '1', fastmath=arm[1] == '1')
                (work / 'run.json').write_text(json.dumps(dict(run_file=1, execution=execution)))
                cmd += ['--settings-json', str(work / 'run.json')]
            if pilot:
                from sosfuse2.jobs.walkthrough import example_state

                # Small CLI exercise with one band, no ground reflection or aerosol layer.
                state = example_state()
                state['id'] = STATE
                state['parameters'].update(aod550=0., albedo=0., stratosphere_tau550=0.)
                grid = dict(spectral_mode='band', wavelengths=1, wavelengths_nm=[780.],
                            bin_edges_nm=[778., 782.], solar_elevation_deg=[-3., -6.], view_shape=[1, 1],
                            nphi=1, path_n=1, anderson_tol=.01)
                (work / 'states.json').write_text(json.dumps({'states': [state]}))
                (work / 'grid.json').write_text(json.dumps(grid))
                cmd += ['--states', str(work / 'states.json'), '--settings-json', str(work / 'grid.json')]
            with (target / 'solve.log').open('w') as log:
                subprocess.run(cmd, env=settings, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=265 if pilot else 3600)
            result = work / 'out' / STATE
            meta = json.loads((result / 'meta.json').read_text())
            solves = meta['source_solve']
            if isinstance(solves, dict):
                solves = [solves]
            if not meta['complete'] or not solves or not all(s['converged'] and all(s['converged']) for s in solves):
                raise ValueError(f'E_INCOMPLETE: {arm}')
            if not pilot and (meta['backend'] != 'cupy' or meta['shape'] != [25, 100, 180, 45]):
                raise ValueError(f'E_PRODUCTION_GRID: {arm}')
            profile = meta['kernel']['launch']['profile'] if not pilot else 'mac'
            defaults = profiles()[profile]['stage1_defaults']
            bits = ''.join(str(int(flag in defaults)) for flag in ('FMAD', 'FASTMATH'))
            record['arms'][arm] = {'profile': profile, 'resolved': bits if arm in ('default', 'repeat') else arm,
                                   'evaluations': [s['evaluations'] for s in solves]}
            shutil.copyfile(result / 'meta.json', target / 'meta.json')
            shutil.copyfile(result / 'table.npz', target / 'table.npz')
    (out / 'device.json').write_text(json.dumps(record, indent=2) + '\n')


def chromaticity(xyz):
    x, y, z = xyz.T
    den = x + 15 * y + 3 * z
    if np.any(den <= 0):
        raise ValueError('E_CHROMATICITY')
    return np.stack((4 * x / den, 9 * y / den), axis=-1)


def compare(reference, trial, rtol=1e-3):
    with np.load(reference / 'table.npz') as a, np.load(trial / 'table.npz') as b:
        ref, test = a['radiance'], b['radiance']
        axes = table_axes(a)
        if differing_axes(table_axes(b), axes, test.shape, ref.shape) or not ref.size:
            raise ValueError('E_GRID')
    if not np.isfinite(ref).all() or not np.isfinite(test).all():
        raise ValueError('E_NONFINITE')
    settings = [json.loads((p / 'meta.json').read_text())['settings'] for p in (reference, trial)]
    if settings[0] != settings[1]:
        raise ValueError('E_SETTINGS')
    weights = spectral.table_weights(settings[0]['spectral'], axes['wavelength_nm'])[0][:, :3]
    cw = np.broadcast_to(np.cos(np.deg2rad(axes['view_elevation_deg'].astype(float)))[:, None], ref.shape[1:3])
    rows, errors, masses = [], [], []
    sum_y2 = 0.
    for deg, r, t in zip(axes['solar_elevation_deg'], ref, test, strict=True):
        r, t = r.astype(float), t.astype(float)
        delta = np.abs(t - r)
        peak = np.abs(r).max()
        pos = np.unravel_index(delta.argmax(), r.shape)
        location = [float(axes[name][i]) for name, i in zip(TABLE_AXES[1:], pos, strict=True)]
        rows.append({'sun_deg': float(deg), 'max_abs': float(delta[pos]), 'peak_reference': float(peak),
                     'max_abs_over_peak': float(delta[pos] / peak) if peak else None, 'location': location,
                     'failed_cells': int(np.count_nonzero(delta > rtol * np.abs(r)))})
        xyz, candidate = r @ weights, t @ weights
        y = xyz[:, :, 1]
        mean_y = np.average(y, weights=cw)
        if mean_y <= 0:
            raise ValueError('E_DARK_ROW')
        mask = y >= 0.01 * mean_y
        mass = cw[mask]
        sum_y2 += np.sum(mass * ((candidate[:, :, 1][mask] - y[mask]) / y[mask]) ** 2)
        errors.append(np.linalg.norm(chromaticity(candidate[mask]) - chromaticity(xyz[mask]), axis=-1))
        masses.append(mass)
    uv, mass = np.concatenate(errors), np.concatenate(masses)
    order = np.argsort(uv)
    cdf = np.cumsum(mass[order])
    duv95 = float(uv[order[np.searchsorted(cdf, .95 * cdf[-1])]])
    rms = float(np.sqrt(sum_y2 / mass.sum()))
    return {'rows': rows, 'Y_rms_pct': 100 * rms, 'duv_p95': duv95, 'product_pass': rms <= .00122 and duv95 <= 2.9e-4,
            'radiance_pass': not any(row['failed_cells'] for row in rows)}


def judge(a, b, output):
    records = [json.loads((p / 'device.json').read_text()) for p in (a, b)]
    left, right = records
    for key in ('inputs', 'wheel', 'cupy', 'libraries', 'runtime', 'numpy', 'python', 'state'):
        if left.get(key) is None or left[key] != right.get(key):
            raise ValueError(f'E_INPUT_MISMATCH: {key}')
    if left['model'] == right['model'] or any(r['pilot'] or set(r['arms']) != set(ARMS) for r in records):
        raise ValueError('E_DEVICE_MATRIX')
    if left['arms']['default']['resolved'] == right['arms']['default']['resolved']:
        raise ValueError('E_IDENTICAL_ARITHMETIC_DEFAULTS')
    pairs = {}
    for label, path, rec in zip(('A', 'B'), (a, b), records, strict=True):
        native = rec['arms']['default']['resolved']
        if any(row['profile'] != rec['arms']['default']['profile'] for row in rec['arms'].values()):
            raise ValueError('E_PROFILE_CHANGED')
        for i, j in [('default', 'repeat'), ('00', '10'), ('00', '01'), ('00', '11'),
                     ('10', '11'), ('01', '11'), (native, 'default')]:
            pairs[f'{label}_{i}_{j}'] = compare(path / i, path / j, rtol=1e-5 if (i, j) == ('default', 'repeat') else 1e-3)
    for arm in ARMS:
        pairs[f'A_B_{arm}'] = compare(a / arm, b / arm)
    output.write_text(json.dumps(pairs, indent=2, allow_nan=False) + '\n')
    return all(p['radiance_pass'] and p['product_pass'] for p in pairs.values())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest='command', required=True)
    sample = cmds.add_parser('run')
    sample.add_argument('out', type=Path)
    sample.add_argument('inputs', type=Path)
    sample.add_argument('--wheel', type=Path, help='local wheel installed in this environment')
    sample.add_argument('--cpu-pilot', action='store_true')
    analysis = cmds.add_parser('judge')
    for name in ('gpu_a', 'gpu_b', 'output'):
        analysis.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == 'run':
        run(args.out.resolve(), args.inputs.resolve(), args.cpu_pilot, args.wheel)
    else:
        sys.exit(0 if judge(args.gpu_a, args.gpu_b, args.output) else 1)
