"""Time one clear_34 wavelength chunk before and after a CUDA edit."""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from contextlib import nullcontext, redirect_stdout
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from sosfuse2.asset_tools.prepare_minor_absorbers import prepare
from sosfuse2.atmosphere import minor_absorbers
from sosfuse2.backends import device_profile
from sosfuse2.backends.flags import GROUND_FLUX
from sosfuse2.checks.reference_compare import RTOL
from sosfuse2.foundation import dependencies, paths
from sosfuse2.foundation.atomic_io import atomic_output
from sosfuse2.foundation.harmonics import source_shape
from sosfuse2.jobs import run_options
from sosfuse2.jobs.geometry_lease import register_geometry, release_geometry
from sosfuse2.jobs.pipeline_tables import captured_queries
from sosfuse2.jobs.run_inputs import create_cached
from sosfuse2.outputs.radiance_table import view_axes
from sosfuse2.solve import configuration
from sosfuse2.solve.build import create_configured
from sosfuse2.solve.bundle_queries import launch_query, state_bundle
from sosfuse2.solve.ray_geometry_cpu import prepare_cache
from sosfuse2.solve.solver_settings import SolverSettings
from sosfuse2.solve.source_iteration import Solver


def check_settings(before, now):
    for key in sorted(before.keys() | now.keys()):
        if key not in before or key not in now or before[key] != now[key]:
            raise SystemExit(f'Cannot compare: {key} changed. Run with --rebase to replace the baseline.')


def inputs(cp, root):
    if not minor_absorbers.o4_path().is_file():
        print('Preparing O4 data from HITRAN...', file=sys.stderr)
        prepare(download=True)
    parser = run_options.build_parser(description=__doc__)
    args = parser.parse_args(['--backend', 'cupy', '--id', 'clear_34', '--work-root', str(root),
                              '--column-cache', str(root / 'columns')])
    environ = dict(os.environ)
    args = run_options.prepare(args, parser, environ)
    os.environ['SOSFUSE2_STATE_ID'] = environ['SOSFUSE2_STATE_ID']
    options = SolverSettings.from_environment(environ)
    state, cfg = configuration.state_settings(args, settings=options)
    waves = configuration.wavelength_chunks(cfg['wavelengths_nm'])[0]
    name = device_profile.cuda_device_name(cp)
    runtime = cp.cuda.runtime
    # The CUDA API version alone can stay unchanged across driver updates.
    version = Path('/proc/driver/nvidia/version')
    driver = version.read_text().splitlines()[0] if version.is_file() else None
    settings = dict(GPU=name, driver=driver, driver_api=runtime.driverGetVersion(), runtime=runtime.runtimeGetVersion(),
                    optics=minor_absorbers.hashes(), nvrtc=cp.cuda.nvrtc.getVersion(),
                    cupy=cp.__version__, profile=device_profile.select(name, options.device)[1], state=state, grid=cfg,
                    wavelengths=waves, environment=configuration.numerical_record('try_kernel', environ, options.columns))
    return args, options, json.loads(json.dumps(settings))


class Profile:
    """Use launch events directly, adding event pairs only inside grouped launches."""

    def __init__(self, kernel):
        self.budget = kernel.budget
        self.cuda = kernel.xp.cuda
        self.events = []
        self.fused_files = defaultdict(set)
        self.budget.profile_entry = self.wrap

    def wrap(self, name, raw):
        def launch(*args, **kwargs):
            start, end = self.cuda.Event(), self.cuda.Event()
            start.record()
            raw(*args, **kwargs)
            end.record()
            self.events.append((name, start, end))
        return launch

    def collect(self, stage, times, ranges):
        log = self.budget.launch_log['ranges']
        for kind, name, start, units, seconds, options in log:
            # Both implementations can contribute to the same view row.
            if name == 'sos_fused':
                file = 'first_light.cu' if '-DFAST_FIRST' in options else 'fused_transport.cu'
                self.fused_files[stage].add(file)
            ranges.append([stage, kind, name, start, units])
            # Direct and angular groups are broken down below. Never count them twice.
            if not kind.endswith(('_direct', '_angular')):
                times[stage + '/' + name] += 1000 * seconds
        for name, start, end in self.events:
            ranges.append([stage, name])
            times[stage + '/' + name] += self.cuda.get_elapsed_time(start, end)
        log.clear()
        self.events.clear()


def measure(solver, query, baseline, repeat):
    s, geometry, kernel = solver.s, solver.geometry, solver.kernel
    xp = kernel.xp
    zero = xp.zeros(source_shape(s), 'f4')
    solver.initialize()
    # One apply from zero supplies a nonzero input. Reuse those exact bytes after edits.
    field = xp.asarray(baseline['source']) if baseline else solver.apply(zero)
    observe = partial(launch_query, s, field, bundle=query, table_query=True)
    solver.apply(field)
    observe(True)
    observe(False)
    observations = kernel.budget.freeze_sizing(baseline.get('sizing'))
    profile = Profile(kernel)
    samples, expected = [], baseline.get('ranges')
    for _ in range(repeat):
        times, ranges = defaultdict(float), []
        first, first_flux = geometry.evaluate(s, zero, first=True)
        profile.collect('first', times, ranges)
        _, ground = geometry.evaluate(s, field, phase=GROUND_FLUX, ground_only=True)
        profile.collect('ground', times, ranges)
        warm, flux = geometry.evaluate(s, field, boundary=ground + first_flux[:len(s.geo.chi)])
        profile.collect('warm', times, ranges)
        direct, scattered = observe(True), observe(False)
        profile.collect('view', times, ranges)
        if expected is None:
            expected = ranges
        check_settings({'launch ranges': expected}, {'launch ranges': ranges})
        samples.append(dict(times))
    outputs = dict(first=kernel.host(first), first_flux=kernel.host(first_flux), ground=kernel.host(ground),
                   warm=kernel.host(warm), warm_flux=kernel.host(flux), view=direct, view_scattered=scattered)
    return dict(sizing=observations, ranges=expected, samples=samples), outputs, field, profile.fused_files


def run(cp, args, options, settings, baseline, repeat):
    state, cfg, cache = settings['state'], settings['grid'], args.geometry_cache
    device_profile.apply_pool_limit(cp, options.device)
    create = partial(create_configured, args.work_root / 'prepare', cfg, settings['wavelengths'],
                     'cupy', state, args.block_size, geometry_cache=cache)
    s, scope = create_cached(state, create, options)
    geometry = register_geometry(s, scope, cache, layers=2)
    try:
        prepare_cache(geometry, cache)
        geometry.s = s
        geometry.prepare()
        solver = Solver(s, geometry)
        ee, aa = np.meshgrid(*view_axes(cfg['view_shape']), indexing='ij')
        packs, = captured_queries(s, [-6.], [0], ee, aa, np.empty(0, 'f4'))
        return measure(solver, state_bundle(s, packs, args.group), baseline, repeat)
    finally:
        release_geometry(cache, geometry.cache, True, keep=True)


def stats(samples):
    mid = median(samples)
    return mid, median(abs(t - mid) for t in samples)


# Separate runs of the same kernel differed by up to 1.2 % on an idle GPU.
SMALLEST_CHANGE = 0.02


def change(before, now):
    old, a = stats(before)
    new, b = stats(now)
    verdict = 'no difference' if abs(new - old) <= max(a + b, SMALLEST_CHANGE * old) else 'faster' if new < old else 'slower'
    percent = f'{(new / old - 1):+.1%}' if old else 'n/a'
    return f'{old:9.3f} ms {new:9.3f} ms {percent:>8}', verdict


def compare(reference, outputs):
    """Largest error of each stage, relative to the largest component of the same cell or ray and wavelength.

    A polarization component can cross zero, where an error relative to itself would flag harmless rounding.
    """
    errors = {}
    for key, actual in outputs.items():
        ref, stage = reference[key], key.split('_')[0]
        error = np.inf
        if actual.shape == ref.shape and np.isfinite(actual).all():
            scale = np.abs(ref)
            if ref.ndim == 3:  # rays end with four Stokes components, moments keep components in the middle
                scale = scale.max(axis=-1 if stage == 'view' else 1, keepdims=True)
            scale = np.maximum(scale, 1e-12 * scale.max())
            error = float(np.max(np.abs(actual - ref) / np.where(scale > 0, scale, 1)))
        previous, _ = errors.get(stage, (0., True))
        errors[stage] = max(previous, error), max(previous, error) <= RTOL
    return errors


def entry_locations():
    """Find CUDA entry definitions in the current checkout after each edit."""
    entry = re.compile(r'__global__\s+void\s+(?:(?:__launch_bounds__\([^)]*\)|SOS_LAUNCH_BOUNDS)\s+)?(\w+)\s*\(')
    locations = defaultdict(dict)
    for part in (*dependencies.CUDA_KERNELS, dependencies.VISITOR_CUDA_SOURCE):
        file = os.path.relpath(part, 'backends/kernel')
        text = (paths.PKG / part).read_text(encoding='utf-8')
        for match in entry.finditer(text):
            line = text.count('\n', 0, match.start(1)) + 1
            locations[match[1]][file] = line
    return locations


def report(before, now, errors, only, fused_files=None):
    names = sorted(now[0], key=lambda k: -median(row[k] for row in now))
    if only:
        names = [k for k in names if k == only or k.split('/')[1] == only]
    if not names:
        raise SystemExit(f'No launch named {only}. Available: {", ".join(now[0])}')
    header = '      before          now   change   relative error (stage)' if before else '      median   jitter'
    locations = entry_locations()
    print('Source files in src/sosfuse2/backends/kernel/')
    print(f'{"stage/kernel":<37} {header}')
    for name in names:
        current = [row[name] for row in now]
        stage, kernel = name.split('/')
        sources = locations[kernel]
        files = fused_files[stage] if kernel == 'sos_fused' and fused_files else sources
        location = ', '.join(f'{file}:{sources[file]}' for file in sorted(files) if file in sources)
        if not before:
            mid, noise = stats(current)
            print(f'{name:<37} {mid:9.3f} ms   MAD {noise:.3f} ms   {location}')
            continue
        row, speed = change([t[name] for t in before], current)
        error, ok = errors[stage]
        print(f'{name:<37} {row}  {error:10.2e}  {"ok" if ok else "FAIL"}  {speed:<13}  {location}')
    if not before:
        return True

    def total(rows):
        return [sum(t[k] for k in names) for t in rows]

    _, speed = change(total(before), total(now))
    failed = [k for k, (_, ok) in errors.items() if not ok]
    result = 'outside tolerance in ' + ', '.join(failed) if failed else 'all outputs within tolerance'
    print(f'{speed.capitalize()}{", but " if failed and speed == "faster" else ", "}{result}.')
    return not failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebase', action='store_true', help='replace the saved baseline')
    parser.add_argument('--repeat', type=int, default=3, help='timed passes after warm-up (default 3)')
    parser.add_argument('--only', help='show one kernel name or stage/kernel, still check all outputs')
    options = parser.parse_args()
    if options.repeat < 1:
        parser.error('--repeat must be positive')
    try:
        import cupy as cp
        available = cp.is_available()
    except (ImportError, OSError, RuntimeError):
        available = False
    if not available:
        raise SystemExit('This needs an NVIDIA GPU and CuPy (pip install -e ".[gpu]"). Without a GPU, see '
                         '"Try a producer change" in src/sosfuse2/backends/kernel/README.md for a check on the CPU.')

    root = paths.work_root() / 'try_kernel'
    root.mkdir(exist_ok=True)
    path = root / 'baseline.npz'
    print('Preparing clear_34 and warming up...', flush=True)
    saved = np.load(path) if path.exists() and not options.rebase else nullcontext()
    with saved as data, (root / 'run.log').open('w') as log, redirect_stdout(log):
        args, solver_settings, settings = inputs(cp, root)
        baseline = {}
        if data is not None:
            baseline = json.loads(str(data['metadata']))
            check_settings(baseline['settings'], settings)
            baseline['source'] = data['source']
        try:
            current, outputs, field, fused_files = run(cp, args, solver_settings, settings, baseline, options.repeat)
        except cp.cuda.compiler.CompileException as error:
            # The note maps compiler line numbers back to the .cu files.
            raise SystemExit('\n'.join([error.get_message(), *getattr(error, '__notes__', ())])) from None
        if baseline:
            errors = compare(data, outputs)
    if baseline:
        return 0 if report(baseline['samples'], current['samples'], errors, options.only, fused_files) else 1
    source = cp.asnumpy(field)
    if not all(np.isfinite(a).all() for a in (*outputs.values(), source)):
        raise SystemExit('Nonfinite output. Baseline not saved.')
    report(None, current['samples'], {}, options.only, fused_files)
    with atomic_output(path) as stream:
        np.savez(stream, metadata=json.dumps(dict(current, settings=settings)), source=source, **outputs)
    print(f'Baseline saved in {path}. Edit a kernel and run again.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
