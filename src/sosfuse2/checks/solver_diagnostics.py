#!/usr/bin/env python3
"""Solver self-test, validation and benchmark runs; tables for use come from run_state, not from here.

One of --selftest, --validate-mac, --benchmark, --iterate, --solve and --states selects the run. --selftest and
--validate-mac write validation.json and stop with E_VALIDATION_FAILED when a check fails. The other runs print a
report with their timings; --states repeats the run for the 40 states of states_v1.json, one folder per state. Files
are written only under the run folder (--work, default <work root>/run, which must lie inside the work root).
"""

import argparse
import gc
import json
import os
import sys
import threading
import time
from pathlib import Path

if __name__ == '__main__':
    sys.dont_write_bytecode = True
from sosfuse2.backends.flags import GROUND_FLUX, MOMENTS
from sosfuse2.foundation import paths
from sosfuse2.foundation.atomic_io import atomic_output, write_json as save
from sosfuse2.foundation.host_limits import monitor


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=('numpy', 'cupy'), default='numpy')
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument('--selftest', action='store_true')
    action.add_argument('--validate-mac', action='store_true')
    action.add_argument('--benchmark', action='store_true')
    action.add_argument('--iterate', action='store_true', help='one complete source apply, including Lambert boundary')
    action.add_argument('--solve', action='store_true')
    action.add_argument('--states', type=int, choices=(40,))
    p.add_argument('--full-source', type=Path, help='reference source NPZ for --validate-mac')
    p.add_argument('--grid', choices=('selftest', 'reduced', 'full'), default='full')
    p.add_argument('--wavelengths', choices=('550', '15'), default='15')
    p.add_argument('--block-size', type=int, choices=(32, 64, 128, 256), default=128)
    p.add_argument('--block-sizes', default='32,64,128,256', help='benchmark sweep only')
    p.add_argument(
        '--geometry-mode',
        choices=('endpoints', 'endpoints-2layer'),
        help='explicit selection of the ~0.87 GB endpoint-resident option; endpoints-2layer = common layer without scale height + per-height aerosol column',
    )
    p.add_argument('--ray-counts', default='10000,100000,full')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--max-eval', type=int, default=16)
    p.add_argument('--tolerance', type=float, default=0.005)
    p.add_argument('--rss-gb', type=float, help='default and ceiling from host_limits (default_rss_gb, rss_cap_gb)')
    p.add_argument(
        '--fixed-boxes', action='store_true', help='observer boxes via one fixed Bundle on the device source'
    )
    from sosfuse2.atmosphere.density import add_arguments

    add_arguments(p)
    p.add_argument('--work', type=Path, default=None, help='run folder (default: <work root>/run, SOSFUSE2_WORK_ROOT)')
    return p


def peak():
    from sosfuse2.foundation.host_limits import peak_rss_bytes

    return peak_rss_bytes()


def _time_prefix(solver, bundle, field, boundary, repeats):
    """Prime the kernel and record both CUDA event times and wall times on a fixed source."""
    kernel, state = solver.kernel, solver.s
    kernel.launch(bundle, state, field, phase=MOMENTS, boundary=boundary)
    kernel.sync()
    kernel_seconds, wall_seconds = [], []
    for _ in range(repeats):
        kernel.sync()
        started = time.perf_counter()
        kernel.launch(bundle, state, field, phase=MOMENTS, boundary=boundary, timed=True)
        kernel.sync()
        wall_seconds.append(time.perf_counter() - started)
        kernel_seconds.append(kernel.cuda_events[-1])
    return dict(
        rays=bundle.rays,
        cells=bundle.cells,
        block_size=kernel.block_size,
        CUDA_seconds=kernel_seconds,
        wall_seconds=wall_seconds,
        attributes=dict(kernel.attributes[str(state.W)]),
        geometry_bytes=bundle.bytes,
        scope='fixed-source fused transport+SH projection; exact ray prefix, ground boundary prepared outside timer',
    )


def _benchmark_prefixes(solver, field, args, output):
    """Keep the prepared ground boundary outside the timing loop, even when sweeping block sizes."""
    geometry, state = solver.geometry, solver.s
    blocks = [int(value) for value in args.block_sizes.split(',')]
    if any(block not in (32, 64, 128, 256) for block in blocks):
        raise ValueError('E_BLOCK_SIZE: sweep uses 32,64,128,256')
    _, flux = geometry.evaluate(state, field, phase=GROUND_FLUX, ground_only=True)
    boundary = flux + solver.first_flux[: len(state.geo.chi)]
    ray_counts = [geometry.bundle.rays if v == 'full' else int(v) for v in args.ray_counts.split(',')]
    previous = solver.kernel.block_size
    records = []
    try:
        for block in blocks:
            solver.kernel.block_size = block
            for ray_count in ray_counts:
                bundle = geometry.prefix(ray_count)
                record = _time_prefix(solver, bundle, field, boundary, args.repeats)
                records.append(record)
                save(output / 'benchmark_progress.json', records)
                best = min(record['CUDA_seconds'])
                print(f'SOSFUSE BENCH rays={bundle.rays} block={block} CUDA_s={best:.6f}', flush=True)
    finally:
        solver.kernel.block_size = previous
    return records


def _exercise(solver, args, output):
    """Run the requested operator. solve() allocates its own first iterate."""
    from sosfuse2.foundation.harmonics import source_shape

    if args.solve or args.states:
        return solver.solve(args.max_eval, args.tolerance)

    # An untimed nonzero seed includes all direct/ground illumination and geometry upload.
    field = solver.apply(solver.xp.zeros(source_shape(solver.s), 'f4'))
    if args.iterate:
        return field, dict(evaluations=1)

    records = _benchmark_prefixes(solver, field, args, output) if args.grid == 'full' else []
    complete = []
    for _ in range(args.repeats):
        solver.kernel.sync()
        started = time.perf_counter()
        solver.apply(field)
        solver.kernel.sync()
        complete.append(time.perf_counter() - started)
    return field, dict(
        prefix_benchmarks=records,
        complete_apply_seconds=complete,
        scope='complete operator: ground transport+full transport+SH projection+source scaling; warm first light/geometry',
    )


def _device_report(kernel, total):
    xp = kernel.xp
    pool = xp.get_default_memory_pool()
    runtime = xp.cuda.runtime
    props = runtime.getDeviceProperties(runtime.getDevice())
    name = props['name']
    return dict(
        VRAM=dict(
            total_bytes=int(total),
            used_pool_bytes=int(pool.used_bytes()),
            reserved_pool_bytes=int(pool.total_bytes()),
            sampled_peaks=kernel.pool_peaks,
        ),
        device=dict(
            name=name.decode() if isinstance(name, bytes) else str(name),
            compute_capability=[int(props['major']), int(props['minor'])],
            CUDA_runtime=int(runtime.runtimeGetVersion()),
            CuPy=xp.__version__,
        ),
    )


def probe_state(args, output, wavelengths, state=None, cache=None, *, settings=None):
    from dataclasses import replace
    import numpy as np
    from sosfuse2.atmosphere.density import metadata, with_options
    from sosfuse2.atmosphere.stratosphere import computed_metadata
    from sosfuse2.foundation.timers import TIMERS
    from sosfuse2.solve.ray_geometry import ResidentGeometry, TwoLayerGeometry, create, normal_state
    from sosfuse2.solve.endpoint_cells import TransientGeometry
    from sosfuse2.solve.solver_settings import SolverSettings
    from sosfuse2.solve.source_iteration import Solver

    if settings is None:
        settings = SolverSettings()
        if args.benchmark:
            settings = replace(settings, transport=replace(settings.transport, ksplit_fallback=False))
    TIMERS.reset()
    state = with_options(normal_state() if state is None else state, args)
    started = time.perf_counter()
    s, scope, grid_settings = create(
        output / 'prepare', args.grid, wavelengths, args.backend, args.block_size, state, settings=settings
    )
    xp = s.kernel.xp
    if xp is not np:
        from sosfuse2.backends.device_profile import apply_pool_limit

        apply_pool_limit(xp, s.kernel.device_settings)
        _, total = xp.cuda.runtime.memGetInfo()
    resident = TwoLayerGeometry if args.geometry_mode == 'endpoints-2layer' else ResidentGeometry
    geometry = resident(s, scope, cache or output / 'geometry') if args.grid == 'full' else TransientGeometry(s, scope)
    solver = Solver(s, geometry, fixed_boxes=args.fixed_boxes)
    field, stats = _exercise(solver, args, output)
    with atomic_output(output / 'source.npz') as stream:
        np.savez_compressed(stream, source=s.kernel.host(field), h=s.geo.h, chi=s.geo.chi, wavelength_nm=s.wl)

    report = dict(
        backend=args.backend,
        settings=grid_settings,
        state=s.fuse_state['id'],
        solve=stats,
        timings=solver.timings,
        geometry=geometry.stats,
        kernel_attributes=s.kernel.attributes,
        kernel_work=s.kernel.metrics,
        peak_rss_bytes=peak(),
        seconds=time.perf_counter() - started,
        physics='polarized Rayleigh + fully depolarizing tropospheric HG + scalar Mie stratosphere + ozone + Lambert',
        **computed_metadata(s.fuse_state, getattr(s, 'strato', None)),
    )
    report['density'] = metadata(s)
    if xp is not np:
        report.update(_device_report(s.kernel, total))
    timing_path = output / f'timings-{time.time_ns()}.json'
    report['timing_file'] = timing_path.name
    save(output / 'benchmark.json', report)
    TIMERS.write(
        timing_path,
        dict(
            state=s.fuse_state['id'],
            scope='stage timers; setup_seconds = first_light_total (includes geometry prepare)',
        ),
    )
    return report


def main(argv=None):
    from ..foundation.host_limits import THREAD_ENV

    for key in THREAD_ENV:
        os.environ.setdefault(key, os.environ.get('OMP_NUM_THREADS', str(os.cpu_count() or 1)))
    args = parser().parse_args(argv)
    output = (args.work or paths.work_root() / 'run').resolve()
    # sosfuse2 public split: run folders live under the work root (SOSFUSE2_WORK_ROOT or the XDG cache), never inside the package
    roots = [paths.work_root()]
    if not any(output == r or r in output.parents for r in roots):
        raise ValueError(f'E_OUTPUT_ROOT: work must be inside the work root {roots[0]}')
    from sosfuse2.foundation.host_limits import default_rss_gb, rss_cap_gb

    if args.rss_gb is None:
        args.rss_gb = default_rss_gb(1)
    if not 0 < args.rss_gb <= rss_cap_gb():
        raise ValueError('E_RSS_BUDGET: require 0<RSS<=%g GB on this host' % rss_cap_gb())
    if args.repeats < 1 or args.max_eval < 2:
        raise ValueError('E_ITERATIONS: repeats>=1 and max-eval>=2')
    if args.tolerance != 0.005:
        raise ValueError('E_CONVERGENCE_TOL: fixed source/observer tolerance is 0.5%')
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('CUPY_CACHE_DIR', str(output / 'nvrtc_cache'))
    os.environ['CUDA_CACHE_PATH'] = str(output / 'cuda_driver_cache')
    environ = dict(os.environ)
    if args.benchmark:
        environ.setdefault('SOSFUSE2_KSPLIT_FALLBACK', '0')
    stop = threading.Event()
    threading.Thread(target=monitor, args=(stop, args.rss_gb * 1e9), daemon=True).start()
    tt = time.perf_counter()
    try:
        if args.selftest or args.validate_mac:
            from sosfuse2.atmosphere.density import LEGACY, with_options

            if any(getattr(args, k, None) is not None for k in LEGACY):
                with_options({}, args)
            if any(getattr(args, k, None) not in (None, v) for k, v in LEGACY.items()):
                raise ValueError(
                    'E_PROFILE_VALIDATION: selftest and validate-mac require the exp8/triangle/keep configuration; '
                    'run enabled density profiles through jobs/run_state.py or checks/reference_checks.py'
                )
            from sosfuse2.checks.validate import validate
            from sosfuse2.solve.solver_settings import SolverSettings

            if args.validate_mac and args.backend != 'numpy':
                raise ValueError('E_MAC_BACKEND: Mac final checkpoint uses numpy')
            solver_settings = SolverSettings.from_environment(environ)
            report = validate(
                output,
                args.backend,
                full=args.validate_mac,
                block_size=args.block_size,
                full_source=args.full_source,
                settings=solver_settings,
                environ=environ,
            )
            report.update(peak_rss_bytes=peak(), seconds=time.perf_counter() - tt)
            save(output / 'validation.json', report)
            print(json.dumps(report, indent=2), flush=True)
            if not report['pass']:
                raise RuntimeError('E_VALIDATION_FAILED: inspect validation.json')
            return
        if sys.platform == 'darwin' and args.grid == 'full':
            raise ValueError('E_MAC_FULL: full benchmarks and solves require a CUDA device')
        if args.backend != 'cupy' and args.grid == 'full':
            raise ValueError('E_FULL_BACKEND: full work requires cupy')
        import numpy as np

        wavelengths = [550.0] if args.wavelengths == '550' else (360 + (np.arange(15) + 0.5) * 470 / 15).tolist()
        if args.grid == 'full' and args.geometry_mode is None:
            raise ValueError(
                'E_GEOMETRY_SELECTION: choose --geometry-mode endpoints only after reviewing the ~0.87 GB geometry budget'
            )
        from sosfuse2.solve.solver_settings import SolverSettings

        solver_settings = SolverSettings.from_environment(environ)
        if args.states:
            if args.grid != 'full' or args.wavelengths != '15':
                raise ValueError('E_STATES_GRID: 40 states require full grid and 15 wavelengths')
            states = json.loads((paths.ASSETS / 'states_v1.json').read_text())['states']
            reports = []
            for state in states:
                target = output / state['id']
                target.mkdir(exist_ok=True)
                report = probe_state(
                    args, target, wavelengths, state, output / 'geometry_cache', settings=solver_settings
                )
                reports.append(report)
                save(output / 'states_progress.json', reports)
                gc.collect()
                import cupy

                cupy.get_default_memory_pool().free_all_blocks()
            report = dict(states=reports, seconds=time.perf_counter() - tt, peak_rss_bytes=peak())
            save(output / 'states.json', report)
        else:
            report = probe_state(args, output, wavelengths, settings=solver_settings)
        print(json.dumps(report, indent=2), flush=True)
    finally:
        stop.set()


if __name__ == '__main__':
    main()
