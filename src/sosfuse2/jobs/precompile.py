#!/usr/bin/env python3
"""Compile solver kernels in parallel to warm the deployment NVRTC cache.
The refracted_rays kernel compiles on first use, even when the settings enable refraction.

A new deployment otherwise compiles its kernels one after another inside the first state (setup
154 s with an empty cache against 12 s with a warm one, measured during development). Run it once
per deployment, e.g. while geometry is copied:

    eval "$(python -m sosfuse2.backends.flags_env C3)"
    SOSFUSE2_COMPILE_CACHE=<deployment>/caches/nvrtc python -B -m sosfuse2.jobs.precompile --jobs 8

Each worker opens its own CUDA context (CuPy loads the module after compiling). The kernels and options are the ones
source_solver.Kernel builds (raw_kernel, fl_project_kernel, strato_lut_kernel), so the cache entries are the ones a run hits.
STRATO is added for stratospheric states; density tables are a runtime pointer/mask, their node count a compile constant
(--profile-step-km selects the grid definitions). --W 1 warms the monochromatic
specializations without the FW15-only KSPLIT kernels. Use --no-strato
for C3_nostrato. Ray-range first light (LAUNCH_RAY_LIMIT + fl_project) is added when the device profile splits
launches (split profile) or SOSFUSE2_FL_PROJECT=1.
"""

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

# (first, phase, boundary) launched by a state: first light, ground, warm with boundary, observer/table queries.
SPECS = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0), (1, 2, 0), (0, 2, 0))


def one(job):
    name, flags, block_size, cache, L, W, step, *domain_arg = job
    from sosfuse2.foundation.top import Domain

    domain = domain_arg[0] if domain_arg else Domain(step_km=step)
    from sosfuse2.backends.compile_cache import configure

    configure(cache, 'cupy', block_size, honor_env=False)
    from sosfuse2.solve.source_solver import Kernel

    k = Kernel(1, backend='cupy', block_size=block_size, flags=flags, L=L, profile_step_km=step, domain=domain)
    started = time.perf_counter()
    if name == 'strato_lut_build':
        k.strato_lut_kernel(W)
    elif name == 'fl_project':
        k.raw_kernel(W, 1, 0, 0, ray_limit=True)
        k.fl_project_kernel(W, 0)
    elif name[0] == 'ksplit':
        _, split_mode, phase, boundary = name
        k.raw_kernel(15, 0, phase, boundary, variant='record')
        if split_mode == '1':
            k.raw_kernel(15, 0, phase, boundary, variant='prod')
        else:
            k.vprod_kernels(15, phase, boundary)
            k.vprod_plan_module().get_function('vp_blocks')
        if split_mode == '3' and phase == 0:
            k.raw_kernel(15, 0, 0, boundary, ray_limit=True, variant='slimray')
            k.slim_proj_kernel(15, boundary)
        else:
            k.raw_kernel(15, 0, phase, boundary, variant='slim')
    else:
        k.raw_kernel(W, *name)
    return str(name), time.perf_counter() - started


def resolve_inputs(a):
    """Resolve settings with the runner; explicitly conflicting CLI values are errors."""
    from sosfuse2.jobs.run_state import settings_for, SH_L
    from sosfuse2.foundation import top
    from sosfuse2.atmosphere import spectral

    raw = json.loads(a.settings_json.read_text()) if a.settings_json else {}
    cfg = settings_for(SimpleNamespace(reduced=False, settings_json=a.settings_json)) if a.settings_json else {}

    def choose(name, cli, setting, explicit, default):
        if cli is not None and explicit and cli != setting:
            raise ValueError(f'E_PRECOMPILE_CONFLICT: {name}: CLI {cli!r} disagrees with settings {setting!r}')
        return cli if cli is not None else setting if explicit else default

    L = choose('L', a.L, cfg.get('L'), 'L' in raw, SH_L)
    width_explicit = bool(set(raw) & ({'wavelengths', 'wavelengths_nm'} | set(spectral.KEYS)))
    width = 1 if cfg.get('wavelengths') == 1 else 15
    W = choose('W', a.W, width, width_explicit, 15)
    step = a.profile_step_km if a.profile_step_km is not None else 0.5
    domain = top.resolve(cfg, step)
    return L, W, step, domain


def parser():
    p = argparse.ArgumentParser(prog='python -m sosfuse2 precompile', description=__doc__.split('\n\n')[0])
    p.add_argument('--cache', default=os.environ.get('SOSFUSE2_COMPILE_CACHE', '').strip(),
                   help='NVRTC cache root (deployment)')
    p.add_argument(
        '--jobs',
        type=int,
        default=min(8, os.cpu_count() or 1),
        help='compiling processes (default: the cores, at most 8)',
    )
    p.add_argument(
        '--no-strato',
        action='store_true',
        help='leave out the STRATO kernels unless SOSFUSE2_KERNEL_FLAGS names STRATO (config C3_nostrato)',
    )
    p.add_argument('--settings-json', type=Path, help='run_state settings JSON; omitted selects the default boundary')
    p.add_argument(
        '--ray-limit',
        choices=('auto', 'on', 'off'),
        default='auto',
        help='ray-range first-light kernels; auto (default): when the device profile splits launches or '
        'SOSFUSE2_FL_PROJECT=1',
    )
    p.add_argument(
        '--L', type=int, choices=(16, 24, 32), default=None, help='SH order (default: run_state.SH_L)'
    )
    p.add_argument(
        '--profile-step-km',
        type=float,
        choices=(0.5, 0.25, 0.125),
        default=None,
        help='PROFILE node spacing of the states (density.profile_step_km); 0.5 = default kernels',
    )
    p.add_argument(
        '--W', type=int, choices=(1, 15), default=None, help='kernel wavelength width (default 15; 1: monochromatic)'
    )
    return p


def main():
    p = parser()
    a = p.parse_args()
    if not a.cache:
        p.error('E_PRECOMPILE: --cache or SOSFUSE2_COMPILE_CACHE required')
    from sosfuse2.solve.source_solver import default_flags, ksplit_setting
    from sosfuse2.backends.flags import resolve_config, deterministic
    mode = deterministic()
    L, W, step, domain = resolve_inputs(a)
    flags = resolve_config(set(default_flags()) | (set() if a.no_strato else {'STRATO'})).flags
    block_size = int(os.environ.get('SOSFUSE2_BLOCK_SIZE', '128'))
    ray = a.ray_limit == 'on'
    if a.ray_limit == 'auto':
        from sosfuse2.backends.device_profile import select, smi_device_name

        name = smi_device_name()
        ray = bool(select(name)[1]['launch_target_seconds']) or os.environ.get('SOSFUSE2_FL_PROJECT', '').strip() == '1'
    tail = (block_size, a.cache, L, W, step, domain)
    jobs = [(spec, flags) + tail for spec in SPECS]
    if resolve_config(flags, W=W).strato:
        jobs.append(('strato_lut_build', flags) + tail)
    if ray and resolve_config(flags, W=W).split_first:
        jobs.append(('fl_project', flags) + tail)
    # KSPLIT kernels are FW15 only (source_solver.Kernel.setup: ksplit_supported); W=1 states run the unsplit kernel.
    split_mode = ksplit_setting('cupy', flags, L, W)
    if W == 15 and split_mode in ('1', '2', '3'):
        jobs += [(('ksplit', split_mode, phase, boundary), flags) + tail for phase, boundary in ((0, 0), (0, 1), (1, 0))]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, a.jobs), mp_context=mp.get_context('spawn')) as pool:
        results = list(pool.map(one, jobs))
    print(
        'PRECOMPILE '
        + json.dumps(
            dict(
                wall_seconds=time.perf_counter() - started,
                jobs=a.jobs,
                kernels=dict(results),
                deterministic=mode,
                flags=list(flags),
                block_size=block_size,
                ray_limit=ray,
                L=L,
                W=W,
                profile_step_km=step,
                domain=domain.identity(),
            )
        ),
        flush=True,
    )


if __name__ == '__main__':
    main()
