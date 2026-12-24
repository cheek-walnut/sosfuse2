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
launches (split profile), or with launch_cells or SOSFUSE2_FL_PROJECT=1. Fast first light has two programs, with
the angular table of ground light and without it; both are compiled, because the table needs memory at run time.
ground_sh adds the first-light
kernels of that ground order.
"""

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

from sosfuse2.backends.transport_settings import Transport
from sosfuse2.backends.flags import GROUND_FLUX, MOMENTS, QUERY, ksplit_request, resolve_config
from sosfuse2.backends.flags_env import read_execution
from sosfuse2.backends.sh_layout import FastTransport
from sosfuse2.foundation import run_file, top
from sosfuse2.solve.solver_settings import SolverSettings

# (first, phase, boundary) launched by a state: first light, ground, warm with boundary, observer/table queries.
SPECS = (
    (1, MOMENTS, 0),
    (0, GROUND_FLUX, 0),
    (0, MOMENTS, 1),
    (0, MOMENTS, 0),
    (1, QUERY, 0),
    (0, QUERY, 0),
)


class CompileJob(NamedTuple):
    """All inputs for one worker. Only the worker creates a CUDA context."""

    name: str | tuple
    settings: SolverSettings
    block_size: int
    cache: str
    L: int
    W: int
    step: float
    domain: top.Domain | None = None


def _compile_split(k, W, mode, phase, boundary):
    k.raw_kernel(W, 0, phase, boundary, variant='record')
    if mode == '1':
        k.raw_kernel(W, 0, phase, boundary, variant='prod')
    else:
        k.split.vprod_kernels(W, phase, boundary)
        k.visitor_plans.module().get_function('vp_blocks')
    if mode == '3' and phase == MOMENTS:
        k.raw_kernel(W, 0, MOMENTS, boundary, ray_limit=True, variant='slimray')
        k.split.slim_proj_kernel(W, boundary)
    else:
        k.raw_kernel(W, 0, phase, boundary, variant='slim')


def _compile(k, W, name):
    match name:
        case 'strato_lut_build':
            k.strato_lut_kernel(W)
        case 'fl_project':
            k.raw_kernel(W, 1, MOMENTS, 0, ray_limit=True)
            k.fl_project_kernel(W, 0)
        case ('hg_table', phase):
            k.raw_kernel(W, 1, phase, 0, ray_limit=phase == MOMENTS, hg_table=True)
            if phase == MOMENTS:
                k.fl_project_kernel(W, 0, hg_table=True)
        case ('warm_rays', boundary):
            k.raw_kernel(W, 0, MOMENTS, boundary, ray_limit=True)
            k.fl_project_kernel(W, boundary, first=False)
        case ('ground_sh', ray_limit):
            # Ground-reflected first light at both cells and observers.
            order = k.ground_sh_l
            for phase in (MOMENTS, QUERY):
                k.raw_kernel(W, 1, phase, 0, ground_sh_l=order)
            if ray_limit:
                k.raw_kernel(W, 1, MOMENTS, 0, ray_limit=True, ground_sh_l=order)
                k.fl_project_kernel(W, 0, ground_sh_l=order)
        case ('ksplit', mode, phase, boundary):
            _compile_split(k, W, mode, phase, boundary)
        case (first, phase, boundary):
            k.raw_kernel(W, first, phase, boundary)
        case _:
            raise ValueError(f'E_PRECOMPILE: unknown specialization {name!r}')


def one(job: CompileJob):
    from sosfuse2.backends.compile_cache import configure
    from sosfuse2.solve.source_solver import Kernel

    settings = job.settings
    configure(job.cache, 'cupy', job.block_size, honor_env=False, transport=settings.transport)
    k = Kernel(
        1, backend='cupy', block_size=job.block_size, transport=settings.transport, L=job.L, profile_step_km=job.step,
        device=settings.device, mlx=settings.mlx, diagnostics=settings.diagnostics,
        domain=job.domain or top.Domain(step_km=job.step),
    )
    started = time.perf_counter()
    _compile(k, job.W, job.name)
    return str(job.name), time.perf_counter() - started


def resolve_inputs(a, settings: SolverSettings) -> tuple[int, int, float, top.Domain]:
    """Resolve settings with the runner; explicitly conflicting CLI values are errors."""
    from sosfuse2.atmosphere import spectral
    from sosfuse2.solve.configuration import SH_L, validate_settings

    raw = a.run_file.settings
    if isinstance(raw, dict) and 'polarization_model' in raw:
        raise ValueError('E_SETTINGS_KEYS: polarization_model belongs in the "state" section of the run file')
    # kernel_flags may name AEROSOL_POL here; a settings file is checked as run_state does, which selects it from the state.
    flags = tuple(f for f in settings.transport.flags if f != 'AEROSOL_POL')
    checked = replace(settings, transport=replace(settings.transport, flags=flags))
    cfg = validate_settings(raw, reduced=False, settings=checked) if a.settings_json else {}

    def choose(name: str, cli: int | None, setting, explicit: bool, default: int) -> int:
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
    p = argparse.ArgumentParser(prog='python -m sosfuse2 precompile', description=__doc__ and __doc__.split('\n\n')[0])
    p.add_argument('--cache', help='NVRTC cache root (deployment)')
    p.add_argument(
        '--jobs',
        type=int,
        default=min(8, os.cpu_count() or 1),
        help='compiling processes (default: the cores, at most 8)',
    )
    p.add_argument(
        '--no-strato',
        action='store_true',
        help='leave out the STRATO kernels unless kernel_flags names STRATO (config C3_nostrato)',
    )
    p.add_argument('--settings-json', type=Path, help='run file or settings JSON of the run; its execution values choose the kernels. Omitted: the default boundary')
    p.add_argument(
        '--ray-limit',
        choices=('auto', 'on', 'off'),
        default='auto',
        help='ray-range first-light kernels; auto (default): when the device profile splits launches, '
        'or with launch_cells or SOSFUSE2_FL_PROJECT=1',
    )
    p.add_argument(
        '--L', type=int, choices=(16, 24, 32), default=None, help='SH order (default: solve.configuration.SH_L)'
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


def _ray_limit(option, settings, visible):
    if option != 'auto':
        return option == 'on'
    from sosfuse2.backends.device_profile import select, smi_device_name

    _, profile, _ = select(smi_device_name(visible), settings.device)
    split = profile['launch_target_seconds'] or profile['launch_cells_fixed']
    return bool(split) or settings.transport.fl_project


def compile_specs(config, L: int, ray_limit, transport: Transport) -> list[str | tuple]:
    """List the specializations in dispatch order and reject invalid modes before spawning."""

    names: list[str | tuple] = list(SPECS)
    if config.strato:
        names.append('strato_lut_build')
    if ray_limit and config.split_first:
        names.append('fl_project')
    ground_sh = bool(transport.ground_sh and config.ground_sh_supported)
    if not transport.deterministic and not ground_sh:
        # The passes whose ground light can come from the angular table: ray-range first light and table queries.
        names.extend(
            ('hg_table', phase)
            for phase, rays in ((MOMENTS, bool(ray_limit)), (QUERY, False))
            if FastTransport.select(L, config, True, phase, ray_limit=rays).hg
        )
    if ray_limit and config.split_warm:
        names.extend(('warm_rays', boundary) for boundary in (0, 1))
    if ground_sh:
        names.append(('ground_sh', ray_limit))

    # VPROD has an order limit even before setup. FW1 always runs unsplit.
    mode, _ = ksplit_request('cupy', config, L, transport)
    if mode != '0' and config.general_only:
        raise ValueError(f'E_POL_BACKEND: polarized aerosols use the general transport only; remove ksplit (got {mode})')
    if (mode in ('2', '3') and L > 16) or (mode != '0' and config.W == 15 and not config.ksplit_supported):
        raise ValueError(
            f'E_KSPLIT_FLAGS: ksplit {mode} needs STRATO, no WARM_RAYSPLIT and, for 2 and 3, L<=16'
        )
    if config.W == 15 and mode != '0':
        names.extend(('ksplit', mode, phase, boundary) for phase, boundary in ((MOMENTS, 0), (MOMENTS, 1), (GROUND_FLUX, 0)))
    return names


def main():
    p = parser()
    a = p.parse_args()
    environ = dict(os.environ)
    if a.cache is not None:
        environ['SOSFUSE2_COMPILE_CACHE'] = a.cache
    else:
        a.cache = environ.get('SOSFUSE2_COMPILE_CACHE', '').strip()
    if not a.cache:
        p.error('E_PRECOMPILE: --cache or SOSFUSE2_COMPILE_CACHE required')
    a.run_file = run_file.load(a.settings_json)
    settings = SolverSettings.resolve(read_execution(a, environ).values, environ)
    transport = settings.transport
    L, W, step, domain = resolve_inputs(a, settings)
    flags = set(transport.flags)
    if not a.no_strato:
        flags.add('STRATO')
    if a.run_file.state.get('polarization_model') == 'preserving':
        flags.update(('AEROSOL_POL', 'TROPO_MIE'))
    config = resolve_config(flags, W=W)
    transport = replace(transport, flags=config.flags)
    block_size = settings.block_size or 128
    ray = _ray_limit(a.ray_limit, settings, environ.get('CUDA_VISIBLE_DEVICES'))
    settings = replace(settings, transport=transport)
    jobs = [
        CompileJob(name, settings, block_size, a.cache, L, W, step, domain)
        for name in compile_specs(config, L, ray, transport)
    ]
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
                deterministic=transport.deterministic,
                flags=list(config.flags),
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
