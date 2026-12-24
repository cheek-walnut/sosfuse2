"""The parallelism of a planned queue on this host and the pipeline command of each GPU."""

from collections.abc import Mapping
import shlex
import warnings
from pathlib import Path

from ..foundation import paths, run_file
from ..foundation.host_limits import default_workers, small_host
from . import queue_capacity
from .pipeline_options import default_gpu_lock
from .queue_inputs import QUEUE_OPTIONS
from .queue_schedule import speedup


def resources(a, n_states, environ, settings):
    """States per GPU (W) and column workers per state (T) for the commands, each with its basis.
    The planner runs on the queue host, so the cores read here are the queue's."""
    budget = queue_capacity.cpu_budget()
    try:
        from ..foundation import available_cpus

        cores = min(budget, available_cpus.cores()[0])
    except Exception as exc:  # noqa: BLE001 - Use the pipeline budget if the optional host probe fails.
        warnings.warn(f'W_PLAN_CPU_PROBE: {type(exc).__name__}', RuntimeWarning, stacklevel=2)
        cores = budget
    per_gpu = -(-n_states // a.gpus)
    if a.workers_per_gpu is not None:
        workers, wbasis = a.workers_per_gpu, '--workers-per-gpu'
    else:
        auto = queue_capacity.auto_workers(per_gpu, 1, 'cupy', True, environ, settings=settings)
        workers = max(1, min(auto, (cores - queue_capacity.CORES_LEFT_FREE) // a.gpus)) if a.gpus > 1 else auto
        wbasis = 'pipeline.auto_workers(%d states, threads 1, cupy, persistent) = %d' % (per_gpu, auto) + (
            ''
            if a.gpus == 1
            else ', at most (%d cores - %d free) // %d GPUs' % (cores, queue_capacity.CORES_LEFT_FREE, a.gpus)
        )
    if settings.preparation.column_workers is not None:
        threads, tbasis = settings.preparation.column_workers, '--column-workers or column_workers of the run file'
    elif small_host():
        threads, tbasis = (
            1,
            (
                'small host (host_limits.small_host: non-Linux or under 48 GB RAM): the split slot PSS budget '
                '(backends/configs/devices.json slot_pss_gb) does not count column worker processes'
            ),
        )
    else:
        threads = max(1, (cores - queue_capacity.CORES_LEFT_FREE) // (a.gpus * workers))
        tbasis = (
            '(%d cores - %d free) // (%d GPUs x %d states): every concurrent state may run a cold build at once'
            % (cores, queue_capacity.CORES_LEFT_FREE, a.gpus, workers)
        )
    # Every GPU's command starts its own W states with T column workers each (see commands()), so the requested parallelism
    # is G x W x T. The command sets the column pool size explicitly.
    if a.gpus * workers * threads > budget:
        raise ValueError(
            'E_PLAN_CPU_BUDGET: %d GPUs x %d workers x %d column workers = %d exceeds this host (queue_capacity.cpu_budget %d)'
            % (a.gpus, workers, threads, a.gpus * workers * threads, budget)
        )
    return dict(
        cores=cores,
        workers=workers,
        workers_basis=wbasis,
        column_workers=threads,
        column_workers_basis=tbasis,
        column_speedup=speedup(threads),
    )


def commands(a, lists, columns, attach_root, out, res, environ: Mapping[str, str]):
    work = (a.work_root or out.parent / 'work').resolve()
    base = [
        *paths.module_command('jobs.pipeline'),
        '--states',
        str(a.states.resolve()),
        '--plan',
        str(out.resolve()),
        '--geometry-cache',
        str(a.geometry_cache.resolve()),
        '--persistent',
        '--backend',
        'cupy',  # the plan is a full-grid CUDA queue; not left to --backend auto
    ]
    # Values of the run file are left to the file: written here, they would hide a later change of it from the check.
    if run_file.is_typed(a, 'geometry_layers'):
        base += ['--geometry-layers', str(a.geometry_layers)]
    if a.geometry_layers == 1:
        base.append('--keep-geometry')
    if columns:
        base += ['--column-cache', str(Path(columns).resolve())]
    for key in ('settings_json', *QUEUE_OPTIONS):
        if run_file.is_typed(a, key) and getattr(a, key) is not None:
            value = getattr(a, key)
            base += ['--' + key.replace('_', '-'), str(value.resolve() if key == 'settings_json' else value)]
    # Both fixed: with --threads T the pipeline's own auto_workers would divide the whole host by T for every GPU.
    base += ['--workers', str(res['workers']), '--threads', str(res['column_workers'])]
    env = {'STRATO_ATTACH_CACHE': str(attach_root.resolve()) if attach_root is not None else 'off'}
    # The pipeline reads the pool sizes from the plan. On its own, each GPU's queue would divide the whole host.
    queues = sum(bool(g['ids']) for g in lists)
    _, _, pools = queue_capacity.prep_workers(max(1, queues) * res['workers'], 1, default_workers(), a.execution.values)
    given = {name: a.execution.values[name] for name in run_file.POOLS if name in a.execution.values}
    res['pools'] = {**pools, **given, 'column_workers': res['column_workers']}
    visible = environ.get('CUDA_VISIBLE_DEVICES')
    devices = [d.strip() for d in visible.split(',')] if visible is not None else None
    for g in lists:
        if not g['ids']:
            continue
        index = g['gpu']
        if devices is not None and (index >= len(devices) or devices[index] in ('', '-1')):
            raise ValueError('E_PLAN_ARGUMENTS: insufficient devices in CUDA_VISIBLE_DEVICES')
        device = devices[index] if devices is not None else str(index)
        cmd = base + [
            '--plan-gpu',
            str(g['gpu']),
            '--work-root',
            str(work / (f'gpu{g["gpu"]}' if len(lists) > 1 else 'queue')),
        ]
        extra = dict(env)
        if len(lists) > 1:
            cmd += ['--gpu-lock', str(default_gpu_lock(device))]
        if len(lists) > 1 or devices is not None:
            extra['CUDA_VISIBLE_DEVICES'] = device
        g['command'] = ' '.join([f'{k}={shlex.quote(v)}' for k, v in extra.items()] + [shlex.quote(x) for x in cmd])
