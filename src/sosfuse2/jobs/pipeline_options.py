"""Command line of a queue: options, values filled in from the host, and the checks before any process starts."""

import argparse
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ..atmosphere import strato_options
from ..foundation import paths, run_file
from ..foundation.host_limits import default_rss_gb, rss_cap_gb
from . import queue_capacity
from .queue_inputs import add_queue_profiles, queue_ids, queue_states

DESCRIPTION = """Bounded, independent state processes sharing the runner's GPU token.

The controller owns no CUDA objects; preflight reads the selected states and settings.
--runner is a subprocess testing seam; exit zero delegates pack verification to
the production runner, and is not independent authentication of arbitrary jobs.
"""


class PipelineParser(argparse.ArgumentParser):
    def error(self, message):
        super().error(message if 'E_PIPELINE_' in message else 'E_PIPELINE_ARGUMENTS: ' + message)


def parser():
    p = PipelineParser(prog='python -m sosfuse2 pipeline', description=DESCRIPTION)
    p.add_argument(
        '--states', type=Path, default=paths.ASSETS / 'states_v2.json', help='default: the packaged states_v2.json'
    )
    p.add_argument('--ids', help='comma list in queue order; required unless --plan')
    p.add_argument(
        '--plan', type=Path, help='plan_queue.py output: run the --plan-gpu list in its order (excludes --ids)'
    )
    p.add_argument('--plan-gpu', type=int, default=0, help='which GPU list of --plan (default 0)')
    p.add_argument('--work-root', type=Path, default=Path('work'), help='default ./work')
    p.add_argument(
        '--column-cache',
        type=Path,
        help="column-array cache folder, or 'off'; default SOSFUSE2_COLUMN_CACHE, else column_cache in the geometry "
        'cache folder on the full grid and none on the reduced grid',
    )
    p.add_argument(
        '--column-cache-plan',
        action='store_true',
        help='print the stratosphere profiles of the queue with the ids that share each, then exit; no backend or '
        'device is looked for',
    )
    p.add_argument('--geometry-cache', type=Path, help='geometry cache folder (default <work-root>/geometry_cache)')
    p.add_argument(
        '--workers', default='auto', help="States prepared at once; 'auto' fills the host's cores ([auto_workers])"
    )
    p.add_argument(
        '--threads',
        type=int,
        default=1,
        help='BLAS/OpenMP threads per state (default 1) and the least number of its column build processes. The '
        "preparation pools share the host's cores among --workers; column_workers, sun_workers, "
        'ground_workers and geometry_workers of the run file are kept',
    )
    p.add_argument(
        '--rss-gb', type=float, help='Per state process; default from the host RAM and --workers ([default_rss_gb])'
    )
    p.add_argument(
        '--gpu-lock',
        type=Path,
        help='GPU lock file (default: per user and first visible device in the temporary folder). '
        'A device number and its UUID select different lock files.',
    )
    p.add_argument('--persistent', action=argparse.BooleanOptionalAction, default=False, help='Resident service with interleaved state solves')
    p.add_argument(
        '--gpu-active',
        default='auto',
        help="Device-resident states; 'auto' from free VRAM and the device profile ([auto_gpu_active])",
    )
    p.add_argument('--legacy', action=argparse.BooleanOptionalAction, default=False, help='Sequential baseline without GPU token; requires workers=1')
    p.add_argument(
        '--runner',
        type=Path,
        default=None,
        help='Python runner script path (default: python -m sosfuse2.jobs.run_state); public subprocess testing seam',
    )
    p.add_argument(
        '--backend',
        choices=('auto', 'numpy', 'cupy'),
        default='auto',
        help='auto (default): cupy when nvidia-smi names a visible device, numpy on a machine without CUDA',
    )
    p.add_argument('--reduced', action='store_true', help='reduced grid; always on with the numpy backend')
    # From here to --rayleigh-column the options are passed on to every state (run_state has the same ones).
    p.add_argument(
        '--block-size', type=int, choices=(128, 256), help='CUDA block size; default block_size of the run file, or 128'
    )
    p.add_argument('--max-eval', type=int, default=64, help='evaluation limit of the source iteration (default 64)')
    p.add_argument('--group', type=int, default=32, help='table query: rays per CUDA block (default 32)')
    p.add_argument('--batch', type=int, default=25, help='table query: solar elevations per launch (default 25)')
    p.add_argument(
        '--fixed-boxes', action=argparse.BooleanOptionalAction, default=False, help='observer boxes from one fixed Bundle on the device source'
    )
    p.add_argument('--settings-json', type=Path, help='run file, or a JSON object with grid settings alone, for every state')
    p.add_argument(
        '--geometry-layers',
        type=int,
        choices=(1, 2),
        default=2,
        help='2 (default): common endpoint layer + per-height aerosol column; a state never removes the common layer',
    )
    p.add_argument(
        '--keep-geometry', action=argparse.BooleanOptionalAction, default=False,
        help='leave the geometry cache of a state in place when the state ends'
    )
    p.add_argument('--attempt', type=int, default=1, help='attempt number written to the run records (default 1)')
    p.add_argument(
        '--polarization-model',
        choices=('depolarizing', 'preserving'),
        default='depolarizing',
        help='depolarizing (default) or preserving, as for run_state; preserving excludes --persistent',
    )
    add_queue_profiles(p)
    from ..backends.flags_env import add_run_options  # standard library only

    add_run_options(p)
    return p


def read_settings(a, environ):
    """Attach the run file, its execution values and the solver settings (`run_file`, `execution`, `solver`), and take
    the retired variables out of `environ`. Options that already went through here come back as they are."""
    from ..backends.flags_env import apply_cache_options, read_execution
    from ..solve.solver_settings import SolverSettings

    if hasattr(a, 'solver'):
        return a
    a = argparse.Namespace(**vars(a))
    if getattr(a, 'run_file', None) is None:
        try:
            a.run_file = run_file.load(a.settings_json)
        except OSError as exc:
            raise ValueError('E_PIPELINE_SETTINGS: cannot read --settings-json') from exc
        except ValueError as exc:
            detail = str(exc) if str(exc).startswith('E_') else 'E_PIPELINE_SETTINGS: invalid settings-json'
            raise ValueError(detail) from exc
    apply_cache_options(a, environ)
    a.execution = read_execution(a, environ)
    a.solver = SolverSettings.resolve(a.execution.values, environ)
    return a


def fill_backend(a, environ):
    """Resolve --backend auto and the reduced grid of the numpy backend (flags_env.resolve_backend), with a line for
    each value that was filled in. The returned options also hold `requested_reduced`, the typed --reduced. Options
    that already went through here come back as they are."""
    from ..backends.flags_env import resolve_backend

    if hasattr(a, 'requested_reduced'):
        return a
    backend, reduced, notes = resolve_backend(a.backend, a.reduced, environ)
    for note in notes:
        print('pipeline: ' + note, file=sys.stderr, flush=True)
    return argparse.Namespace(**{**vars(a), 'backend': backend, 'reduced': reduced, 'requested_reduced': a.reduced,
                                 'backend_auto': a.backend == 'auto'})


def default_gpu_lock(gpu):
    """Lock file shared by one user's pipelines on this host: the temporary folder with the user id in the name.

    The first visible device selects the lock. Device numbers and UUIDs are separate identifiers
    even when they refer to the same device.
    """
    user = f'-{os.getuid()}' if hasattr(os, 'getuid') else ''
    device = '' if str(gpu) in ('', '0') else '-gpu' + str(gpu).replace('/', '_')
    return Path(tempfile.gettempdir()) / f'sosfuse2_gpu{user}{device}.lock'


@dataclass(frozen=True)
class Budgets:
    """What the queue may use at once: the typed values, or the host's where an option was 'auto' or absent."""

    workers: int
    rss_gb: float
    gpu_active: int


def _budgets(a, n_states, environ, settings):
    if not 1 <= a.threads <= (os.cpu_count() or 1):
        raise ValueError('E_PIPELINE_CPU_BUDGET: invalid per-child threads')
    workers = (
        queue_capacity.auto_workers(n_states, a.threads, a.backend, a.persistent, environ, settings=settings)
        if a.workers == 'auto' else int(a.workers)
    )
    if workers < 1 or workers * a.threads > queue_capacity.cpu_budget():
        raise ValueError(
            'E_PIPELINE_CPU_BUDGET: workers*threads exceeds available CPU budget or invalid per-child threads'
        )
    cap = rss_cap_gb(settings.rss_gb)
    # The service is one more process.
    rss_gb = default_rss_gb(workers + a.persistent, settings.rss_gb) if a.rss_gb is None else a.rss_gb
    if not math.isfinite(rss_gb) or not 0 < rss_gb <= cap:
        raise ValueError('E_PIPELINE_RSS_BUDGET: finite 0 < rss-gb <= %g required on this host' % cap)
    if a.max_eval < 2 or a.group < 1 or a.batch < 1 or a.attempt < 1:
        raise ValueError('E_PIPELINE_BUDGET: invalid runner budget')
    gpu_active = (
        queue_capacity.auto_gpu_active(workers, a.backend, environ, settings=settings)
        if a.gpu_active == 'auto' else int(a.gpu_active)
    )
    return Budgets(workers, rss_gb, gpu_active)


def _check_mode(a, budgets):
    if budgets.gpu_active < 1 or (a.persistent and a.legacy):
        raise ValueError('E_PIPELINE_MODE: positive gpu-active; persistent excludes legacy')
    if a.legacy and (budgets.workers != 1 or a.gpu_lock is not None):
        raise ValueError('E_PIPELINE_MODE: legacy requires workers=1 and no gpu-lock')
    if a.backend == 'numpy' and not a.reduced:
        raise ValueError('E_PIPELINE_MODE: numpy requires reduced')
    if sys.platform == 'darwin' and (a.backend != 'numpy' or not a.reduced):
        raise ValueError('E_PIPELINE_MODE: Mac requires numpy + reduced')


def _validate_first_light(a, states, settings, visible):
    # Same first-light split rule as the runner, for every state before any process starts (split profile: C2 8.6 s launches).
    from ..backends.device_profile import first_light_split_error, select, smi_device_name

    pname, profile, _ = select(smi_device_name(visible), settings.device)
    flags = settings.transport.flags
    for state in states:
        tau = strato_options.tau_of(state, force_on=a.stratosphere == 'on')
        err = first_light_split_error(flags, tau > 0, pname, profile)
        if err:
            message = err.replace('E_LAUNCH_BUDGET_CONFIG', 'E_LAUNCH_BUDGET_CONFIG ' + state['id'], 1)
            raise ValueError(message)


def _validate_queue_inputs(a, states):
    if a.runner is not None and not a.runner.is_file():
        raise ValueError('E_PIPELINE_RUNNER: runner must be a Python file')
    if not a.legacy or a.persistent:
        from ..solve.configuration import check_queue_transport

        queue_settings = a.run_file.settings
        if not isinstance(queue_settings, dict):
            raise ValueError('E_PIPELINE_SETTINGS: settings must be an object')
        if a.polarization_model != 'depolarizing':
            queue_settings = dict(queue_settings, polarization_model=a.polarization_model)
        check_queue_transport(queue_settings, states, persistent=a.persistent, gpu_lock=not a.legacy)


@dataclass(frozen=True)
class QueuePaths:
    """Absolute files and folders of the queue; None where the queue runs without one."""

    states: Path
    work_root: Path
    geometry_cache: Path
    column_cache: Path | None
    runner: Path | None
    settings_json: Path | None
    gpu_lock: Path | None


def _queue_paths(a, environ):
    work_root = a.work_root.resolve()
    geometry_cache = (a.geometry_cache or work_root / 'geometry_cache').resolve()
    # Column cache is on by default for full-grid runs; '--column-cache off' disables it.
    column_cache = a.column_cache
    if column_cache is None and 'SOSFUSE2_COLUMN_CACHE' in environ:
        column_cache = Path(environ['SOSFUSE2_COLUMN_CACHE'])
    if column_cache is not None and str(column_cache) == 'off':
        column_cache = None
    elif column_cache is None and not a.reduced:
        column_cache = geometry_cache / 'column_cache'
    gpu = environ.get('CUDA_VISIBLE_DEVICES', '').split(',')[0].strip()
    gpu_lock = default_gpu_lock(gpu) if not a.legacy and a.gpu_lock is None else a.gpu_lock
    return QueuePaths(
        states=a.states.resolve(),
        work_root=work_root,
        geometry_cache=geometry_cache,
        column_cache=column_cache,
        runner=a.runner.resolve() if a.runner is not None else None,
        settings_json=a.settings_json.resolve() if a.settings_json is not None else None,
        gpu_lock=gpu_lock.resolve() if gpu_lock is not None else None,
    )


def validate(a, environ):
    """Complete read-only preflight before starting any state process.

    Returns new options for run_queue: `ids` is the list of states, and the fields of Budgets and QueuePaths replace
    the typed ones.
    """
    a = fill_backend(read_settings(a, environ), environ)
    if a.work_root is None:
        raise ValueError('E_PIPELINE_ARGUMENTS: --work-root required')
    ids = queue_ids(a.ids)
    budgets = _budgets(a, len(ids), environ, a.solver)
    _check_mode(a, budgets)
    states = queue_states(a.states, ids)
    if a.backend == 'cupy':
        _validate_first_light(a, states, a.solver, environ.get('CUDA_VISIBLE_DEVICES'))
    _validate_queue_inputs(a, states)
    return argparse.Namespace(**{**vars(a), 'ids': ids, **vars(budgets), **vars(_queue_paths(a, environ))})
