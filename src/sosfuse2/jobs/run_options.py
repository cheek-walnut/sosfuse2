"""Command-line options for one run_state process.

The early thread scan runs before NumPy imports a BLAS library. Keep
dependencies which can import NumPy local to the parser and resolver.
"""

import argparse
import os
import re
import sys
from pathlib import Path

from ..atmosphere import density_options
from ..foundation import paths, run_file
from ..foundation.host_limits import THREAD_ENV

DEFAULT_THREADS = 2
DEFAULT_ID = 'clear_34'  # the state of the README quick start
DEFAULT_WORK_ROOT = 'work'


def set_thread_env(threads, environ):
    for k in THREAD_ENV:
        environ[k] = str(threads)


def thread_env_before_numpy(argv, environ, *, description=None):
    """Write the thread count of a direct run to the thread variables: --threads, else the run file's, else 2.

    BLAS libraries read these variables once, when NumPy is first imported, and run_state can load NumPy during
    initialization, so a direct run has to set them before that import. A count below 1 writes nothing; main() then
    rejects it. Returns the value written, or None.
    """
    threads = run_file.parse_args(build_parser(description=description), argv).threads
    if threads is None:
        threads = DEFAULT_THREADS
    if threads < 1:
        return None
    set_thread_env(threads, environ)
    return threads


def bound_pool_workers(threads, execution):
    """An explicit --threads also sizes each preparation pool that has no value of its own."""
    for name in run_file.POOLS:
        if name not in execution.values:
            execution.set(name, threads, 'derived')


def build_parser(*, description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--id', default=DEFAULT_ID, help=f'state id in --states (default {DEFAULT_ID})')
    p.add_argument('--out-name')
    p.add_argument('--states', type=Path, default=paths.ASSETS / 'states_v2.json')
    p.add_argument(
        '--work-root',
        type=Path,
        default=Path(DEFAULT_WORK_ROOT),
        help=f'folder of out/, tmp/, pack/ and the caches of the run (default ./{DEFAULT_WORK_ROOT})',
    )
    p.add_argument('--geometry-cache', type=Path)
    p.add_argument(
        '--backend',
        choices=['auto', 'cupy', 'numpy'],
        default='auto',
        help='auto (default): cupy when nvidia-smi names a visible device, numpy on a machine without CUDA',
    )
    p.add_argument(
        '--reduced', action='store_true', help='reduced grid; always on with the numpy backend, except --geometry-only'
    )
    p.add_argument(
        '--threads',
        type=int,
        help='value for OMP_NUM_THREADS and the related thread variables, default 2; given explicitly, it also sets each '
        'preparation pool (column_workers, sun_workers, ground_workers, geometry_workers) that the run file does not '
        'set to N. Omitted: the pools use all available CPUs',
    )
    p.add_argument('--max-eval', type=int, default=64)
    p.add_argument('--rss-gb', type=float)
    p.add_argument(
        '--block-size',
        type=int,
        choices=(128, 256),
        default=None,
        help='CUDA threads per block. Shared memory depends on the kernel variant. Default block_size of the run file, or 128',
    )
    p.add_argument(
        '--fixed-boxes', action=argparse.BooleanOptionalAction, default=False, help='observer boxes from one fixed Bundle on the device source'
    )
    p.add_argument(
        '--geometry-layers',
        type=int,
        choices=(1, 2),
        default=2,
        help='2 (default): common endpoint layer (endpoint_identity signature, no scale height) + per-height aerosol column; a worker never removes the common layer',
    )
    p.add_argument(
        '--extra-elevations',
        help='comma list, e.g. --extra-elevations=-3.5,-4.5,-6.5; table rows from a stored source, no solve',
    )
    p.add_argument('--source-out-name', help='out_name whose <work-root>/tmp/<name>/source.npz is reused')
    p.add_argument('--attempt', type=int, default=1)
    p.add_argument('--group', type=int, default=32)
    p.add_argument('--batch', type=int, default=25)
    p.add_argument('--geometry-only', action='store_true')
    p.add_argument('--lease-pid', type=int)
    p.add_argument('--column-cache', type=Path)
    p.add_argument('--gpu-lock', type=Path, help='CPU prepare first, exclusive GPU token, CPU finalize after release')
    p.add_argument('--keep-geometry', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--settings-json', type=Path, help='run file, or a JSON object with grid settings alone')
    p.add_argument(
        '--polarization-model',
        choices=['depolarizing', 'preserving'],
        default='depolarizing',
        help='preserving: Mie aerosols scatter linear polarization (degrees 2 to 4; docs/MODEL.md lists the supported '
        'states and grids). Default depolarizing: light scattered by aerosols is unpolarized',
    )
    from sosfuse2.backends.flags_env import add_run_options

    density_options.add_arguments(p)
    add_run_options(p)
    p.add_argument(
        '--stratosphere',
        choices=['on'],
        help='explicitly enable the state stratospheric layer; default honors state.stratosphere.status',
    )
    return p


def _cache_environment(a, environ):
    """Use one column-cache job per work root, with the attach cache beside geometry."""
    if a.column_cache is not None:
        environ['SOSFUSE2_COLUMN_CACHE'] = str(a.column_cache.resolve())
    # Column-cache job scope (column_cache.py first-use comparison): one work-root = one job, shared by
    # every state of a pipeline queue. Its markers live outside out/ and pack/, never archived.
    environ['SOSFUSE2_COLUMN_CACHE_JOB'] = str(a.work_root)
    environ['SOSFUSE2_STATE_ID'] = a.out_name or a.id
    # Attach cache is on by default; only an explicit 'off' disables it.
    attach = environ.get('STRATO_ATTACH_CACHE', '').strip()
    if attach.lower() == 'off':
        environ.pop('STRATO_ATTACH_CACHE', None)
    elif not attach:
        environ['STRATO_ATTACH_CACHE'] = str(a.geometry_cache / 'attach_cache')


def prepare(a: argparse.Namespace, parser: argparse.ArgumentParser, environ: dict[str, str]) -> argparse.Namespace:
    """Resolve a state command and return its options, with `execution` and the solver settings as `solver`.

    Paths and the state id go into environ; the retired variables are taken out of it.
    """
    from ..backends.flags_env import apply_cache_options, read_execution
    from ..solve.configuration import kernel_settings
    from ..solve.solver_settings import SolverSettings

    threads = DEFAULT_THREADS if a.threads is None else a.threads
    if threads < 1:
        parser.error('--threads must be a positive integer')
    work_root = a.work_root.resolve()
    geometry_cache = (a.geometry_cache or work_root / 'geometry_cache').resolve()
    resolved = dict(
        threads=threads, threads_explicit=a.threads is not None, work_root=work_root, geometry_cache=geometry_cache
    )
    a = argparse.Namespace(**{**vars(a), **resolved})

    apply_cache_options(a, environ)
    _cache_environment(a, environ)
    if any(not re.fullmatch('[A-Za-z0-9_-]+', s) for s in (a.id, a.out_name or a.id)):
        parser.error('unsafe state/output id')
    try:
        a.execution = read_execution(a, environ)
        if a.threads_explicit:
            bound_pool_workers(threads, a.execution)
        a.solver = SolverSettings.resolve(a.execution.values, environ)
        kernel = kernel_settings(a.block_size, settings=a.solver)
    except ValueError as e:
        parser.error(str(e))
    if a.block_size is None:
        a.block_size = (kernel or {}).get('block_size', 128)
    return a


def _resolve_backend(
    a: argparse.Namespace, parser: argparse.ArgumentParser, environ: dict[str, str]
) -> dict[str, str | bool]:
    """The backend and grid that will run, and whether the backend rather than the command chose the reduced grid."""
    from ..backends.flags_env import resolve_backend

    if a.gpu_lock and (a.geometry_only or a.extra_elevations):
        parser.error('E_PIPELINE_MODE: gpu-lock requires ordinary state mode')
    try:
        backend, reduced, notes = resolve_backend(
            'numpy' if a.geometry_only else a.backend, a.reduced, environ, full_numpy=a.geometry_only
        )
    except ValueError as e:
        parser.error(str(e))
    for note in notes:
        print('run_state: ' + note, file=sys.stderr, flush=True)
    if backend == 'numpy' and not reduced and not a.geometry_only:
        parser.error('numpy requires --reduced unless geometry-only')
    if sys.platform == 'darwin' and (backend != 'numpy' or not reduced):
        parser.error('Mac requires numpy + reduced')
    return dict(backend=backend, reduced=reduced, reduced_by_backend=reduced and not a.reduced,
                backend_auto=a.backend == 'auto')


def validate(a, parser, environ):
    """Resolve the device, then check host limits and mutually dependent modes.

    Returns new options with the backend, reduced grid and memory limit that the run will use, and
    `reduced_by_backend` for its record.
    """
    a = argparse.Namespace(**{**vars(a), **_resolve_backend(a, parser, environ)})
    from sosfuse2.foundation.host_limits import default_rss_gb, rss_cap_gb

    limit = a.solver.rss_gb
    rss_gb = default_rss_gb(1, limit) if a.rss_gb is None else a.rss_gb  # one state process
    if not 0 < rss_gb <= rss_cap_gb(limit):
        parser.error('E_RSS_BUDGET: 0 < rss-gb <= %g required on this host' % rss_cap_gb(limit))
    if not 1 <= a.threads <= (os.cpu_count() or 1) or a.max_eval < 2 or a.group < 1 or a.batch < 1:
        parser.error('invalid budgets')
    if a.lease_pid is not None and not a.geometry_only:
        parser.error('--lease-pid requires --geometry-only')
    if bool(a.extra_elevations) != bool(a.source_out_name):
        parser.error('--extra-elevations and --source-out-name go together')
    if a.extra_elevations and a.geometry_only:
        parser.error('--extra-elevations has no geometry phase')
    return argparse.Namespace(**{**vars(a), 'rss_gb': rss_gb})
