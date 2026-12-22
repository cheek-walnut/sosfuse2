"""Command-line options for one run_state process.

The early thread scan runs before NumPy imports a BLAS library. Keep
dependencies which can import NumPy local to the parser and resolver.
"""

import argparse
import contextlib
import os
import re
import sys
from pathlib import Path

from ..atmosphere import density_options
from ..foundation import paths
from ..foundation.host_limits import PREP_WORKER_ENV as POOL_WORKER_ENV, THREAD_ENV

DEFAULT_THREADS = 2
DEFAULT_ID = 'clear_34'  # the state of the README quick start
DEFAULT_WORK_ROOT = 'work'


def set_thread_env(threads, environ):
    for k in THREAD_ENV:
        environ[k] = str(threads)


def thread_env_before_numpy(argv, environ):
    """Write the --threads value of argv (default 2) to the thread variables, as every mode of main() does.

    BLAS libraries read these variables once, when NumPy is first imported, and run_state can load NumPy
    during initialization, so a direct run has to set them before that import. The last --threads N or --threads=N before a bare
    '--' wins, as in argparse, and so do its prefixes from --t: argparse reads a prefix as --threads or, when another
    option shares it, rejects the command line, so no mode runs with a value other than the one written here
    (test_threads_blas_env pins that no other option name is itself such a prefix). A value that is not a positive
    integer writes nothing; main() then rejects it. Returns the value written, or None.
    """
    value = str(DEFAULT_THREADS)
    for i, arg in enumerate(argv):
        if arg == '--':
            break
        name, eq, rest = arg.partition('=')
        if not (len(name) >= 3 and '--threads'.startswith(name)):
            continue
        if eq:
            value = rest
        elif i + 1 < len(argv):
            value = argv[i + 1]
    try:
        n = int(value)
    except ValueError:
        return None
    if n < 1:
        return None
    set_thread_env(n, environ)
    return n


def bound_pool_workers(threads, environ):
    """An explicit --threads also sizes each preparation pool whose variable is unset or blank; nonblank values are kept."""
    for name in POOL_WORKER_ENV:
        if not environ.get(name, '').strip():
            environ[name] = str(threads)


@contextlib.contextmanager
def pool_limit(threads, environ):
    """Apply bound_pool_workers for one mode call and put the previous values back afterwards, also after an error."""
    saved = {name: environ.get(name) for name in POOL_WORKER_ENV}
    bound_pool_workers(threads, environ)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                environ.pop(name, None)
            else:
                environ[name] = value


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
        'unset or blank preparation-pool variable (POOL_WORKER_ENV) to N for the run in every mode, and nonblank values '
        'take precedence. Omitted: the pool variables are left unchanged',
    )
    p.add_argument('--max-eval', type=int, default=64)
    p.add_argument('--rss-gb', type=float)
    p.add_argument(
        '--block-size',
        type=int,
        choices=(128, 256),
        default=None,
        help='CUDA threads per block. Shared memory depends on the kernel variant. Default SOSFUSE2_BLOCK_SIZE or 128',
    )
    p.add_argument(
        '--fixed-boxes', action='store_true', help='observer boxes from one fixed Bundle on the device source'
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
        help='M3: comma list, e.g. --extra-elevations=-3.5,-4.5,-6.5; table rows from a stored source, no solve',
    )
    p.add_argument('--source-out-name', help='M3: out_name whose <work-root>/tmp/<name>/source.npz is reused')
    p.add_argument('--attempt', type=int, default=1)
    p.add_argument('--group', type=int, default=32)
    p.add_argument('--batch', type=int, default=25)
    p.add_argument('--geometry-only', action='store_true')
    p.add_argument('--lease-pid', type=int)
    p.add_argument('--column-cache', type=Path)
    p.add_argument('--gpu-lock', type=Path, help='CPU prepare first, exclusive GPU token, CPU finalize after release')
    p.add_argument('--keep-geometry', action='store_true')
    p.add_argument('--settings-json', type=Path)
    p.add_argument('--polarization-model', choices=['depolarizing', 'preserving'], default='depolarizing')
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


def prepare(a, parser):
    """Resolve a parsed state command, including flags that affect settings and caches.

    Returns new options: threads and block_size are numbers, work_root and geometry_cache are absolute, and
    `threads_explicit` tells a typed --threads from the default.
    """
    from ..backends.flags_env import apply_run_options
    from ..solve.configuration import kernel_settings

    threads = DEFAULT_THREADS if a.threads is None else a.threads
    if threads < 1:
        parser.error('--threads must be a positive integer')
    work_root = a.work_root.resolve()
    geometry_cache = (a.geometry_cache or work_root / 'geometry_cache').resolve()
    resolved = dict(
        threads=threads, threads_explicit=a.threads is not None, work_root=work_root, geometry_cache=geometry_cache
    )
    a = argparse.Namespace(**{**vars(a), **resolved})

    try:
        apply_run_options(a, os.environ)  # before the kernel settings, the profile and the caches are read below
    except ValueError as e:
        parser.error(str(e))
    _cache_environment(a, os.environ)
    if any(not re.fullmatch('[A-Za-z0-9_-]+', s) for s in (a.id, a.out_name or a.id)):
        parser.error('unsafe state/output id')
    try:
        kernel = kernel_settings(a.block_size)
    except ValueError as e:
        parser.error(str(e))
    if a.block_size is not None:
        return a
    return argparse.Namespace(**{**vars(a), 'block_size': (kernel or {}).get('block_size', 128)})


def _resolve_backend(a, parser):
    """The backend and grid that will run, and whether the backend rather than the command chose the reduced grid."""
    from ..backends.flags_env import resolve_backend

    if a.gpu_lock and (a.geometry_only or a.extra_elevations):
        parser.error('E_PIPELINE_MODE: gpu-lock requires ordinary state mode')
    try:
        backend, reduced, notes = resolve_backend(
            'numpy' if a.geometry_only else a.backend, a.reduced, full_numpy=a.geometry_only
        )
    except ValueError as e:
        parser.error(str(e))
    for note in notes:
        print('run_state: ' + note, file=sys.stderr, flush=True)
    if backend == 'numpy' and not reduced and not a.geometry_only:
        parser.error('numpy requires --reduced unless geometry-only')
    if sys.platform == 'darwin' and (backend != 'numpy' or not reduced):
        parser.error('Mac requires numpy + reduced')
    return dict(backend=backend, reduced=reduced, reduced_by_backend=reduced and not a.reduced)


def validate(a, parser):
    """Resolve the device, then check host limits and mutually dependent modes.

    Returns new options with the backend, reduced grid and memory limit that the run will use, and
    `reduced_by_backend` for its record.
    """
    a = argparse.Namespace(**{**vars(a), **_resolve_backend(a, parser)})
    from sosfuse2.foundation.host_limits import default_rss_gb, rss_cap_gb

    rss_gb = default_rss_gb(1) if a.rss_gb is None else a.rss_gb  # one state process
    if not 0 < rss_gb <= rss_cap_gb():
        parser.error('E_RSS_BUDGET: 0 < rss-gb <= %g required on this host' % rss_cap_gb())
    if not 1 <= a.threads <= (os.cpu_count() or 1) or a.max_eval < 2 or a.group < 1 or a.batch < 1:
        parser.error('invalid budgets')
    if a.lease_pid is not None and not a.geometry_only:
        parser.error('--lease-pid requires --geometry-only')
    if bool(a.extra_elevations) != bool(a.source_out_name):
        parser.error('--extra-elevations and --source-out-name go together')
    if a.extra_elevations and a.geometry_only:
        parser.error('--extra-elevations has no geometry phase')
    return argparse.Namespace(**{**vars(a), 'rss_gb': rss_gb})
