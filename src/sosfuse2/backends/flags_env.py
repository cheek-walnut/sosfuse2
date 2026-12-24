#!/usr/bin/env python3
"""Print shell exports for a named sosfuse2 kernel config (sosfuse2/backends/configs/<name>.json).

usage: flags=$(python -m sosfuse2.backends.flags_env C3) && eval "$flags"
Checks: active flags are validated by flags, none is automatic or diagnostic; retired names warn and disappear,
block size 128/256. Physical dependency checks run when source_solver.Kernel attaches the state.
The exports set retired variables; a run file or --config NAME replaces them.

read_execution combines the run file with the options --config, --ground-sh, --device-profile and --block-size.
apply_cache_options writes the two cache options into the command's copy of the environment.

resolve_backend fills in what was not typed: --backend auto (the default) is cupy when nvidia-smi names a visible
device and numpy on a machine without CUDA (cuda_device_present), and numpy selects the reduced grid, the only one it solves."""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

from sosfuse2.foundation import paths, run_file

HERE = paths.CONFIGS
AUTOMATIC = {'STRATO', 'TROPO_MIE', 'AEROSOL_2L', 'LAYERED_AIR', 'AEROSOL_POL'}
DIAGNOSTIC = {'EXP_SECTION_CLOCKS'}  # wrong-physics / observer-only flags


def _kernel_config(path):
    """The parsed config, or None when the file is not readable JSON with kernel_flags and block_size."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and 'kernel_flags' in data and 'block_size' in data else None


def load(name):
    from sosfuse2.backends.flags import RETIRED_FLAGS, resolve_config

    if '/' in name or '\\' in name:
        raise SystemExit(f'E_CONFIG_UNKNOWN: {name!r}: expected a kernel config name')
    path = HERE / f'{name}.json'
    if not path.is_file():
        raise SystemExit(f'E_CONFIG_UNKNOWN: {name!r}: no backends/configs/{name}.json')
    c = _kernel_config(path)
    if c is None:  # e.g. devices.json in the same folder
        kernels = sorted(p.stem for p in HERE.glob('*.json') if _kernel_config(p) is not None)
        raise SystemExit(f'E_CONFIG_UNKNOWN: {name!r}: backends/configs/{name}.json is not a kernel config '
                         f'(kernel configs: {", ".join(kernels)})')
    flags = c['kernel_flags']
    resolved = resolve_config(flags)
    bs = c['block_size']
    bad = [f for f in resolved.flags if f in AUTOMATIC or f in DIAGNOSTIC]
    active = [f for f in flags if f not in RETIRED_FLAGS]
    if bad or len(set(active)) != len(active):
        raise SystemExit(f'E_CONFIG_FLAGS: {name}: {bad or "duplicates"}')
    if bs not in (128, 256):
        raise SystemExit(f'E_CONFIG_BLOCK: {name}: {bs}')
    c['kernel_flags'] = list(resolved.flags)
    return c


def add_run_options(parser):
    """Options for the settings a full run usually changes. read_execution and apply_cache_options read them."""
    parser.add_argument(
        '--config',
        metavar='NAME',
        help='kernel config backends/configs/NAME.json (for instance C3): sets kernel_flags and block_size',
    )
    parser.add_argument('--ground-sh', type=int, choices=(0, 16, 24, 32), help='ground convolution order')
    parser.add_argument('--device-profile', metavar='NAME', help='profile of backends/configs/devices.json')
    parser.add_argument(
        '--compile-cache', metavar='DIR', help='CUDA runtime compilation cache; sets SOSFUSE2_COMPILE_CACHE'
    )
    parser.add_argument(
        '--attach-cache', metavar='DIR|off', help='stratosphere attach cache folder, or off; sets STRATO_ATTACH_CACHE'
    )


def add_execution_file(parser):
    """--settings-json for a command whose physics comes from a stored source or a fixed case."""
    parser.add_argument(
        '--settings-json', type=Path,
        help='run file; this command reads its execution values and ignores the other sections',
    )
    parser.set_defaults(execution_only=True)


def read_execution(args, environ):
    """The execution values of a command: its run file, the retired variables of `environ`, then the typed options.

    Takes the retired variables out of `environ` and reports them. Raises ValueError for an unknown config, for a
    --block-size that differs from the config's and for a value out of range."""
    options = {}
    config = None
    typed = hasattr(args, 'config')  # the command has the options of add_run_options
    block = getattr(args, 'block_size', None) if typed else None
    if typed and args.config is not None:
        try:
            config = load(args.config)
        except SystemExit as e:
            raise ValueError(str(e)) from None
        if block is not None and block != config['block_size']:
            raise ValueError(
                f"E_KERNEL_BLOCK_SIZE: --block-size {block} differs from block_size {config['block_size']} "
                f'of --config {args.config}'
            )
        options.update(kernel_flags=tuple(sorted(config['kernel_flags'])), block_size=config['block_size'])
    if typed:
        given = dict(ground_sh=args.ground_sh, device_profile=args.device_profile, block_size=block)
        options.update((name, value) for name, value in given.items() if value is not None)
    if getattr(args, 'column_workers', None) is not None:  # plan_queue
        options['column_workers'] = args.column_workers
    file = getattr(args, 'run_file', None)
    if file is None:
        file = run_file.load(getattr(args, 'settings_json', None))
    if getattr(args, 'execution_only', False) and (file.settings or file.state):
        print('W_RUN_FILE: this command reads only the execution section', file=sys.stderr, flush=True)
    result = run_file.execution(environ, file, options)
    if config and config.get('single_launch') and result.values.get('launch_cells'):
        raise ValueError(f'E_CONFIG_LAUNCH_CELLS: {args.config} needs one launch per cell grid; remove launch_cells')
    if result.retired:
        print(run_file.retired_message(result.retired), file=sys.stderr, flush=True)
    return result


def apply_cache_options(args, environ):
    """Write --compile-cache and --attach-cache into `environ`. An option that was not given leaves its variable as
    it is; a blank one writes an empty value, which selects the default like an empty variable."""
    if args.compile_cache is not None:
        text = args.compile_cache.strip()
        environ['SOSFUSE2_COMPILE_CACHE'] = str(Path(text).resolve()) if text else ''
    if args.attach_cache is not None:
        text = args.attach_cache.strip()
        environ['STRATO_ATTACH_CACHE'] = 'off' if text.lower() == 'off' else str(Path(text).resolve()) if text else ''


def cuda_device_present(environ):
    """Whether --backend auto has a CUDA device to use, without initializing CUDA. False on a Mac, when
    CUDA_VISIBLE_DEVICES is set and blank (every device hidden), and when the machine has neither nvidia-smi nor CuPy.
    True when nvidia-smi names the visible device and CuPy is installed. The cases in between are E_BACKEND_AUTO, so
    the choice between a full CUDA table and a reduced NumPy table is not made silently: nvidia-smi without an
    answering device, CuPy installed without nvidia-smi on PATH, and a device without CuPy. stokes
    --observer-backend auto runs the same check for an unrefracted source solved on CUDA and stops in the same cases."""
    if sys.platform == 'darwin':
        return False
    visible = environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None and not visible.strip():
        return False
    if shutil.which('nvidia-smi') is None:
        if importlib.util.find_spec('cupy') is None:
            return False
        raise ValueError(
            'E_BACKEND_AUTO: CuPy is installed but nvidia-smi is not on PATH; pass --backend cupy or --backend numpy'
        )
    from sosfuse2.backends.device_profile import smi_device_name

    if smi_device_name(visible) is None:
        raise ValueError(
            'E_BACKEND_AUTO: nvidia-smi is installed but names no visible device; pass --backend cupy or --backend numpy'
        )
    if importlib.util.find_spec('cupy') is None:
        raise ValueError(
            'E_BACKEND_AUTO: nvidia-smi names a CUDA device but CuPy is not installed; install the gpu extra '
            '(pip install ".[gpu]") or pass --backend numpy'
        )
    return True


def resolve_backend(backend, reduced, environ, *, full_numpy=False, cuda=None):
    """(backend, reduced, notes) for the typed --backend and --reduced. 'auto' becomes cupy when `cuda()` (default
    cuda_device_present) is true and numpy otherwise. NumPy solves only the reduced grid, so numpy turns `reduced` on unless `full_numpy` (a phase that
    runs on NumPy at full resolution, such as --geometry-only). Typed values are kept. `notes` are the lines to show
    the person for each value that was filled in."""
    notes = []
    if backend == 'auto':
        available = cuda() if cuda else cuda_device_present(environ)
        backend = 'cupy' if available else 'numpy'
        notes.append(f'--backend auto: {backend} ' + ('(CUDA device found)' if backend == 'cupy' else '(no CUDA device)'))
    if backend == 'numpy' and not reduced and not full_numpy:
        reduced = True
        notes.append('W_REDUCED_GRID: NumPy enabled --reduced for software validation only. '
                     'Use --backend cupy for the full grid.')
    return backend, reduced, notes


if __name__ == '__main__':
    c = load(sys.argv[1] if len(sys.argv) > 1 else 'C3')
    print(run_file.retired_message(('SOSFUSE2_KERNEL_FLAGS', 'SOSFUSE2_BLOCK_SIZE')), file=sys.stderr)
    print(f"export SOSFUSE2_BLOCK_SIZE={c['block_size']} SOSFUSE2_KERNEL_FLAGS={','.join(sorted(c['kernel_flags']))}")
