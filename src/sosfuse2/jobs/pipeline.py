#!/usr/bin/env python3
"""Bounded, independent state processes sharing the runner's GPU token.

The controller owns no CUDA objects; preflight reads the selected states and settings.
--runner is a subprocess testing seam; exit zero delegates pack verification to
the production runner, and is not independent authentication of arbitrary jobs.
"""

import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from sosfuse2.backends.vram_budget import KSPLIT_STATE_VRAM_GB
from sosfuse2.foundation import paths
from sosfuse2.foundation.top import NORMALIZATION_TOP_KM
from sosfuse2.foundation.host_limits import (
    default_rss_gb,
    default_workers,
    ksplit_fallback_warning,
    rss_cap_gb,
    small_host,
    usable_ram_gb,
)

THREAD_ENV = (
    'OMP_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
    'NUMEXPR_NUM_THREADS',
    'BLIS_NUM_THREADS',
)
# Process pools of one state's CPU preparation (column_parallel, sun_parallel, ground_parallel, ray_geometry_parallel).
# Unset, each pool takes every usable CPU, so W states prepared at once started W x cores processes
# (4 states x 12 workers, solar table 52 s).
PREP_WORKER_ENV = (
    'SOSFUSE2_COLUMN_WORKERS',
    'SOSFUSE2_SUN_WORKERS',
    'SOSFUSE2_GROUND_WORKERS',
    'SOSFUSE2_GEOMETRY_WORKERS',
)
SAFE_ID = re.compile(r'(?!(?i:GPU_SERVICE)\Z)[A-Za-z0-9_-]+\Z')
SAMPLE_INTERVAL = 0.1
TERMINATE_GRACE = 2.0
SERVICE_START_SECONDS = 30  # wait for the persistent service's ready file


def clocks():
    return dict(timestamp_ns=time.time_ns(), monotonic_ns=time.monotonic_ns())


CORES_LEFT_FREE = 4  # for the resident GPU service, the queue, telemetry and the OS
WORKER_RSS_GB = 3.0
RAM_SHARE = 0.8


def slot_workers(states, persistent):
    """Worker count from the slot memory budget, or None when no slot budget is set.

    A persistent queue budgets for one service and one worker per state. A separate runner uses a full process per state.
    """
    from sosfuse2.backends.device_profile import select

    name, _ = gpu_memory()
    _, p, _ = select(name)
    slot = p.get('slot_pss_gb')
    if not slot:
        return None
    if persistent:
        n = int((slot - p['service_pss_gb']) // p['worker_pss_gb'])
    else:
        n = int(slot // p['state_process_pss_gb'])
    return max(1, min(states, n))


def auto_workers(states, threads, backend='numpy', persistent=False):
    """States prepared at once when --workers is not given: as many as the cores read right now allow with
    [CORES_LEFT_FREE] kept back, never more than the states or than [RAM_SHARE] of usable Linux RAM holds (minimum
    one worker). State preparation is single-threaded. Non-Linux hosts and hosts under 48 GB usable RAM
    normally keep at most 2 workers unless a GPU slot profile supplies the worker count."""
    ram = usable_ram_gb() if sys.platform == 'linux' else None
    by_ram = max(1, int(ram * RAM_SHARE // WORKER_RSS_GB)) if ram is not None else math.inf
    if backend == 'cupy':
        slot = slot_workers(states, persistent)
        if slot is not None:
            return max(1, min(slot, by_ram, cpu_budget() // threads))
    if small_host():  # non-Linux hosts and Linux hosts under 48 GB keep 2
        return max(1, min(states, 2, by_ram, cpu_budget() // threads))
    by_cores = max(1, (cpu_budget() - CORES_LEFT_FREE) // threads)
    return max(1, min(states, by_cores, by_ram))


VRAM_SHARE = 0.85  # of the GPU memory free at queue start; the rest for the context, LUTs and fragmentation


def gpu_memory():
    """(name, free GB) of the visible GPU from nvidia-smi; the controller never initializes CUDA itself."""
    import subprocess

    dev = (os.environ.get('CUDA_VISIBLE_DEVICES') or '0').split(',')[0]
    try:
        out = (
            subprocess.run(
                ['nvidia-smi', '-i', dev, '--query-gpu=name,memory.free', '--format=csv,noheader,nounits'],
                capture_output=True,
                text=True,
                timeout=20,
                check=True,
            )
            .stdout.strip()
            .splitlines()[0]
        )
        name, free = [x.strip() for x in out.rsplit(',', 1)]
        return name, float(free) / 1024.0
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None, None


def auto_gpu_active(workers, backend):
    """Persistent-service states resident on the GPU at once when --gpu-active is not given: as many as [VRAM_SHARE]
    of the free GPU memory holds at the device profile's per-state cost, capped by workers. The cost includes
    [KSPLIT_STATE_VRAM_GB] unless SOSFUSE2_KSPLIT=0. The NumPy path defaults to 2."""
    if backend != 'cupy':
        return max(1, min(workers, 2))
    from sosfuse2.backends.device_profile import select

    name, free = gpu_memory()
    _, profile, _ = select(name)
    per = profile.get('state_vram_gb') or 3.7
    if os.environ.get('SOSFUSE2_KSPLIT', '').strip() != '0':  # KSPLIT is the CuPy default (source_solver.ksplit_setting)
        per += KSPLIT_STATE_VRAM_GB
    if free is None:
        return 1
    return max(1, min(workers, int(free * VRAM_SHARE // per)))


def prep_workers(workers, threads, host_cores, environ, column_budget=None):
    """Per-state pool sizes for the PREP_WORKER_ENV names the caller left unset: max(1, host_cores // workers), and
    the column builds max(--threads, column_budget // workers) (its help; column_budget = cpu_budget(), which keeps
    macOS at 4: the RSS guard counts the state process only, not these pool children).
    A name with a nonempty value is kept as given (each module's workers() treats empty as unset the same way).
    Pool sizes preserve prepared values within rtol 1e-6 (parallel module tests).
    Returns (per_state, explicit names, {name: value} to export)."""
    per_state = max(1, host_cores // max(1, workers))
    column = max(threads, (host_cores if column_budget is None else column_budget) // max(1, workers))
    explicit = [k for k in PREP_WORKER_ENV if environ.get(k, '').strip()]
    updates = {
        k: str(column if k == 'SOSFUSE2_COLUMN_WORKERS' else per_state) for k in PREP_WORKER_ENV if k not in explicit
    }
    return per_state, explicit, updates


def cpu_budget():
    if sys.platform == 'darwin':
        return min(4, os.cpu_count() or 1)
    if sys.platform == 'linux':
        return default_workers()
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


class PipelineParser(argparse.ArgumentParser):
    def error(self, message):
        super().error(message if 'E_PIPELINE_' in message else 'E_PIPELINE_ARGUMENTS: ' + message)


def parser():
    p = PipelineParser(prog='python -m sosfuse2 pipeline', description=__doc__)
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
        default=os.environ.get('SOSFUSE2_COLUMN_CACHE'),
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
        help='Per state; its CPU preparation is single-threaded (measured) '
        'except the cold column builds, which use this many processes (SOSFUSE2_COLUMN_WORKERS)',
    )
    p.add_argument(
        '--rss-gb', type=float, help='Per state process; default from the host RAM and --workers ([default_rss_gb])'
    )
    p.add_argument(
        '--gpu-lock', type=Path,
        help='GPU lock file (default: per user and first visible device in the temporary folder). '
        'A device number and its UUID select different lock files.',
    )
    p.add_argument('--persistent', action='store_true', help='Resident service with interleaved state solves')
    p.add_argument(
        '--gpu-active',
        default='auto',
        help="Device-resident states; 'auto' from free VRAM and the device profile ([auto_gpu_active])",
    )
    p.add_argument('--legacy', action='store_true', help='Sequential baseline without GPU token; requires workers=1')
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
        '--block-size', type=int, choices=(128, 256), help='CUDA block size; default SOSFUSE2_BLOCK_SIZE or 128'
    )
    p.add_argument('--max-eval', type=int, default=64, help='evaluation limit of the source iteration (default 64)')
    p.add_argument('--group', type=int, default=32, help='table query: rays per CUDA block (default 32)')
    p.add_argument('--batch', type=int, default=25, help='table query: solar elevations per launch (default 25)')
    p.add_argument(
        '--fixed-boxes', action='store_true', help='observer boxes from one fixed Bundle on the device source'
    )
    p.add_argument('--settings-json', type=Path, help='settings JSON given to every state')
    p.add_argument(
        '--geometry-layers',
        type=int,
        choices=(1, 2),
        default=2,
        help='2 (default): common endpoint layer + per-height aerosol column; a state never removes the common layer',
    )
    p.add_argument(
        '--keep-geometry', action='store_true', help='leave the geometry cache of a state in place when the state ends'
    )
    p.add_argument('--attempt', type=int, default=1, help='attempt number written to the run records (default 1)')
    p.add_argument(
        '--polarization-model',
        choices=('depolarizing', 'preserving'),
        default='depolarizing',
        help='depolarizing (default); a state stops with E_UNSUPPORTED_POL_MODEL for preserving',
    )
    p.add_argument(
        '--stratosphere',
        choices=('on',),
        help='explicitly enable the stratospheric layer of the states; default honors state.stratosphere.status',
    )
    # These choices match density.add_arguments without importing it while building the parser.
    density_help = 'overrides the density block of every state, as in run_state'
    p.add_argument('--density-profile', choices=('exp8', 'usstd76'), help=density_help)
    p.add_argument('--ozone-profile', choices=('triangle', 'usstd76'), help=density_help)
    p.add_argument('--rayleigh-column', choices=('keep', 'usstd'), help=density_help)
    from sosfuse2.backends.flags_env import add_run_options  # standard library only

    add_run_options(p)
    return p


def fill_backend(a):
    """--backend auto and the reduced grid of the numpy backend (flags_env.resolve_backend), with a line for each value
    that was filled in. A second call changes nothing."""
    from sosfuse2.backends.flags_env import resolve_backend

    if not hasattr(a, '_requested_reduced'):
        a._requested_reduced = a.reduced
    a.backend, a.reduced, notes = resolve_backend(a.backend, a.reduced)
    for note in notes:
        print('pipeline: ' + note, file=sys.stderr, flush=True)
    return a


def default_gpu_lock(gpu=None):
    """Lock file shared by one user's pipelines on this host: the temporary folder with the user id in the name.

    The first visible device selects the lock. Device numbers and UUIDs are separate identifiers
    even when they refer to the same device.
    """
    user = f'-{os.getuid()}' if hasattr(os, 'getuid') else ''
    if gpu is None:
        gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')[0].strip()
    device = '' if str(gpu) in ('', '0') else '-gpu' + str(gpu).replace('/', '_')
    return Path(tempfile.gettempdir()) / f'sosfuse2_gpu{user}{device}.lock'


def _validate_budgets_and_mode(a, ids):
    if not 1 <= a.threads <= (os.cpu_count() or 1):
        raise ValueError('E_PIPELINE_CPU_BUDGET: invalid per-child threads')
    a.workers = auto_workers(len(ids), a.threads, a.backend, a.persistent) if a.workers == 'auto' else int(a.workers)
    if a.workers < 1 or not 1 <= a.threads <= (os.cpu_count() or 1) or a.workers * a.threads > cpu_budget():
        raise ValueError(
            'E_PIPELINE_CPU_BUDGET: workers*threads exceeds available CPU budget or invalid per-child threads'
        )
    cap = rss_cap_gb()
    if a.rss_gb is None:
        a.rss_gb = default_rss_gb(a.workers + a.persistent)  # the service is one more process
    if not math.isfinite(a.rss_gb) or not 0 < a.rss_gb <= cap:
        raise ValueError('E_PIPELINE_RSS_BUDGET: finite 0 < rss-gb <= %g required on this host' % cap)
    if a.max_eval < 2 or a.group < 1 or a.batch < 1 or a.attempt < 1:
        raise ValueError('E_PIPELINE_BUDGET: invalid runner budget')
    a.gpu_active = auto_gpu_active(a.workers, a.backend) if a.gpu_active == 'auto' else int(a.gpu_active)
    if a.gpu_active < 1 or (a.persistent and a.legacy):
        raise ValueError('E_PIPELINE_MODE: positive gpu-active; persistent excludes legacy')
    if a.legacy and (a.workers != 1 or a.gpu_lock is not None):
        raise ValueError('E_PIPELINE_MODE: legacy requires workers=1 and no gpu-lock')
    if a.backend == 'numpy' and not a.reduced:
        raise ValueError('E_PIPELINE_MODE: numpy requires reduced')
    if sys.platform == 'darwin' and (a.backend != 'numpy' or not a.reduced):
        raise ValueError('E_PIPELINE_MODE: Mac requires numpy + reduced')


def _read_queue_states(path, ids):
    try:
        doc = json.loads(path.read_text())
        states = list(doc['states'])
        if doc.get('parent'):
            inherited = json.loads((path.parent / doc['parent']).read_text())['states']
            own = {s['id'] for s in states}
            states.extend(s for s in inherited if s['id'] not in own)
        for i in ids:
            if sum(s['id'] == i and bool(s.get('runnable')) for s in states) != 1:
                raise ValueError('E_PIPELINE_STATE_ID: exactly one runnable state required for ' + i)
    except (OSError, KeyError, TypeError, AttributeError, json.JSONDecodeError) as e:
        raise ValueError('E_PIPELINE_STATES_INPUT: invalid states or parent input') from e
    return states


def _validate_first_light(a, states, ids):
    # Same first-light split rule as the runner, for every state before any process starts (split profile: C2 8.6 s launches).
    from sosfuse2.backends.device_profile import first_light_split_error, select, smi_device_name

    pname, profile, _ = select(smi_device_name())
    flags = [f for f in os.environ.get('SOSFUSE2_KERNEL_FLAGS', '').replace(' ', '').split(',') if f]
    for i in ids:
        st = next(s for s in states if s['id'] == i and s.get('runnable'))
        layer = st.get('stratosphere') if isinstance(st.get('stratosphere'), dict) else {}
        on = a.stratosphere == 'on' or layer.get('status') == 'enabled'
        try:
            tau = float(st.get('parameters', st).get('stratosphere_tau550', 0.0) or 0.0)
        except (TypeError, ValueError):
            tau = 0.0
        err = first_light_split_error(flags, on and tau > 0, pname, profile)
        if err:
            raise ValueError(err.replace('E_LAUNCH_BUDGET_CONFIG', 'E_LAUNCH_BUDGET_CONFIG ' + i, 1))


def _validate_queue_inputs(a, states, ids):
    if a.runner is not None and not a.runner.is_file():
        raise ValueError('E_PIPELINE_RUNNER: runner must be a Python file')
    if a.settings_json is not None and not a.settings_json.is_file():
        raise ValueError('E_PIPELINE_SETTINGS: settings-json file does not exist')
    if not a.legacy or a.persistent:
        from sosfuse2.solve.configuration import check_queue_transport

        try:
            queue_settings = json.loads(a.settings_json.read_text()) if a.settings_json else {}
            if not isinstance(queue_settings, dict):
                raise ValueError('settings must be an object')
        except (OSError, ValueError) as exc:
            raise ValueError('E_PIPELINE_SETTINGS: invalid settings-json') from exc
        selected = [s for s in states if s['id'] in ids and s.get('runnable')]
        check_queue_transport(queue_settings, selected, persistent=a.persistent, gpu_lock=not a.legacy)


def _resolve_queue_paths(a, ids):
    a.ids = ids
    a.states = a.states.resolve()
    a.work_root = a.work_root.resolve()
    a.geometry_cache = (a.geometry_cache or a.work_root / 'geometry_cache').resolve()
    # Column cache is on by default for full-grid runs; '--column-cache off' disables it.
    if a.column_cache is not None and str(a.column_cache) == 'off':
        a.column_cache = None
    elif a.column_cache is None and not a.reduced:
        a.column_cache = a.geometry_cache / 'column_cache'
    if a.runner is not None:
        a.runner = a.runner.resolve()
    if a.settings_json is not None:
        a.settings_json = a.settings_json.resolve()
    if not a.legacy and a.gpu_lock is None:
        a.gpu_lock = default_gpu_lock()
    if a.gpu_lock is not None:
        a.gpu_lock = a.gpu_lock.resolve()
    return a


def validate(a):
    """Complete read-only preflight before starting any state process."""
    a = fill_backend(a)
    if a.work_root is None:
        raise ValueError('E_PIPELINE_ARGUMENTS: --work-root required')
    ids = a.ids.split(',')
    if not ids or any(not SAFE_ID.fullmatch(i) for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('E_PIPELINE_IDS: nonempty, unique safe IDs required')
    _validate_budgets_and_mode(a, ids)
    states = _read_queue_states(a.states, ids)
    if a.backend == 'cupy':
        _validate_first_light(a, states, ids)
    _validate_queue_inputs(a, states, ids)
    return _resolve_queue_paths(a, ids)


def child_command(a, state_id):
    cmd = [sys.executable, '-B', str(a.runner)] if a.runner is not None else paths.module_command('jobs.run_state')
    cmd += ['--id', state_id, '--out-name', state_id]
    for key in (
        'states',
        'work_root',
        'geometry_cache',
        'threads',
        'rss_gb',
        'backend',
        'block_size',
        'max_eval',
        'group',
        'batch',
        'settings_json',
        'geometry_layers',
        'attempt',
        'polarization_model',
        'stratosphere',
        'density_profile',
        'ozone_profile',
        'rayleigh_column',
        'gpu_lock',
        'column_cache',
    ):
        value = getattr(a, key)
        if value is not None:
            cmd.extend(['--' + key.replace('_', '-'), str(value)])
    for key in ('reduced', 'fixed_boxes', 'keep_geometry'):
        if key == 'reduced' and a.runner is None and not getattr(a, '_requested_reduced', a.reduced):
            continue
        if getattr(a, key):
            cmd.append('--' + key.replace('_', '-'))
    return cmd


def linux_sample(pid):
    """Only this child's accumulated CPU time and resident bytes, not wall time."""
    try:
        raw = Path(f'/proc/{pid}/stat').read_text()
        fields = raw[raw.rfind(')') + 2 :].split()
        return dict(
            cpu_seconds=(int(fields[11]) + int(fields[12])) / os.sysconf('SC_CLK_TCK'),
            rss_bytes=int(fields[21]) * os.sysconf('SC_PAGE_SIZE'),
        )
    except (OSError, ValueError, IndexError):
        return None


def log_code(log):
    """The last E_ code in the final 32 KiB of a log, or None."""
    try:
        with log.open('rb') as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 32768))
            codes = re.findall(r'\bE_[A-Z][A-Z0-9_]*\b', f.read().decode('utf-8', errors='replace'))
        if codes:
            return codes[-1]
    except OSError:
        pass
    return None


def failure_reason(log, code):
    return log_code(log) or ('E_CHILD_SIGNAL' if code < 0 else 'E_CHILD_EXIT')


def kill_group(pid, signum):
    """Signal the process group of `pid`; False when no live process was left to receive it."""
    # start_new_session makes each child PID the process-group identifier.
    try:
        os.killpg(pid, signum)
    except ProcessLookupError:
        return False
    except PermissionError:
        if sys.platform != 'darwin':
            raise  # macOS: EPERM for an all-zombie group
        return False
    return True


def queue_environment(a):
    """Return the environment shared by the queue's children and the record of its preparation workers."""
    env = paths.child_env(dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))  # children import sosfuse2 in-tree too
    env.update({key: str(a.threads) for key in THREAD_ENV})
    # Each state's preparation pools share the host's usable CPUs with the other states prepared at once (bytes
    # unchanged by construction); --workers 1 gives every pool all of them, the children's own default.
    host_cores = default_workers()
    per_state, explicit, updates = prep_workers(a.workers, a.threads, host_cores, env, cpu_budget())
    env.update(updates)
    prep = dict(
        host_cores=host_cores,
        states_at_once=a.workers,
        per_state=per_state,
        explicit=explicit,
        env={k: env.get(k) for k in PREP_WORKER_ENV},
    )
    if a.column_cache is not None:
        env['SOSFUSE2_COLUMN_CACHE'] = str(a.column_cache.resolve())
    else:
        env.pop(
            'SOSFUSE2_COLUMN_CACHE', None
        )  # off (incl. the literal 'off' of the environment) must not reach a child as a folder name
    return env, prep


class ServiceProcess:
    """The persistent GPU service of one queue: its process, log stream and session folder.

    Every attribute stays None until `start` creates it, so `stop` releases whatever a failed start left behind.
    `failure` records how a service failed (stage, cause, its own exit code and, after `stop`, the last error code
    in the final 32 KiB of its log) for the queue summary; it stays None for a service that ran until `stop` ended it. `stop` looks for an
    exit of the service's own before it sends the signal, so an exit while the last states were collected counts. A
    later end counts too when it is certain: the service ended with a status other than the signals of `stop` that
    `kill_group` delivered (the service keeps the default action of SIGTERM), for example a SIGKILL from elsewhere
    after the grace when the SIGKILL of `stop` found no live process. An end with the status of a delivered signal
    cannot be told apart from that signal and is not recorded; on Linux a signal is also delivered to a group whose
    processes have exited but are not yet collected.
    """

    def __init__(self):
        self.process = self.log = self.session = self.failure = None

    def start(self, a, env, logs):
        """Start the service and wait for its ready file. Adds the session root and key to `env` for the children."""
        self.session = tempfile.TemporaryDirectory(prefix='sos-persistent-')
        env.update(SOS_PERSISTENT_ROOT=self.session.name, SOS_PERSISTENT_KEY=os.urandom(32).hex())
        self.log = (logs / 'GPU_SERVICE.log').open('w')
        self.process = subprocess.Popen(
            [
                sys.executable,
                '-B',
                '-m',
                'sosfuse2.jobs.pipeline_execution',
                self.session.name,
                a.backend,
                str(a.gpu_lock),
                str(a.gpu_active),
                str(a.rss_gb),
            ],
            env=env,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.monotonic() + SERVICE_START_SECONDS
        while not (Path(self.session.name) / 'ready').exists():
            code = self.process.poll()
            if code is not None:
                self.failure = dict(stage='start', cause='exit', exit_code=code)
                raise RuntimeError('E_PERSISTENT_SERVICE_START')
            if time.monotonic() > deadline:
                self.failure = dict(stage='start', cause='timeout', exit_code=None)
                raise RuntimeError('E_PERSISTENT_SERVICE_START_TIMEOUT')
            time.sleep(0.05)

    def lost(self):
        """True once a started service has exited; the first exit seen is kept in `failure`."""
        code = self.process.poll() if self.process is not None else None
        if code is not None and self.failure is None:
            self.failure = dict(stage='run', cause='exit', exit_code=code)
        return code is not None

    def stop(self):
        if self.process is not None:
            self.lost()  # an exit of its own, seen before this stop signals the service, is a failure
            delivered = set()  # the signals of this stop that kill_group delivered
            if kill_group(self.process.pid, signal.SIGTERM):
                delivered.add(signal.SIGTERM)
            try:
                code = self.process.wait(timeout=TERMINATE_GRACE)
            except subprocess.TimeoutExpired:
                if kill_group(self.process.pid, signal.SIGKILL):
                    delivered.add(signal.SIGKILL)
                code = self.process.wait()
            if self.failure is None and -code not in delivered:
                # The service ended after the last look, on its own or by a signal this stop did not deliver.
                self.failure = dict(stage='run', cause='exit', exit_code=code)
        if self.log is not None:
            self.log.close()
            if self.failure is not None:
                code, log = self.failure['exit_code'], Path(self.log.name)
                self.failure['reason'] = log_code(log) if code is None else failure_reason(log, code)
        if self.session is not None:
            self.session.cleanup()


class Children:
    """The queue's running state processes: `active` maps a process-group leader pid to (process, log stream, row)."""

    def __init__(self):
        self.active = {}
        self.sample_count = 0

    def launch(self, a, row, env):
        """Start the child of one state. A launch failure is recorded on the row and leaves `active` unchanged."""
        row['start'] = clocks()
        stream = Path(row['log']).open('w')
        try:
            proc = subprocess.Popen(
                child_command(a, row['id']),
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            stream.close()
            row.update(end=clocks(), status='failed', reason='E_CHILD_LAUNCH', detail=f'{type(exc).__name__}: {exc}')
            return
        row.update(pid=proc.pid, status='running')
        self.active[proc.pid] = (proc, stream, row)

    def finish(self, pid, code, reason=None):
        """Record the outcome of an exited child on its row."""
        proc, stream, row = self.active.pop(pid)
        stream.close()
        row.update(
            end=clocks(),
            exit_code=code,
            status='succeeded' if code == 0 and reason is None else 'failed',
            reason=reason if reason is not None else (None if code == 0 else failure_reason(Path(row['log']), code)),
        )

    def poll(self, samples, sampled):
        """Write one CPU sample per running child where the platform provides it, and finish the children that exited."""
        for pid, (proc, _stream, row) in list(self.active.items()):
            if sampled:
                sample = linux_sample(pid)
                if sample is not None:
                    samples.write(json.dumps(dict(id=row['id'], pid=pid, **clocks(), **sample)) + '\n')
                    self.sample_count += 1
            code = proc.poll()
            if code is not None:
                self.finish(pid, code)
        samples.flush()

    def terminate(self, reason):
        """Stop every running child (TERM, then KILL after the grace period) and record `reason` on each row."""
        owned = list(self.active)
        for pid in owned:
            kill_group(pid, signal.SIGTERM)
        # Retain group identities until escalation: the leader may exit while a
        # descendant ignores TERM, and polling the leader alone would miss it.
        deadline = time.monotonic() + TERMINATE_GRACE
        while time.monotonic() < deadline:
            live = False
            for pid in owned:
                try:
                    os.killpg(pid, 0)
                    live = True
                except ProcessLookupError:
                    pass
                except PermissionError:
                    # macOS answers EPERM for a group whose members are all zombies after a timeout: nothing left to signal; the leader is reaped below.
                    pass
                self.active[pid][0].poll()
            if not live:
                break
            time.sleep(0.05)
        for pid in owned:
            kill_group(pid, signal.SIGKILL)
        for pid in owned:
            self.finish(pid, self.active[pid][0].wait(), reason)


def record_events(a, rows, logs):
    """Read the PHASE events of every log into the rows; return the queue's attach-cache and column-cache totals.

    Each row gains its column-cache and attach-cache counts, its profile events and its KSPLIT decision. A KSPLIT
    fallback is also kept on the row and printed to stderr as a warning.
    """
    counts = {r['id']: dict(hit=0, miss=0, invalid=0, disabled=0) for r in rows}
    profiles = {r['id']: [] for r in rows}  # ②b PROFILE evidence (run_state host, persistent service upload)
    attach = {r['id']: dict(hit=0, miss=0, unused=0, disabled=0) for r in rows}
    decisions = {r['id']: None for r in rows}
    for path in [*(Path(r['log']) for r in rows), logs / 'GPU_SERVICE.log']:
        if not path.is_file() or (path.name == 'GPU_SERVICE.log' and not a.persistent):
            continue
        # A log holds whatever the state printed; a byte that is not UTF-8 must not cost the queue its summary.
        with path.open(encoding='utf-8', errors='replace') as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict) and event.get('phase') == 'column_cache' and event.get('id') in counts:
                    if event.get('result') in counts[event['id']]:
                        counts[event['id']][event['result']] += 1
                if isinstance(event, dict) and event.get('phase') == 'profile' and event.get('id') in profiles:
                    profiles[event['id']].append(
                        {
                            k: v
                            for k, v in event.items()
                            if k not in ('event', 'id', 'phase', 'utc', 'timestamp_ns', 'monotonic_ns', 'pid')
                        }
                    )
                if isinstance(event, dict) and event.get('phase') == 'attach_cache' and event.get('id') in attach:
                    if event.get('result') in attach[event['id']]:
                        attach[event['id']][event['result']] += 1
                if isinstance(event, dict) and event.get('phase') == 'ksplit' and event.get('id') in decisions:
                    decisions[event['id']] = event.get('decision')
                if isinstance(event, dict) and event.get('phase') == 'KSPLIT_FALLBACK':
                    for row in rows:
                        if row['id'] == event.get('id'):
                            row.setdefault('ksplit_fallback', []).append(event)
                            print(ksplit_fallback_warning(event, row['id']), file=sys.stderr, flush=True)
    for row in rows:
        row['column_cache'] = counts[row['id']]
    for row in rows:
        row['attach_cache'] = attach[row['id']]
    for row in rows:
        row['profile'] = profiles[row['id']]
        row['ksplit'] = decisions[row['id']]
    return (
        {k: sum(v[k] for v in attach.values()) for k in ('hit', 'miss', 'unused', 'disabled')},
        {k: sum(v[k] for v in counts.values()) for k in ('hit', 'miss', 'invalid', 'disabled')},
    )


def write_whole(path, text):
    """Write text beside path and move it over path: an interrupted write leaves the previous file whole.

    The name beside it belongs to this call alone, so two queues that end in one work root at the same time each
    move a whole file, and it is removed when the write or the move fails."""
    part = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.part')
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        mode = None
    stream = part.open('x')
    try:
        with stream:
            if mode is not None and stat.S_ISREG(mode):
                os.fchmod(stream.fileno(), stat.S_IMODE(mode))
            stream.write(text)
        os.replace(part, path)
    except BaseException:
        with contextlib.suppress(OSError):
            part.unlink()
        raise


def run_queue(a):
    """Run an already validated queue, always retaining each child's outcome."""
    from ..atmosphere.components import production_only

    production_only()
    a.work_root.mkdir(parents=True, exist_ok=True)
    logs = a.work_root / 'logs' / str(time.time_ns())
    logs.mkdir(parents=True, exist_ok=False)
    env, prep = queue_environment(a)
    start = clocks()
    rows = [
        dict(id=i, out_name=i, status='pending', exit_code=None, reason=None, log=str(logs / (i + '.log')))
        for i in a.ids
    ]
    children = Children()
    index = 0
    interrupted = None
    controller_error = None
    controller_detail = None
    sampled = sys.platform.startswith('linux') and Path('/proc/self/stat').is_file()
    sample_path = logs / 'cpu_samples.jsonl'
    service = ServiceProcess()
    old_handlers = {}

    def on_signal(signum, _frame):
        nonlocal interrupted
        if interrupted is None:
            interrupted = signum

    samples = None
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            old_handlers[sig] = signal.signal(sig, on_signal)
        # Create an empty file on unsupported platforms too, preventing stale
        # samples from a previous run from being mistaken for this execution.
        samples = sample_path.open('w')
        if a.persistent:
            service.start(a, env, logs)
        while index < len(rows) or children.active:
            if service.lost():
                controller_error = 'E_PERSISTENT_SERVICE_LOST'
                break
            if interrupted is not None:
                break
            while index < len(rows) and len(children.active) < a.workers and interrupted is None:
                row = rows[index]
                index += 1
                children.launch(a, row, env)
            children.poll(samples, sampled)
            if children.active and interrupted is None:
                time.sleep(SAMPLE_INTERVAL)
    except Exception as exc:  # noqa: BLE001 - Record controller failure before cleaning up the children.
        controller_error = str(exc) if str(exc).startswith('E_PERSISTENT_') else 'E_PIPELINE_CONTROLLER'
        controller_detail = (
            f'{type(exc).__name__}: {exc}'  # the code alone hides the cause; the traceback goes to stderr
        )
        traceback.print_exc(file=sys.stderr)
    finally:
        reason = 'E_PIPELINE_INTERRUPTED' if interrupted is not None else controller_error or 'E_PIPELINE_CONTROLLER'
        if children.active:
            children.terminate(reason)
        for row in rows:
            if row['status'] == 'pending':
                row.update(
                    status='failed'
                    if controller_error and controller_error.startswith('E_PERSISTENT_')
                    else 'not_started',
                    reason=controller_error
                    or ('E_NOT_STARTED_SIGNAL' if interrupted is not None else 'E_NOT_STARTED_CONTROLLER'),
                )
        service.stop()
        if samples is not None:
            samples.close()
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
    success = interrupted is None and controller_error is None and all(r['status'] == 'succeeded' for r in rows)
    code = 128 + interrupted if interrupted is not None else (0 if success else 1)
    sample_count = children.sample_count
    summary = dict(
        complete=success,
        exit_code=code,
        signal=interrupted,
        reason='E_PIPELINE_INTERRUPTED' if interrupted is not None else controller_error,
        controller_detail=controller_detail,
        controller=dict(pid=os.getpid(), start=start, end=clocks()),
        workers=a.workers,
        threads=a.threads,
        prep_workers=prep,
        rss_gb=a.rss_gb,
        gpu_lock=str(a.gpu_lock) if a.gpu_lock is not None else None,
        legacy=a.legacy,
        persistent=a.persistent,
        gpu_active=a.gpu_active,
        logs=str(logs),
        service_pid=service.process.pid if service.process else None,
        service_failure=service.failure,
        cpu_sampling=dict(
            status='available' if sample_count else 'absent',
            reason=None if sample_count else ('E_CPU_SAMPLES_UNAVAILABLE' if sampled else 'E_CPU_SAMPLES_PLATFORM'),
            path=str(sample_path),
            count=sample_count,
            interval_seconds=SAMPLE_INTERVAL,
        ),
        states=rows,
    )
    summary['attach_cache'], summary['column_cache'] = record_events(a, rows, logs)
    write_whole(a.work_root / 'pipeline_summary.json', json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(
        json.dumps(dict(complete=success, exit_code=code, summary=str(a.work_root / 'pipeline_summary.json'))),
        flush=True,
    )
    return code


def column_cache_plan(a):
    # Same profile defaults as stratosphere.profile_config; no NumPy/CUDA imports.
    doc = json.loads(a.states.read_text())
    states = doc['states']
    ids = a.ids.split(',')
    if doc.get('parent'):
        own = {s['id'] for s in states}
        states += [s for s in json.loads((a.states.parent / doc['parent']).read_text())['states'] if s['id'] not in own]
    if len(set(ids)) != len(ids) or any(not SAFE_ID.fullmatch(i) for i in ids):
        raise ValueError('E_PIPELINE_IDS')
    groups = {}
    inactive = []
    for identifier in ids:
        found = [s for s in states if s['id'] == identifier and s.get('runnable')]
        if len(found) != 1:
            raise ValueError('E_PIPELINE_STATE_ID: ' + identifier)
        state = found[0]
        layer = state.get('stratosphere', {})
        if (
            not (a.stratosphere == 'on' or layer.get('status') == 'enabled')
            or float(state['parameters'].get('stratosphere_tau550', 0)) == 0
        ):
            inactive.append(identifier)
            continue
        center, sigma = float(layer.get('center_km', 21)), float(layer.get('sigma_km', 3))
        if (
            not math.isfinite(center + sigma)
            or not 0 <= center <= NORMALIZATION_TOP_KM
            or sigma < 1
            or layer.get('profile', 'gaussian') != 'gaussian'
        ):
            raise ValueError('E_PIPELINE_PROFILE')
        groups.setdefault((center, sigma), []).append(identifier)
    print(
        json.dumps(
            dict(
                profile_count=len(groups),
                profiles=[dict(center=c, sigma=s, ids=v) for (c, s), v in groups.items()],
                inactive_ids=inactive,
                assumption='Same grid settings assumed; ray hashes not computed; actual cache hits require identical input bytes.',
            )
        )
    )
    return 0


def resolve_plan(a):
    """--plan: the ids of one GPU list of a plan_queue.py plan, in its order, if the plan was made from these states."""
    if a.plan is None:
        if not a.ids:
            raise ValueError('E_PIPELINE_ARGUMENTS: --ids or --plan required')
        return a
    if a.ids:
        raise ValueError('E_PIPELINE_PLAN: --ids and --plan are exclusive')
    try:
        plan = json.loads(a.plan.read_text())
        inputs = plan['inputs']
        ids = {g['gpu']: g['ids'] for g in plan['gpus']}.get(a.plan_gpu)
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError('E_PIPELINE_PLAN: unreadable plan') from e
    if plan.get('version') != 1 or ids is None or not ids:
        raise ValueError('E_PIPELINE_PLAN: version 1 plan with a nonempty list for --plan-gpu required')
    import hashlib

    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    if sha(a.states) != inputs.get('states_sha256'):
        raise ValueError('E_PIPELINE_PLAN_STALE: --states differs from the planned states file')
    doc = json.loads(a.states.read_text())
    parent = doc.get('parent')
    states = list(doc['states'])
    if parent:
        if sha(a.states.parent / parent) != inputs.get('parent_sha256'):
            raise ValueError('E_PIPELINE_PLAN_STALE: parent states file differs from the planned one')
        own = {s['id'] for s in states}
        states += [s for s in json.loads((a.states.parent / parent).read_text())['states'] if s['id'] not in own]
    # The keys and groups also depend on the grid settings and the optical options the runner applies.
    settings = (
        sha(a.settings_json)
        if a.settings_json is not None and a.settings_json.is_file()
        else (None if a.settings_json is None else 'missing')
    )
    run = dict(
        settings_sha256=settings,
        reduced=bool(a.reduced),
        geometry_layers=a.geometry_layers,
        **{k: getattr(a, k) for k in ('stratosphere', 'density_profile', 'ozone_profile', 'rayleigh_column')},
    )
    planned = dict(
        settings_sha256=inputs.get('settings_sha256'),
        reduced=bool(inputs.get('reduced', False)),
        geometry_layers=inputs.get('geometry_layers'),
        **inputs.get('options', {}),
    )
    differ = sorted(k for k in run if run[k] != planned.get(k))
    if differ:
        raise ValueError('E_PIPELINE_PLAN_STALE: run arguments differ from the plan: ' + ','.join(differ))
    # Every GPU list together: each planned state exactly once, and (planned without --ids) every runnable state.
    every = [i for g in plan['gpus'] for i in g['ids']]
    runnable = [s['id'] for s in states if s.get('runnable')]
    if (
        len(every) != len(set(every))
        or set(every) != set(inputs.get('ids', ()))
        or any(runnable.count(i) != 1 for i in every)
        or (not inputs.get('ids_explicit') and set(every) != set(runnable))
    ):
        raise ValueError('E_PIPELINE_PLAN: GPU lists must hold every planned runnable state exactly once')
    a.ids = ','.join(ids)
    return a


def main(argv=None):
    p = parser()
    try:
        a = p.parse_args(argv)
    except (ValueError, OSError, KeyError, TypeError) as e:
        p.error(str(e))
    from sosfuse2.backends.flags_env import run_options_environment

    # The option values are in the environment while the queue runs, so its children inherit them, and are taken out
    # again when main returns or fails: a later call in the same process starts from the caller's environment.
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(run_options_environment(a, os.environ))
            if a.plan is None and not a.ids:  # before the device is looked for
                raise ValueError('E_PIPELINE_ARGUMENTS: --ids or --plan required')
            if a.column_cache_plan:  # read from the states file alone: no backend, so no device is looked for
                return column_cache_plan(resolve_plan(a))
            a = resolve_plan(fill_backend(a))
            a = validate(a)
        except (ValueError, OSError, KeyError, TypeError) as e:
            p.error(str(e))
        return run_queue(a)


if __name__ == '__main__':
    sys.exit(main())
