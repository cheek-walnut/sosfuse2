"""The processes of one queue: a child for each running state and the optional persistent GPU service.

Each child leads its own process group, so a stop reaches its preparation workers too.
"""

import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ..foundation import paths, run_file
from ..foundation.events import clocks
from ..foundation.host_limits import THREAD_ENV, default_workers
from . import queue_capacity
from .pipeline_logs import failure_reason, log_code
from .queue_inputs import QUEUE_OPTIONS

TERMINATE_GRACE = 2.0
SERVICE_START_SECONDS = 30  # wait for the persistent service's ready file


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
        *QUEUE_OPTIONS,
        'gpu_lock',
        'column_cache',
    ):
        value = getattr(a, key)
        if value is not None:
            cmd.extend(['--' + key.replace('_', '-'), str(value)])
    for key in ('reduced', 'fixed_boxes', 'keep_geometry'):
        if key == 'reduced' and a.runner is None and not getattr(a, 'requested_reduced', a.reduced):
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


def queue_environment(a, environ):
    """Return the environment and the execution values shared by the queue's children, and the record of its
    preparation workers."""
    env = paths.child_env(dict(environ, PYTHONDONTWRITEBYTECODE='1'))  # children import sosfuse2 in-tree too
    env.update({key: str(a.threads) for key in THREAD_ENV})
    # Each state's preparation pools share the host's usable CPUs with the other states prepared at once (bytes
    # unchanged by construction); --workers 1 gives every pool all of them, the children's own default.
    host_cores = default_workers()
    execution = run_file.Execution(dict(a.execution.values), dict(a.execution.sources))
    per_state, explicit, sizes = queue_capacity.prep_workers(
        a.workers, a.threads, host_cores, execution.values, queue_capacity.cpu_budget()
    )
    planned = getattr(a, 'plan_resources', None)
    if planned and planned['workers'] == a.workers:
        sizes = planned['pools']  # sized for all the queues of the plan, which share this host
    for name, size in sizes.items():
        execution.set(name, size, 'derived')
    prep = dict(
        host_cores=host_cores,
        states_at_once=a.workers,
        per_state=per_state,
        explicit=explicit,
        pools={name: execution.values[name] for name in run_file.POOLS},
    )
    if a.column_cache is not None:
        env['SOSFUSE2_COLUMN_CACHE'] = str(a.column_cache.resolve())
    else:
        env.pop(
            'SOSFUSE2_COLUMN_CACHE', None
        )  # off (incl. the literal 'off' of the environment) must not reach a child as a folder name
    env[run_file.SOURCES_ENV] = run_file.inherited(a, execution)
    return env, execution, prep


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
                str(a.settings_json),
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
        """Close the log and session even if an earlier step of shutdown fails."""
        with contextlib.ExitStack() as cleanup:
            if self.session is not None:
                cleanup.callback(self.session.cleanup)
            if self.log is not None:
                cleanup.callback(self._close_log)
            if self.process is not None:
                self._stop_process()

    def _close_log(self):
        self.log.close()
        if self.failure is not None:
            code, log = self.failure['exit_code'], Path(self.log.name)
            self.failure['reason'] = log_code(log) if code is None else failure_reason(log, code)

    def _stop_process(self):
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
        _, stream, row = self.active.pop(pid)
        row.update(
            end=clocks(),
            exit_code=code,
            status='succeeded' if code == 0 and reason is None else 'failed',
            reason=reason if reason is not None else (None if code == 0 else failure_reason(Path(row['log']), code)),
        )
        stream.close()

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
        # A log close failure must not strand the remaining children.
        with contextlib.ExitStack() as reap:
            for pid in reversed(owned):
                reap.callback(self._reap, pid, reason)

    def _reap(self, pid, reason):
        process, _, _ = self.active[pid]
        self.finish(pid, process.wait(), reason)
