#!/usr/bin/env python3
"""Run a queue of states: one process per state, bounded by the host, with one summary at the end."""

import argparse
import contextlib
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from sosfuse2.atmosphere import strato_options
from sosfuse2.foundation import run_file
from sosfuse2.foundation.atomic_io import write_text as write_whole
from sosfuse2.foundation.events import clocks
from sosfuse2.jobs.pipeline_children import Children, ServiceProcess, queue_environment
from sosfuse2.jobs.pipeline_logs import record_events
from sosfuse2.jobs.pipeline_options import fill_backend, parser, read_settings, validate
from sosfuse2.jobs.queue_inputs import queue_ids, queue_states, resolve_plan

# Kept here for callers that size a queue before they start one.
from sosfuse2.jobs.queue_capacity import auto_gpu_active as auto_gpu_active, auto_workers as auto_workers

SAMPLE_INTERVAL = 0.1


class _QueueRun:
    """One queue owns its child processes, service, samples and temporary signal handlers."""

    def __init__(self, args, logs):
        self.args = args
        self.logs = logs
        self.start = clocks()
        self.rows = [
            dict(id=i, out_name=i, status='pending', exit_code=None, reason=None, log=str(logs / (i + '.log')))
            for i in args.ids
        ]
        self.children = Children()
        self.service = ServiceProcess()
        self.sampled = sys.platform.startswith('linux') and Path('/proc/self/stat').is_file()
        self.sample_path = logs / 'cpu_samples.jsonl'
        self.interrupted = None
        self.error = None
        self.detail = None

    def _on_signal(self, signum, _frame):
        if self.interrupted is None:
            self.interrupted = signum

    @property
    def reason(self):
        return 'E_PIPELINE_INTERRUPTED' if self.interrupted is not None else self.error

    def execute(self, env):
        try:
            with contextlib.ExitStack() as cleanup:
                self._run(env, cleanup)
        except Exception as exc:  # The controller still owes the caller a summary.
            if self.error is None:
                self.error = str(exc) if str(exc).startswith('E_PERSISTENT_') else 'E_PIPELINE_CONTROLLER'
            self.detail = f'{type(exc).__name__}: {exc}'
            traceback.print_exc(file=sys.stderr)

        pending_reason = self.error or (
            'E_NOT_STARTED_SIGNAL' if self.interrupted is not None else 'E_NOT_STARTED_CONTROLLER'
        )
        # A lost service fails the whole queue, including states that were waiting for a slot.
        for row in self.rows:
            if row['status'] == 'pending':
                service_failure = self.error and self.error.startswith('E_PERSISTENT_')
                row.update(
                    status='failed' if service_failure else 'not_started',
                    reason=pending_reason,
                )

    def _run(self, env, cleanup):
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous = signal.signal(sig, self._on_signal)
            cleanup.callback(signal.signal, sig, previous)

        # Keep the same sample path on every platform, including those without /proc.
        samples = cleanup.enter_context(self.sample_path.open('w'))
        cleanup.callback(self.service.stop)
        cleanup.callback(self._stop_children)
        if self.args.persistent:
            self.service.start(self.args, env, self.logs)
        self._dispatch(env, samples)

    def _dispatch(self, env, samples):
        children = self.children
        index = 0
        while index < len(self.rows) or children.active:
            if self.service.lost():
                self.error = 'E_PERSISTENT_SERVICE_LOST'
                return
            if self.interrupted is not None:
                return
            while index < len(self.rows) and len(children.active) < self.args.workers and self.interrupted is None:
                children.launch(self.args, self.rows[index], env)
                index += 1
            children.poll(samples, self.sampled)
            if children.active and self.interrupted is None:
                time.sleep(SAMPLE_INTERVAL)

    def _stop_children(self):
        if self.children.active:
            self.children.terminate(self.reason or 'E_PIPELINE_CONTROLLER')

    def _sampling_record(self):
        count = self.children.sample_count
        return dict(
            status='available' if count else 'absent',
            reason=None if count else ('E_CPU_SAMPLES_UNAVAILABLE' if self.sampled else 'E_CPU_SAMPLES_PLATFORM'),
            path=str(self.sample_path),
            count=count,
            interval_seconds=SAMPLE_INTERVAL,
        )

    def summary(self, prep: dict) -> dict[str, Any]:
        """A late service exit is still recorded even if all states have already succeeded."""
        a = self.args
        success = self.reason is None and all(row['status'] == 'succeeded' for row in self.rows)
        code = 128 + self.interrupted if self.interrupted is not None else int(not success)
        summary: dict[str, Any] = dict(
            complete=success,
            exit_code=code,
            signal=self.interrupted,
            reason=self.reason,
            controller_detail=self.detail,
            controller=dict(pid=os.getpid(), start=self.start, end=clocks()),
            workers=a.workers,
            threads=a.threads,
            prep_workers=prep,
            rss_gb=a.rss_gb,
            gpu_lock=str(a.gpu_lock) if a.gpu_lock is not None else None,
            legacy=a.legacy,
            persistent=a.persistent,
            gpu_active=a.gpu_active,
            logs=str(self.logs),
            service_pid=self.service.process.pid if self.service.process else None,
            service_failure=self.service.failure,
            cpu_sampling=self._sampling_record(),
            states=self.rows,
        )
        summary['attach_cache'], summary['column_cache'] = record_events(a, self.rows, self.logs)
        return summary


def run_queue(a, environ) -> int:
    """Run an already validated queue, always retaining each child's outcome."""
    from ..atmosphere.components import production_only

    production_only()
    logs = a.work_root / 'logs' / str(time.time_ns())
    logs.mkdir(parents=True, exist_ok=False)
    env, execution, prep = queue_environment(a, environ)
    # The children and the GPU service read this copy, so a change of the original file cannot split the queue.
    resolved = logs / 'run_file.json'
    run_file.write(resolved, a, execution)
    a = argparse.Namespace(**{**vars(a), 'settings_json': resolved})
    queue = _QueueRun(a, logs)
    queue.execute(env)
    summary = queue.summary(prep)
    path = a.work_root / 'pipeline_summary.json'
    write_whole(path, json.dumps(summary, indent=2, allow_nan=False) + '\n')
    code = summary['exit_code']
    print(json.dumps(dict(complete=summary['complete'], exit_code=code, summary=str(path))), flush=True)
    return code


def column_cache_plan(a):
    """Group the same Gaussian profiles as the solver, without loading NumPy or probing a device."""
    states = queue_states(a.states, queue_ids(a.ids))
    groups = {}
    inactive = []
    for state in states:
        identifier = state['id']
        try:
            if strato_options.tau_of(state, force_on=a.stratosphere == 'on') == 0:
                inactive.append(identifier)
                continue
            profile = strato_options.profile_parameters(state)
        except ValueError as exc:
            raise ValueError(f'E_PIPELINE_PROFILE: {identifier}: {exc}') from exc
        groups.setdefault(profile, []).append(identifier)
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


def main(argv=None):
    p = parser()
    try:
        a = run_file.parse_args(p, sys.argv[1:] if argv is None else argv)
    except (ValueError, OSError, KeyError, TypeError) as e:
        p.error(str(e))
    environ = dict(os.environ)
    try:
        a = read_settings(a, environ)
        if a.plan is None and not a.ids:
            raise ValueError('E_PIPELINE_ARGUMENTS: --ids or --plan required')
        if a.column_cache_plan:
            return column_cache_plan(resolve_plan(a))
        a = resolve_plan(fill_backend(a, environ))
        a = validate(a, environ)
    except (ValueError, OSError, KeyError, TypeError) as e:
        p.error(str(e))
    return run_queue(a, environ)


if __name__ == '__main__':
    sys.exit(main())
