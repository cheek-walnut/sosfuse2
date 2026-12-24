"""CPU checks for pipeline worker budgets and summary records using stub runners."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest

from sosfuse2.foundation import run_file
from sosfuse2.jobs import pipeline as pl  # noqa: E402
from sosfuse2.jobs import pipeline_children, pipeline_logs, pipeline_options, queue_capacity
from sosfuse2.foundation.host_limits import default_workers  # noqa: E402

NAMES = run_file.POOLS


class PrepWorkers(unittest.TestCase):
    def test_cores_shared_by_states(self):
        per, explicit, updates = queue_capacity.prep_workers(4, 1, 12, {})
        self.assertEqual((per, explicit), (3, []))
        self.assertEqual(updates, {k: 3 for k in NAMES})

    def test_explicit_env_kept(self):
        env = {'sun_workers': 7}
        per, explicit, updates = queue_capacity.prep_workers(4, 1, 12, env)
        self.assertEqual(explicit, ['sun_workers'])
        self.assertNotIn('sun_workers', updates)
        self.assertEqual(updates['ground_workers'], 3)

    def test_minimum_one(self):
        per, _, updates = queue_capacity.prep_workers(4, 1, 2, {})
        self.assertEqual(per, 1)
        self.assertEqual(set(updates.values()), {1})

    def test_one_state_keeps_child_defaults(self):
        # --workers 1: every pool gets all usable CPUs, the value each child computes itself when unset
        # (sun/ground/geometry_parallel.workers() -> default_workers()); the column builds stay >= --threads.
        cores = default_workers()
        _, _, updates = queue_capacity.prep_workers(1, 1, cores, {})
        self.assertEqual(updates, {k: cores for k in NAMES})
        _, _, updates = queue_capacity.prep_workers(1, 3, 2, {})
        self.assertEqual((updates['column_workers'], updates['sun_workers']), (3, 2))

    def test_run_queue_child_env(self):
        tmp = Path(tempfile.mkdtemp(prefix='prep-workers-'))
        self.addCleanup(lambda: __import__('shutil').rmtree(tmp, ignore_errors=True))
        (tmp / 'states.json').write_text(
            json.dumps(dict(states=[dict(id='S0', runnable=True), dict(id='S1', runnable=True)]))
        )
        (tmp / 'runner.py').write_text('raise SystemExit(0)\n')
        seen = []

        class FakeChild:
            count = 0

            def __init__(self, cmd, env=None, **_):
                FakeChild.count += 1
                self.pid = 900000 + FakeChild.count
                values = run_file.load(cmd[cmd.index('--settings-json') + 1]).execution
                assert not set(env) & set(run_file.VARIABLES.values())
                seen.append(dict(id=cmd[cmd.index('--id') + 1], env={k: values.get(k) for k in NAMES}))

            def poll(self):
                return 0

            def wait(self, timeout=None):
                return 0

        a = pipeline_options.parser().parse_args(
            [
                '--states',
                str(tmp / 'states.json'),
                '--ids',
                'S0,S1',
                '--work-root',
                str(tmp / 'work'),
                '--workers',
                '2',
                '--backend',
                'numpy',
                '--reduced',
                '--runner',
                str(tmp / 'runner.py'),
                '--gpu-lock',
                str(tmp / 'gpu.lock'),
            ]
        )
        environ = {k: v for k, v in os.environ.items() if k not in run_file.VARIABLES.values()}
        environ['SOSFUSE2_GEOMETRY_WORKERS'] = '5'
        with (
            mock.patch.object(pipeline_children, 'default_workers', return_value=12),
            mock.patch.object(queue_capacity, 'cpu_budget', return_value=12),
            mock.patch.object(pipeline_children.subprocess, 'Popen', FakeChild),
            mock.patch.object(pipeline_children, 'linux_sample', return_value=None),
        ):
            code = pl.run_queue(pipeline_options.validate(a, environ), environ)
        self.assertEqual(code, 0)
        expected = dict(
            column_workers=6,
            sun_workers=6,
            ground_workers=6,
            geometry_workers=5,
        )
        self.assertEqual(seen, [dict(id='S0', env=expected), dict(id='S1', env=expected)])
        prep = json.loads((tmp / 'work' / 'pipeline_summary.json').read_text())['prep_workers']
        self.assertEqual(
            prep,
            dict(host_cores=12, states_at_once=2, per_state=6, explicit=['geometry_workers'], pools=expected),
        )


def test_column_keeps_the_cpu_budget_cap():
    # macOS cpu_budget() = 4: the column pool stays at the old max(--threads, budget // workers) while the other pools
    # take host_cores // workers (pool children are outside the RSS guard).
    _, _, updates = queue_capacity.prep_workers(1, 1, 10, {}, column_budget=4)
    assert updates['column_workers'] == 4 and updates['sun_workers'] == 10
    _, _, updates = queue_capacity.prep_workers(2, 3, 10, {}, column_budget=4)
    assert updates['column_workers'] == 3 and updates['ground_workers'] == 5


def test_pipeline_reports_ksplit_decision_per_state(tmp_path, capsys):
    states = tmp_path / 'states.json'
    states.write_text(json.dumps(dict(states=[dict(id=i, runnable=True) for i in ('off', 'fallback')])))
    runner = tmp_path / 'runner.py'
    runner.write_text(
        'import sys\n'
        'from sosfuse2.jobs.run_state import phase\n'
        'state = sys.argv[sys.argv.index("--id") + 1]\n'
        'decision = dict(requested=0, effective=0, reason="sh_order_gt_16")\n'
        'if state == "fallback":\n'
        '    decision.update(requested=3, peak=3_000_000_000, budget=2_000_000_000,\n'
        '                    reason="state_minimum_exceeds_solo_budget")\n'
        '    phase(state, "KSPLIT_FALLBACK", **decision)\n'
        'phase(state, "ksplit", decision=decision)\n'
    )
    args = ['--states', str(states), '--ids', 'off,fallback', '--work-root', str(tmp_path)]
    a = pipeline_options.parser().parse_args(args + ['--workers', '1', '--backend', 'numpy', '--reduced', '--runner', str(runner)])
    environ = dict(os.environ)
    assert pl.run_queue(pipeline_options.validate(a, environ), environ) == 0
    off, fallback = json.loads((tmp_path / 'pipeline_summary.json').read_text())['states']
    assert off['ksplit'] == dict(requested=0, effective=0, reason='sh_order_gt_16')
    assert 'ksplit_fallback' not in off
    assert fallback['ksplit']['reason'] == 'state_minimum_exceeds_solo_budget'
    assert fallback['ksplit']['requested'] == 3 and fallback['ksplit']['effective'] == 0
    assert len(fallback['ksplit_fallback']) == 1
    warnings = [line for line in capsys.readouterr().err.splitlines() if line.startswith('WARNING KSPLIT')]
    assert len(warnings) == 1 and warnings[0].startswith('WARNING KSPLIT fallback in state fallback: requested 3 -> 0,')


def test_record_events_counts_caches_and_keeps_profiles(tmp_path):
    from types import SimpleNamespace

    log = tmp_path / 'S0.log'
    events = [
        dict(event='PHASE', id='S0', phase='column_cache', result='hit'),
        dict(event='PHASE', id='S0', phase='column_cache', result='miss'),
        dict(event='PHASE', id='S0', phase='column_cache', result='unknown'),
        dict(event='PHASE', id='S0', phase='attach_cache', result='unused'),
        dict(event='PHASE', id='other', phase='attach_cache', result='hit'),
        dict(event='PHASE', id='S0', phase='profile', pid=7, timestamp_ns=1, compiled=2),
    ]
    log.write_text('not json\n' + ''.join(json.dumps(e) + '\n' for e in events))
    # The service log is read only for a persistent queue.
    (tmp_path / 'GPU_SERVICE.log').write_text(json.dumps(dict(event='PHASE', id='S0', phase='column_cache', result='hit')))
    rows = [dict(id='S0', log=str(log)), dict(id='S1', log=str(tmp_path / 'absent.log'))]
    attach, column = pipeline_logs.record_events(SimpleNamespace(persistent=False), rows, tmp_path)
    assert column == dict(hit=1, miss=1, invalid=0, disabled=0)
    assert attach == dict(hit=0, miss=0, unused=1, disabled=0)
    assert rows[0]['profile'] == [dict(compiled=2)] and rows[0]['ksplit'] is None
    assert rows[1]['column_cache'] == dict(hit=0, miss=0, invalid=0, disabled=0) and rows[1]['profile'] == []
    _, column = pipeline_logs.record_events(SimpleNamespace(persistent=True), rows, tmp_path)
    assert column['hit'] == 2


def test_record_events_reads_a_log_with_bytes_that_are_not_utf8(tmp_path):
    """A state can print any bytes to its log. The events on the other lines are still counted, so the queue can
    write its summary."""
    from types import SimpleNamespace

    log = tmp_path / 'S0.log'
    event = json.dumps(dict(event='PHASE', id='S0', phase='column_cache', result='hit')).encode() + b'\n'
    log.write_bytes(event + b'\xff\xfe broken \xc3\n' + event + b'{"phase": "column_cache", "id": "S0\xff"}\n')
    rows = [dict(id='S0', log=str(log))]
    attach, column = pipeline_logs.record_events(SimpleNamespace(persistent=False), rows, tmp_path)
    assert column == dict(hit=2, miss=0, invalid=0, disabled=0) == rows[0]['column_cache']
    assert attach == dict(hit=0, miss=0, unused=0, disabled=0)


def test_only_usable_events_reach_the_summary(tmp_path):
    """A state log can contain arbitrary JSON between the runner's events."""
    from types import SimpleNamespace

    log = tmp_path / 'S0.log'
    events = [
        '{"phase":"profile","id":[]}',
        '{"phase":"column_cache","id":"S0","result":{}}',
        '{"phase":"attach_cache","id":"S0","result":[]}',
        '{"phase":"ksplit","id":"S0","decision":{"bytes":1e999}}',
        '{"phase":"profile","id":"S0","duration":NaN}',
        '{"phase":"profile","id":"S0","duration":2}',
        '{"phase":"column_cache","id":"S0","result":"miss"}',
    ]
    log.write_text('\n'.join(events))
    rows = [dict(id='S0', log=str(log))]
    _, column = pipeline_logs.record_events(SimpleNamespace(persistent=False), rows, tmp_path)
    assert column == dict(hit=0, miss=1, invalid=0, disabled=0)
    assert rows[0]['profile'] == [dict(duration=2)] and rows[0]['ksplit'] is None
    json.dumps(rows, allow_nan=False)


def test_controller_failure_keeps_the_summary_and_restores_signal_handlers(tmp_path):
    import signal

    states = tmp_path / 'states.json'
    states.write_text(json.dumps(dict(states=[dict(id='S0', runnable=True)])))
    args = ['--states', str(states), '--ids', 'S0', '--work-root', str(tmp_path), '--backend', 'numpy', '--workers', '1']
    environ = dict(os.environ)
    queue = pipeline_options.validate(pipeline_options.parser().parse_args(args), environ)
    original = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    with mock.patch.object(pipeline_children.Children, 'launch', side_effect=OSError('failed launching child')):
        assert pl.run_queue(queue, environ) == 1
    assert all(signal.getsignal(sig) == handler for sig, handler in original.items())
    summary = json.loads((tmp_path / 'pipeline_summary.json').read_text())
    assert summary['reason'] == 'E_PIPELINE_CONTROLLER'
    assert summary['states'][0]['status'] == 'not_started'
    assert 'failed launching child' in summary['controller_detail']


def test_failed_service_cleanup_still_releases_the_session(tmp_path):
    service = pipeline_children.ServiceProcess()
    service.session = tempfile.TemporaryDirectory(dir=tmp_path)
    service.log = mock.Mock()
    service.log.close.side_effect = OSError('service close failed')
    with pytest.raises(OSError, match='service close failed'):
        service.stop()
    assert not Path(service.session.name).exists()


def test_two_queues_that_end_together_each_move_a_whole_summary(tmp_path):
    """Two queues can end in one work root at the same time. Each writes under a name of its own: the queue that moves
    second still finds its file. A move that fails leaves the summary before it and no other file."""
    place = tmp_path / 'pipeline_summary.json'
    replace = os.replace

    def other_queue_ends_first(src, dst):
        with mock.patch.object(os, 'replace', replace):
            pl.write_whole(place, 'second\n')  # after this queue's write, before its move
        assert place.read_text() == 'second\n'
        return replace(src, dst)

    with mock.patch.object(os, 'replace', other_queue_ends_first):
        pl.write_whole(place, 'first\n')
    assert place.read_text() == 'first\n'
    with mock.patch.object(os, 'replace', side_effect=OSError(28, 'No space left on device')):
        with pytest.raises(OSError, match='No space left on device'):
            pl.write_whole(place, 'third\n')
    assert place.read_text() == 'first\n' and [p.name for p in tmp_path.iterdir()] == [place.name]


def test_service_that_exits_before_ready_is_a_start_error_and_is_released(tmp_path):
    from types import SimpleNamespace

    class Exited:
        pid = 1

        def __init__(self, *_, **__):
            pass

        def poll(self):
            return 1

        def wait(self, timeout=None):
            return 1

    service = pipeline_children.ServiceProcess()
    env = {}
    a = SimpleNamespace(backend='numpy', gpu_lock=tmp_path / 'gpu.lock', gpu_active=1, rss_gb=1.0, settings_json=tmp_path / 'run.json')
    with mock.patch.object(pipeline_children.subprocess, 'Popen', Exited), mock.patch.object(pipeline_children, 'kill_group') as kill:
        try:
            service.start(a, env, tmp_path)
        except RuntimeError as exc:
            assert str(exc) == 'E_PERSISTENT_SERVICE_START'
        else:
            raise AssertionError('start returned for a service that never became ready')
        assert service.lost() and set(env) == {'SOS_PERSISTENT_ROOT', 'SOS_PERSISTENT_KEY'}
        service.stop()
    assert kill.call_count == 1 and service.log.closed and not Path(env['SOS_PERSISTENT_ROOT']).exists()
    # A service whose process could not be created at all still closes its log and removes its session folder.
    failed = pipeline_children.ServiceProcess()
    with mock.patch.object(pipeline_children.subprocess, 'Popen', side_effect=OSError('no such interpreter')):
        try:
            failed.start(a, {}, tmp_path)
        except OSError:
            pass
        else:
            raise AssertionError('start returned although the process could not be created')
    failed.stop()
    assert failed.process is None and failed.log.closed and not Path(failed.session.name).exists()


FAKE_SERVICE = (
    'import sys, time\n'
    'from pathlib import Path\n'
    'root, mode = Path(sys.argv[1]), sys.argv[2]\n'
    'if mode in ("lost", "stopped"):\n'
    '    (root / "ready").touch()\n'
    'if mode == "lost":\n'  # exit once the state process has started, not after a fixed delay
    '    deadline = time.monotonic() + 30\n'
    '    while not (root / "state-started").exists() and time.monotonic() < deadline:\n'
    '        time.sleep(0.01)\n'
    'if mode in ("hang", "stopped"):\n'
    '    time.sleep(60)\n'
    'print("E_TEST_SERVICE_OOM: out of device memory", flush=True)\n'
    'sys.exit(3)\n'
)
STATE_RUNNER = (
    'import os, sys, time\n'
    'from pathlib import Path\n'
    '(Path(os.environ["SOS_PERSISTENT_ROOT"]) / "state-started").write_text(str(os.getpid()))\n'
    'Path(sys.argv[0]).with_suffix(".started").write_text(str(os.getpid()))\n'
    'time.sleep(0 if os.environ.get("TEST_STATE_SUCCEEDS") else 30)\n'
)


def persistent_queue(tmp_path, monkeypatch, mode):
    """Run a one-state persistent queue with a fake service; return the summary and the state's recorded pid."""
    import subprocess
    import sys

    states = tmp_path / 'states.json'
    states.write_text(json.dumps(dict(states=[dict(id='S0', runnable=True)])))
    runner = tmp_path / 'runner.py'
    runner.write_text(STATE_RUNNER)
    popen = subprocess.Popen

    def start(cmd, **kwargs):
        if 'sosfuse2.jobs.pipeline_execution' in cmd:
            cmd = [sys.executable, '-c', FAKE_SERVICE, cmd[cmd.index('sosfuse2.jobs.pipeline_execution') + 1], mode]
        return popen(cmd, **kwargs)

    monkeypatch.setattr(pipeline_children.subprocess, 'Popen', start)
    if mode == 'hang':
        monkeypatch.setattr(pipeline_children, 'SERVICE_START_SECONDS', 1.0, raising=False)
    if mode == 'stopped':
        monkeypatch.setenv('TEST_STATE_SUCCEEDS', '1')
    args = ['--states', str(states), '--ids', 'S0', '--work-root', str(tmp_path / 'work'), '--workers', '1',
            '--backend', 'numpy', '--reduced', '--runner', str(runner), '--persistent']
    environ = dict(os.environ)
    queue = pipeline_options.validate(pipeline_options.parser().parse_args(args), environ)
    code = pl.run_queue(queue, environ)
    summary = json.loads((tmp_path / 'work' / 'pipeline_summary.json').read_text())
    # the summary is written beside its place and moved over it; nothing of that stays behind
    assert [p.name for p in (tmp_path / 'work').iterdir() if 'pipeline_summary' in p.name] == ['pipeline_summary.json']
    started = runner.with_suffix('.started')
    return code, summary, int(started.read_text()) if started.exists() else None


@pytest.mark.parametrize(('mode', 'reason', 'failure'), [
    ('exit', 'E_PERSISTENT_SERVICE_START',
     dict(stage='start', cause='exit', exit_code=3, reason='E_TEST_SERVICE_OOM')),
    ('hang', 'E_PERSISTENT_SERVICE_START_TIMEOUT', dict(stage='start', cause='timeout', exit_code=None, reason=None)),
    ('lost', 'E_PERSISTENT_SERVICE_LOST', dict(stage='run', cause='exit', exit_code=3, reason='E_TEST_SERVICE_OOM')),
])
def test_service_failure_reaches_the_summary(tmp_path, monkeypatch, mode, reason, failure):
    """A service that exits before ready, never gets ready or exits while a state runs leaves its exit code and its
    last error code in the summary."""
    code, summary, pid = persistent_queue(tmp_path, monkeypatch, mode)
    assert code == 1
    assert summary['reason'] == reason and summary['states'][0]['reason'] == reason
    assert summary.get('service_failure') == failure
    # Only the lost service had a state process; the queue recorded that process.
    assert pid == (summary['states'][0].get('pid') if mode == 'lost' else None)
    assert mode != 'lost' or pid is not None


def test_service_stopped_by_the_queue_is_not_a_failure(tmp_path, monkeypatch):
    code, summary, pid = persistent_queue(tmp_path, monkeypatch, 'stopped')
    assert code == 0 and summary['reason'] is None and summary['states'][0]['status'] == 'succeeded'
    assert summary['service_failure'] is None and pid == summary['states'][0]['pid']


def test_service_exit_while_the_last_state_is_collected_is_kept(tmp_path, monkeypatch):
    """The service exits after the loop's last check, while its last state is collected: the queue's stop sees the
    exit before it signals the service, so the summary keeps the service's own exit and reason."""
    import subprocess
    import sys

    states = tmp_path / 'states.json'
    states.write_text(json.dumps(dict(states=[dict(id='S0', runnable=True)])))
    runner = tmp_path / 'runner.py'
    runner.write_text('raise RuntimeError("E_PERSISTENT_SERVICE_LOST")\n')
    script = (
        'from pathlib import Path\nimport sys, time\n'
        'd = Path(sys.argv[1])\n(d / "ready").touch()\n'
        'while not (d / "finish").exists(): time.sleep(0.01)\n'
        'print("E_TEST_SERVICE_OOM", flush=True)\nsys.exit(3)\n'
    )
    popen, poll = subprocess.Popen, pipeline_children.Children.poll
    service = []

    def start(cmd, **kwargs):
        if 'sosfuse2.jobs.pipeline_execution' in cmd:
            root = Path(cmd[cmd.index('sosfuse2.jobs.pipeline_execution') + 1])
            service.append((root, popen([sys.executable, '-c', script, str(root)], **kwargs)))
            return service[-1][1]
        return popen(cmd, **kwargs)

    def collect(children, samples, sampled):
        root, process = service[0]
        if children.active and process.poll() is None:  # after the loop's check that the service is alive
            for proc, _, _ in children.active.values():
                assert proc.wait(timeout=10) == 1
            (root / 'finish').touch()
            assert process.wait(timeout=10) == 3
        return poll(children, samples, sampled)

    monkeypatch.setattr(pipeline_children.subprocess, 'Popen', start)
    monkeypatch.setattr(pipeline_children.Children, 'poll', collect)
    args = ['--states', str(states), '--ids', 'S0', '--work-root', str(tmp_path / 'work'), '--workers', '1',
            '--backend', 'numpy', '--reduced', '--runner', str(runner), '--persistent']
    environ = dict(os.environ)
    queue = pipeline_options.validate(pipeline_options.parser().parse_args(args), environ)
    assert pl.run_queue(queue, environ) == 1
    summary = json.loads((tmp_path / 'work' / 'pipeline_summary.json').read_text())
    assert summary['states'][0]['reason'] == 'E_PERSISTENT_SERVICE_LOST'
    assert summary['service_failure'] == dict(stage='run', cause='exit', exit_code=3, reason='E_TEST_SERVICE_OOM')


@pytest.mark.parametrize('signal_reaches', [False, True])
def test_service_exit_just_before_the_stop_signal_is_kept(tmp_path, monkeypatch, signal_reaches):
    """The service exits after the last look of `stop` and before its signal. The signal then finds no live process,
    or (as on Linux, before the exit is collected) reaches only the exited one; either way the status 3 is not the
    signal's, so the exit is the service's own and is kept."""
    import subprocess
    import sys

    finish = tmp_path / 'finish'
    service = pipeline_children.ServiceProcess()
    service.log = (tmp_path / 'GPU_SERVICE.log').open('w')
    service.process = subprocess.Popen(
        [sys.executable, '-c', 'import pathlib, sys, time\n'
         'while not pathlib.Path(sys.argv[1]).exists(): time.sleep(0.01)\n'
         'print("E_TEST_SERVICE_OOM", flush=True)\nsys.exit(3)\n', str(finish)],
        stdout=service.log, stderr=subprocess.STDOUT, start_new_session=True)
    kill = pipeline_children.kill_group

    def exit_first(pid, signum):
        finish.touch()
        assert service.process.wait(timeout=10) == 3
        return True if signal_reaches else kill(pid, signum)

    monkeypatch.setattr(pipeline_children, 'kill_group', exit_first)
    service.stop()
    assert service.failure == dict(stage='run', cause='exit', exit_code=3, reason='E_TEST_SERVICE_OOM')


def exited_unreaped(pid, limit=10.0):
    """Wait until `pid` has exited without collecting it (os.waitid with WNOWAIT where Python has it, as on Linux and
    from Python 3.13 on macOS; otherwise until `ps` shows the zombie)."""
    import subprocess
    import time

    if hasattr(os, 'waitid'):
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)
        return
    deadline = time.monotonic() + limit
    while 'Z' not in subprocess.run(['ps', '-o', 'stat=', '-p', str(pid)], capture_output=True, text=True).stdout:
        assert time.monotonic() < deadline, f'process {pid} did not exit'
        time.sleep(0.01)


@pytest.mark.parametrize('kill_reaches', [False, True])
def test_service_killed_by_another_after_the_grace_is_kept(tmp_path, monkeypatch, kill_reaches):
    """The service outlives the grace after SIGTERM. A SIGKILL of `stop` that reaches it is the queue's own stop; when
    another process killed the service first, so that the SIGKILL of `stop` finds no live process, the -9 is kept."""
    import signal
    import subprocess
    import sys
    import time

    ready = tmp_path / 'ready'
    service = pipeline_children.ServiceProcess()
    service.log = (tmp_path / 'GPU_SERVICE.log').open('w')
    service.process = subprocess.Popen(
        [sys.executable, '-c', 'import pathlib, signal, sys, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n'
         'pathlib.Path(sys.argv[1]).touch()\ntime.sleep(60)\n', str(ready)],
        stdout=service.log, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.monotonic() + 10
    while not ready.exists():
        assert service.process.poll() is None and time.monotonic() < deadline
        time.sleep(0.01)
    kill, sent = pipeline_children.kill_group, []

    def killed_first(pid, signum):
        sent.append(signum)
        if signum == signal.SIGKILL and not kill_reaches:
            os.kill(pid, signal.SIGKILL)  # another process ends the service; the queue has not collected it yet
            exited_unreaped(pid)
            return False  # what kill_group gives when no live process is left (macOS: EPERM for a zombie group)
        return kill(pid, signum)

    monkeypatch.setattr(pipeline_children, 'TERMINATE_GRACE', 0.2)
    monkeypatch.setattr(pipeline_children, 'kill_group', killed_first)
    service.stop()
    assert sent == [signal.SIGTERM, signal.SIGKILL] and service.process.returncode == -signal.SIGKILL
    assert service.failure == (None if kill_reaches else
                               dict(stage='run', cause='exit', exit_code=-9, reason='E_CHILD_SIGNAL'))


if __name__ == '__main__':
    unittest.main(verbosity=2)


def test_service_log_name_reserved():
    for name in ('GPU_SERVICE', 'gpu_service', 'Gpu_Service'):
        for mode in ([], ['--persistent']):
            a = pipeline_options.parser().parse_args(['--ids', name, '--backend', 'numpy', *mode])
            with pytest.raises(ValueError, match='E_PIPELINE_IDS'):
                pipeline_options.validate(a, dict(os.environ))


def test_summary_permissions(tmp_path):
    path = tmp_path / 'summary.json'
    previous = os.umask(0o022)
    try:
        pl.write_whole(path, 'first')
        assert path.stat().st_mode & 0o777 == 0o644
        path.chmod(0o600)
        pl.write_whole(path, 'second')
        assert path.stat().st_mode & 0o777 == 0o600
    finally:
        os.umask(previous)
