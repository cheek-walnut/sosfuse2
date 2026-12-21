"""The stratosphere check reuses zero-layer measurements in val_zero/ only when this code recorded them.

Measurements left by other code are computed again before V1 compares them. A baseline that is the measurement folder
or shares a file with it fails V1 before any file changes; a failed computation or store fails V1 with its reason.
Runs on one measurement folder, also through a symlink, take turns up to a wait limit. A broken symlink on the way to
the measurements fails V1 before anything is made, and so does a path that changes while the run takes the lock.
"""

import contextlib
import errno
import hashlib
import json
import os
import struct
import sys
import threading
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest


def baseline_pair(folder, full=2.0):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / 'selftest_values.npz', radiance=[1.0])
    np.savez(folder / 'full_35_values.npz', single=[full])
    return folder


def run_check(tmp_path, monkeypatch, baseline, full=3.0, fail=None, extra=(), stub_full=True):
    """Run the CLI with stub measurements; return the report and the measurements it computed.

    With `stub_full` False the real full measurement runs up to its source checks (the geometry is a stub)."""
    from sosfuse2.checks import stratosphere_checks as v, validate

    calls = []

    def full_queries(out, backend, block_size, full_source):
        calls.append('full_35')
        if fail:
            raise RuntimeError(fail)
        np.savez(out / 'full_35_values.npz', single=[full])

    def reduced(out, backend, block_size):
        calls.append('selftest')
        np.savez(out / 'selftest_values.npz', radiance=[1.0])

    monkeypatch.setattr(v, '_configure_process', lambda: None)
    if stub_full:
        monkeypatch.setattr(validate, 'full_queries', full_queries)
    else:
        monkeypatch.setattr(validate, 'create', lambda *args, **kwargs: calls.append('geometry') or (None, None, None))
    monkeypatch.setattr(validate, 'reduced', reduced)
    monkeypatch.setattr(v, 'thin_case', lambda *args: ({'pass_': True}, None, None, None))
    monkeypatch.setattr(v, 'energy', lambda: {'source_integral_pass_': True})
    monkeypatch.setattr(v, 'additivity', lambda *args: {'pass_': True})
    monkeypatch.setattr(v, 'profile_grid', lambda *args: {'pass_': True})
    monkeypatch.setattr(v.json, 'load', lambda f: {'checks': {'sample': {'pass_': True}}})
    monkeypatch.setattr(
        sys, 'argv', ['stratosphere_checks', '--out', str(tmp_path / 'out'), '--baseline', str(baseline),
                      '--skip-timing', *extra]
    )
    return v.main(), calls


def test_zero_measurements_of_other_code_are_recomputed(tmp_path, monkeypatch):
    from sosfuse2.checks import stratosphere_checks as v

    baseline = baseline_pair(tmp_path / 'baseline')
    baseline_pair(tmp_path / 'out' / 'val_zero')  # left by other code, equal to the baseline
    report, calls = run_check(tmp_path, monkeypatch, baseline)
    assert sorted(calls) == ['full_35', 'selftest']
    assert report['V1']['pass_'] is False and report['local_numeric_pass_'] is False
    # Same code: the recorded measurements are reused, and they still fail.
    report, calls = run_check(tmp_path, monkeypatch, baseline)
    assert calls == [] and report['V1']['pass_'] is False
    # The option recomputes them; another code identity does too.
    _, calls = run_check(tmp_path, monkeypatch, baseline, extra=['--regenerate-zero'])
    assert sorted(calls) == ['full_35', 'selftest']
    monkeypatch.setattr(v, 'zero_identity', lambda: 'other code')
    report, calls = run_check(tmp_path, monkeypatch, baseline, full=2.0)
    assert sorted(calls) == ['full_35', 'selftest'] and report['V1']['pass_'] is True


def test_baseline_that_is_the_measurement_folder_is_refused(tmp_path, monkeypatch):
    baseline = baseline_pair(tmp_path / 'out' / 'val_zero')
    before = {p.name: p.read_bytes() for p in baseline.iterdir()}
    report, calls = run_check(tmp_path, monkeypatch, baseline)
    assert calls == []
    assert report['V1']['pass_'] is False and report['V1']['reason'].startswith('E_BASELINE_SAME_PATH')
    assert {p.name: p.read_bytes() for p in baseline.iterdir()} == before


def test_failed_recomputation_fails_v1_with_its_reason(tmp_path, monkeypatch):
    baseline = baseline_pair(tmp_path / 'baseline')
    baseline_pair(tmp_path / 'out' / 'val_zero')  # old files that would compare equal
    report, _ = run_check(tmp_path, monkeypatch, baseline, fail='E_FULL_SOURCE_INPUT: set --full-source')
    assert report['V1']['pass_'] is False and report['V1']['reason'].startswith('E_FULL_SOURCE_INPUT')
    assert [row['reason'].split(':')[0] for row in report['V1']['files'].values()] == ['E_FULL_SOURCE_INPUT'] * 2


def alias(kind, target, link):
    if kind == 'symlink':
        link.symlink_to(target)
    else:
        link.hardlink_to(target)


@pytest.mark.parametrize('kind', ['symlink', 'hardlink', 'crossed'])
def test_baseline_files_that_are_the_measurements_are_refused(tmp_path, monkeypatch, kind):
    """A separate baseline folder whose files alias the measurements, also under the other name, would compare them
    with themselves or change with them."""
    current = baseline_pair(tmp_path / 'out' / 'val_zero')
    baseline = tmp_path / 'reference'
    baseline.mkdir()
    names = ['selftest_values.npz', 'full_35_values.npz']
    for name, target in zip(names, names[::-1] if kind == 'crossed' else names):
        alias('symlink' if kind == 'crossed' else kind, current / target, baseline / name)
    before = {p.name: p.read_bytes() for p in current.iterdir()}
    report, calls = run_check(tmp_path, monkeypatch, baseline)
    assert calls == []
    assert report['V1']['pass_'] is False and report['V1']['reason'].startswith('E_BASELINE_SAME_PATH')
    assert {p.name: p.read_bytes() for p in current.iterdir()} == before


@pytest.mark.parametrize('kind', ['symlink', 'hardlink'])
def test_a_record_linked_to_a_baseline_file_leaves_the_baseline(tmp_path, monkeypatch, kind):
    """The measurement record is moved into place, so a link at its path to a baseline file is replaced."""
    baseline = baseline_pair(tmp_path / 'baseline')
    current = tmp_path / 'out' / 'val_zero'
    current.mkdir(parents=True)
    alias(kind, baseline / 'full_35_values.npz', current / 'zero_identity.json')
    before = {p.name: p.read_bytes() for p in baseline.iterdir()}
    report, calls = run_check(tmp_path, monkeypatch, baseline, full=2.0)
    assert sorted(calls) == ['full_35', 'selftest'] and report['V1']['pass_'] is True
    assert {p.name: p.read_bytes() for p in baseline.iterdir()} == before
    record = current / 'zero_identity.json'
    assert not record.is_symlink() and json.loads(record.read_text())['files']


def test_comparison_of_an_aliased_file_fails_its_row(tmp_path):
    from sosfuse2.checks import stratosphere_checks as v

    current = baseline_pair(tmp_path / 'current')
    baseline = tmp_path / 'reference'
    baseline.mkdir()
    (baseline / 'selftest_values.npz').symlink_to(current / 'selftest_values.npz')
    np.savez(baseline / 'full_35_values.npz', single=[2.0])
    rows = v.zero_bytes(current, baseline)['files']
    assert rows['selftest_values.npz']['reason'].startswith('E_BASELINE_SAME_PATH')
    assert rows['full_35_values.npz']['pass_'] is True


def test_an_entry_that_is_not_an_array_fails_its_row_also_on_one_side(tmp_path):
    from sosfuse2.checks import stratosphere_checks as v

    current = baseline_pair(tmp_path / 'current')
    baseline = baseline_pair(tmp_path / 'reference')
    with zipfile.ZipFile(baseline / 'full_35_values.npz', 'a') as archive:
        archive.writestr('note.txt', 'not an array')
    rows = v.zero_bytes(current, baseline)['files']
    assert rows['full_35_values.npz']['reason'].startswith('E_ZERO_IO')
    assert rows['selftest_values.npz']['pass_'] is True


def test_a_measurement_folder_at_the_root_fails_with_the_lock_code(tmp_path):
    from sosfuse2.checks import stratosphere_checks as v

    link = tmp_path / 'out' / 'val_zero'
    link.parent.mkdir()
    link.symlink_to('/')
    with pytest.raises(RuntimeError, match='E_ZERO_LOCK'), v.zero_lock(link):
        pass


def test_runs_on_one_output_take_turns(tmp_path, monkeypatch):
    """Two runs of different code on one output: the second waits, so the record always names the code that wrote
    the files and each run compares its own measurements."""
    from sosfuse2.checks import stratosphere_checks as v, validate

    baseline = baseline_pair(tmp_path / 'reference')
    current = tmp_path / 'out' / 'val_zero'
    current.parent.mkdir()
    who = threading.local()
    a_computing, b_waiting = threading.Event(), threading.Event()
    calls, reports = [], {}
    flock = v.fcntl.flock

    def lock(f, op):
        if getattr(who, 'name', None) == 'B':
            b_waiting.set()
        return flock(f, op)

    def full_queries(out, *args):
        calls.append(who.name + ':full_35')
        if who.name == 'A':
            a_computing.set()
            assert b_waiting.wait(5)
        np.savez(out / 'full_35_values.npz', single=[3.0 if who.name == 'A' else 2.0])

    def reduced(out, *args):
        calls.append(who.name + ':selftest')
        np.savez(out / 'selftest_values.npz', radiance=[1.0])

    monkeypatch.setattr(v, 'zero_identity', lambda: who.name)
    monkeypatch.setattr(v.fcntl, 'flock', lock)
    monkeypatch.setattr(validate, 'full_queries', full_queries)
    monkeypatch.setattr(validate, 'reduced', reduced)

    def run(name):
        who.name = name
        reports[name] = v.check_zero(current, baseline, None)

    a = threading.Thread(target=run, args=('A',))
    a.start()
    assert a_computing.wait(5)
    b = threading.Thread(target=run, args=('B',))
    b.start()
    a.join(10)
    b.join(10)
    assert not a.is_alive() and not b.is_alive()
    assert calls == ['A:full_35', 'A:selftest', 'B:full_35', 'B:selftest']
    assert reports['A']['pass_'] is False and reports['B']['pass_'] is True
    record = json.loads((current / 'zero_identity.json').read_text())
    assert record['code_identity'] == 'B'
    assert v._reusable(current, 'B')[0] == {'selftest_values.npz', 'full_35_values.npz'}


def test_comparison_runs_under_the_lock(tmp_path, monkeypatch):
    import fcntl

    from sosfuse2.checks import stratosphere_checks as v

    current = baseline_pair(tmp_path / 'out' / 'val_zero')
    baseline = baseline_pair(tmp_path / 'reference')
    monkeypatch.setattr(v, 'prepare_zero', lambda *args, **kwargs: None)
    compare = v.zero_bytes
    held = []

    def zero_bytes(*args):
        with (tmp_path / 'out' / 'val_zero.lock').open('a') as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.append(True)
        return compare(*args)

    monkeypatch.setattr(v, 'zero_bytes', zero_bytes)
    assert v.check_zero(current, baseline, None)['pass_'] is True and held == [True]


def test_explicit_full_source_content_is_part_of_reuse(tmp_path, monkeypatch):
    from sosfuse2.checks import stratosphere_checks as v, validate

    baseline = baseline_pair(tmp_path / 'reference')
    current = tmp_path / 'out' / 'val_zero'
    old, new = tmp_path / 'old.npz', tmp_path / 'new.npz'
    np.savez(old, source=[2.0])
    np.savez(new, source=[3.0])
    calls = []

    def full_queries(out, backend, block_size, source):
        calls.append(source.name)
        with np.load(source) as z:
            np.savez(out / 'full_35_values.npz', single=z['source'])
        return dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())  # as validate.full_queries

    monkeypatch.setattr(validate, 'full_queries', full_queries)
    monkeypatch.setattr(validate, 'reduced', lambda out, *args: np.savez(out / 'selftest_values.npz', radiance=[1.0]))
    assert v.check_zero(current, baseline, old)['pass_'] is True and calls == ['old.npz']
    assert v.check_zero(current, baseline, old)['pass_'] is True and calls == ['old.npz']  # same content: reused
    assert v.check_zero(current, baseline, new)['pass_'] is False and calls == ['old.npz', 'new.npz']
    assert v.check_zero(current, baseline, None)['pass_'] is False and len(calls) == 2  # no source named: reused


def test_full_source_without_its_arrays_fails_v1_rows(tmp_path, monkeypatch):
    baseline = baseline_pair(tmp_path / 'reference')
    broken = tmp_path / 'broken.npz'
    np.savez(broken, unrelated=[2.0])
    report, _ = run_check(tmp_path, monkeypatch, baseline, stub_full=False, extra=['--full-source', str(broken)])
    reasons = [row['reason'] for row in report['V1']['files'].values()]
    assert reasons == ['E_FULL_SOURCE_INPUT: the full source lacks source, h, chi'] * 2
    assert report['V2']['pass_'] is True and (tmp_path / 'out' / 'strato_validation.json').is_file()


def test_store_error_fails_v1_with_its_code(tmp_path, monkeypatch):
    from pathlib import Path

    baseline = baseline_pair(tmp_path / 'reference')
    write = Path.write_text

    def full_disk(path, *args, **kwargs):
        if 'zero_identity.json' in path.name:  # the record, also while it is written beside its place
            raise OSError(errno.ENOSPC, 'No space left on device')
        return write(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'write_text', full_disk)
    report, _ = run_check(tmp_path, monkeypatch, baseline)
    assert report['V1']['reason'].startswith('E_ZERO_IO: cannot compute or store the measurements')
    assert 'No space left on device' in report['V1']['reason']
    assert all(row['reason'] == report['V1']['reason'] for row in report['V1']['files'].values())
    assert (tmp_path / 'out' / 'strato_validation.json').is_file()


def test_report_is_replaced_whole_or_not_at_all(tmp_path, monkeypatch):
    """The report is written beside its place and moved over it. A write that stops half way (full disk) leaves the
    report of the run before readable, and a finished run leaves no partial file."""
    from sosfuse2.checks.stratosphere_checks import write_whole
    from sosfuse2.foundation import atomic_io

    baseline = baseline_pair(tmp_path / 'reference')
    report, _ = run_check(tmp_path, monkeypatch, baseline)
    place = tmp_path / 'out' / 'strato_validation.json'
    first = place.read_text()
    assert json.loads(first) == report

    sibling = place.with_name('ordinary.txt')
    sibling.write_text('ordinary')
    assert place.stat().st_mode & 0o777 == sibling.stat().st_mode & 0o777
    place.chmod(0o600)
    mask = os.umask(0o022)  # a new file would be 0644 here, so 0600 can only come from the replaced report
    try:
        write_whole(place, first)
    finally:
        os.umask(mask)
    assert place.stat().st_mode & 0o777 == 0o600
    assert [p.name for p in (tmp_path / 'out').iterdir() if 'strato_validation' in p.name] == [place.name]
    prior = set(place.parent.iterdir())
    publish = atomic_io.atomic_output

    @contextlib.contextmanager
    def run_out_of_space(path):
        with publish(path) as stream:
            write = stream.write

            def half_written(data):
                write(data[: len(data) // 2])
                raise OSError(errno.ENOSPC, 'No space left on device')

            if path == place:
                stream.write = half_written
            yield stream

    monkeypatch.setattr(atomic_io, 'atomic_output', run_out_of_space)
    with pytest.raises(OSError, match='No space left on device'):
        run_check(tmp_path, monkeypatch, baseline)
    assert place.read_text() == first
    assert place.stat().st_mode & 0o777 == 0o600
    assert set(place.parent.iterdir()) == prior


def test_two_runs_that_end_together_each_move_a_whole_report(tmp_path, monkeypatch):
    """Two runs can share an output folder (they wait for each other on the measurements). Each writes its report
    under a name of its own, so the run that moves second still finds its file."""
    import os

    from sosfuse2.checks import stratosphere_checks as v

    place = tmp_path / 'strato_validation.json'
    replace = os.replace

    def other_run_ends_first(src, dst):
        monkeypatch.setattr(os, 'replace', replace)
        v.write_whole(place, 'second\n')  # after this run's write, before its move
        assert place.read_text() == 'second\n'
        return replace(src, dst)

    monkeypatch.setattr(os, 'replace', other_run_ends_first)
    v.write_whole(place, 'first\n')
    assert place.read_text() == 'first\n' and [p.name for p in tmp_path.iterdir()] == [place.name]


def test_lock_failure_fails_v1_with_its_code(tmp_path, monkeypatch):
    from sosfuse2.checks import stratosphere_checks as v

    def no_locks(f, op):
        raise OSError(errno.ENOLCK, 'No locks available')

    baseline = baseline_pair(tmp_path / 'reference')
    monkeypatch.setattr(v.fcntl, 'flock', no_locks)
    report, calls = run_check(tmp_path, monkeypatch, baseline)
    assert calls == [] and report['V1']['reason'].startswith('E_ZERO_LOCK: cannot lock')
    assert all(row['reason'] == report['V1']['reason'] for row in report['V1']['files'].values())
    assert report['V2']['pass_'] is True and (tmp_path / 'out' / 'strato_validation.json').is_file()


def test_baseline_folder_named_in_other_letter_case_is_refused(tmp_path):
    from sosfuse2.checks import stratosphere_checks as v

    current = tmp_path / 'out' / 'val_zero'
    current.mkdir(parents=True)
    baseline = tmp_path / 'out' / 'VAL_ZERO'
    if not baseline.exists():
        pytest.skip('the file system tells letter case apart')
    assert v.check_zero(current, baseline, None)['reason'].startswith('E_BASELINE_SAME_PATH')


def contested_lock(monkeypatch, v):
    """Check that every lock call is non-blocking, and give the run a clock that moves only when it sleeps, so the
    whole wait limit passes at once. Returns the lock attempts and the clock."""
    import fcntl

    flock, attempts, clock = v.fcntl.flock, [], [0.0]

    def lock(f, op):
        assert op == fcntl.LOCK_EX | fcntl.LOCK_NB  # a blocking call would wait without a limit
        attempts.append(op)
        return flock(f, op)

    def sleep(seconds):
        clock[0] += seconds
        assert clock[0] <= v.ZERO_LOCK_WAIT, 'slept past the wait limit'

    monkeypatch.setattr(v.fcntl, 'flock', lock)
    monkeypatch.setattr(v, 'time', SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
    return attempts, clock


@pytest.mark.parametrize('link', [False, True], ids=['same-path', 'symlink'])
def test_a_run_waits_for_the_folder_lock_up_to_a_limit(tmp_path, monkeypatch, link):
    """Another run holds the lock of the measurement folder, which this run names directly or through a symlinked
    folder of another output: this run tries again for one hour, then V1 fails with E_ZERO_LOCK and nothing is
    computed."""
    from sosfuse2.checks import stratosphere_checks as v, validate

    baseline = baseline_pair(tmp_path / 'reference')
    current = tmp_path / 'out-a' / 'val_zero'
    current.mkdir(parents=True)
    path = current
    if link:
        path = tmp_path / 'out-b' / 'val_zero'
        path.parent.mkdir()
        path.symlink_to(current, target_is_directory=True)
    calls = []
    monkeypatch.setattr(validate, 'full_queries', lambda out, *args: calls.append('full_35'))
    monkeypatch.setattr(validate, 'reduced', lambda out, *args: calls.append('selftest'))
    attempts, clock = contested_lock(monkeypatch, v)
    with v.zero_lock(current):
        report = v.check_zero(path, baseline, None)
    assert calls == [] and report['reason'].startswith('E_ZERO_LOCK: waited 3600 s')
    assert clock == [v.ZERO_LOCK_WAIT] and len(attempts) > 2  # the holder's attempt, then several of this run


def test_baseline_errors_come_before_the_lock(tmp_path, monkeypatch):
    from sosfuse2.checks import stratosphere_checks as v

    current = baseline_pair(tmp_path / 'out' / 'val_zero')
    empty = tmp_path / 'reference'
    empty.mkdir()
    contested_lock(monkeypatch, v)
    with v.zero_lock(current):
        missing = v.check_zero(current, empty, None)
        same = v.check_zero(current, current, None)
    assert [row['reason'] for row in missing['files'].values()] == ['E_BASELINE_MISSING'] * 2
    assert same['reason'].startswith('E_BASELINE_SAME_PATH')


@pytest.mark.parametrize('broken', ['folder', 'parent'])
def test_a_broken_symlink_to_the_measurements_makes_nothing(tmp_path, monkeypatch, broken):
    """`val_zero`, or the output folder above it, is a symlink to a missing folder: V1 fails before any folder or lock
    file is made, here or where the symlink points."""
    from sosfuse2.checks import stratosphere_checks as v, validate

    baseline = baseline_pair(tmp_path / 'reference')
    out = tmp_path / 'out'
    link = out / 'val_zero' if broken == 'folder' else out
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(tmp_path / 'absent', target_is_directory=True)  # in a folder that exists
    calls = []
    monkeypatch.setattr(validate, 'full_queries', lambda out, *args: calls.append('full_35'))
    monkeypatch.setattr(validate, 'reduced', lambda out, *args: calls.append('selftest'))
    before = sorted(tmp_path.rglob('*'))
    report = v.check_zero(out / 'val_zero', baseline, None)
    assert calls == [] and sorted(tmp_path.rglob('*')) == before
    assert report['reason'].startswith('E_ZERO_IO' if broken == 'folder' else 'E_ZERO_LOCK')


@pytest.mark.parametrize('change', ['new-link', 'target-removed', 'retargeted', 'replaced'])
def test_a_measurement_path_that_changes_while_the_lock_is_taken_fails_v1(tmp_path, monkeypatch, change):
    """`val_zero` changes after the first check: a broken symlink appears where nothing was, the folder that its
    symlink names is removed, or, while the run takes its lock, the folder is replaced by a symlink to a folder whose
    lock another run holds, or moved aside for a new folder of the same name. V1 fails, and nothing is measured or
    made where the path points."""
    from pathlib import Path
    from sosfuse2.checks import stratosphere_checks as v, validate

    baseline = baseline_pair(tmp_path / 'reference')
    current = tmp_path / 'out' / 'val_zero'
    current.parent.mkdir()
    target = tmp_path / 'other' / 'val_zero'
    target.parent.mkdir()
    under_lock = change in ('retargeted', 'replaced')
    if change == 'target-removed':
        target.mkdir()
        current.symlink_to(target, target_is_directory=True)
    elif under_lock:
        target.mkdir()
        current.mkdir()
    calls = []
    monkeypatch.setattr(validate, 'full_queries', lambda out, *args: calls.append('full_35'))
    monkeypatch.setattr(validate, 'reduced', lambda out, *args: calls.append('selftest'))
    with v.zero_lock(target) if change == 'retargeted' else contextlib.nullcontext():
        if under_lock:
            flock = v.fcntl.flock

            def replace_then_lock(f, op):
                if change == 'retargeted' and not current.is_symlink():
                    current.rmdir()
                    current.symlink_to(target, target_is_directory=True)
                elif change == 'replaced' and not (tmp_path / 'aside').exists():
                    current.rename(tmp_path / 'aside')  # kept, so the new folder cannot reuse its inode
                    current.mkdir()
                return flock(f, op)

            monkeypatch.setattr(v.fcntl, 'flock', replace_then_lock)
        else:
            mkdir = Path.mkdir

            def change_then_mkdir(path, *args, **kwargs):
                if path == current.parent:
                    if change == 'new-link':
                        current.symlink_to(target, target_is_directory=True)
                    else:
                        target.rmdir()
                return mkdir(path, *args, **kwargs)

            monkeypatch.setattr(Path, 'mkdir', change_then_mkdir)
        report = v.check_zero(current, baseline, None)
    assert calls == [] and report['reason'].startswith('E_ZERO_LOCK' if under_lock else 'E_ZERO_IO')
    made = sorted(p.name for p in target.parent.rglob('*'))
    assert made == {'retargeted': ['val_zero', 'val_zero.lock'], 'replaced': ['val_zero']}.get(change, [])


def test_full_measurement_records_the_hash_of_the_bytes_it_read(tmp_path, monkeypatch):
    """The source is replaced while the full measurement runs: the record names the measured content, so the next run
    with that path measures the new content."""
    from sosfuse2.checks import stratosphere_checks as v, validate
    from sosfuse2.foundation.harmonics import source_size

    baseline = baseline_pair(tmp_path / 'reference')
    current = tmp_path / 'out' / 'val_zero'
    source, replacement = tmp_path / 'source.npz', tmp_path / 'new.npz'
    geometry = SimpleNamespace(ns=1, h=np.array([1.0]), chi=np.array([1.0]), pack=None)
    solver = SimpleNamespace(geo=geometry, kernel=None, W=1)
    shape = (geometry.ns, source_size(solver), 2 * solver.W)
    np.savez(source, source=np.full(shape, 2.0, order='F'), h=[1.0], chi=[1.0])
    np.savez(replacement, source=np.full(shape, 3.0, 'f4'), h=[1.0], chi=[1.0])
    measured = hashlib.sha256(source.read_bytes()).hexdigest()
    queries = []

    def query(h, el, az, field, first):
        if replacement.exists():
            replacement.replace(source)
        assert field.dtype == np.float32 and field.flags.c_contiguous
        queries.append(float(field[0, 0, 0]))
        return np.array([[field[0, 0, 0]]], dtype='f8')

    solver.query = query
    monkeypatch.setattr(validate, 'create', lambda *args, **kwargs: (solver, None, {}))
    monkeypatch.setattr(validate, 'original_kernel', lambda *args: None)

    def full_queries(out, backend, block_size, full_source):
        values = validate.full_queries_values(out, backend, block_size, full_source)
        np.savez(out / 'full_35_values.npz', single=values['actual']['single'][0])
        return values

    monkeypatch.setattr(validate, 'full_queries', full_queries)
    monkeypatch.setattr(validate, 'reduced', lambda out, *args: np.savez(out / 'selftest_values.npz', radiance=[1.0]))
    assert v.check_zero(current, baseline, source)['pass_'] is True and set(queries) == {2.0}
    assert json.loads((current / 'zero_identity.json').read_text())['full_source_sha256'] == measured
    queries.clear()
    assert v.check_zero(current, baseline, source)['pass_'] is False and set(queries) == {3.0}
    queries.clear()
    for bad in (np.zeros(shape[::-1]), np.zeros(shape, complex), np.zeros(shape, int),
                np.full(shape, np.nan), np.full(shape, 1e100)):
        np.savez(source, source=bad, h=[1.0], chi=[1.0])
        with pytest.raises(RuntimeError, match='E_FULL_SOURCE_INPUT'):
            validate.full_queries_values(current, 'numpy', 128, source)
    assert not queries


def npz_with_a_plain_entry(path, key, **arrays):
    """An NPZ archive with `arrays` and an entry `key` that is not an NPY file, which NumPy lists and loads as bytes."""
    np.savez(path, **arrays)
    with zipfile.ZipFile(path, 'a') as archive:
        archive.writestr(key, 'not an array')


def npz_with_a_damaged_entry(path, key, **arrays):
    """A compressed NPZ archive whose first entry `key` does not decompress: its first data byte asks for an invalid
    DEFLATE block type."""
    np.savez_compressed(path, **{key: [2.0]}, **arrays)
    data = bytearray(path.read_bytes())
    name_length, extra_length = struct.unpack_from('<HH', data, 26)  # local header of the first entry
    data[30 + name_length + extra_length] = 7
    path.write_bytes(data)


@pytest.mark.parametrize('kind', ['text', 'empty', 'npy', 'object', 'entry', 'damaged'])
def test_full_source_in_another_format_fails_v1_rows(tmp_path, monkeypatch, kind):
    """Before the geometry is built; the other checks still run."""
    baseline = baseline_pair(tmp_path / 'reference')
    source = tmp_path / 'bad.npz'
    if kind == 'text':
        source.write_text('not an archive')
    elif kind == 'empty':
        source.write_bytes(b'')
    elif kind == 'npy':
        with source.open('wb') as f:
            np.save(f, [1.0])
    elif kind == 'entry':
        npz_with_a_plain_entry(source, 'source', h=[1.0], chi=[1.0])
    elif kind == 'damaged':
        npz_with_a_damaged_entry(source, 'source', h=[1.0], chi=[1.0])
    else:
        np.savez(source, source=np.array([None], dtype=object), h=[1.0], chi=[1.0])
    report, calls = run_check(tmp_path, monkeypatch, baseline, stub_full=False, extra=['--full-source', str(source)])
    reasons = [row['reason'] for row in report['V1']['files'].values()]
    assert calls == [] and len(reasons) == 2 and all(r.startswith('E_FULL_SOURCE_INPUT') for r in reasons)
    assert report['V2']['pass_'] is True and (tmp_path / 'out' / 'strato_validation.json').is_file()


@pytest.mark.parametrize('kind', ['npy', 'entry-measurement', 'entry-baseline', 'damaged'])
def test_a_file_that_is_not_an_npz_of_arrays_fails_its_row(tmp_path, kind):
    from sosfuse2.checks import stratosphere_checks as v

    current = baseline_pair(tmp_path / 'current')
    baseline = baseline_pair(tmp_path / 'reference')
    if kind == 'npy':
        with (baseline / 'full_35_values.npz').open('wb') as f:
            np.save(f, [2.0])
    elif kind == 'damaged':
        npz_with_a_damaged_entry(baseline / 'full_35_values.npz', 'single')
    else:
        npz_with_a_plain_entry((current if kind == 'entry-measurement' else baseline) / 'full_35_values.npz', 'single')
    rows = v.zero_bytes(current, baseline)['files']
    assert rows['full_35_values.npz']['reason'].startswith('E_ZERO_IO') and rows['selftest_values.npz']['pass_']


def test_explicit_source_unreadable_for_the_reuse_check_fails_with_its_code(tmp_path, monkeypatch):
    """The source passes the readability check and is gone when the reuse check hashes it."""
    from sosfuse2.checks import stratosphere_checks as v, validate

    baseline = baseline_pair(tmp_path / 'reference')
    current = tmp_path / 'out' / 'val_zero'
    source = tmp_path / 'source.npz'
    np.savez(source, source=[2.0])

    def full_queries(out, backend, block_size, full_source):
        np.savez(out / 'full_35_values.npz', single=[2.0])
        return dict(source_sha256=hashlib.sha256(full_source.read_bytes()).hexdigest())

    monkeypatch.setattr(validate, 'full_queries', full_queries)
    monkeypatch.setattr(validate, 'reduced', lambda out, *args: np.savez(out / 'selftest_values.npz', radiance=[1.0]))
    assert v.check_zero(current, baseline, source)['pass_'] is True
    checked = validate.full_source_path

    def removed_after_the_check(path):
        found = checked(path)
        found.unlink()
        return found

    monkeypatch.setattr(validate, 'full_source_path', removed_after_the_check)
    assert v.check_zero(current, baseline, source)['reason'].startswith('E_FULL_SOURCE_INPUT: cannot read')


@pytest.mark.parametrize('change', ['backend', 'kind', 'content'])
def test_zero_inputs_change(tmp_path, monkeypatch, change):
    from sosfuse2.checks import validate

    baseline = baseline_pair(tmp_path / 'reference')
    legacy = tmp_path / 'legacy.npz'
    monkeypatch.setattr(validate, 'LEGACY', legacy)
    monkeypatch.setenv('SOSFUSE2_MLX', '0')
    if change == 'content':
        legacy.write_text('old')
    run_check(tmp_path, monkeypatch, baseline)
    assert run_check(tmp_path, monkeypatch, baseline)[1] == []
    if change == 'backend':
        monkeypatch.setenv('SOSFUSE2_MLX', '1')
    elif change == 'kind':
        legacy.write_bytes(validate.RECORD.read_bytes())
    else:
        legacy.write_text('new')
    calls = run_check(tmp_path, monkeypatch, baseline)[1]
    assert 'selftest' in calls
    if change == 'backend':
        assert 'full_35' in calls


def test_zero_snapshot(tmp_path, monkeypatch):
    from sosfuse2.checks import stratosphere_checks as v

    current, baseline = (baseline_pair(tmp_path / name) for name in ('current', 'baseline'))
    path = baseline / v.SELFTEST_VALUES
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    compare = v.within_tol

    def replace(*args, **kwargs):
        result = compare(*args, **kwargs)
        np.savez(path, radiance=[5])
        return result

    monkeypatch.setattr(v, 'within_tol', replace)
    row = v.zero_bytes(current, baseline)['files'][v.SELFTEST_VALUES]
    assert row['pass_'] and row['archive_sha256'] == digest
