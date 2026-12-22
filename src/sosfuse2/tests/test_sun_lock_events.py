"""PHASE event fields and serialization of concurrent solar table builds."""

from concurrent.futures import ThreadPoolExecutor
import ast
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from sosfuse2.foundation import events, paths
from sosfuse2.precompute import host_cache, sun_parallel


def test_every_phase_line_carries_trace_fields(monkeypatch, capsys):
    # The controller also reads logs from external workers. In the package,
    # keep the one emitter so a new producer cannot silently omit a field.
    producers = []
    for path in paths.production_files():
        source = path.read_text()
        if 'PHASE' not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.keyword) and node.arg == 'event':
                if isinstance(node.value, ast.Constant) and node.value.value == 'PHASE':
                    producers.append(path)
            if isinstance(node, ast.Dict):
                for key, value in zip(node.keys, node.values, strict=True):
                    if (isinstance(key, ast.Constant) and key.value == 'event'
                            and isinstance(value, ast.Constant) and value.value == 'PHASE'):
                        producers.append(path)
    assert producers == [paths.PKG / 'foundation/events.py']

    monkeypatch.delenv('SOSFUSE2_STATE_ID', raising=False)
    events.worker_phase('column_parallel', workers=2)
    monkeypatch.setenv('SOSFUSE2_STATE_ID', 'worker')
    events.worker_phase('geometry_parallel', result='serial')
    events.emit_phase('resident', 'gpu_wait')
    lines = capsys.readouterr().out.splitlines()
    assert all(line.startswith('{"event": "PHASE"') for line in lines)
    records = list(map(json.loads, lines))
    assert [record['id'] for record in records] == ['COLUMN_CACHE', 'worker', 'resident']
    assert [record['phase'] for record in records] == ['column_parallel', 'geometry_parallel', 'gpu_wait']
    assert records[0]['workers'] == 2 and records[1]['result'] == 'serial'
    for record in records:
        assert record['pid'] == os.getpid()
        assert record['timestamp_ns'] > 0 and record['monotonic_ns'] > 0


def test_nonfinite_phase_value_emits_no_partial_record(capsys):
    with pytest.raises(ValueError):
        events.emit_phase('state', 'table_done', seconds=float('nan'))
    assert not capsys.readouterr().out


def test_concurrent_sun_builds_are_serialized(tmp_path):
    active = []
    peak = []
    built = []

    def prebuild(old, scale, folder, count):
        active.append(1)
        peak.append(len(active))
        time.sleep(0.2)
        path = folder / 'sun_columns.npz'
        if not path.exists():
            path.write_bytes(b'x')
            built.append(1)
        active.pop()
        return None

    class Sun:
        def __init__(self, scale, folder):
            self.h = [0] * (80 * scale + 1)
            self.x = [0] * (400 * scale + 1)
            self.build_seconds = 0.0

    old = SimpleNamespace(SunGeometry=Sun, Z=80.0)
    with mock.patch.object(sun_parallel, 'prebuild', prebuild), ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(host_cache.sun_geometry, old, 4, tmp_path, 1.2, 1) for _ in range(3)]
        for f in futs:
            f.result()
    assert max(peak) == 1 and len(built) == 1


def _fake(tmp_path):
    built = []

    def prebuild(old, scale, folder, count):
        time.sleep(0.1)
        path = folder / 'sun_columns.npz'
        if not path.exists():
            path.write_bytes(b'x')
            built.append(folder)

    class Sun:
        def __init__(self, scale, folder):
            self.h = [0] * (80 * scale + 1)
            self.x = [0] * (400 * scale + 1)
            self.build_seconds = 0.0

    def total_columns(p, d, n):
        return None

    return SimpleNamespace(SunGeometry=Sun, total_columns=total_columns, R=6371.0, Z=80.0), prebuild, built


def test_states_share_one_table_through_the_geometry_cache(tmp_path):
    old, prebuild, built = _fake(tmp_path)
    shared = tmp_path / 'geometry'
    states = [tmp_path / f'state{i}' for i in range(3)] + [tmp_path / 'state3' / 'aerosol_profile' / 'tagA']
    with mock.patch.object(sun_parallel, 'prebuild', prebuild), ThreadPoolExecutor(max_workers=len(states)) as pool:
        futs = [pool.submit(host_cache.sun_geometry, old, 4, s, 1.2, 1, shared=shared) for s in states]
        for f in futs:
            f.result()
    # One table for the three plain states, a separate one for the aerosol profile; nothing in the state folders.
    assert len(built) == 2 and all(shared in b.parents for b in built)
    assert any('aerosol_profile' in b.parts for b in built)
    assert not any((s / 'host_sun').exists() for s in states)


def test_unwritable_shared_root_falls_back_to_the_state_folder(tmp_path):
    old, prebuild, built = _fake(tmp_path)
    shared = tmp_path / 'readonly'
    shared.write_text('not a folder')
    with (
        mock.patch.object(sun_parallel, 'prebuild', prebuild),
        pytest.warns(RuntimeWarning, match='HOST_SUN_SHARED_UNAVAILABLE'),
    ):
        host_cache.sun_geometry(old, 4, tmp_path / 'state', 1.2, 1, shared=shared)
    assert built == [tmp_path / 'state' / 'host_sun' / 'scale4' / (1.2).hex()]


def test_profile_code_change_misses_the_shared_table(tmp_path):
    # the aerosol_profile tag hashes the profile config, so tropo_profile.py's code must key it.
    old, prebuild, built = _fake(tmp_path)
    shared = tmp_path / 'geometry'
    state = tmp_path / 'aerosol_profile' / 'tagA'
    real = Path.read_bytes
    for edit in (b'', b'\nIDENTITY_PROBE = 1\n'):

        def read_bytes(self, edit=edit):
            return real(self) + edit if self == paths.PKG / 'atmosphere/tropo_profile.py' else real(self)

        with mock.patch.object(sun_parallel, 'prebuild', prebuild), mock.patch.object(Path, 'read_bytes', read_bytes):
            host_cache.sun_geometry(old, 4, state, 1.2, 1, shared=shared)
    assert len(built) == 2 and built[0] != built[1]


def test_shared_write_failure_after_lock_falls_back_with_errno(tmp_path):
    # mkdir and the lock succeed, then prebuild's write is refused (e.g. folder made read-only).
    old, prebuild, built = _fake(tmp_path)
    shared = tmp_path / 'geometry'

    def refusing(old_, scale, folder, count):
        if shared in folder.parents:
            raise PermissionError(13, 'Permission denied')
        prebuild(old_, scale, folder, count)

    with (
        mock.patch.object(sun_parallel, 'prebuild', refusing),
        pytest.warns(RuntimeWarning, match='HOST_SUN_SHARED_UNAVAILABLE: .* errno=13'),
    ):
        host_cache.sun_geometry(old, 4, tmp_path / 'state', 1.2, 1, shared=shared)
    assert built == [tmp_path / 'state' / 'host_sun' / 'scale4' / (1.2).hex()]
