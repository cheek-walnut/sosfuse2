"""Stratosphere cache overlay (precompute.attach_cache): two processes attaching one key never share a folder.

CPU only, no solver. Each worker stands in for stratosphere._ground_geometry: it writes a fixed-name tmp file (the
worst case; the production writer names it per process) into STRATO_ATTACH_CACHE, holds it, checks the bytes are still
its own and renames it to a published attach file. The geometry-only prefetch uses record=False, which keeps this overlay and writes no attach_cache PHASE record.
"""

import json
import multiprocessing
import os
import time
from pathlib import Path
from types import SimpleNamespace

from sosfuse2.foundation import paths
from sosfuse2.precompute import attach_cache
from sosfuse2.jobs.run_inputs import create_cached
from sosfuse2.solve.solver_settings import Preparation, SolverSettings

STATE = json.loads((paths.FIXTURES / 'states_lutv2_strato_usstd.json').read_text())['states'][0]
PUBLISHED = 'attach_geometry_' + 'a' * 24 + '.npz'


def attach_once(root, record, start, out):
    result = dict(records=[])

    def report(**fields):
        result['records'].append(fields['result'])

    def create(folder):
        tmp = folder / 'key.tmp.npz'
        mine = str(os.getpid()).encode()
        tmp.write_bytes(mine)
        time.sleep(0.3)
        intact = tmp.read_bytes() == mine
        os.replace(tmp, folder / PUBLISHED)
        result.update(private=folder != Path(root), intact=intact)
        return SimpleNamespace(strato=None), {}

    start.wait()
    attach_cache.cached(STATE, create, Path(root), report=report if record else None)
    out.put(result)


def run_pair(tmp_path, record):
    ctx = multiprocessing.get_context('spawn')
    start, out = ctx.Event(), ctx.Queue()
    procs = [ctx.Process(target=attach_once, args=(str(tmp_path), record, start, out)) for _ in range(2)]
    try:
        for p in procs:
            p.start()
        start.set()
        results = [out.get(timeout=60) for _ in procs]
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0
        return results
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=10)


def test_two_writers_of_one_key_stay_private(tmp_path):
    results = run_pair(tmp_path, record=False)
    assert all(r['private'] and r['intact'] for r in results)
    assert all(r['records'] == [] for r in results)  # record=False: no attach_cache PHASE
    assert (tmp_path / PUBLISHED).is_file()
    assert not list(tmp_path.glob('*.tmp.npz')) and not list(tmp_path.glob('overlay-*'))


def test_record_true_keeps_the_phase_record(tmp_path):
    results = run_pair(tmp_path, record=True)
    assert all(r['records'] == ['unused'] for r in results)


def test_failed_assembly_restores_environment_without_publishing(tmp_path, monkeypatch):
    import pytest

    setting = f'  {tmp_path}  '
    monkeypatch.setenv('STRATO_ATTACH_CACHE', setting)

    def fail(overlay):
        assert overlay.parent == tmp_path
        (overlay / PUBLISHED).write_bytes(b'partial')
        raise ValueError('assembly failed')

    with pytest.raises(ValueError, match='assembly failed'):
        attach_cache.cached(STATE, fail, tmp_path)
    assert os.environ['STRATO_ATTACH_CACHE'] == setting
    assert not list(tmp_path.glob('overlay-*'))
    assert not (tmp_path / PUBLISHED).exists()
    assert not list(tmp_path.glob('*.done'))


def test_prefetch_publishes_the_same_file_that_a_worker_counts_as_a_hit(tmp_path, monkeypatch):
    from sosfuse2.atmosphere import stratosphere

    monkeypatch.setenv('STRATO_ATTACH_CACHE', str(tmp_path))
    monkeypatch.setattr(stratosphere, '_geometry_key', lambda *args: 'a' * 24)
    solver = SimpleNamespace(strato={'profile': {}})
    calls = []

    def create(private):
        own = private / PUBLISHED
        calls.append(own.exists())
        if own.exists():
            assert own.samefile(tmp_path / PUBLISHED)
        else:
            own.write_bytes(b'geometry')
        return solver, None

    records = []
    attach_cache.cached(STATE, create, tmp_path)
    group = attach_cache.attach_lock_name(STATE)
    assert (tmp_path / f'{group}.done').is_file()
    (tmp_path / 'foreign.tmp.npz').write_bytes(b'incomplete')
    assert attach_cache.cached(STATE, create, tmp_path, report=lambda **kw: records.append(kw)) == (solver, None)
    assert calls == [False, True]
    event, = records
    assert (event['result'], event['locked'], event['files'], event['lock']) == ('hit', False, 1, group)
    assert os.environ['STRATO_ATTACH_CACHE'] == str(tmp_path)


def test_create_cached_restores_shared_folder(tmp_path):
    def create(*, settings):
        folder = settings.preparation.attach_cache
        assert folder.parent == tmp_path and folder.is_dir()
        return folder, SimpleNamespace(preparation=settings.preparation)

    settings = SolverSettings(preparation=Preparation(attach_cache=tmp_path))
    folder, scope = create_cached(STATE, create, settings)
    assert not folder.exists() and scope.preparation is settings.preparation
