"""Disk layout, recovery and reader checks without any atmospheric inputs."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from sosfuse2.precompute.endpoint_identity import DTYPES, FIELDS, TRAIL
from sosfuse2.precompute.packed_cache import SerialPackedCache


def cell(index):
    rays = index + 1
    host = {name: np.full((rays, *TRAIL.get(name, ())), index, DTYPES[name]) for name in FIELDS}
    host['edges'] = np.tile([0., 1.], rays)
    host['edge_off'] = np.arange(rays + 1, dtype='u4') * 2
    return host, dict(rays=rays, edges=2 * rays, nq=3, samples=3 * rays)


def contents(cache):
    return {path.name: path.read_bytes() for path in cache.folder.iterdir()}


@pytest.mark.parametrize('short', [False, True])
def test_restart_discards_torn_bytes_and_rebuilds_a_short_field(tmp_path, short):
    expected = SerialPackedCache(tmp_path / 'expected')
    expected.build(4, cell)
    cache = SerialPackedCache(tmp_path / 'work')

    def interrupt(index):
        if index == 1:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        cache.build(4, cell, interrupt)
    assert not cache.complete()
    with (cache.folder / 'journal.jsonl').open('ab') as stream:
        stream.write(b'{"cell": 2,')
    with (cache.folder / 'edges.bin').open('ab') as stream:
        stream.write(b'uncommitted bytes')
    if short:
        (cache.folder / 'dirs.bin').write_bytes(b'')
    progress = []
    cache.build(4, cell, progress.append)
    assert progress == ([0, 1, 2, 3] if short else [2, 3])
    assert contents(cache) == contents(expected)
    arrays, journal = cache.open()
    np.testing.assert_array_equal(arrays['cell_off'], [0, 1, 3, 6, 10])
    np.testing.assert_array_equal(arrays['edge_off'], np.arange(11) * 2)
    assert [record['edges_total'] for record in journal] == [2, 6, 12, 20]


@pytest.mark.parametrize('failed', ['cell_off.bin', 'layout.json', 'complete.json'])
def test_restart_after_final_write_uses_every_committed_cell(tmp_path, monkeypatch, failed):
    expected = SerialPackedCache(tmp_path / 'expected')
    expected.build(3, cell)
    cache = SerialPackedCache(tmp_path / 'work')
    replace = os.replace

    def fail(source, target):
        if target.name == failed:
            raise OSError('publication interrupted')
        return replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, 'replace', fail)
        with pytest.raises(OSError, match='publication interrupted'):
            cache.build(3, cell)
    assert not cache.complete()
    cache.build(3, lambda _: pytest.fail('committed cell was recomputed'))
    assert contents(cache) == contents(expected)


def test_failure_opening_a_field_closes_earlier_files(tmp_path, monkeypatch):
    cache = SerialPackedCache(tmp_path)
    original = Path.open
    opened = []

    def fail(path, *args, **kwargs):
        if path.name == 'edges.bin':
            raise OSError('no file descriptors')
        stream = original(path, *args, **kwargs)
        opened.append(stream)
        return stream

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'open', fail)
        with pytest.raises(OSError, match='no file descriptors'):
            cache.build(2, cell)
    assert opened and all(stream.closed for stream in opened)
    assert not cache.complete()
    cache.build(2, cell)
    assert cache.complete()


@pytest.mark.parametrize('damage, code', [
    ('dtypes', 'E_PACKED_LAYOUT'),
    ('shapes', 'E_PACKED_LAYOUT'),
    ('counts', 'E_PACKED_LAYOUT'),
    ('length', 'E_PACKED_SIZE'),
    ('journal', 'E_PACKED_CELLS'),
])
def test_reader_refuses_inconsistent_data(tmp_path, damage, code):
    cache = SerialPackedCache(tmp_path)
    cache.build(2, cell)
    path = tmp_path / 'layout.json'
    layout = json.loads(path.read_text())
    if damage == 'dtypes':
        layout['dtypes']['end_col'] = 'i4'
    elif damage == 'shapes':
        # Same byte count, wrong grouping.
        layout['shapes']['targets'] = [6, 3]
    elif damage == 'counts':
        layout['cells'] = 2.0
    elif damage == 'length':
        with (tmp_path / 'dirs.bin').open('ab') as stream:
            stream.write(b'?')
    elif damage == 'journal':
        (tmp_path / 'journal.jsonl').write_text('')
    path.write_text(json.dumps(layout))
    with pytest.raises(ValueError, match=code):
        cache.open()
