"""Ordered, resumable storage of ray endpoints, one raw file per field.

Only the writer appends cells. Each journal line records the flushed end
of every field, so retry discards a partial cell even when several workers
produced the data. Readers use the completed layout and one map per field.
"""

from contextlib import ExitStack
import json
import math
from pathlib import Path

import numpy as np

from ..foundation.atomic_io import atomic_output, write_json, write_text
from .endpoint_identity import PACKED_LAYOUT_VERSION

# Independently checked against the geometry rules by endpoint_identity.check.
FIELDS = ('starts', 'targets', 'dirs', 'weights', 'edge_off', 'edges', 'lower', 'end_j', 'end_f', 'end_col', 'hits')
DTYPES = dict(
    cell_off='i8',
    starts='f8',
    targets='f8',
    dirs='f8',
    weights='f4',
    edge_off='u4',
    edges='f8',
    lower='u2',
    end_j='i4',
    end_f='f4',
    end_col='f4',
    hits='u1',
)
TRAIL = dict(starts=(3,), targets=(3, 3), dirs=(3,), end_col=(5,))


def _committed(journal):
    """Read the prefix up to an interrupted line. A cell is usable only after its record."""
    if not journal.exists():
        return []
    records = []
    with journal.open() as lines:
        for line in lines:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return records


def _resume(fields, journal):
    """Recover the journal before truncating the uncommitted tail of each field."""
    records = _committed(journal)
    if records:
        sizes = records[-1]['sizes']
        # A short file invalidates the prefix. Rebuild every field from zero.
        if any(stream.tell() < sizes[name] for name, stream in fields.items()):
            records = []
    write_text(journal, ''.join(json.dumps(record) + '\n' for record in records))
    for name, stream in fields.items():
        stream.seek(records[-1]['sizes'][name] if records else 0)
        stream.truncate()
    return records


def _append_cell(fields, cell, host, meta, base):
    """Write one frame per cell and one global edge offset per ray. The final sentinel follows all cells."""
    total = base + meta['edges']
    if total >= 2**32:
        raise RuntimeError('E_EDGE_OFFSET: exceeds uint32')
    rows = dict(
        starts=host['starts'][:1],
        targets=host['targets'][:1],
        edge_off=(np.asarray(host['edge_off'][:-1]).astype('u8') + base).astype('u4'),
    )
    for name, stream in fields.items():
        values = rows.get(name, host[name])
        stream.write(np.ascontiguousarray(values, DTYPES[name]).tobytes())
    for stream in fields.values():
        stream.flush()
    return dict(
        cell=cell,
        rays=meta['rays'],
        edges=meta['edges'],
        samples=meta['samples'],
        nq=meta['nq'],
        edges_total=total,
        sizes={name: stream.tell() for name, stream in fields.items()},
    )


def _shapes(cells, rays, edges):
    shapes = dict(
        cell_off=[cells + 1],
        starts=[cells, 3],
        targets=[cells, 3, 3],
        edge_off=[rays + 1],
        edges=[edges],
    )
    for name in ('dirs', 'weights', 'lower', 'end_j', 'end_f', 'end_col', 'hits'):
        shapes[name] = [rays, *TRAIL.get(name, ())]
    return shapes


def _finish(folder, records, edges):
    """Publish the completion marker last, once all field sizes match the layout."""
    counts = [record['rays'] for record in records]
    cell_off = np.r_[0, np.cumsum(counts)].astype('i8')
    with atomic_output(folder / 'cell_off.bin') as stream:
        stream.write(cell_off.tobytes())
    cells, rays = len(records), int(cell_off[-1])
    shapes = _shapes(cells, rays, edges)
    for name, shape in shapes.items():
        expected = math.prod(shape) * np.dtype(DTYPES[name]).itemsize
        if (folder / f'{name}.bin').stat().st_size != expected:
            raise RuntimeError(f'E_PACKED_SIZE: {name}')
    totals = dict(cells=cells, rays=rays, edges=edges)
    layout = dict(version=PACKED_LAYOUT_VERSION, **totals, dtypes=DTYPES, shapes=shapes)
    write_json(folder / 'layout.json', layout, indent=1)
    write_json(folder / 'complete.json', totals, indent=None)


class SerialPackedCache:
    """One writer owns the journal, even when worker processes prepare cells in parallel."""

    def __init__(self, folder):
        self.folder = Path(folder)

    def complete(self):
        return (self.folder / 'complete.json').exists()

    def build(self, ncell, cell_arrays, progress=None):
        self.folder.mkdir(parents=True, exist_ok=True)
        journal = self.folder / 'journal.jsonl'
        with ExitStack() as stack:
            fields = {name: stack.enter_context((self.folder / f'{name}.bin').open('ab')) for name in FIELDS}
            records = _resume(fields, journal)
            base = records[-1]['edges_total'] if records else 0
            with journal.open('a') as log:
                for cell in range(len(records), ncell):
                    host, meta = cell_arrays(cell)
                    record = _append_cell(fields, cell, host, meta, base)
                    log.write(json.dumps(record) + '\n')
                    log.flush()
                    records.append(record)
                    base = record['edges_total']
                    if progress:
                        progress(cell)
            fields['edge_off'].write(np.array([base], 'u4').tobytes())
        _finish(self.folder, records, base)

    def open(self):
        """Read-only views in bundle order, plus the per-cell records."""
        layout = json.loads((self.folder / 'layout.json').read_text())
        if layout.get('version') != PACKED_LAYOUT_VERSION:
            raise ValueError('E_PACKED_LAYOUT: incompatible optical component layout')
        counts = [layout.get(key) for key in ('cells', 'rays', 'edges')]
        if any(type(n) is not int or n < 0 for n in counts):
            raise ValueError('E_PACKED_LAYOUT: invalid counts')
        shapes = _shapes(*counts)
        if layout.get('shapes') != shapes or layout.get('dtypes') != DTYPES:
            raise ValueError('E_PACKED_LAYOUT: incompatible optical component layout')
        records = [json.loads(line) for line in (self.folder / 'journal.jsonl').read_text().splitlines()]
        if len(records) != layout['cells']:
            raise ValueError('E_PACKED_CELLS: journal length differs from layout')

        arrays = {}
        for name in ('cell_off', *FIELDS):
            path = self.folder / f'{name}.bin'
            shape = tuple(shapes[name])
            size = math.prod(shape) * np.dtype(DTYPES[name]).itemsize
            if path.stat().st_size != size:
                raise ValueError(f'E_PACKED_SIZE: {name}')
            arrays[name] = (
                np.memmap(path, dtype=DTYPES[name], mode='r', shape=shape) if size else np.zeros(shape, DTYPES[name])
            )
        return arrays, records
