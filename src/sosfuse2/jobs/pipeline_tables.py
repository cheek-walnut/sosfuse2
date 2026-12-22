"""Build a host query plan, transport it on the device, and replay it on the host.

Only the worker sees the whole plan. The CUDA service needs the packed
geometry, while NumPy also needs the reference quadrature for each ray.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..backends import vram_trace
from ..solve.bundle_columns import prepare_bundle
from ..solve.bundle_queries import query_bundle
from .pipeline_payload import promote_bundle

if TYPE_CHECKING:
    from ..solve.engine_core import Observer


def captured_queries(s, hs, part, ee, aa, dummy):
    """Capture a batch of query packs, reusing straight rays across optical states."""
    from ..outputs.radiance_table import capture_rays
    from ..precompute.query_cache import get_or_capture

    heights = [hs[j] for j in part]

    def capture():
        return [capture_rays(s, h, ee, aa, dummy) for h in heights]

    return get_or_capture(s, heights, ee, aa, capture)


def prepare_tables(s, hs, el, az, group, batch):
    import numpy as np
    from ..outputs.radiance_table import table_batches

    batches = table_batches(hs, group, batch)
    ee, aa = np.meshgrid(el, az, indexing='ij')
    dummy = np.empty(0, 'f4')
    prepared = []
    for part in batches:
        captured = captured_queries(s, hs, part, ee, aa, dummy)
        flat = [g for raws in captured for g in raws]
        bundle = query_bundle(flat, group, np, geometry_workers=s.ctx.preparation.geometry_workers)
        prepare_bundle(s.kernel, s.kernel.setup(s, bundle.nq), bundle)
        prepared.append(dict(part=part, captured=captured, flat=flat, bundle=bundle))
    return dict(
        batches=prepared,
        ee=ee,
        aa=aa,
        hs=hs,
        group=group,
        curved_view=getattr(s, 'observer_refraction', False),
        shape=(len(hs), len(el), len(az), s.W),
    )


def evaluate_tables(s, field, prepared, *, paired=False):
    """GPU transport + completed host collection; replay is deferred to CPU."""
    from ..outputs.radiance_table import transport_batch

    xp = s.kernel.xp
    import numpy as np

    if prepared.get('curved_view', False) != getattr(s, 'observer_refraction', False):
        raise ValueError('E_REFRACTION_VIEW: prepared table uses a different observer path')
    if paired and xp is np:
        raise ValueError('E_EVALUATE_INTENSITY_OUT: intensity_out requires the CuPy backend')
    device_field = np.ascontiguousarray(field, 'f4') if xp is np else field
    results = []
    for b in prepared['batches']:
        with vram_trace.item('query.table_geometry'):
            bundle = None if xp is np else promote_bundle(b['bundle'], xp)
        values = transport_batch(s, device_field, prepared['group'], b['flat'], bundle, paired=paired)
        results.append(values)
        del bundle
    return results


@dataclass(slots=True)
class DeferredTable:
    """Only the directions, view grid and host values are needed after transport."""

    index: int
    count: int
    observer: 'Observer'
    prepared: dict
    results: list

    @classmethod
    def capture(cls, index, count, state, prepared, results):
        from ..solve.engine_core import Observer

        batches = []
        for batch in prepared['batches']:
            captured = [[{'d': raw['d']} for raw in packs] for packs in batch['captured']]
            batches.append(dict(part=batch['part'], captured=captured))
        grid = dict(hs=prepared['hs'], ee=prepared['ee'], aa=prepared['aa'], batches=batches)
        return cls(index, count, Observer.from_solver(state), grid, results)

    def replay(self):
        return replay_tables(self.observer, self.prepared, self.results)


def replay_tables(s, prepared, results):
    from ..outputs.radiance_table import TableReplay

    output = TableReplay(s, prepared['hs'], prepared['ee'], prepared['aa'])
    batches = prepared['batches']
    if len(batches) != len(results):
        raise RuntimeError('E_REPLAY_COUNT: missing or extra batches')
    for batch, values in zip(batches, results):
        output.add(batch['part'], batch['captured'], values)
    return output.table
