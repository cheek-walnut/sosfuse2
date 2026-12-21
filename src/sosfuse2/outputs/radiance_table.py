#!/usr/bin/env python3
"""Rebuild a folded radiance table from a saved source and state.

Capture the endpoint packs requested by Solver.query, transport batches
of solar elevations, then replay the queries with their per-ray results.
Replay preserves the original summation order and solar weighting. CUDA
table queries can interpolate an angular table for the warm contribution.
"""

import argparse
from dataclasses import dataclass
import json
import os
import sys
import time
import zipfile
import zlib
from pathlib import Path

if __name__ == '__main__':
    sys.dont_write_bytecode = True
from sosfuse2.foundation import paths, content_identity
from sosfuse2.foundation.atomic_io import atomic_output, write_json
from sosfuse2.foundation.harmonics import source_shape
from sosfuse2.backends import vram_trace
from ..solve.bundle_queries import _bundle, _evaluate, _groups as _groups, capture, replay
from ..atmosphere.components import check_external_optics, optics_table_hashes
from ..solve.configuration import default_table_settings
from .source_records import (
    check_source_density as check_source_density,
    check_source_refraction as check_source_refraction,
    check_source_tol as check_source_tol,
    load_source,
    read_source_header,
    read_source_record as read_source_record,
    recorded_block as recorded_block,
    restored_settings,
    with_source_density,
)
import numpy as np

UNITS = 'W m^-2 sr^-1 nm^-1'


def view_axes(view_shape):
    """Centers of the elevation and folded azimuth bins, in degrees."""
    nr, nc = view_shape
    el = 90 - (np.arange(nr) + 0.5) * 90 / nr
    az = (np.arange(nc) + 0.5) * 180 / nc
    return el, az


def axes(reduced=False):
    return restored_axes(default_table_settings(reduced))


def _capture(s, h, ee, aa, dummy):
    return capture(s.query, float(h), ee, aa, dummy, first=True)


def _replay(s, h, ee, aa, dummy, raws, values, first, *, paired=False):
    return replay(s.query, float(h), ee, aa, dummy, raws=raws, values=values, first=first, paired=paired)


class TableReplay:
    """Fill one host table from standalone batches or a service's deferred results."""

    def __init__(self, s, hs, ee, aa):
        self.s = s
        self.hs = hs
        self.ee = ee
        self.aa = aa
        self.dummy = np.empty(0, 'f4')
        self._remaining = set(range(len(hs)))
        self._table = np.empty((len(hs), *ee.shape, s.W), 'f4')
        self.first = first_order_buffer(s, self._table.shape)

    @property
    def table(self):
        """Never return uninitialized rows, even if both capture and results omit a batch."""
        if self._remaining:
            raise RuntimeError(f'E_REPLAY_COUNT: missing solar elevation indices {sorted(self._remaining)}')
        return self._table

    def add(self, part, captured, results):
        """A batch contains either a pair of pack lists or one flat array of intensity pairs."""
        from sosfuse2.foundation.timers import stage

        if len(part) != len(captured):
            raise RuntimeError('E_REPLAY_COUNT: missing or extra solar elevations')
        paired = isinstance(results, np.ndarray)
        if paired:
            if results.shape[1:] != (self.s.W, 2):
                raise RuntimeError(f'E_REPLAY_SHAPE: expected (rays, {self.s.W}, 2), received {results.shape}')
        elif len(results) != 2:
            raise RuntimeError('E_REPLAY_COUNT: expected first and multiple scattering results')
        offset = 0
        for j, raws in zip(part, captured):
            if j not in self._remaining:
                raise RuntimeError(f'E_REPLAY_COUNT: invalid or repeated solar elevation index {j!r}')
            with stage('table_replay'):
                args = (self.s, self.hs[j], self.ee, self.aa, self.dummy, raws)
                if paired:
                    end = offset + self.ee.size
                    pair = _replay(*args, results[offset:end], True, paired=True)
                    one, multiple = pair[..., 0], pair[..., 1]
                else:
                    end = offset + len(raws)
                    one = _replay(*args, results[0][offset:end], True)[..., 0]
                    multiple = _replay(*args, results[1][offset:end], False)[..., 0]
                offset = end
                # Each scattering order receives its solar weight in FP64 before addition.
                spec = (one + multiple).astype('f4')
                if not np.isfinite(spec).all() or (spec < 0).any():
                    raise RuntimeError('E_RADIANCE_INVALID: nonfinite/negative')
                self._table[j] = spec
                if self.first is not None:
                    self.first[j] = one
                self._remaining.remove(j)
        lengths = [len(results)] if paired else [len(order) for order in results]
        if any(count != offset for count in lengths):
            raise RuntimeError('E_REPLAY_COUNT: unused batch results')


def table_batches(hs, group, batch):
    """Validate the ray grouping and return the solar rows in each table batch."""
    if group < 1:
        raise ValueError('E_TABLE_GROUP: group must be positive')
    if batch < 1:
        raise ValueError('E_TABLE_BATCH: batch must be positive')
    return (list(range(start, min(start + batch, len(hs)))) for start in range(0, len(hs), batch))


def transport_batch(s, field, group, flat, bundle, *, paired=False):
    """Evaluate first and multiple scattering in the order expected by TableReplay."""
    if paired:
        # The service only returns intensity. Keep both orders separate until
        # replay applies the FP64 solar weights to each one.
        values = np.empty((bundle.rays, s.W, 2), dtype='f8')
        for lane, first in enumerate((True, False)):
            _evaluate(s, flat, field, first, group, bundle, table_query=True, intensity_out=values[..., lane])
    else:
        one = _evaluate(s, flat, field, True, group, bundle, table_query=True)
        multiple = _evaluate(s, flat, field, False, group, bundle, table_query=True)
        values = one, multiple
    s.kernel.sync()
    return values


def make_table(s, source, hs, el, az, group=32, batch=25, log=print):
    """Return (table[len(hs),nr,nc,W] float32, per-batch seconds).

    export_first_order keeps a separate host array in s.first_order_table before addition.
    This observed first-order term includes reflection of direct sunlight by the ground.
    """
    from sosfuse2.foundation.timers import stage

    batches = table_batches(hs, group, batch)
    kernel = s.kernel
    xp = kernel.xp
    source = np.ascontiguousarray(source, 'f4')
    if source.shape != source_shape(s):
        raise ValueError(f'E_SOURCE_SHAPE: {source.shape}')
    with vram_trace.item('query.source'):
        field = source if xp is np else xp.asarray(source)
    ee, aa = np.meshgrid(el, az, indexing='ij')
    output = TableReplay(s, hs, ee, aa)
    seconds = []
    for part in batches:
        t = time.monotonic()
        with stage('table_capture'):
            captured = [_capture(s, hs[j], ee, aa, output.dummy) for j in part]
        flat = [g for raws in captured for g in raws]
        bundle = _bundle(s, flat, group)
        values = transport_batch(s, field, group, flat, bundle)
        del bundle
        output.add(part, captured, values)
        del values
        seconds.append(time.monotonic() - t)
        log(
            f'TABLE_FAST sun={hs[part[0]]:+g}..{hs[part[-1]]:+g} rays={sum(len(g["d"]) for g in flat)} seconds={seconds[-1]:.2f}'
        )
    return output.table, seconds


def first_order_buffer(s, shape):
    """Allocate only host storage for the optional observed term, including direct-ground reflection."""
    if not getattr(s, 'export_first_order', False):
        return None
    s.first_order_table = np.empty(shape, 'f4')
    return s.first_order_table


def save_first_order(out, parts, wl, hs, el, az, *, filename='first_order.npz'):
    """Save the observed first-order term, including direct-ground reflection, with the table axes."""
    if not parts:
        raise RuntimeError('E_FIRST_ORDER_MISSING: no first-order arrays collected')
    table = np.concatenate(parts, axis=-1)
    if (
        table.shape != (len(hs), len(el), len(az), len(wl))
        or table.dtype != np.dtype('f4')
        or not np.isfinite(table).all()
    ):
        raise RuntimeError('E_FIRST_ORDER_ARRAY: invalid shape, dtype or values')
    save_table(Path(out) / filename, table, wl, hs, el, az)
    return dict(
        first_order=dict(file=filename, shape=list(table.shape), dtype='float32', includes_ground_reflection=True)
    )


def exports_first_order(meta):
    settings = meta.get('settings')
    if settings is None:
        return False
    if not isinstance(settings, dict):
        raise ValueError('E_FIRST_ORDER_SETTINGS: expected a settings object or null')
    return bool(settings.get('export_first_order'))


def first_order_complete(out, meta=None, *, first_path=None):
    """Check the stored first-order array, axes and units before reusing an export.

    Without readable metadata the export setting is unknown and the table/pack rule of the caller decides.
    """
    if meta is None:
        try:
            meta = json.loads((Path(out) / 'meta.json').read_text())
        except (OSError, ValueError):
            return True
    if not isinstance(meta, dict) or meta.get('complete') is False:
        return False
    try:
        exported = exports_first_order(meta)
    except ValueError:
        return False
    if not exported:
        return True
    first = meta.get('first_order')
    if not isinstance(first, dict) or first.get('file') != 'first_order.npz':
        return False
    try:
        with (
            np.load(first_path or Path(out) / first['file'], allow_pickle=False) as saved,
            np.load(Path(out) / 'table.npz', allow_pickle=False) as total,
        ):
            radiance = saved['radiance']
            shape = []
            for key in ('solar_elevation_deg', 'view_elevation_deg', 'relative_azimuth_deg', 'wavelength_nm'):
                axis = saved[key]
                if axis.ndim != 1 or not np.isfinite(axis).all() or not np.array_equal(axis, total[key]):
                    return False
                shape.append(len(axis))
            return (
                radiance.shape == tuple(shape)
                and list(radiance.shape) == first.get('shape')
                and radiance.dtype == np.dtype('f4')
                and np.isfinite(radiance).all()
                and saved['units'].item() == UNITS
            )
    except (OSError, ValueError, TypeError, RuntimeError, EOFError, KeyError, zipfile.BadZipFile, zlib.error):
        return False


TABLE_AXES = ('solar_elevation_deg', 'view_elevation_deg', 'relative_azimuth_deg', 'wavelength_nm')


def read_table(path):
    with np.load(path, allow_pickle=False) as archive:
        axes = tuple(archive[k] for k in TABLE_AXES)
        radiance = archive['radiance']
        if (
            any(
                axis.ndim != 1 or not axis.size or axis.dtype.kind not in 'fiu' or not np.isfinite(axis).all()
                for axis in axes
            )
            or radiance.shape != tuple(len(axis) for axis in axes)
            or radiance.dtype != np.dtype('f4')
            or not np.isfinite(radiance).all()
            or archive['units'].item() != UNITS
        ):
            raise ValueError('E_TABLE_ARRAY: invalid axes, radiance or units')
        return axes, radiance


def table_meta_path(path):
    path = Path(path)
    return path.with_name('meta.json' if path.name == 'table.npz' else path.name + '.meta.json')


def _same_file(a, b):
    a, b = Path(a), Path(b)
    return a.resolve() == b.resolve() or (a.exists() and b.exists() and os.path.samefile(a, b))


def mark_incomplete(table):
    meta_path = table_meta_path(table)
    if not (meta_path.exists() or table.exists()):
        return
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    meta['complete'] = False
    write_json(meta_path, meta)


def table_arrays(table, wl, hs, el, az):
    """The five numeric arrays shared by saved tables and the offline walkthrough."""
    return dict(
        radiance=table,
        wavelength_nm=wl.astype('f4'),
        solar_elevation_deg=hs.astype('f4'),
        view_elevation_deg=el.astype('f4'),
        relative_azimuth_deg=az.astype('f4'),
    )


def save_table(path, table, wl, hs, el, az, *, compressed=True):
    """Store one radiance table. Run archives defer compression to the packer."""
    from sosfuse2.foundation.timers import stage

    save = np.savez_compressed if compressed else np.savez
    with stage('table_save'), atomic_output(path) as stream:
        save(stream, **table_arrays(table, wl, hs, el, az), units=np.array(UNITS))


def query_signature(state, backend, reduced, wl, hs, nr, nc, settings, hashes):
    """Identity of a re-queried table, including its selected observer path."""
    import hashlib
    from ..atmosphere.components import canonical_state, optics_state, physics
    from ..solve.configuration import effective_tol

    record = dict(
        physics=physics(),
        optics_state=optics_state(state),
        state=canonical_state(state),
        backend=backend,
        reduced=reduced,
        wavelengths_nm=wl.tolist(),
        solar_elevation_deg=hs.tolist(),
        view_shape=[nr, nc],
        tolerance=effective_tol(settings or {}),
        code_hashes=hashes,
    )
    if settings is not None:
        record['settings'] = settings
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def restored_axes(cfg):
    wl = np.asarray(cfg['wavelengths_nm'])
    hs = np.asarray(cfg['solar_elevation_deg'])
    return wl, hs, *view_axes(cfg['view_shape'])


def source_field(full, start, count, width):
    """Select physical source lanes and repeat the last one in the padded tail."""
    field = full[..., start : start + count]
    if count < width:
        padding = np.repeat(field[..., -1:], width - count, axis=-1)
        field = np.concatenate([field, padding], axis=-1)
    return field


def interleaved_source(field):
    """Observer queries use the value slot in each value/correction pair."""
    data = np.zeros((*field.shape[:2], 2 * field.shape[-1]), 'f4')
    data[..., ::2] = field
    return data


def source_chunks(path, state, cfg, prepare, source_backend, query_backend, create):
    """Restore and check a configured source once, yielding padded fields and their unpadded wavelength axes.

    The last item of each tuple is the external optics table hashes of the first chunk: every later chunk is checked
    against that same dictionary, and callers record it rather than looking the tables up again."""
    from ..solve.configuration import kernel_wavelengths, wavelength_chunks

    wl = np.asarray(cfg['wavelengths_nm'])
    block_size = (cfg.get('kernel') or {}).get('block_size', 128)
    chunks = wavelength_chunks(wl)
    start = 0
    for index, chunk in enumerate(chunks):
        waves = kernel_wavelengths(chunk, single_chunk=len(chunks) == 1)
        t = time.monotonic()
        s, _ = create(prepare / f'prepare_{index}', cfg, waves, query_backend, state, block_size)
        seconds = time.monotonic() - t
        loaded_optics = optics_table_hashes(state, external_only=True, solver=s)
        if start == 0:
            full = load_source(path, s, wl, settings=cfg, backend=source_backend, full_settings=True)
            first_optics = loaded_optics
            if full.shape != source_shape(s, len(wl)):
                raise ValueError(f'E_SOURCE_SHAPE: {full.shape}')
        else:
            check_external_optics(
                first_optics, loaded_optics
            )  # each chunk must load the tables the source was solved with
        field = source_field(full, start, len(chunk), s.W)
        yield s, field, chunk, seconds, first_optics
        start += len(chunk)
        if len(chunks) > 1:
            s.kernel.constants.clear()
            s.kernel.device_constants.clear()


def restored_table(
    path,
    state,
    cfg,
    prepare,
    backend,
    group,
    batch,
    log,
    *,
    first_order_out=None,
    first_order_name='first_order.npz',
    table_path=None,
):
    """Replay the production source in the same FW=15 chunks as run_extra()."""
    from ..solve.build import create_configured

    if cfg.get('export_first_order') and first_order_out is None:
        raise ValueError('E_FIRST_ORDER_MISSING: restored output requires first_order_out')
    wl, hs, el, az = restored_axes(cfg)
    tables = []
    first_tables = []
    seconds = []
    create_seconds = 0.0
    table_seconds = 0.0
    from ..atmosphere.density import chunk_metadata

    table_density = None
    external_optics = None
    for s, field, chunk, elapsed, external_optics in source_chunks(
        path, state, cfg, prepare, backend, backend, create_configured
    ):
        count = len(chunk)
        create_seconds += elapsed
        table_density = chunk_metadata(s, chunk, table_density)
        s.ms = interleaved_source(field)
        t = time.monotonic()
        part, times = make_table(s, field, hs, el, az, group, batch, log)
        table_seconds += time.monotonic() - t
        tables.append(part[..., :count])
        if cfg.get('export_first_order'):
            first_tables.append(s.first_order_table[..., :count])
        seconds.extend(times)
    from ..atmosphere.stratosphere import computed_metadata
    from ..solve.configuration import refraction_metadata

    if table_path is not None and cfg.get('export_first_order'):
        mark_incomplete(table_path)
    first_meta = (
        save_first_order(first_order_out, first_tables, wl, hs, el, az, filename=first_order_name)
        if cfg.get('export_first_order')
        else {}
    )

    return (
        np.concatenate(tables, -1),
        seconds,
        create_seconds,
        table_seconds,
        dict(
            computed_metadata(state, getattr(s, 'strato', None)),
            density=table_density,
            external_optics_sha256=external_optics,
            **refraction_metadata(cfg),
            **first_meta,
        ),
    )


def build_solver(state, prepare, reduced, backend):
    """Same constructor call as run_state (optics, ground pool, sun columns)."""
    from sosfuse2.solve import ray_geometry as geometry_module

    wl, _, _, _ = axes(reduced)
    return geometry_module.create(prepare, 'selftest' if reduced else 'full', wl, backend, 128, state)


@dataclass(frozen=True)
class SourceTable:
    """One replay and the inputs and timings needed by either table command."""

    table: np.ndarray
    query_seconds: list[float]
    create_seconds: float
    table_seconds: float
    optical_meta: dict
    settings: dict
    coordinates: tuple

    def save(self, path):
        # For two-table exports restored_table invalidated the record before
        # writing first_order.npz. Otherwise this is the first product to change.
        if not self.settings.get('export_first_order'):
            mark_incomplete(path)
        save_table(path, self.table, *self.coordinates)

    def metadata(self, state, backend, environment, *, recorded_settings=None):
        from ..atmosphere.components import physics, optics_state
        from ..solve.configuration import RECORD_FORMAT, effective_tol

        settings = self.settings if recorded_settings is None else recorded_settings
        meta = dict(
            complete=True,
            record_format=RECORD_FORMAT,
            physics=physics(),
            optics_state=optics_state(state),
            id=state['id'],
            numerical_environment=environment,
            settings=settings,
            anderson_tol=effective_tol(settings),
            backend=backend,
            shape=list(self.table.shape),
            dtype=str(self.table.dtype),
        )
        if self.optical_meta is not None:
            meta.update(self.optical_meta, unsupported_parameters=[])
        return meta


def evaluate_source(
    path, state, settings, prepare, *, output, backend, reduced, group, batch, log, first_order_name='first_order.npz'
):
    """Query a stored source after restored_settings selected its grid."""
    if settings is not None:
        result = restored_table(
            path,
            state,
            settings,
            prepare,
            backend,
            group,
            batch,
            log,
            first_order_out=output.parent,
            first_order_name=first_order_name,
            table_path=output,
        )
        return SourceTable(*result, settings, restored_axes(settings))

    from ..atmosphere.stratosphere import computed_metadata
    from ..atmosphere.density import metadata as density_metadata

    start = time.monotonic()
    solver, _, legacy = build_solver(state, prepare, reduced, backend)
    create_seconds = time.monotonic() - start
    coordinates = axes(reduced)
    wl, hs, el, az = coordinates
    field = load_source(path, solver, wl, settings=legacy, backend=backend)
    start = time.monotonic()
    table, seconds = make_table(solver, field, hs, el, az, group, batch, log)
    elapsed = time.monotonic() - start
    optics = computed_metadata(state, getattr(solver, 'strato', None))
    return SourceTable(
        table, seconds, create_seconds, elapsed, dict(optics, density=density_metadata(solver)), legacy, coordinates
    )


def parser():
    p = argparse.ArgumentParser(prog='python -m sosfuse2 radiance_table', description=__doc__.splitlines()[0])
    p.add_argument('--id', required=True, help='state id in --states')
    p.add_argument(
        '--states', type=Path, default=paths.ASSETS / 'states_v2.json', help='default: the packaged states_v2.json'
    )
    p.add_argument('--source', type=Path, required=True, help='stored source field of the state (source.npz)')
    p.add_argument('--prepare', type=Path, required=True, help='solver scratch folder (sun columns cache)')
    p.add_argument('--out', type=Path, required=True, help='table.npz path')
    p.add_argument(
        '--backend', choices=['cupy', 'numpy'], default='cupy', help='backend that solved the source (default cupy)'
    )
    p.add_argument(
        '--reduced', action='store_true', help='the source was solved on the reduced grid (run_state --reduced)'
    )
    p.add_argument(
        '--observer-refraction',
        action=argparse.BooleanOptionalAction,
        default=None,
        help='override the stored view path when querying a refracted source',
    )
    p.add_argument(
        '--group',
        type=int,
        default=32,
        help='rays per CUDA block',
    )
    p.add_argument('--batch', type=int, default=25, help='solar elevations per launch (default 25)')
    return p


def _observer_settings(settings, observer_refraction):
    """Override only the observer path. The source fixes the solar path."""
    if observer_refraction is None:
        return settings
    if observer_refraction and not (settings or {}).get('solar_refraction'):
        raise ValueError('E_REFRACTION_VIEW: observer_refraction requires solar_refraction')
    if settings is None:
        return None
    settings = dict(settings)
    if observer_refraction:
        settings['observer_refraction'] = True
    else:
        settings.pop('observer_refraction', None)
    return settings


def _first_order_target(a, settings, meta_path, parser):
    """Keep the first-order table and metadata distinct from the input and total table."""
    first_order_name = 'first_order.npz'
    if a.out.name != 'table.npz':
        first_order_name = a.out.name + '.first_order.npz'
    if settings and settings.get('export_first_order') and _same_file(a.out.with_name(first_order_name), a.source):
        parser.error('E_TABLE_OUTPUT_IS_SOURCE: first-order output is the --source file; choose a different --out')
    names = (a.out.name.casefold(), a.out.resolve().name.casefold())
    if any(
        n in ('first_order.npz', 'meta.json') or n.endswith(('.first_order.npz', '.meta.json')) for n in names
    ) or a.out.resolve() in (a.out.with_name(first_order_name).resolve(), meta_path.resolve()):
        parser.error('E_FIRST_ORDER_OUTPUT_CONFLICT: choose a different --out')
    return first_order_name


def main():
    p = parser()
    a = p.parse_args()
    if a.group < 1:
        p.error('E_TABLE_GROUP: group must be positive')
    if a.batch < 1:
        p.error('E_TABLE_BATCH: batch must be positive')
    # The table and metadata replace these paths, so a source named there would be lost; stop before anything is read.
    meta_path = table_meta_path(a.out)
    if _same_file(a.out, a.source) or _same_file(meta_path, a.source):
        p.error('E_TABLE_OUTPUT_IS_SOURCE: output path is the --source file; choose a different --out')
    from ..solve.configuration import numerical_environment, read_states

    # This command can replay an archived state even if it is no longer runnable.
    matches = [s for s in read_states(a.states, True) if s['id'] == a.id]
    if not matches:
        p.error(f'E_STATE_ID: no state {a.id!r} in {a.states}')
    if len(matches) > 1:
        p.error(f'E_STATE_ID: multiple states {a.id!r} in {a.states}')
    # Keep the same open file across the metadata checks and the solver build.
    # A concurrent rename can replace the path while the old file is in use.
    with a.source.open('rb') as snapshot:
        header = read_source_header(snapshot)
        state = with_source_density(header, matches[0])
        settings = restored_settings(header, state, a.reduced, a.backend)
        settings = _observer_settings(settings, a.observer_refraction)
        query_environment = numerical_environment('query')
        first_order_name = _first_order_target(a, settings, meta_path, p)
        snapshot.seek(0)
        result = evaluate_source(
            snapshot,
            state,
            settings,
            a.prepare,
            output=a.out,
            backend=a.backend,
            reduced=a.reduced,
            group=a.group,
            batch=a.batch,
            log=lambda m: print(m, flush=True),
            first_order_name=first_order_name,
        )
    result.save(a.out)
    meta = result.metadata(state, a.backend, query_environment)
    if result.settings.get('solar_refraction'):
        wl, hs, el, az = result.coordinates
        hashes = content_identity.package_hashes()
        hashes.update(result.optical_meta['external_optics_sha256'])
        meta['signature'] = query_signature(
            state, a.backend, a.reduced, wl, hs, len(el), len(az), result.settings, hashes
        )
    write_json(meta_path, meta)
    print(
        f'TABLE_FAST_DONE id={a.id} create_seconds={result.create_seconds:.2f} '
        f'table_seconds={result.table_seconds:.2f} shape={list(result.table.shape)}',
        flush=True,
    )


if __name__ == '__main__':
    main()
