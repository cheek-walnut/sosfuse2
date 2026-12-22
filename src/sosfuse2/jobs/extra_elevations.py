"""Build table rows at extra solar elevations from the stored source of a finished run, without a new solve."""

import hashlib
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..atmosphere.components import check_external_optics, optics_table_hashes, physics
from ..backends import vram_trace
from ..solve import configuration
from . import run_metadata, run_options, run_storage as storage
from .run_inputs import create_configured, resolve_inputs
from .run_session import configure_compile_cache, locked_run, trace_state
from .run_storage import atomic_json, verify_pack
from .solve_worker import phase


@dataclass(frozen=True)
class SourceJob:
    """The finished run whose source is reused: its output folder and its source.npz."""

    out: Path
    path: Path


@dataclass(frozen=True)
class CheckedSource:
    """What the check of the stored source established, for the record of the derived table."""

    path: Path
    meta: dict
    sha256: str
    optical_meta: dict


@dataclass(frozen=True)
class DerivedTable:
    """The new rows, with the last solver and the source they came from."""

    table: np.ndarray
    first_order: list[np.ndarray] | None
    s: object
    source: CheckedSource
    table_density: dict
    create_seconds: float
    query_seconds: float


def _source_job(a, inputs):
    if inputs.name == a.source_out_name:
        raise ValueError('E_EXTRA_SOURCE: output must differ from source')
    return SourceJob(a.work_root / 'out' / a.source_out_name, a.work_root / 'tmp' / a.source_out_name / 'source.npz')


def _create_solver(a, inputs, chunks, index):
    """The solver of one chunk and the seconds its construction took."""
    waves = configuration.kernel_wavelengths(chunks[index], single_chunk=len(chunks) == 1)
    start = time.monotonic()
    s, _ = create_configured(
        inputs.prepare / f'prepare_{index}',
        inputs.cfg,
        waves,
        a.backend,
        inputs.state,
        a.block_size,
        geometry_cache=a.geometry_cache,
        settings=inputs.settings,
    )
    return s, time.monotonic() - start


def _read_source_record(a, inputs, source):
    phase(inputs.name, 'source_reuse_start', source_out_name=a.source_out_name)
    expected = dict(
        complete=True,
        record_format=configuration.RECORD_FORMAT,
        physics=physics(),
        id=a.id,
        settings=inputs.cfg,
        backend=a.backend,
        polarization_model=a.polarization_model,
        mode='reduced-validation' if a.reduced else 'full',
        code_hashes=inputs.hashes,
    )
    return storage.read_source_metadata(source.out, source.path, inputs.optics, expected)


def _load_source(a, inputs, source, meta, s, wl, started):
    """Check the original run under its shared lock before querying any new rows."""
    from ..atmosphere.stratosphere import computed_metadata
    from ..outputs import radiance_table

    optical_meta = computed_metadata(inputs.state, getattr(s, 'strato', None))
    keys = ('parameters_requested', 'parameters_computed', 'stratosphere')
    if any(meta.get(k) != optical_meta[k] for k in keys):
        raise RuntimeError('E_EXTRA_SOURCE: requested/computed optical state differs')

    # Read and fingerprint the same snapshot without a second archive-sized allocation.
    with source.path.open('rb') as snapshot:
        full = radiance_table.load_source(
            snapshot, s, wl, cfg=inputs.cfg, backend=a.backend, full_settings=True, solver_settings=inputs.settings
        )
        snapshot.seek(0)
        sha = hashlib.file_digest(snapshot, 'sha256').hexdigest()
    phase(inputs.name, 'source_reuse_done', seconds=time.monotonic() - started, source_sha256=sha)
    return full, CheckedSource(source.path, meta, sha, optical_meta)


def _query_rows(a, inputs, source, started):
    """Reuse the first solver from the source check and validate each remaining chunk."""
    from ..atmosphere.density import chunk_metadata
    from ..outputs import radiance_table

    meta = _read_source_record(a, inputs, source)
    wl = np.asarray(inputs.cfg['wavelengths_nm'])
    hs = np.asarray(inputs.derived['table_elevations'])
    el, az = radiance_table.view_axes(inputs.cfg['view_shape'])
    chunks = configuration.wavelength_chunks(wl)
    s, create_seconds = _create_solver(a, inputs, chunks, 0)
    full, checked = _load_source(a, inputs, source, meta, s, wl, started)

    tables, first_order = [], []
    query_seconds = 0.0
    density = None
    start = 0
    for index, chunk in enumerate(chunks):
        trace = vram_trace.current.get()
        if trace is not None:
            trace.chunk, trace.stage = index, 'table_transport'
        if index:
            s, seconds = _create_solver(a, inputs, chunks, index)
            create_seconds += seconds
        check_external_optics(inputs.external_optics, optics_table_hashes(inputs.state, external_only=True, solver=s))
        density = chunk_metadata(s, chunk, density)
        if index == len(chunks) - 1 and meta.get('density') != density:
            raise RuntimeError('E_EXTRA_SOURCE: density profile differs')

        count = len(chunk)
        field = radiance_table.source_field(full, start, count, s.W)
        start += count
        s.ms = radiance_table.interleaved_source(field)
        t = time.monotonic()
        part, _ = radiance_table.make_table(s, field, hs, el, az, a.group, a.batch)
        seconds = time.monotonic() - t
        query_seconds += seconds
        tables.append(part[..., :count])
        if inputs.cfg.get('export_first_order'):
            first_order.append(s.first_order_table[..., :count])
        phase(inputs.name, 'table_done', chunk=index, seconds=seconds, rows=len(hs))
        if len(chunks) > 1:
            s.kernel.constants.clear()
            s.kernel.device_constants.clear()

    table = np.concatenate(tables, axis=-1)
    if not np.isfinite(table).all():
        raise RuntimeError('E_TABLE_FINITE')
    first = first_order if inputs.cfg.get('export_first_order') else None
    return DerivedTable(table, first, s, checked, density, create_seconds, query_seconds), (wl, hs, el, az)


def _write_rows(a, inputs, source, started):
    rows, (wl, hs, el, az) = _query_rows(a, inputs, source, started)
    anchors = storage.check_anchor_rows(source.out, rows.table, hs)
    # Keep an earlier completion until write_table replaces the previous table.
    first_meta = storage.write_table(inputs.out, rows.table, wl, hs, el, az, first_tables=rows.first_order)
    atomic_json(inputs.meta_path, run_metadata.derived(inputs, a, rows, first_meta, anchors, started))
    pack = storage.pack_output(inputs.out, a.work_root / 'pack', started, inputs.signature, verify=verify_pack)
    phase(
        inputs.name,
        'pack_done',
        bytes=pack.stat().st_size,
        **run_metadata.table_mode(a),
        geometry_cache_removed=False,
        reason='no_geometry',
    )


def run_extra(a, environ):
    """Build rows at extra solar elevations from a stored source, without a new solve."""
    from ..atmosphere.components import production_only

    production_only()
    if not shutil.which('zstd'):
        raise RuntimeError('E_ZSTD_MISSING: install zstd (required by pack and verify)')
    run_options.set_thread_env(a.threads, os.environ)
    if a.polarization_model != 'depolarizing':
        raise RuntimeError('E_POL_SOURCE_REUSE: tables of polarized aerosols come from a solve, not from a stored source')
    inputs = resolve_inputs(a, environ, reuse_source=True)
    source = _source_job(a, inputs)
    with trace_state(a, inputs), locked_run(a, inputs) as held:
        configure_compile_cache(a, inputs.settings)
        os.environ['CUDA_CACHE_PATH'] = str(inputs.prepare / 'cuda_driver_cache')
        with storage.source_lock(source.out):
            _write_rows(a, inputs, source, held.started)
