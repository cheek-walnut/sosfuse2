#!/usr/bin/env python3
"""Solve one atmospheric state and write its radiance table.

The state named by --id (default clear_34) is read from --states and solved under the work root (default ./work).
There the table and its record are out/<name>/table.npz and out/<name>/meta.json, and the source field is
tmp/<name>/source.npz; <name> is the state id unless --out-name gives another. The default backend, auto, is CuPy
on a machine with a visible CUDA device and NumPy elsewhere; the NumPy backend always solves the reduced grid. Every
argument is optional. docs/ENVIRONMENT.md describes the options shared with the queue and the environment variables.
"""

import contextlib
import os
import shutil
import sys

from . import run_options


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    run_options.thread_env_before_numpy(sys.argv[1:], os.environ)


# Keep imports that can load NumPy below the BLAS preflight.
from ..atmosphere.components import canonical_state, physics
from . import run_metadata, run_storage as storage
from .extra_elevations import run_extra
from .geometry_prefetch import geometry_only
from .run_chunks import TableGrid, finish_tables, solve_wavelength_chunks
from .run_inputs import resolve_inputs
from .run_session import configure_compile_cache, locked_run, trace_state
from .run_storage import atomic_json, verify_pack
from .solve_worker import phase

# Names that existing callers and the documentation import from here.
from ..foundation.content_identity import (  # noqa: F401
    ACCEPTED_SOURCES,
    DATA_ASSETS,
    HOST_MODULES,
    package_hashes,
    package_info,
)
from ..solve.configuration import (  # noqa: F401
    ANDERSON_TOLERANCE,
    RECORD_FORMAT,
    effective_state,
    kernel_settings,
    read_states,
    refined_chi,
    refined_heights,
    resolve_settings,
    settings_for,
)
from .geometry_lease import register_geometry, release_geometry  # noqa: F401
from .run_inputs import create_configured  # noqa: F401
from .run_metadata import signed_record  # noqa: F401
from .solve_worker import chunk_summary  # noqa: F401


def _check_run_options(a):
    from ..atmosphere.components import production_only

    production_only()
    if a.polarization_model == 'preserving':
        raise RuntimeError(
            'E_UNSUPPORTED_POL_MODEL: fused depolarizing HG only; sosfuse2 solve/source_solver.py and backends/kernel/ need a preserving tensor transport'
        )
    if not shutil.which('zstd'):
        raise RuntimeError('E_ZSTD_MISSING: install zstd (required by pack and verify)')
    if (
        os.environ.get('SOS_PERSISTENT_ROOT')
        and getattr(a, 'gpu_lock', None)
        and os.environ.get('SOSFUSE2_EXPORT_MOMENT') == '1'
    ):
        # persistent_chunk() never reaches the moment export further down: refuse instead of silently writing no moment.npz
        raise RuntimeError(
            'E_EXPORT_MOMENT_PERSISTENT: SOSFUSE2_EXPORT_MOMENT=1 is not supported by the persistent queue; run without --persistent'
        )


def _prepare_run_grid(a, inputs):
    """Point the compile caches at this run and return the axes of its table."""
    from ..outputs.radiance_table import restored_axes

    if not getattr(a, 'gpu_lock', None):  # a queued run configures its cache once it holds the GPU
        configure_compile_cache(a)
    os.environ['CUDA_CACHE_PATH'] = str(inputs.prepare / 'cuda_driver_cache')
    return TableGrid(*restored_axes(inputs.cfg))


def _pack_verified_output(a, inputs, held, *, queued):
    pack_dir = a.work_root / 'pack'
    storage.pack_output(inputs.out, pack_dir, held.started, inputs.signature, verify=verify_pack)
    # layers=2: the common layer is shared by every state; never removed by a worker.
    result = held.end_lease(a.keep_geometry or a.geometry_layers == 2)
    storage.update_metadata(inputs.meta_path, result)
    phase(inputs.name, 'geometry_cleanup', **result)
    # Repack once so archived meta records the actual post-verification deletion result.
    # This attempt's first pack and verification completed; its previews are ready.
    pack = storage.pack_output(
        inputs.out, pack_dir, held.started, inputs.signature, verify=verify_pack, reuse_previews=True
    )
    phase(inputs.name, 'pack_done', bytes=pack.stat().st_size, **run_metadata.table_mode(a), **result)
    if queued:
        phase(inputs.name, 'cpu_finalize_done')


@trace_state
def run(a):
    """Solve all chunks and publish the source and tables under one output lock."""
    _check_run_options(a)
    run_options.set_thread_env(a.threads, os.environ)
    inputs = resolve_inputs(a, os.environ, persistent=bool(os.environ.get('SOS_PERSISTENT_ROOT')))
    with locked_run(a, inputs) as held:
        grid = _prepare_run_grid(a, inputs)
        job = solve_wavelength_chunks(a, inputs, grid, held)
        tables = finish_tables(inputs.name, job, export_first_order=bool(inputs.cfg.get('export_first_order')))
        record = dict(
            state=canonical_state(inputs.state),
            anderson_tol=job.sources[0].stats['tolerance'],
            external_optics_sha256=inputs.external_optics,
            settings=inputs.cfg,
            backend=a.backend,
            polarization_model=a.polarization_model,
        )
        first_meta = storage.write_run_arrays(
            inputs.out,
            inputs.prepare,
            tables.table,
            grid.wl,
            grid.hs,
            grid.el,
            grid.az,
            h=job.s.geo.h,
            chi=job.s.geo.chi,
            fields=job.fields,
            moments=job.moments,
            order=job.s.kernel.L,
            physical=physics(),
            optics=inputs.optics,
            record=record,
            first_tables=tables.first_order,
        )
        atomic_json(inputs.meta_path, run_metadata.solved(inputs, a, job, tables, first_meta, held.started))
        _pack_verified_output(a, inputs, held, queued=job.queued)


def build_parser():
    return run_options.build_parser(description=__doc__)


def main():
    parser = build_parser()
    a = run_options.prepare(parser.parse_args(), parser)
    a = run_options.validate(a, parser)
    # An explicit limit holds in every mode (geometry only, extra elevations, solve) for this call only; without one the
    # pool variables are left as they are.
    with run_options.pool_limit(a.threads, os.environ) if a.threads_explicit else contextlib.nullcontext():
        if a.geometry_only:
            geometry_only(a)
        elif a.extra_elevations:
            run_extra(a)
        else:
            run(a)


if __name__ == '__main__':
    main()
