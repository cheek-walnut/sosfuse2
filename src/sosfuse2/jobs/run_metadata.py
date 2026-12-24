"""Build the records written alongside solved and derived radiance tables.

Both paths report what was requested and what the solver actually used. Only a
fresh solve owns convergence statistics, a geometry lease and device uploads.
A derived table identifies the exact source snapshot and its anchor checks.
"""

import hashlib
import json
import time

from ..atmosphere import aerosol_polarization
from ..atmosphere.components import canonical_state, optics_state, optics_table_hashes, physics
from ..atmosphere.density import evidence as profile_evidence
from ..atmosphere.stratosphere import computed_metadata
from ..backends import vram_trace
from ..foundation.content_identity import package_hashes, package_info
from ..foundation.host_limits import peak_rss_bytes
from ..outputs.radiance_table import UNITS
from ..solve.configuration import RECORD_FORMAT, effective_tol, grid_metadata, refraction_metadata


def _input_hashes(state, cfg, amounts):
    """Include physical assets actually used by this state and spectral grid."""
    from ..atmosphere import density
    from ..atmosphere.components import reference_active

    if amounts['o4'] and not reference_active():
        from ..atmosphere.minor_absorbers import load

        load('o4')
    hashes = package_hashes()
    hashes.update(optics_table_hashes(state))
    if aerosol_polarization.enabled(cfg):
        hashes.update(aerosol_polarization.asset_hashes(state))
    if density.build(state)['meta'].get('asset_sha256') is not None:
        hashes[density.ASSET_KEY] = hashlib.sha256(density.asset_path().read_bytes()).hexdigest()
    block = cfg.get('spectral')
    if block is not None:
        from ..atmosphere import spectral
        from ..atmosphere.components import check_current

        check_current(block.get('physics'), what='spectral settings block')
        spectral.check_asset(block)
        hashes[block['asset']] = spectral.asset()['sha']
        spectral.check_state(block, state)
        hashes.update(spectral.asset_hashes(block))
    return hashes


def signed_record(state, cfg, backend, reduced, polarization_model, derived=None):
    """Hash the resolved inputs. Execution details and package version go in the output record."""
    state = canonical_state(state)
    amounts = optics_state(state)
    hashes = _input_hashes(state, cfg, amounts)
    record = dict(
        record_format=RECORD_FORMAT,
        physics=physics(),
        optics_state=amounts,
        state=state,
        backend=backend,
        reduced=reduced,
        settings=cfg,
        polarization_model=polarization_model,
        tolerance=effective_tol(cfg),
        code_hashes=hashes,
        grid=grid_metadata(cfg, state=state),
    )
    # Only a derived table signs the extra mode, elevations and source name.
    if derived is not None:
        record['derived'] = derived
    signature = hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return signature, hashes


def table_mode(a):
    """Fields shared by the final pack event and the table record."""
    if not a.reduced:
        return dict(mode='full')
    return dict(
        mode='reduced-validation',
        grid_purpose='software validation only',
        reduced_by_backend=getattr(a, 'reduced_by_backend', False),
    )


def _kernel(s, cfg):
    return dict(
        deterministic=s.kernel.deterministic,
        requested=cfg.get('kernel'),
        effective_flags=list(s.kernel.flags),
        block_size=s.kernel.block_size,
        launch=getattr(vars(s.kernel).get('budget'), 'launch_log', None),
        profile_n=s.kernel.profile_n,
    )


def _record_troposphere(meta, s):
    if getattr(s, 'tropo', None) is not None:
        meta['troposphere_phase_computed'] = s.tropo['meta']
    if getattr(s, 'aerosol_profile', None) is not None:
        meta['troposphere_profile_computed'] = s.aerosol_profile['meta']
    if getattr(s, 'aerosol_polarization', None) is not None:
        meta['aerosol_polarization_computed'] = s.aerosol_polarization['meta']


def _provenance(inputs, a):
    return dict(
        numerical_environment=inputs.numerical_environment,
        run_inputs=inputs.run_inputs,
        complete=True,
        record_format=RECORD_FORMAT,
        physics=physics(),
        optics_state=inputs.optics,
        **package_info(),
        signature=inputs.signature,
        id=a.id,
        out_name=inputs.name,
    )


def _state(inputs, a, optical_meta, s, table):
    return dict(
        parameters=inputs.state['parameters'],
        **optical_meta,
        settings=inputs.cfg,
        grid=grid_metadata(inputs.cfg, s.geo.h),
        shape=list(table.shape),
        dtype='float32',
        code_hashes=inputs.hashes,
        backend=a.backend,
        polarization_model=a.polarization_model,
    )


def table_method(runner, a):
    return dict(runner=runner, table='table_fast.make_table', group=a.group, batch=a.batch)


def _execution(a, runner, gpu):
    return dict(
        threads=a.threads,
        peak_rss_bytes=peak_rss_bytes(),
        attempt=a.attempt,
        gpu=gpu,
        unsupported_parameters=[],
        units=UNITS,
        folding='mirror azimuth around solar plane',
        table_method=table_method(runner, a),
    )


def _profile(job):
    # A resident service records its own device uploads. The parent can always
    # report the host profile and the method used to build its column tables.
    return dict(
        host=profile_evidence(getattr(job.s, 'density_optics', None), job.s.kernel.profile_n),
        consumed=getattr(job.s.kernel, 'profile_consumed', None),
        persistent_service=job.persistent,
        sun_method=getattr(job.s, 'density_sun_method', None),
    )


def solved(inputs, a, job, tables, first_meta, started):
    """Snapshot the live solver and geometry (`job`, a run_chunks.SolvedRun) before releasing their leases."""
    optical_meta = computed_metadata(inputs.state, getattr(job.s, 'strato', None))
    stats = [source.stats for source in job.sources]
    meta = dict(
        **table_mode(a),
        **refraction_metadata(inputs.cfg),
        **first_meta,
        **vram_trace.metadata([source.trace for source in job.sources if source.trace is not None]),
        density=job.table_density,
        profile=_profile(job),
        **_provenance(inputs, a),
        **_state(inputs, a, optical_meta, job.s, tables.table),
        anderson_tol=stats[0]['tolerance'],
        solve_grid=dict(h_km=job.s.geo.h.tolist(), chi_rad=job.s.geo.chi.tolist(), L=job.s.kernel.L),
        source_solve=stats[0] if len(stats) == 1 else stats,
        source_seconds=sum(source.seconds for source in job.sources),
        query_seconds=tables.query_seconds,
        elapsed_seconds=time.monotonic() - started,
        geometry=job.geometry.stats,
        timings=[source.timings for source in job.sources],
        **_execution(a, 'run_gpu_state_v3', inputs.gpu),
        spectral_chunks=[source.count for source in job.sources],
        ksplit_effective=(job.ksplit_decision or {}).get('effective', 0),
        ksplit=job.ksplit_decision,
        geometry_cache_removed=False,
        reason='pack_not_verified',
        kernel=dict(_kernel(job.s, inputs.cfg), domain=job.s.kernel.domain.identity()),
    )
    monitors = job.s.kernel.domain.monitors()
    if monitors['record']:
        meta.update(monitor_sets=monitors, convergence_path='extended-top-observer')
    _record_troposphere(meta, job.s)
    return meta


def derived(inputs, a, rows, first_meta, anchors, started):
    """Record the optical state already checked against the source at load time (`rows`, an
    extra_elevations.DerivedTable)."""
    source = rows.source
    meta = dict(
        **table_mode(a),
        **first_meta,
        **refraction_metadata(inputs.cfg),
        **vram_trace.metadata(),
        density=rows.table_density,
        **_provenance(inputs, a),
        derived=inputs.derived,
        **_state(inputs, a, source.optical_meta, rows.s, rows.table),
        source_file=str(source.path.relative_to(a.work_root)),
        source_sha256=source.sha256,
        anderson_tol=inputs.cfg['anderson_tol'],
        source_signature=source.meta.get('signature'),
        anchor_check=anchors,
        solver_create_seconds=rows.create_seconds,
        query_seconds=rows.query_seconds,
        elapsed_seconds=time.monotonic() - started,
        **_execution(a, 'run_gpu_state_v3 --extra-elevations', inputs.gpu),
        geometry_cache_removed=False,
        reason='no_geometry',
        kernel=_kernel(rows.s, inputs.cfg),
    )
    _record_troposphere(meta, rows.s)
    return meta
