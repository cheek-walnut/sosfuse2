"""Ordered package inputs to source identities and cache keys.

Register each package-relative path once in FILES. Every Python row contributes to package
provenance and (unless check_exclude is set) the reference code identity. An empty row is sufficient
for a module used only by those two consumers. Other fields give a zero-based position in a
consumer's input list. A tuple of positions hashes the file once per slot. shared_sun=True
selects a path for the lexically ordered shared table. column_name overrides a numeric
slot label in the column-cache source dictionary.

An engine cell includes engine_source, engine_extra and cell_extra. Both preview_functions
and pack_state therefore affect the cell key. The common endpoint includes endpoint_upstream,
the endpoint identity module itself, and the column method identity. Consumers retain their own hash
encoding and add their runtime inputs, such as grids, profiles and arrays.
"""

from functools import cache

CUDA_PARTS = (
    'backends/kernel/configuration.cu',
    'backends/kernel/profiles.cu',
    'backends/kernel/samples.cu',
    'backends/kernel/optical_depth.cu',
    'backends/kernel/ray_paths.cu',
    'backends/kernel/geometry.cu',
    'backends/kernel/direction_tables.cu',
    'backends/kernel/policy.cu',
    'backends/kernel/quadrature.cu',
    'backends/kernel/ground.cu',
    'backends/kernel/sample_views.cu',
    'backends/kernel/batched_panels.cu',
    'backends/kernel/transport.cu',
    'backends/kernel/transport_ray.cu',
    'backends/kernel/transport_ground.cu',
    'backends/kernel/transport_corners.cu',
    'backends/kernel/transport_segments.cu',
    'backends/kernel/transport_cells.cu',
    'backends/kernel/transport_first.cu',
    'backends/kernel/transport_run.cu',
    'backends/kernel/projection.cu',
    'backends/kernel/aerosol.cu',
    'backends/kernel/fast_transport.cu',
    'backends/kernel/fast_math.cu',
    'backends/kernel/fast_interpolation.cu',
    'backends/kernel/fast_shading.cu',
    'backends/kernel/fast_consumer.cu',
    'backends/kernel/chunk_projection.cu',
)
REFRACTED_CUDA_SOURCE = 'backends/refracted.cu'
LAYERED_CUDA_SOURCE = 'solve/layered_rayleigh.cu'
VISITOR_CUDA_SOURCE = 'backends/visitor_plan.cu'
METRICS_CUDA_SOURCE = 'backends/source_metrics.cu'
AUXILIARY_CUDA_SOURCES = (LAYERED_CUDA_SOURCE, REFRACTED_CUDA_SOURCE, VISITOR_CUDA_SOURCE, METRICS_CUDA_SOURCE)
NATIVE_SOURCE = 'backends/native/sh_cpu.cpp'
COLUMN_SOURCE = 'atmosphere/native_columns.c'

# MLX supplies the Metal function signature around each body. Include the
# shared headers in the same fixed inventory as the individual kernels.
METAL_SOURCES = (
    'backends/metal/header.metal',
    'backends/metal/panels.metal',
    'backends/metal/basis.metal',
    'backends/metal/seg_prefix.metal',
    'backends/metal/vp_count.metal',
    'backends/metal/vp_scatter.metal',
    'backends/metal/vp_blocks.metal',
    'backends/metal/vp_vprod.metal',
    'backends/metal/vp_vprod_f4_w64.metal',
    'backends/metal/integrate.metal',
    'backends/metal/project.metal',
    'backends/metal/hg_table.metal',
    'backends/metal/strato_lut.metal',
    'backends/metal/mie_table.metal',
    'backends/metal/first.metal',
    'backends/metal/query_helpers.metal',
    'backends/metal/query_prepare.metal',
    'backends/metal/query_modes.metal',
    'backends/metal/query_multiple.metal',
)

# Kernels and headers needed in an installed distribution, in provenance order.
DEVICE_SOURCES = (*CUDA_PARTS, *METAL_SOURCES, *AUXILIARY_CUDA_SOURCES)
COMPILED_SOURCES = (*DEVICE_SOURCES, NATIVE_SOURCE, COLUMN_SOURCE)

FILES = {
    '__init__.py': {},
    '__main__.py': {},
    'foundation/__init__.py': dict(host_module=0),
    'atmosphere/__init__.py': {},
    'rays/__init__.py': {},
    'precompute/__init__.py': {},
    'backends/__init__.py': {},
    'solve/__init__.py': dict(accepted=0),
    'outputs/__init__.py': {},
    'nightsky/__init__.py': {},
    'jobs/__init__.py': {},
    'checks/__init__.py': {},
    'asset_tools/__init__.py': {},
    'foundation/available_cpus.py': dict(host_module=1),
    'foundation/top.py': dict(
        engine_source=0,
        endpoint_upstream=0,
        column_integral=2,
        shared_sun=True,
        sun_table=1,
        worker=0,
        strato_geometry=0,
    ),
    'atmosphere/upper_air.py': {},
    'asset_tools/generate_upper_air.py': {},
    'backends/flags_env.py': {},
    'solve/engine.py': dict(
        accepted=1,
        engine_extra=0,
        endpoint_upstream=1,
        shared_sun=True,
        column_name='engine',
        density_columns=5,
        strato_columns=5,
    ),
    'outputs/pack_state.py': dict(host_module=2, engine_extra=1),
    'atmosphere/air_wavelength.py': {},
    'rays/solar_refraction.py': {},
    'rays/observer_refraction.py': {},
    'backends/arithmetic.py': {},
    'jobs/cache_store.py': {},
    'jobs/cache_units.py': {},
    'jobs/cache_archive.py': {},
    'jobs/cache_transfer.py': {},
    'jobs/cache_push.py': {},
    'jobs/cache_pull.py': {},
    'precompute/attach_cache.py': {},
    'precompute/column_cache.py': {},
    'precompute/column_parallel.py': dict(
        endpoint_upstream=10,
        shared_sun=True,
        sun_table=7,
        host_context=7,
        worker=9,
        strato_geometry=6,
        density_columns=9,
        strato_columns=9,
        column_name='chunks',
    ),
    'atmosphere/slant_columns.py': dict(column_integral=0, sun_table=5, host_context=6, strato_geometry=5, worker=13),
    'backends/compile_cache.py': {},
    'atmosphere/components.py': dict(
        cell_extra=1, endpoint_upstream=8, worker=17, density_columns=10, column_name='components',
    ),
    'atmosphere/density.py': dict(
        cell_extra=0,
        endpoint_upstream=7,
        shared_sun=True,
        sun_table=2,
        host_context=1,
        worker=7,
        strato_geometry=4,
        density_columns=0,
    ),
    'atmosphere/profile_inputs.py': dict(
        cell_extra=4, endpoint_upstream=16, shared_sun=True, sun_table=12, host_context=13,
        worker=18, strato_geometry=13, density_columns=11, column_name='profiles',
    ),
    'atmosphere/density_options.py': dict(
        cell_extra=5, endpoint_upstream=18, shared_sun=True, sun_table=13, host_context=14,
        worker=19, strato_geometry=14, density_columns=12, column_name='density_options',
    ),
    # The C99 implementation and its Python binding move together. Both
    # contribute to the results of density and stratospheric quadrature.
    **{
        name: dict(
            cell_extra=2 + i,
            endpoint_upstream=14 + i,
            shared_sun=True,
            sun_table=10 + i,
            host_context=11 + i,
            worker=15 + i,
            strato_geometry=11 + i,
            density_columns=7 + i,
            strato_columns=7 + i,
            column_integral=5 + i,
        )
        for i, name in enumerate(('atmosphere/native_columns.py', COLUMN_SOURCE))
    },
    'backends/device_profile.py': {},
    'backends/vram_budget.py': {},
    'backends/vram_trace.py': {},
    'solve/source_solver.py': {},
    'solve/kernel_context.py': {},
    'solve/sh_sidecar.py': {},
    'solve/launch_budget.py': {},
    'solve/fast_transport.py': {},
    'solve/transport_arguments.py': {},
    'solve/transport_program.py': {},
    'solve/transport_constants.py': {},
    'solve/transport_launch.py': {},
    'solve/launch_state.py': {},
    'solve/ray_launch.py': {},
    'solve/refracted_transport.py': {},
    'solve/source_iteration.py': {},
    'solve/anderson.py': {},
    'solve/layered_observer.py': {},
    'solve/layered_rayleigh.py': {},
    **{part: {} for part in AUXILIARY_CUDA_SOURCES},
    'checks/reference_checks.py': dict(check_exclude=0),
    'checks/gate.py': dict(check_exclude=1),
    'checks/reference_store.py': dict(check_exclude=2),
    'checks/reference_compare.py': dict(check_exclude=3),
    'checks/reference_runs.py': dict(check_exclude=4),
    'checks/reference_gf.py': dict(check_exclude=5),
    'checks/reference_bless.py': dict(check_exclude=6),
    'checks/kernel_diagnostics.py': {},
    'asset_tools/generate_density_profile.py': {},
    'asset_tools/generate_minor_absorbers.py': {},
    'asset_tools/generate_strato_optics.py': {},
    'asset_tools/generate_tropo_optics.py': {},
    'solve/ray_geometry.py': dict(query=1, packed_geometry=0),
    'solve/ray_bundle.py': dict(packed_geometry=1),
    'solve/endpoint_cells.py': dict(query=5, packed_geometry=3),
    'solve/geometry_workers.py': {},
    'precompute/packed_cache.py': dict(packed_geometry=2),
    'precompute/endpoint_identity.py': dict(endpoint_identity=0),
    'solve/ray_geometry_cpu.py': {},
    'solve/aerosol_column_store.py': {},
    'solve/ray_geometry_parallel.py': dict(endpoint_upstream=9, worker=6),
    'precompute/ground_parallel.py': dict(host_context=5, host_aerosol=0, worker=11, strato_geometry=2),
    'solve/ground_sh.py': {},
    'precompute/host_cache.py': dict(host_context=0),
    'foundation/host_limits.py': {},
    'foundation/atomic_io.py': {},
    'foundation/events.py': {},
    'foundation/content_identity.py': {},
    'foundation/source_text.py': {},
    'asset_tools/iprt.py': {},
    'backends/flags.py': {},
    'solve/ksplit.py': {},
    'solve/ksplit_diagnostics.py': {},
    'solve/ksplit_budget.py': {},
    'solve/ksplit_execution.py': {},
    'solve/ksplit_plan.py': {},
    'asset_tools/mie.py': {},
    'atmosphere/minor_absorbers.py': {},
    'checks/numerical_checks.py': {},
    'atmosphere/ozone_temperature.py': {},
    'foundation/paths.py': {},
    'asset_tools/prepare_minor_absorbers.py': {},
    'rays/shell_segments.py': dict(
        engine_source=1,
        endpoint_upstream=2,
        shared_sun=True,
        sun_table=0,
        worker=1,
        strato_geometry=8,
        density_columns=(1, 2, 3),
        strato_columns=(1, 2, 3),
    ),
    'atmosphere/extinction.py': dict(engine_source=2),
    'atmosphere/ground.py': dict(engine_source=11),
    'rays/incoming_quadrature.py': dict(engine_source=3, host_context=3, worker=2, strato_geometry=7),
    'rays/incoming_rings.py': dict(engine_source=4, endpoint_upstream=3, worker=3),
    'rays/zenith_interpolation.py': dict(engine_source=5),
    'solve/engine_core.py': dict(engine_source=6, endpoint_upstream=4, worker=5),
    'outputs/preview_functions.py': dict(engine_source=7),
    'jobs/pipeline.py': {},
    'jobs/pipeline_options.py': {},
    'jobs/pipeline_children.py': {},
    'jobs/pipeline_logs.py': {},
    'jobs/queue_capacity.py': {},
    'jobs/pipeline_execution.py': {},
    'jobs/pipeline_payload.py': {},
    'jobs/pipeline_tables.py': dict(query=2),
    'jobs/pipeline_ipc.py': {},
    'jobs/plan_queue.py': {},
    'jobs/plan_survey.py': {},
    'jobs/plan_commands.py': {},
    'jobs/plan_report.py': {},
    'jobs/queue_inputs.py': {},
    'jobs/queue_schedule.py': {},
    'jobs/precompile.py': {},
    'checks/validation_evidence.py': {},
    'rays/ray_columns.py': dict(
        endpoint_upstream=6,
        shared_sun=True,
        sun_table=4,
        host_context=2,
        worker=4,
        strato_geometry=3,
        column_name='joint_columns',
        density_columns=4,
        strato_columns=4,
    ),
    'atmosphere/rayleigh.py': {},
    'backends/numpy_harmonics.py': {},
    'backends/numpy_layers.py': {},
    'backends/numpy_reference.py': {},
    'checks/solver_diagnostics.py': {},
    'jobs/run_state.py': dict(endpoint_upstream=11),
    # Parts of the runner that build the solver and the endpoint cache. They stay in the endpoint identity.
    'jobs/geometry_lease.py': dict(endpoint_upstream=21),
    'jobs/geometry_prefetch.py': dict(endpoint_upstream=22),
    'jobs/run_inputs.py': dict(endpoint_upstream=23),
    'jobs/run_chunks.py': dict(endpoint_upstream=24),
    'jobs/run_session.py': {},
    'jobs/extra_elevations.py': {},
    'jobs/run_options.py': dict(endpoint_upstream=17),
    'solve/configuration.py': dict(endpoint_upstream=12),
    'solve/build.py': dict(endpoint_upstream=13),
    'jobs/run_metadata.py': {},
    'jobs/solve_worker.py': {},
    'jobs/run_storage.py': {},
    'jobs/walkthrough.py': {},
    'backends/cuda_source.py': {},
    'backends/sh_layout.py': {},
    'atmosphere/spectral.py': {},
    'solve/strato_sh_aux.py': {},
    'asset_tools/strato_states.py': {},
    'backends/mlx_backend.py': {},
    'backends/mlx_boundary.py': {},
    'backends/mlx_constants.py': {},
    'backends/mlx_inputs.py': {},
    'backends/mlx_ops.py': {},
    'backends/mlx_query.py': {},
    'backends/mlx_query_kernel.py': {},
    'backends/mlx_rays.py': {},
    'backends/mlx_runtime.py': {},
    'backends/mlx_source.py': {},
    'backends/mlx_transport.py': {},
    'backends/mlx_warm.py': {},
    'backends/mlx_warm_kernels.py': {},
    'atmosphere/stratosphere.py': dict(worker=8, strato_geometry=1, strato_columns=0),
    'atmosphere/strato_options.py': dict(worker=20, strato_geometry=15, strato_columns=10),
    'precompute/sun_parallel.py': dict(shared_sun=True, sun_table=6, host_context=4, worker=10),
    'outputs/radiance_table.py': dict(query=0),
    'outputs/table_files.py': {},
    'outputs/product_archive.py': {},
    'outputs/source_records.py': {},
    'outputs/stokes.py': {},
    'outputs/stokes_archive.py': {},
    'outputs/quantized_stokes.py': {},
    'outputs/quantized_table.py': {},
    'nightsky/floor.py': {},
    'nightsky/geometry.py': {},
    'jobs/tables_from_sources.py': {},
    'foundation/timers.py': {},
    'foundation/version.py': {},
    'atmosphere/tropo_mie.py': {},
    'atmosphere/tropo_profile.py': dict(
        engine_source=8,
        endpoint_upstream=5,
        column_integral=1,
        shared_sun=True,
        sun_table=3,
        host_aerosol=1,
    ),
    'checks/validate.py': {},
    'checks/stratosphere_checks.py': {},
    'solve/ksplit_tolerance.py': {},
    'atmosphere/usstd76.py': {},
    'atmosphere/iprt.py': {},
    'rays/column_table.py': dict(column_integral=4, sun_table=9, host_context=10, strato_geometry=10, worker=14),
    'foundation/numpy_primitives.py': dict(
        column_integral=3, shared_sun=True, sun_table=8, host_context=8,
        worker=12, strato_geometry=9, engine_source=10, density_columns=6, strato_columns=6,
    ),
    'foundation/array_cache.py': dict(host_context=9),
    'foundation/harmonics.py': dict(engine_source=12),
    'solve/bundle_columns.py': {},
    'solve/bundle_queries.py': dict(query=3),
    'precompute/query_cache.py': dict(query=4),
    'foundation/dependencies.py': {},
    'atmosphere/component_options.py': dict(
        cell_extra=6, endpoint_upstream=19, worker=21, density_columns=13, column_name='component_options',
    ),
    'atmosphere/density_profiles.py': dict(
        cell_extra=7, endpoint_upstream=20, shared_sun=True, sun_table=14, host_context=15,
        worker=22, strato_geometry=16, density_columns=14, column_name='density_profiles',
    ),
    'atmosphere/column_sidecars.py': dict(
        column_integral=7, sun_table=15, host_context=16, strato_geometry=17, worker=23,
    ),
    'atmosphere/fine_spectrum.py': {},
    'atmosphere/column_settings.py': {},
    'precompute/preparation_settings.py': {},
    'backends/transport_settings.py': {},
    'solve/solver_settings.py': {},
    **{part: {} for part in CUDA_PARTS},
    **{part: {} for part in METAL_SOURCES},
    NATIVE_SOURCE: dict(engine_extra=2),
    'assets/spectra.json': dict(asset=0, engine_source=9),
    'assets/spectra_fine.json': dict(asset=1),
    'assets/spectra_fine_temperature.json': dict(asset=2),
    'assets/lef_cie.json': dict(asset=3),
    'assets/cmf_1nm.json': dict(asset=4),
    'assets/states_v1.json': dict(asset=5, state_asset=0),
    'assets/states_v2.json': dict(asset=6, state_asset=1),
    'assets/states_v1_usstd.json': dict(asset=7, state_asset=2),
    'assets/rgb_weights.npy': dict(asset=8, engine_extra=3),
    'assets/temperature_usstd76.json': dict(asset=9),
    'assets/no2_afglus_profile.json': dict(asset=10, shared_sun=True),
    'assets/no2_vandaele1998_fine.json': dict(asset=11),
    'assets/upper_air_us76_neff.json': dict(asset=12),
    'checks/reference_data/fixtures.json': dict(check_fixture=0),
    'backends/configs/C3.json': dict(check_config=0),
    'backends/configs/C3_nostrato.json': dict(check_config=1),
    'backends/configs/devices.json': dict(check_config=2),
}


@cache
def files(scope):
    """Return paths in this consumer's order, preserving repeated inputs."""
    if scope == 'shared_sun':
        return tuple(sorted(path for path, scopes in FILES.items() if scopes.get(scope)))
    ordered = {}
    for path, scopes in FILES.items():
        if scope not in scopes:
            continue
        positions = scopes[scope]
        if isinstance(positions, int):
            positions = (positions,)
        for index in positions:
            if index in ordered:
                raise ValueError(f'Duplicate {scope} position {index}: {ordered[index]} and {path}')
            ordered[index] = path
    if not ordered:
        raise KeyError(scope)
    return tuple(ordered[index] for index in sorted(ordered))


def column_slots(density):
    """Numeric string slots and named slots in the column-cache source dictionary."""
    names = files('density_columns' if density else 'strato_columns')
    for index, name in enumerate(names):
        yield FILES[name].get('column_name', str(index)), name
