# Architecture

This guide outlines package organisation and entry points. Paths are relative to `src/sosfuse2/` unless prefixed with
`docs/`. Run `python -m sosfuse2 walkthrough` for the smallest complete solve. The
[task table](../AGENTS.md#where-to-start) pairs topics with files and tests.

## 1. One input state and one output table

A *state* defines atmospheric parameters (aerosol, ozone, ground and stratosphere) as an entry in `assets/states_v2.json`
(or `assets/states_v1.json`). *Settings* (`solve/configuration.py::settings_for`) fix height and angle grids, wavelengths
and solar elevations, while the runner passes solar elevations via `solar_elevation_deg` outside state definitions.
State, settings and code are signed together into `meta.json` beside each table (`docs/PROVENANCE_V3.md`).

Each state produces one table, `table.npz`, whose `radiance` array has axes `(solar_elevation, view_elevation,
relative_azimuth, wavelength)` (`docs/MODEL.md`). Between state and table, the solver converges one scattering source
field on the height–angle grid and evaluates every table row from it.

For a first pass, read the three functions in section 4, then follow `foundation` upward to the layer you need. Each
layer imports only from itself and earlier layers.

### Angle notation

Table rows use solar elevation in degrees (negative below the horizon). Grids and comparisons measured from the zenith
use solar zenith angle (SZA), `SZA = 90° − solar elevation`. Sunward views face the Sun's azimuth (0° relative azimuth);
antisolar views face 180°. View elevation measures angle above the local horizon.

## 2. The eleven layers and the direction of imports

Modules may import only from their own layer and the layers in `May import from`. `tests/test_layers.py` inspects all
imports, including function-local imports, and rejects any upward import. Modules of one layer may import each other in
one direction only: the same file rejects import cycles. `assets/` and `tests/` are not layers.

| Layer | Role | May import from |
|---|---|---|
| `foundation` | resource paths, content identity, host limits, timers | nothing |
| `atmosphere` | state and wavelength to densities and optical coefficients | foundation |
| `rays` | spherical ray segments, incoming-direction quadrature, column amounts | foundation, atmosphere |
| `precompute` | reusable central processing unit (CPU) arrays and caches | foundation through rays |
| `backends` | transport and observation queries, arithmetic, spherical-harmonic (SH) layout, compile rules | foundation through precompute |
| `solve` | per-state solver assembly and source-field iteration | foundation through backends |
| `outputs` | converged field to radiance tables, Stokes spectra, previews and archives | foundation through solve |
| `nightsky` | post-processing airglow, zodiacal light and faint starlight for one time, place and direction (`docs/NIGHT_SKY.md`); no other layer imports it (`tests/test_layers.py`) | foundation through outputs; uses `foundation` and `atmosphere` |
| `jobs` | single-state runner, queues, planner, caches and provenance records | foundation through outputs |
| `checks` | numeric checks, provenance checks and test fixtures | foundation through jobs |
| `asset_tools` | data-asset generators and minor-absorber preparation | all of them |

Folders group modules by primary responsibility, though some combine roles (e.g., `solve/source_solver.py` defines
`Kernel` for Compute Unified Device Architecture (CUDA) launches, and `solve/source_iteration.py` defines `Solver` for
iteration). For one evaluation, `Solver._evaluate_source` checks the evaluated field, restores
wavelengths that have converged and measures the changes at the observation boxes.
`solve/anderson.py::AndersonHistory` owns the per-wavelength residuals, the placement
decision and the next mixed field. Completed wavelengths release their histories before the
next candidate is allocated.

In `jobs/run_options.py`, `thread_env_before_numpy` sets the BLAS thread limits before the first
NumPy import. `prepare` resolves work paths, cache locations and flags shared with the walkthrough.
`validate` selects the device and checks budgets and mode combinations for the state command.
Both return new options and leave the parsed ones as they were.
Every runner mode resolves state and settings from input assets via `solve/configuration.py::state_settings`.
`jobs/run_inputs.py::resolve_inputs` signs them through `jobs/run_metadata.py::signed_record` before the output
lock is taken, and returns the frozen `RunInputs` that every later stage reads. `run_metadata.py` also
records the solve statistics or the verified source used for extra elevations. In `jobs/run_session.py`,
`locked_run` checks the previous output, starts the memory monitor and releases any outstanding device
token and geometry lease on exit; `RunResources` holds them. `jobs/geometry_lease.py` registers a process as a
user of an endpoint folder and removes the folder after its last user. `jobs/run_storage.py` manages the lock, marks a rerun incomplete,
publishes the arrays and calls `outputs/product_archive.py::verify_pack` before releasing the lock.
The verifier and `outputs/pack_state.py` share the list of required archive members. New packs must
contain the exact table bytes. A replay can have different NPZ bytes if its axes and dtypes match
and its radiance agrees to a relative tolerance of `1e-5`. `foundation/atomic_io.py` replaces one file
only after closing it successfully. Derived tables hold a shared lock on the source job through verification.

## 3. The walkthrough

```sh
python -m sosfuse2 walkthrough            # run the example and print the steps
python -m sosfuse2 walkthrough --write    # also write docs/WALKTHROUGH.md (in the current directory)
```

`jobs/walkthrough.py` executes a small offline reduced-grid NumPy solve in an empty temporary work root through the three
calls in section 4, printing inputs, array shapes, evaluation count and finite table outputs. The generated
`docs/WALKTHROUGH.md` pairs observed values with a fixed table mapping intermediate steps (density, sun path, optical
coefficients, cells, segments, columns, first scattering, transport) to their files and functions, and notes production
paths not exercised. Both the command and the walkthrough fill the reduced grid in
`solve/ray_geometry.py::filled_transient`. The five numeric arrays of `table.npz` come from
`outputs/table_files.py::table_arrays`. Production tables also include units. Failed runs
leave an existing document untouched.

## 4. The call spine

```
state + settings
  -> solve/build.py::create_configured           build the Solver for one state
  -> solve/source_iteration.py::Solver.solve     iterate the source field to convergence
  -> outputs/radiance_table.py::make_table       read the table rows from the converged field
```

`create_configured` binds the state to densities and optical coefficients (`atmosphere/density.py`,
`atmosphere/extinction.py`), ray and cell geometry (`solve/endpoint_cells.py`), and `solve/source_solver.py::Kernel`. On
each iteration, `Solver.solve` calls `Solver.apply` for ground reflection and one scattering update; the first call runs
`Solver.initialize` for first scattering. Transport runs in `backends/numpy_reference.py::transport` on NumPy and in
`backends/kernel/` (via `Kernel`) on CUDA.

For external profiles, `atmosphere/profile_inputs.py` validates state options and copies
the sampled table or shell arrays. The constructors remain available from `atmosphere.density`.
`atmosphere/density_profiles.py::build` (also exported by `atmosphere.density`) resolves the execution domain, adds the minor absorbers,
and computes the identity of the final table before making its arrays read-only.

For column integration, `atmosphere/column_sidecars.py`, `atmosphere/slant_columns.py`, `rays/ray_columns.py` and
`precompute/sun_parallel.py` use the C99 loops in `atmosphere/native_columns.c` for
supported arrays and quadrature rules. `atmosphere/native_columns.py::load` binds the
compiled library and handles fallback to NumPy. The source text and C compiler flags
enter both the library name and the identity of the tables it builds.

`solve/kernel_context.py::KernelContext` holds device settings, compiled programs and timing history.
The transport stages use this context. `solve/source_solver.py::Kernel` assembles the stages and starts each launch.

For host constants start at `Kernel.setup`. `solve/transport_constants.py` attaches the enabled
components and builds the quadrature arrays. `Kernel.constants_device` uses the same packing code
for fresh and preinstalled constants. The optional Mie table follows the scattering coefficients
in `asca`. The optional shell data or two-layer profile follows the height grid in `sun_h`.
`solve/source_iteration.py::_Scattering` prepares Rayleigh and aerosol coefficients
on the first application and reuses them for the lifetime of that solver. Phase and
scattering remain separate multipliers. The harmonic indices for the coefficients
and the CUDA and Metal interpolation tables come from `foundation/harmonics.py`.

In `solve/ray_bundle.py`, `Bundle` compresses distances and orientation bits in ray order.
A cell shares an origin and frame. With a group size of one, `solve/bundle_queries.py::query_bundle`
keeps each sightline's frame, including the rotated meridian frames for Stokes spectra.
The host keeps FP64 distances and coordinates for column reconstruction. `device_paths` turns
distances into FP32 start and signed length pairs, and `Bundle.prefix` shares those arrays with
the ground pass. The serial writer in `precompute/packed_cache.py` flushes all fields before it
adds a cell to the journal. On restart it removes any uncommitted tail. Only the final completion
marker makes the layout visible to the planner. Versions 2 and 3 of the geometry signature track
the writer, `solve/ray_geometry.py`, `solve/ray_bundle.py` and `solve/endpoint_cells.py` in `packed_geometry`.
The common endpoint cache follows the separate rules in `precompute/endpoint_identity.py`.

`solve/bundle_columns.py` computes and attaches molecular and stratospheric columns on demand.
The persistent service checks their profile keys while the CPU routines are still available.
For the 24-node quadrature, the serial path, worker processes and host cache all use
`precompute/column_parallel.py::column_chunks`. `precompute/column_cache.py::cache_key`
uses the same chunk size and integration order.

For a [CUDA launch](KERNEL.md#following-a-cuda-launch), `Kernel._prepare_launch` binds the inputs and
allocates the outputs once. The frozen records in `solve/launch_state.py` extend `LaunchRequest` through
`LaunchInputs`. Each attempt in `solve/transport_launch.py::execute` builds a new `LaunchPlan`,
`WorkRanges` and `SelectedKernels`. A fused launch adds grid dimensions in `Dispatch`.
Only the table time in `LaunchMetrics` carries over to the next report.
Whole-grid and chunked cell launches both use `_launch_cell_ranges`.
`solve/transport_arguments.py` binds named arrays and scalars in kernel parameter order.
`cell_arguments` moves cell-indexed pointers to the start of the chunk and sorts only
that chunk when required. The ray offsets still index the original bundle.
`solve/ray_launch.py` limits the radiance buffer to spans of whole cells and projects each span
after its last ray launch. In `solve/launch_state.py`, `FastPlan` records which producer fits the
memory budget. `solve/fast_transport.py::_FastPass` owns its direction tables and point records for one pass.
`solve/ksplit_budget.py::StateBudget` sizes the retained columns and visitor plans for all
bundles of a state. `solve/ksplit.py` records the columns and allocates the shared aerosol buffer.
`solve/ksplit_execution.py::VisitorPass` handles the separate producer, ray integration, projection
and verification windows on the split path. `solve/ksplit_diagnostics.py` compares the results and writes optional dumps. See [the kernel guide](KERNEL.md) for the device side.

For the NumPy reference, follow `backends/numpy_reference.py::_transport` from each quadrature
sample to `_FirstLight` or `_warm_source`, then `_boundary_light`. The warm path caches the four
interpolation corners in `backends/numpy_harmonics.py::CornerHarmonics`. Each corner can carry
both tropospheric and stratospheric SH planes. `backends/arithmetic.py` supplies the shared FP32
arithmetic, angular basis and reduction order.

On the NumPy path, `solve/endpoint_cells.py::TransientGeometry.evaluate` can dispatch transport to Apple silicon's
experimental MLX backend (`backends/mlx_backend.py::evaluate`), with observer and table queries routed to
`backends/mlx_backend.py::query` ([MLX coverage](ENVIRONMENT.md#experimental-mlx-transport-apple-silicon)).
The Metal host code and source files are mapped in [the kernel guide](KERNEL.md#following-a-metal-launch).

**Endpoint preparation.** The prefetch command, standalone runner and walkthrough call
`solve/ray_geometry_cpu.py::prepare_cache` under a geometry lease. They build the packed
endpoints under the signature lock. `host_geometry` uses a private NumPy kernel and requests
`prepare_on_host=True`. Direct construction of resident geometry still requires CUDA by default.
The planner and runner use `geometry_class(layers)` to choose the same cache identity and
`solve/ray_bundle.py::packed_bundles` to form the main and ground views.
A two-layer cache then checks the column for one aerosol
scale height (`solve/aerosol_column_store.py`), taking its writer lock only on a miss. The initial check determines the cache
hit reported in the phase event, even if another writer supplies the column during the wait.

**From wavelengths to a stored table.** `jobs/run_chunks.py::solve_wavelength_chunks` uses
`solve/configuration.py::wavelength_chunks` to partition the requested wavelengths. A monochromatic run
uses width 1. For all other runs, `kernel_wavelengths` repeats the final wavelength up to width 15,
including a final chunk of just one wavelength. Only physical lanes enter the output. For a saved
source, `outputs/radiance_table.py::source_field` restores the same padding and `interleaved_source`
places the source in the even lanes used by the solver.
It returns a `SolvedRun` with the host source of every chunk, and `finish_tables` joins the tables,
replaying the deferred ones of a queued run. `jobs/run_state.py::run` writes and packs the result.

Both the standalone process and the resident service call `jobs/solve_worker.py::solve_chunk`.
They use the same convergence check and record which solver produced the field.
`foundation/events.py::emit_phase` includes the state ID, process ID and both clocks in each
`PHASE` record. A preparation worker reads its state ID from the environment. The resident
service supplies the ID from the current request and serializes output across its threads.

**Observer queries.** `solve/bundle_queries.py::capture` records the ray packs requested by
`solve/engine_core.py::Solver.query` or `Solver.boxes`. After transport, `pair_packs` gives every captured
pack its result, and `replay` checks the directions and pack lengths while applying the same solar weights and
quadrature. These hooks belong to one call. `check_count` in the same file compares the numbers of captured and received
batches, packs and rays (`E_REPLAY_COUNT`).
For straight rays, `precompute/query_cache.py::get_or_capture` stores the captured packs by elevation.
It hashes the elevation and azimuth arrays separately because each angle is converted to radians at
its own precision. Curved observer rays bypass this cache.
`outputs/radiance_table.py::TableReplay` accepts either a list of ray packs per scattering order or
one array containing both orders' intensities. It applies solar weights before adding the terms and
stores a separate first-order table when requested.

**Execution and reuse.** `jobs/pipeline.py::run_queue` runs multiple states in child processes.
`_QueueRun` stops the children and service, closes the CPU sample file and restores signal handlers
before writing the summary. `jobs/pipeline_options.py::validate` returns the queue's options with the budgets of
`jobs/queue_capacity.py` and absolute paths filled in. `jobs/pipeline_children.py` starts and stops the processes,
and `jobs/pipeline_logs.py` counts the events in their logs.
A queue worker prepares geometry and optics on the CPU. `jobs/pipeline_payload.py`
can promote those arrays in the same process or package them for a resident service.
Both paths use the same profile grid and upload code. Each worker selects constants
by solver identity before sending only the quadrature orders to the service. The
service attaches them to the new solver identity.

With `--persistent`, a worker prepares one chunk ahead. In `jobs/pipeline_execution.py`,
`persistent_chunk` sends the geometry and source constants to `ResidentService.serve`.
Each `_ResidentChunk` runs on a separate thread. The service shares the compilation cache,
device token and memory reservations. A chunk keeps its reservation while `observe` yields
the compute lock for CPU replay. The last resident releases the device token.
`release_device` drops per-solve buffers before returning idle blocks to the allocator.
Both queue paths use `jobs/pipeline_tables.py` for capture and deferred replay. They share
`outputs/radiance_table.py::table_batches` and `transport_batch` with standalone queries.
`DeferredTable` saves the view grid, directions and host results. Its
`solve/engine_core.py::Observer` keeps the frame, observer radius and solar weights so the
worker can release each solver before assembling its table in wavelength order.

`jobs/pipeline_ipc.py` handles the socket messages and memory-mapped array buffers.
The sender keeps its temporary files until the receiver replies. Read-only geometry
can be reused across wavelength chunks while its lease is held. `tests/test_resident_service.py`
exercises the handoff, disconnects, setup failures and cleanup with two local pipe endpoints.

Stored sources are checked twice in `outputs/source_records.py`. `read_source_header` reads the record
and wavelengths once for density restoration, solver selection and batch identity checks. Stokes also
requests the physics member. `restored_settings` selects the recorded grid or the legacy preset.
After solver construction, `load_source` reads the coefficient field and checks the grid and
optics actually loaded. Coordinates and coefficients must have real numeric types.
The table and Stokes commands keep the same file open from the first metadata read
through the field read, so an atomic replacement cannot mix two versions.

Both table commands use `outputs/radiance_table.py::evaluate_source`.
A single-table query can read an inactive state by ID. A batch uses only runnable states, reports
`E_STATE_ID` for each ambiguous match and continues with the other IDs. In both commands a child
entry shadows its parent.

`jobs/extra_elevations.py::run_extra` reads a verified source for additional elevations.
`outputs/stokes.py::export_stokes` queries a source for chosen directions.
`outputs/stokes_archive.py` writes and reads the archive.
The optional Stokes codec lives in `outputs/quantized_stokes.py` and shares delta coding and byte
ordering with `outputs/quantized_table.py`.

CPU solver routines live in `rays/shell_segments.py`, `rays/incoming_quadrature.py`, `rays/incoming_rings.py`,
`rays/zenith_interpolation.py`, `atmosphere/extinction.py` and `solve/engine_core.py`. `solve/engine.py` builds a
per-state `EngineContext` binding only the inputs each routine reads, and `create()` returns `(solver, context,
settings)`. Access attributes directly (e.g., `context.b`, `context.Solver`); read-only dict-style indexing is
deprecated.

`solve/configuration.py::source_heights` applies the same refinement and shell boundaries
to the grid count, the signed height array and the engine grid. `engine.create` accepts
a single wavelength or a one-dimensional block in nm. Both production and self-test paths
build a single solver for that block. `solve/engine.py::EngineContext.attach_profiles` defers the
ground arrays until density correction, stratospheric attenuation or the refracted solar
beam can supply the final radiance. A later solver created via `context.Solver` still
prepares its own ground arrays by default. `atmosphere/ground.py` supplies the reflected solar
radiance and polarization tensor for cached and uncached geometry. Both Stokes and scalar
queries use `solve/engine_core.py::observer_rays` for the observation frame.

Separating optical coefficients from column and geometry producers prevents coefficient edits from invalidating geometry
caches. `solve/build.py::create_configured` and `atmosphere/tropo_profile.py::engine_hooks` inject the production grid,
spectrum, sun geometry, deferred ground preparation and two-layer aerosol profile into `create()` via keyword-only hooks.

## 5. Topics that cross layers

| Topic | Where it lives |
|---|---|
| Ray geometry | segments and grids in `rays/shell_segments.py`, columns in `rays/ray_columns.py`, rays and endpoints of one cell in `solve/endpoint_cells.py`, resident geometry and cache identity in `solve/ray_geometry.py`, aerosol column files in `solve/aerosol_column_store.py`, bundle packing and upload in `solve/ray_bundle.py`, CPU build in `solve/ray_geometry_cpu.py`, process pool in `solve/ray_geometry_parallel.py`, worker count in `precompute/column_parallel.py`, shared build rules in `precompute/endpoint_identity.py` |
| Stratosphere | optical layer in `atmosphere/stratosphere.py`, single-precision sidecar in `solve/strato_sh_aux.py`, checks in `checks/stratosphere_checks.py`, assets in `asset_tools/generate_strato_optics.py` and `asset_tools/strato_states.py` |
| Caches | prepared arrays in `precompute/host_cache.py`, private stratosphere builds in `precompute/attach_cache.py`, observer packs in `precompute/query_cache.py`, column arrays in `precompute/column_cache.py`, profile tables in `atmosphere/slant_columns.py`, compiled kernels in `backends/compile_cache.py`, shared bake store in `jobs/cache_store.py` (complete units in `cache_units.py`, stored tars in `cache_archive.py`, rclone in `cache_transfer.py`, `cache_push.py`, `cache_pull.py`) |
| Code and data identity | registered inputs in `foundation/dependencies.py::FILES`, source normalization in `foundation/source_text.py`, output hashes in `foundation/content_identity.py::package_hashes`, baseline identity in `checks/reference_runs.py::code_identity` |
| CUDA launch | `Kernel` in `solve/source_solver.py`, device state in `solve/kernel_context.py`, launch records in `solve/launch_state.py`, compile inputs in `solve/transport_program.py`, constant preparation in `solve/transport_constants.py`, launch steps in `solve/transport_launch.py` and `solve/ray_launch.py`, argument order and cell ranges in `solve/transport_arguments.py`, launch sizing in `solve/launch_budget.py::LaunchBudget`, direction tables and fast launch in `solve/fast_transport.py::FastExecutor`, SH sidecars in `solve/sh_sidecar.py` |
| CUDA kernel source | sections, entry points, compile symbols and CPU-only checks in `docs/KERNEL.md` |
| Split transport (KSPLIT) | kernels in `solve/ksplit.py`, verification in `solve/ksplit_diagnostics.py`, chunk execution in `solve/ksplit_execution.py`, visitor plan in `solve/ksplit_plan.py` and `backends/visitor_plan.cu`, budget in `solve/ksplit_budget.py`, tolerance in `solve/ksplit_tolerance.py`, record layout in `atmosphere/components.py` and `backends/kernel/` |
| Device memory | named estimates in `backends/vram_budget.py`, CuPy allocation diagnostics in `backends/vram_trace.py`, persistent admission in `jobs/pipeline_execution.py::ResidentService.admit` |
| Machine limits and parallel sizes | `foundation/host_limits.py`, `foundation/available_cpus.py`, `backends/device_profile.py`, `jobs/queue_capacity.py::cpu_budget` |
| Refusals needed at more than one entry | one function decides, and each entry calls it: air above 80 km (`E_SETTINGS_TOP`) in `atmosphere/density_options.py::check_extended_air` and `foundation/top.py::check_upper_air`, transports of refracted beams (`E_REFRACTION_BACKEND`) in `solve/configuration.py::check_refraction_backend`, captured and received counts (`E_REPLAY_COUNT`) in `solve/bundle_queries.py::check_count`, assets of a spectral block (`E_SPECTRAL_MISMATCH`) in `atmosphere/fine_spectrum.py::check_block_asset` |
| Additional diagnostics | `checks/solver_diagnostics.py::probe_state`, `_exercise` and `_benchmark_prefixes`, `checks/kernel_diagnostics.py`, `checks/numerical_checks.py` |

Section 8 covers cache-key file registration. `backends/compile_cache.py::cache_key` hashes the assembled
kernel and every file in `AUXILIARY_CUDA_SOURCES` for the deployment cache. CuPy also keys each compiled
entry by its source, options, architecture and compiler. The shared bake store in `jobs/cache_store.py`
has its own key. The process-local memo in `atmosphere/slant_columns.py::tables` caches up to nine profiles (ground and
tangent tables each): four legacy, four corrected and one stratospheric.

Four non-obvious connections:

- `solve/build.py::create_configured` passes a kernel factory to `solve/engine.py::create`, constructing
  `solve/source_solver.py::Kernel` with the backend, block size and state settings; its `host` method uses that
  instance's array module for transfers. Backend-agnostic code passes `device=xp is not np` to
  `foundation/timers.py::stage`, retaining each CUDA event provider until the report is read.
- Both packer and state runner call `outputs/pack_state.py::render_functions`. The packer imports
  `outputs/preview_functions.py` directly and binds each renderer's luminance weights. Portable Network Graphics (PNG)
  compression is controlled by `outputs/pack_state.py::PREVIEW_PNG_LEVEL`.
- `solve/ray_geometry.py::ResidentGeometry.packed` constructs `PackedCache` with the current worker setting;
  `PackedCache(folder, workers=n)` sets a count explicitly. For cells of a resident geometry its `build` method calls
  `ResidentGeometry.write_cells`, which delegates to `solve/ray_geometry_parallel.py::build_cells`, where each worker uses `EndpointCells` to read a legacy cell or compute its arrays.
  The parent writes cells in order. Falling back to serial writing for an unsupported callback or fewer than two cells emits a `PHASE` event with
  `phase=geometry_parallel`, `result=fallback` and `reason` set to `callback is not ResidentGeometry.cached_cell` or
  `fewer than two cells`; one worker with a supported callback runs serially without fallback.
- `solve/source_solver.py::load_engine` loads the CPU engine module as a private copy.

## 6. Known upward imports

None. The solver context supplies ground-cell preparation and host cache to atmospheric setup; density profiles and ray
preparation share slant-column routines (`rays.column_table` aliases the same module and process-local cache); fixed
observer boxes, table generation and the persistent service share `solve/bundle_queries.py`; and the table reader obtains
solver settings and assembly directly from `solve`.

### Public Python API

Proposed Application Programming Interface (API) compatibility policy for 1.x releases (see
[the walkthrough](WALKTHROUGH.md) for a reduced-grid example):

| Import path | Names | Operation |
|---|---|---|
| `sosfuse2` | `__version__` | Read the installed version string. |
| `sosfuse2.solve.configuration` | `settings_for`, `resolve_settings` | Select grid settings and resolve them for a state. |
| `sosfuse2.atmosphere.density` | `with_profile` | Return a state with an external density profile. |
| `sosfuse2.solve.build` | `create_configured` | Build the per-state solver and context for the supplied wavelengths. |
| `sosfuse2.solve.source_iteration` | `Solver`, `Solver.solve` | Wrap the assembled solver and geometry; return the source field and iteration statistics. |
| `sosfuse2.solve.source_solver` | `Solver` | Compatibility import of the same iteration class. |
| `sosfuse2.outputs.radiance_table` | `make_table`, `read_table`, `save_table` | Evaluate a converged field on observer axes and read or write radiance arrays. |
| `sosfuse2.outputs.stokes` | `export_stokes`, `load_stokes` | Query a stored source for linear Stokes spectra and write a new archive (the `stokes` command); with the default `observer_backend='auto'` it stops with `E_BACKEND_AUTO` when the CUDA check is unclear, so name `observer_backend`. `load_stokes` reads any Stokes archive into a dictionary of `I`, `Q`, `U`, their coordinates, `meta` and, by default, `DoLP` and `AoLP_deg` on (solar elevation, view, wavelength) axes. |
| `sosfuse2.solve.layered_rayleigh` | `solve_layers` | Opt-in, CUDA only: polarised Rayleigh scattering in homogeneous spherical shells over a black surface (International Polarized Radiative Transfer (IPRT) case E1). Takes shell boundaries in km and vertical optical depth per shell; returns the diffuse field on height × solar zenith axes and diagnostics (check `converged`). Unused by default commands. |
| `sosfuse2.solve.layered_observer` | `query` | Opt-in: single- and multiple-scattering radiance per unit irradiance (sr⁻¹) from a `solve_layers` field. Unused by default commands. |
| `sosfuse2.nightsky` | `Site`, `night_sky`, `NightSky`, `band_average`, `luminance`, `magnitude` | Post-processing airglow, zodiacal light and faint starlight for one time, place and direction (`docs/NIGHT_SKY.md`). Unused by default commands. |

Within 1.x, updates preserve these import paths, existing positional and keyword signatures, return tuple order, units
and axis order, and may add optional keywords, settings or statistics fields. Removals or breaking changes receive a
deprecation notice and replacement in the changelog before a major release. Numerical fixes, defaults and backend
arithmetic may change between releases. Direct `Solver.solve()` defaults to 16 evaluations and tolerance `0.005`,
whereas `run_state` supplies its own controls.

Section 7 covers supported commands and internal services; [Provenance formats](PROVENANCE_V3.md) define accepted saved
records. Cache keys, temporary files, private helpers, backend layouts and unlisted internals may change within 1.x.

`sosfuse2.atmosphere.density.with_layers` (homogeneous air shells, see
[Validation](VALIDATION.md#default-solver-with-homogeneous-shells-1130)) is experimental and outside this policy: its
signature and checks may change within 1.x. It checks the shell boundaries and air values (`E_LAYERS_AXIS`,
`E_LAYERS_AIR`) and returns the state. The solver checks the rest when it resolves the calculation domain: it refuses a
layered state with aerosol, ozone, NO₂, O₄, stratospheric particles, troposphere blocks or a reflecting surface
(`E_LAYERS_COMPONENTS`), with more than one wavelength per solve (`E_LAYERS_BACKEND`), and with a last boundary other
than the settings' `top_km` or, with an extended top, `upper_air: vacuum` (`E_LAYERS_TOP`).

## 7. Commands and settings

Running `python -m sosfuse2` prints the command table from `__main__.py`, which maps each command to its module and
replaces the process via `os.execv` without importing calculation code first so unknown commands fail immediately. For
example, `python -m sosfuse2 run_state ...` executes `python -B -m sosfuse2.jobs.run_state ...` (the direct
`python -B -m sosfuse2.<layer>.<module>` form also works). The table includes `walkthrough` and marks
`pipeline_execution` (the child process of `pipeline`) as internal.

Inputs arrive from command-line options (`--help`), a state file, a run file (`--settings-json`), and environment variables
for folders and diagnostics ([ENVIRONMENT](ENVIRONMENT.md#the-run-file) has the keys and the order of precedence).
`foundation/run_file.py` reads the file. Its `EXECUTION` table holds the type, range and error code of each execution key
and the `SolverSettings` field it sets. `parse_args` puts the option values of the file in front of the typed ones,
`backends/flags_env.py::read_execution` combines the rest, and `solve/solver_settings.py::SolverSettings.resolve`
makes the settings once per command. Each part of the solver receives the settings it uses (`atmosphere/column_settings.py`,
`precompute/preparation_settings.py`, `backends/transport_settings.py`). A new field of `SolverSettings` needs a row in
`EXECUTION` or a place in the list of `tests/test_run_file.py::test_settings_fields_are_keys_paths_or_diagnostics`.
A queue writes its resolved values to one run file, which its states and the GPU service read.
`tests/environment_access.txt` lists the functions
that may read `os.environ`. `atmosphere/density_options.py` defines the three density selections for both single states and queues.
`atmosphere/strato_options.py` checks optical depth and Gaussian parameters before the solver
normalizes a profile. The queue's `--column-cache-plan` uses those checks without importing NumPy.
`solve/configuration.py::kernel_settings` copies the kernel choices into signed settings so queue, prefetch
and runner agree.

For a queue, `jobs/plan_survey.py::collect` records one probe per optical class and the cache items
required by each state. `jobs/queue_schedule.py::order` chooses one state to build each missing
item and balances the GPU lists. `jobs/plan_commands.py` sizes the queues and writes each GPU's command, and
`jobs/plan_report.py` prints the plan. Equal scores retain input order. A missing item with a measured
cost of zero still needs a builder. An unmeasured item gets a scheduling weight of one and is
listed separately from measured seconds.

`--costs` accepts a JSON object that replaces individual values from `COST_PROFILES`.
Use finite nonnegative seconds (seconds per ray for fields ending in `_per_ray`). For example,
`{"state_seconds": {"strato": 60}, "attach_miss_seconds": null}` sets the time for
a stratospheric state, keeps the selected profile's `off` time, and marks attachment cost
as unmeasured. Invalid times stop the planner with `E_PLAN_COSTS` before the first probe.

The plan records the hashes of the state and parent files, the hash of the `settings` section, and the execution values its cache survey depends on.
`jobs/queue_inputs.py::resolve_plan` checks them, the optical options and the assignment of
every state across GPU lists before selecting one GPU. Child IDs shadow parent IDs even for
inactive children.

## 8. Moving or adding a file

`solve/launch_state.py` and `solve/ksplit_diagnostics.py` have empty rows because they only describe launches and inspect results.

Register every production file once in `foundation/dependencies.py::FILES`. An empty row (`'solve/example.py': {}`)
includes the module in package provenance and the reference-check code identity. If the file affects a cache, add its
scope to the row: ordered scopes take the next position, and the path-sorted shared sun table uses `shared_sun=True`
(e.g., `engine_source` adds the file to both engine fingerprint and cell key). After adding or moving a file, run from
the repository root:

```sh
python -m pytest -q src/sosfuse2/tests/test_ozone_temperature.py::test_03c_v4_fixed_provenance_lists src/sosfuse2/tests/test_identity_caches.py
```

Within `atmosphere/`, `density_profiles.py`, `component_options.py` and `column_sidecars.py` inherit the cache
scopes of `density.py`, `components.py` and `slant_columns.py`, respectively. The shared band helpers in
`fine_spectrum.py` use the same empty row as `spectral.py`. In `backends/`, `numpy_layers.py` and `mlx_source.py`
inherit the empty rows of `numpy_reference.py` and `mlx_warm.py`, respectively.
In `jobs/`, `geometry_lease.py`, `geometry_prefetch.py`, `run_inputs.py` and `run_chunks.py` share the
`endpoint_upstream` scope of `run_state.py`: they build the solver and the endpoint cache.

The reference check is the command line `checks/reference_checks.py` over `reference_store.py` (fixed data and records),
`reference_compare.py` (verdicts), `reference_runs.py` (child runs), `reference_gf.py` (the fixed full-grid table) and
`reference_bless.py` (approval). Each of these files carries `check_exclude`, so editing the check keeps the code identity
of the recorded baselines.

When moving a file, rename its path in the fixed lists of
`tests/test_identity_caches.py::test_registered_source_order` while preserving position and column slots. Update imports
and child-process module names passed to `foundation/paths.py::module_command` in `jobs/pipeline_children.py`,
`jobs/plan_commands.py`, `checks/reference_runs.py` and `checks/reference_gf.py`. Resolve package resources via `foundation/paths.py`, and list
the assembled CUDA program in compilation order in `foundation/dependencies.py::CUDA_PARTS`.
Register separate CUDA sources in `AUXILIARY_CUDA_SOURCES` and Metal headers and bodies in
`METAL_SOURCES`. These tuples populate `DEVICE_SOURCES` and their rows in `FILES`.
`COMPILED_SOURCES` adds the C99 column integrator and the C++ spherical harmonics helper.
Use that inventory for package checks and register cache scopes for each source.
See [the kernel guide](KERNEL.md) for the per-backend checks.

Preserve recorded names (environment variables, phase events, provenance formats, result fields and the O₄ asset's
recorded generator module), and verify moves with `tests/test_layers.py`, `tests/test_names.py`,
`tests/test_entry_points.py` and `tests/test_structure_imports.py`.
