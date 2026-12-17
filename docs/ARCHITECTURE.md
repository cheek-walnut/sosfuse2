# Architecture

This guide outlines package organisation and entry points. Paths are relative to `src/sosfuse2/` unless prefixed with
`docs/`. Run `python -m sosfuse2 walkthrough` for the smallest complete solve. The
[task table](../AGENTS.md#where-to-start) pairs topics with files and tests; `tests/test_docs_pointers.py` verifies that
files and symbols named in `AGENTS.md` and this document exist.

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
imports, including function-local imports, and rejects any upward import. `assets/` and `tests/` are not layers.

| Layer | Role | Modules | May import from |
|---|---|---|---|
| `foundation` | resource paths, content identity, host limits, timers | `paths`, `dependencies`, `array_cache`, `harmonics`, `numpy_primitives`, `content_identity`, `host_limits`, `available_cpus`, `timers`, `top`, `version` | nothing |
| `atmosphere` | state and wavelength to densities and optical coefficients | `components`, `density`, `slant_columns`, `iprt`, `usstd76`, `upper_air`, `spectral`, `ozone_temperature`, `minor_absorbers`, `rayleigh`, `air_wavelength`, `tropo_profile`, `tropo_mie`, `stratosphere`, `extinction` | foundation |
| `rays` | spherical ray segments, incoming-direction quadrature, column amounts | `shell_segments`, `incoming_quadrature`, `incoming_rings`, `zenith_interpolation`, `ray_columns`, `column_table`, `solar_refraction`, `observer_refraction` | foundation, atmosphere |
| `precompute` | reusable central processing unit (CPU) arrays and caches | `host_cache`, `column_cache`, `column_parallel`, `sun_parallel`, `ground_parallel`, `endpoint_identity` | foundation through rays |
| `backends` | transport and observation queries, arithmetic, spherical-harmonic (SH) layout, compile rules | `numpy_reference`, `arithmetic`, `sh_layout`, `flags`, `flags_env`, `device_profile`, `compile_cache`, `vram_budget`, `vram_trace`, `mlx_backend`, `mlx_ops`, `mlx_transport`, `mlx_warm`, `mlx_warm_kernels`, `mlx_query`, `mlx_query_kernel`, `kernel/`, `refracted.cu`, `native/`, `configs/` | foundation through precompute |
| `solve` | per-state solver assembly and source-field iteration | `configuration`, `build`, `bundle_queries`, `engine`, `engine_core`, `ray_geometry`, `ray_geometry_cpu`, `ray_geometry_parallel`, `source_solver`, `transport_launch`, `launch_budget`, `fast_transport`, `refracted_transport`, `sh_sidecar`, `source_iteration`, `ksplit`, `ksplit_plan`, `ksplit_tolerance`, `ground_sh`, `strato_sh_aux`, `layered_rayleigh`, `layered_observer`, `layered_rayleigh.cu` | foundation through backends |
| `outputs` | converged field to radiance tables, Stokes spectra, previews and archives | `radiance_table`, `stokes`, `quantized_table`, `pack_state`, `preview_functions` | foundation through solve |
| `nightsky` | post-processing airglow, zodiacal light and faint starlight for one time, place and direction (`docs/NIGHT_SKY.md`); no other layer imports it (`tests/test_layers.py`) | `floor`, `geometry` | foundation through outputs; uses `foundation` and `atmosphere` |
| `jobs` | single-state runner, queues, planner, caches and provenance records | `run_state`, `run_storage`, `pipeline`, `pipeline_execution`, `plan_queue`, `tables_from_sources`, `precompile`, `cache_store`, `walkthrough` | foundation through outputs |
| `checks` | numeric checks, provenance checks and test fixtures | `reference_checks`, `validate`, `validation_evidence`, `numerical_checks`, `solver_diagnostics`, `kernel_diagnostics`, `stratosphere_checks`, `testkit`, `reference_data/`, `fixtures/` | foundation through jobs |
| `asset_tools` | data-asset generators and minor-absorber preparation | `generate_density_profile`, `generate_upper_air`, `generate_minor_absorbers`, `generate_strato_optics`, `generate_tropo_optics`, `mie`, `iprt`, `prepare_minor_absorbers`, `strato_states` | all of them |

Folders group modules by primary responsibility, though some combine roles (e.g., `solve/source_solver.py` defines
`Kernel` for Compute Unified Device Architecture (CUDA) launches, and `solve/source_iteration.py` defines `Solver` for
iteration).

Every runner mode resolves state and settings from input assets via `solve/configuration.py::state_settings`.
`jobs/run_state.py` manages device admission, signing, leases and monitoring, passing host arrays and measured records to
`jobs/run_storage.py` for locked publication. Derived tables hold a shared lock on the source job through verification.

## 3. The walkthrough

```sh
python -m sosfuse2 walkthrough            # run the example and print the steps
python -m sosfuse2 walkthrough --write    # also write docs/WALKTHROUGH.md (in the current directory)
```

`jobs/walkthrough.py` executes a small offline reduced-grid NumPy solve in an empty temporary work root through the three
calls in section 4, printing inputs, array shapes, evaluation count and finite table outputs. The generated
`docs/WALKTHROUGH.md` pairs observed values with a fixed table mapping intermediate steps (density, sun path, optical
coefficients, cells, segments, columns, first scattering, transport) to their files and functions, and notes production
paths not exercised. Failed runs leave an existing document untouched.

## 4. The call spine

```
state + settings
  -> solve/build.py::create_configured           build the Solver for one state
  -> solve/source_iteration.py::Solver.solve     iterate the source field to convergence
  -> outputs/radiance_table.py::make_table       read the table rows from the converged field
```

`create_configured` binds the state to densities and optical coefficients (`atmosphere/density.py`,
`atmosphere/extinction.py`), ray and cell geometry (`solve/ray_geometry.py`), and `solve/source_solver.py::Kernel`. On
each iteration, `Solver.solve` calls `Solver.apply` for ground reflection and one scattering update; the first call runs
`Solver.initialize` for first scattering. Transport runs in `backends/numpy_reference.py::transport` on NumPy and in
`backends/kernel/` (via `Kernel`) on CUDA.

On the NumPy path, `solve/ray_geometry.py::TransientGeometry.evaluate` can dispatch transport to Apple silicon's
experimental MLX backend (`backends/mlx_backend.py::evaluate`), with observer and table queries routed to
`backends/mlx_backend.py::query` ([MLX coverage](ENVIRONMENT.md#experimental-mlx-transport-apple-silicon)).
`jobs/run_state.py::run` coordinates a single solve; `jobs/pipeline.py::run_queue` runs multiple states in child
processes. With `--persistent`, children send prepared states to one service process where
`jobs/pipeline_execution.py::ResidentService` admits them by device memory and serves each on its own thread.

CPU solver routines live in `rays/shell_segments.py`, `rays/incoming_quadrature.py`, `rays/incoming_rings.py`,
`rays/zenith_interpolation.py`, `atmosphere/extinction.py` and `solve/engine_core.py`. `solve/engine.py` builds a
per-state `EngineContext` binding only the inputs each routine reads, and `create()` returns `(solver, context,
settings)`. Access attributes directly (e.g., `context.b`, `context.Solver`); read-only dict-style indexing is
deprecated.

Separating optical coefficients from column and geometry producers prevents coefficient edits from invalidating geometry
caches. `solve/build.py::create_configured` and `atmosphere/tropo_profile.py::engine_hooks` inject the production grid,
spectrum, sun geometry, deferred ground preparation and two-layer aerosol profile into `create()` via keyword-only hooks.

## 5. Topics that cross layers

| Topic | Where it lives |
|---|---|
| Ray geometry | segments and grids in `rays/shell_segments.py`, columns in `rays/ray_columns.py`, endpoint arrays in `solve/ray_geometry.py`, CPU build in `solve/ray_geometry_cpu.py`, process pool in `solve/ray_geometry_parallel.py`, shared build rules in `precompute/endpoint_identity.py` |
| Stratosphere | optical layer in `atmosphere/stratosphere.py`, single-precision sidecar in `solve/strato_sh_aux.py`, checks in `checks/stratosphere_checks.py`, assets in `asset_tools/generate_strato_optics.py` and `asset_tools/strato_states.py` |
| Caches | prepared arrays in `precompute/host_cache.py`, column arrays in `precompute/column_cache.py`, profile tables in `atmosphere/slant_columns.py`, compiled kernels in `backends/compile_cache.py`, shared bake store in `jobs/cache_store.py` |
| Code and data identity | registered inputs in `foundation/dependencies.py::FILES`, output hashes in `foundation/content_identity.py::package_hashes`, baseline identity in `checks/reference_checks.py::code_identity` |
| CUDA launch | `Kernel`, constants and compiled programs in `solve/source_solver.py`, launch steps in `solve/transport_launch.py`, launch sizing in `solve/launch_budget.py`, direction tables and fast launch in `solve/fast_transport.py`, SH sidecars in `solve/sh_sidecar.py` |
| CUDA kernel source | sections, entry points, compile symbols and CPU-only checks in `docs/KERNEL.md`, kept in step with `backends/kernel/` by `tests/test_kernel_guide.py` |
| Split transport (KSPLIT) | host side in `solve/ksplit.py`, visitor plan in `solve/ksplit_plan.py`, tolerance in `solve/ksplit_tolerance.py`, record layout in `atmosphere/components.py` and `backends/kernel/` |
| Device memory | named estimates in `backends/vram_budget.py`, CuPy allocation diagnostics in `backends/vram_trace.py`, persistent admission in `jobs/pipeline_execution.py::ResidentService.admit` |
| Machine limits and parallel sizes | `foundation/host_limits.py`, `foundation/available_cpus.py`, `backends/device_profile.py`, `jobs/pipeline.py::cpu_budget` |
| Additional diagnostics | `checks/solver_diagnostics.py::probe_state`, `checks/kernel_diagnostics.py`, `checks/numerical_checks.py` |

Section 8 covers cache-key file registration; `backends/compile_cache.py::cache_key` and `jobs/cache_store.py` define
their own keys. The process-local memo in `atmosphere/slant_columns.py::tables` caches up to nine profiles (ground and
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
  `PackedCache(folder, workers=n)` sets a count explicitly. Its `build` method delegates to
  `solve/ray_geometry_parallel.py::build_cells`, where spawned workers compute cells while the parent writes them in
  order. Falling back to serial writing for an unsupported callback or fewer than two cells emits a `PHASE` event with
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

Inputs arrive from three sources: module command-line interface (CLI) flags (`--help`), signed state and settings files,
and environment variables for devices, caches and worker counts (`docs/ENVIRONMENT.md` documents layer, default and
precedence). `solve/configuration.py::kernel_settings` copies kernel variables into signed settings so queue, prefetch
and runner agree.

## 8. Moving or adding a file

Register every production file once in `foundation/dependencies.py::FILES`. An empty row (`'solve/example.py': {}`)
includes the module in package provenance and the reference-check code identity. If the file affects a cache, add its
scope to the row: ordered scopes take the next position, and the path-sorted shared sun table uses `shared_sun=True`
(e.g., `engine_source` adds the file to both engine fingerprint and cell key). After adding or moving a file, run from
the repository root:

```sh
python -m pytest -q src/sosfuse2/tests/test_ozone_temperature.py::test_03c_v4_fixed_provenance_lists src/sosfuse2/tests/test_identity_caches.py
```

When moving a file, rename its path in the fixed lists of
`tests/test_identity_caches.py::test_registered_source_order` while preserving position and column slots. Update imports
and child-process module names passed to `foundation/paths.py::module_command` in `jobs/pipeline.py`,
`jobs/plan_queue.py` and `checks/reference_checks.py`. Resolve package resources via `foundation/paths.py`, and list
CUDA parts in compilation order in `foundation/dependencies.py::CUDA_PARTS` (see `docs/KERNEL.md`).

Preserve recorded names (environment variables, phase events, provenance formats, result fields and the O₄ asset's
recorded generator module), and verify moves with `tests/test_layers.py`, `tests/test_names.py`,
`tests/test_entry_points.py`, `tests/test_structure_imports.py` and `tests/test_docs_pointers.py`.
