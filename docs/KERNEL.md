# The CUDA kernel source

The files in `backends/kernel/` form a Compute Unified Device Architecture (CUDA) source compiled into multiple programs by varying
preprocessor symbols and selecting one entry point by name. For refracted transport, `solve/refracted_transport.py`
appends `backends/refracted.cu` to that source before compilation; the guide tables below cover only the assembled source, called `kernel.cu` below.
Paths below are relative to `src/sosfuse2/` unless prefixed with `docs/`.

`kernel.cu` carries a top-of-file map, a `// ---- name ----` marker at each section start, and a comment above each
entry point. `tests/test_kernel_guide.py` generates those comments from the code and verifies the three tables below in
a source checkout (skipping in installed packages, which omit `docs/`). It verifies documentation consistency only, not
host logic:

- **Sections:** section numbers and names, every listed identifier's presence in its section, and the `Transport`
  struct paragraph (quoted names in indented-marker order and all listed identifiers in the section).
- **Entry points:** section number, sections used, exact set of host functions containing the entry-point name as a
  string constant, and presence of the name in each listed test.
- **Compile symbols:** every cell.

Because the map and entry-point comments inside `kernel.cu` depend only on `kernel.cu` (sections, preprocessor guards
and sections used), renaming or moving a host caller updates only this page. Editing any comment inside `kernel.cu`
changes its compilation cache key. Hand-written prose outside the checked tables and `Transport` paragraph is not tested;
if prose and code disagree, the code wins.

```sh
PYTHONPATH=src python tools/refresh_kernel_guide.py --write
python -m pytest -q src/sosfuse2/tests/test_kernel_guide.py
```

## Editing and locating source lines

Start with the map in `backends/kernel/configuration.cu`. The File column below gives paths relative to
`backends/kernel/`. Each file starts at a section marker except the first, which also carries the map.
`foundation/paths.py::kernel_bytes` joins the files in `foundation/dependencies.py::CUDA_PARTS` order without
inserting separators. Keep the final newline in each file. Macros remain visible in later parts. Close every
conditional in the file that opens it. Each transport part has its own `#ifndef LUT_ONLY` around the code following the section
header. Keep the lookup table builder and its input checks in `profiles.cu` available to LUT builds.

When CuPy reports an NVRTC error, `solve/transport_program.py::compile_entry` adds a traceback
note with package-relative file names and line numbers. The mapper checks the actual source
and program name on the [CuPy exception](https://github.com/cupy/cupy/blob/v13.6.0/cupy/cuda/compiler.py#L617-L636)
so it can account for [headers added before compilation](https://github.com/cupy/cupy/blob/v14.0.1/cupy/_core/core.pyx#L2338-L2356).
It skips unmatched diagnostics and input that differs from the current checkout.

For a line number in the assembled program before CuPy adds headers, pass the SH order
and combined-plane setting used for compilation. To find line 2400 in an order-16
build with the combined plane, run

```sh
python -c 'from sosfuse2.backends.cuda_source import kernel_location; print(kernel_location(2400, 16, True))'
```

The result is the package-relative path and one-based line in that file. Pass `refracted=True`
for programs with `backends/refracted.cu` appended. Generated definitions, separator lines and
positions outside the program raise `ValueError`.

When adding or moving a part, update `CUDA_PARTS` and keep one top-level section per file. The tuple supplies one row per part
in `FILES`. Package identity includes both the parts and the Python module that defines their order.
Run `tools/refresh_kernel_guide.py` with the test dependencies installed. It reports stale files and exits
with status 1 if changes are pending. Add `--write` to update the map, entry comments and tables.
The script keeps the selected identifiers by filename and test pointers by entry point. Edit those columns
by hand for new or renamed items, then run the guide and identity tests.

## Following a CUDA launch

Start at `solve/source_solver.py::Kernel.launch`. For straight rays it calls two
functions in `solve/transport_launch.py`. The first, `prepare`, binds the constants,
source field, boundary input and output arrays once. The second, `execute`, chooses a
layout and runs all the cells. A memory or launch-resource failure in an accelerated
pass can restart that step at cell zero with a smaller layout.

The phase selects the output. `backends/flags.py` supplies the same integer to
`K_PHASE` at compile time and to `phase_arg` at launch time.

| Python phase | CUDA value | Output consumed by the caller |
|---|---:|---|
| `MOMENTS` | 0 | Projected moments and flux per cell |
| `GROUND_FLUX` | 1 | Incident flux used to build the ground boundary |
| `QUERY` | 2 | Four Stokes components per ray, in input order |

Two other inputs vary independently. `first` selects the illumination source.
`has_boundary` records whether the caller supplied boundary radiance. The launcher
also binds a zero-filled array for an absent boundary, so the pointer alone cannot
tell the kernel which case applies.

## Editing a transport method

Use the Sections table to find the definition. The declarations and nested records live in
`transport.cu`. For a change inside a method, search for `Transport<Record>::` followed by its name.
For a signature change, edit the declaration and definition together. Keep the template parameter
list for the class before any method template parameters.

- Follow `sos_fused` and `run` in `transport_run.cu` to see which loop owns a ray.
- For a general ray, start with `trace_ray` in `transport_ray.cu`. The segment visitor in
  `ray_paths.cu` splits each path at active layer boundaries and skips empty edges. The general and
  slim paths share this traversal and the search for a ray's owner cell.
- Follow `integrate_piece` in `transport_segments.cu` to the corner blend in `transport_corners.cu`.
  `batched_panels.cu` defines the endpoint and midpoint mapping and carries optical depth
  forward across batches. Compare its weights with `backends/numpy_reference.py::SimpsonPrefix`.
- For specialized first light, read `FirstWave::shade` and `trace_fast_first_ray` together in
  `transport_first.cu`. For specialized warm rays, follow `sos_fast_slim` in `fast_consumer.cu`
  through the block, warp and ray records. Look in `fast_shading.cu` for tensor interpolation,
  `fast_interpolation.cu` for angular table reads and `fast_math.cu` for the arithmetic variants.
- For point rotation and interpolation weights, compare `point_frame`, `rotation_tensor` and
  `point_stencil` in `geometry.cu` with `backends/numpy_reference.py::sample`. Check the sample
  accessors when fields change.
- For dynamic shared memory, keep `SharedStorage` and `Transport<Record>::bind_shared` in
  `transport_cells.cu` in step with `backends/sh_layout.py::general_shared_bytes`.
  `tests/shared_layout.cpp` checks the offsets and alignment using the actual device methods on the CPU.
- For the SH projection, start at `sh_basis` in `samples.cu`. The general and tiled
  projectors share the column recurrence and the local normal weight. The tiled
  `fl_project` requests explicit fused multiply-adds even when contraction is disabled.
  `ProjectionRay` reads the block's row for `accumulate_round` and a published global
  row for `project_completed_cell`. Keep the publication fences with their ticket counters.
- For a kernel parameter change, compare the signature with the named arguments in
  `solve/transport_arguments.py`. Check the full launch, a subset of cells and a split launch.
  `tests/test_transport_arguments.py` compares the Python argument names and scalar types with
  preprocessed CUDA declarations. `tests/test_fused_host.py` forwards the actual
  `Kernel.launch` arguments to the compiled entry points on the CPU. It compares
  two chunks with NumPy for each path. The general kernel `sos_fused` handles a
  first-order query, first-order ray ranges followed by `fl_project`, and warm
  split-cell moments. The fast paths prepare the inputs to `sos_fast_slim` in two ways.
  - Direct evaluation starts from `vp_c0cp_chunk` point records. For a sparse
    query, `sh_query_ray` contracts the source at each corner. For moments,
    `solve/ksplit_plan.py` launches the counting sort in `backends/visitor_plan.cu`.
    The producer reads the visiting rays and the basis from `sos_vprod_y`.
    Finally `sos_slim_proj` projects the radiance.
  - Angular interpolation uses `sh_direction_table`. For a table query,
    `query_owners` first identifies the source rows touched by the rays.
    The warm moment test uses 55 rays per cell to trigger the table and
    projects the resulting radiance with `sh_project`.

### Following a refracted ray

`solve/refracted_transport.py::ray_source` appends `backends/refracted.cu`. Start at
`refracted_rays`, where each thread owns a single wavelength of a ray. In a 15-wavelength
launch, each half-warp handles one ray and its last lane is inactive. Straight intervals can
share geometry. A curved viewing path uses wavelength-specific knots throughout.

1. For first light, `refr_first_segment` bounds the solar limb over the interval. When a bound
   is inconclusive, the group probes in sixteenths. Each lane solves its own crossings with
   `refr_find_root`. Sharing resumes only on an interval common to every participating lane.
2. `refr_segment` integrates one interval. `RefrDepth` carries the Simpson prefix to its last
   endpoint. Dark intervals on direct-only rays still attenuate later light.
3. `refr_point` uses the common point frame and profile. `refr_direct` projects the bent beam
   and adds ground light. `refr_corners` interpolates the source and `RefrHarmonics` contracts
   separate or density-weighted SH coefficients in the same degree order.

The solar beam tables start in `rays/solar_refraction.py::build`. For a given wavelength,
`_outward_paths` integrates the bending angle and constituent columns from each shell
to space. `_family` joins the upward and downward branches at the tangent. In
`_sample_zeniths` the dilution stays linear while a bounded cubic interpolates the other
fields. `tests/test_direct_table_horizon.py` compares the result with a fine ray integral.

On the host, `solve/refracted_transport.py::_Rays.arguments` joins the launch
window, geometry, viewing classes and medium in declaration order. The class
index belongs to the full set of knots. Only the output and the crossing counts
start at the current ray window. `tests/test_refracted_launch.py` checks these
indices against the preprocessed declaration and exercises split windows on the CPU.
`_project_direct` and `solve/ray_launch.py` use the same `projection_arguments`
for `fl_project`.

## How the file is compiled

Hand-written summary:

- `backends/cuda_source.py::kernel_source` returns `kernel.cu` and prepends `#define SH_L` and `#define SH_COMBINE` when
  requested (where `SH` denotes spherical harmonics).
- In `solve/transport_program.py`, `CompileTarget` holds the harmonic order, physical flags,
  profile grid and deterministic setting. It shares source text across passes with the same
  order and combined-plane setting. `TransportProgram.select` combines this target with
  a pass, split variant and arithmetic flags. Its `key` and `attribute_name` distinguish
  the profile grid, harmonic order and arithmetic.
  `solve/source_solver.py::Kernel.transport_spec` supplies the live solver settings.
  `Kernel.raw_kernel` compiles `sos_fused` and retains the source and options. `Kernel.fl_project_kernel`,
  `solve/ksplit.py::KsplitMixin.vprod_kernels`, `solve/ksplit.py::KsplitMixin.slim_proj_kernel` and
  `solve/fast_transport.py::FastTransportMixin.table_kernel` compile additional entry points from that retained source
  and option set.
- `solve/fast_transport.py::_fast_entries` lists the functions needed by each producer.
  `FastTransportMixin.fast_vprod_kernels` compiles them from one source and option
  pair per layout. It checks current free memory even on cache hits.
  `solve/transport_launch.py::_prepare_fast_transport` returns a `FastPlan` with
  the proposed producer, resident arrays and cell ranges. `_compile_fast_pass`
  updates the ranges once the driver's local memory estimate is known.
  `Kernel.launch` retries a resource failure from the first cell. Warm iteration
  can switch from an angular table to direct sums. A failed fast query falls
  back to the general kernel.
- `Kernel.strato_lut_kernel` compiles the stratospheric look-up table (LUT) builder
  `strato_lut_build` from `CompileTarget.strato_lut_program`.
- `backends/sh_layout.py::FastTransport.select` chooses a transport layout role (`none`, `warm` or `first`); `none`
  emits no layout symbol from `FastTransport.defines`.
- `solve/transport_arguments.py::_source_sidecar` selects one plane, two separate
  planes or the density-weighted combination. In `backends/sh_layout.py`,
  `pack_planes` writes consecutive planes with a padded mode dimension. Paired
  layouts put neighboring wavelengths in a `float2`. `pack_waves` keeps the wavelength
  dimension contiguous for fast transport. Both leave unused lanes zero.
- In `jobs/precompile.py`, `resolve_inputs` uses the runner's settings validator. `compile_specs`
  selects jobs using the same `backends/flags.py::ksplit_request` as the solver. Each worker calls
  `_compile` to populate the cache via `Kernel.raw_kernel`, `Kernel.strato_lut_kernel`,
  `Kernel.fl_project_kernel`, `KsplitMixin.vprod_kernels` and `KsplitMixin.slim_proj_kernel`.
  Fast producers and refracted rays compile on first use.
- In `solve/transport_launch.py`, `_allocate_transport_outputs` allocates the full moment array for phase 0 and a
  single-element array for other phases; `_dispatch_transport` labels stages `launch_first` (first scattering),
  `launch_ground` (phase 1), `launch_query` (phase 2) and `launch_warm` (all other warm launches).

The "Compiled when" line above each entry point in `kernel.cu` (generated by `test_kernel_guide.py`) specifies which
entry points exist under a given set of preprocessor definitions.

## Sections

Section numbers reflect file order and shift when sections are added; refer to sections by name.

| No. | Section | Names that occur there (a selection) | File |
|---|---|---|---|
| 1 | Compile-time configuration | `NCOMP`, `SLIM_ON`, `PROD_ON`, `REC_ON`, `FW`, `SH_L`, `K`, `SRC_ROWS`, `NMOM`, `KPAD`, `ACC_IN_GLOBAL`, `LPT_ACTIVE`, `SPLIT_ACTIVE`, `GF_ON`, `FL_SPLIT_ON`, `SECTION_BEGIN`, `SECTION_END`, `LMTable`, `ProfilePolicy` | `configuration.cu` |
| 2 | Scalar helpers, profile grid and phase tables | `clip`, `search`, `PROFILE_N`, `support_extended`, `outside_support`, `profile_value`, `aerosol_two_layer`, `ix`, `hg`, `strato_phase_node`, `strato_lut_build`, `PhaseKnot`, `mie_phase`, `kah`, `layer_live` | `profiles.cu` |
| 3 | Sample records and SH basis | `ProjectionSum`, `PointData`, `Sample`, `projection_column`, `sh_basis`, `projection_cosines`, `ground_weight`, `ProjectionRay` | `samples.cu` |
| 4 | Profile evaluation and optical-depth integration | `ProfileParams`, `ExtinctionParams`, `RayGeometry`, `PathEdge`, `PathSegment`, `path_point`, `path_cell`, `solar_coordinate`, `profile_at`, `extinction_at`, `beta_at`, `simpson_piece` | `optical_depth.cu` |
| 5 | Ray and segment traversal | `cell_for_ray`, `warp_cell_for_ray`, `RaySegments`, `visit` | `ray_paths.cu` |
| 6 | Quadrature point geometry | `point_stencil`, `rotation_tensor`, `point_frame`, `point_profile`, `solar_columns`, `point`, `point_warm`, `SlimFrame`, `point_slim`, `point_first`, `point_m2` | `geometry.cu` |
| 7 | Query owner cells and ground direction tables | `query_owners`, `HgPhase`, `build_hg_table`, `hg_filter_line`, `hg_prefilter`, `HgSpline`, `ground_hg_at`, `HG_TABLE_ON` | `direction_tables.cu` |
| 8 | Transport policy | `TransportPolicy` | `policy.cu` |
| 9 | Quadrature nodes and corner SH contraction | `quadrature_node`, `evaluate_point`, `warm_sh_pair`, `contract_corner`, `contract_corner_paired`, `reduce_scatter_corner`, `reuse_corner` | `quadrature.cu` |
| 10 | Ground phase sums | `tropo_phase`, `tropo_pair`, `ground_cubic`, `ground_sh_sums`, `sum_ground_group`, `gf_sums` | `ground.cu` |
| 11 | Sample views | `SelectType`, `FullSampleView`, `CompactSampleViewBase`, `SampleLane`, `LayerMask` | `sample_views.cu` |
| 12 | Batched Simpson panels | `EndpointProfiles`, `endpoint_profiles`, `PanelSample`, `PanelBounds`, `panel_bounds`, `PairedPrefix`, `accumulate_pair` | `batched_panels.cu` |
| 13 | Fused transport | `ColumnRecord`, `RayFrame`, `TransportInputs`, `Transport`, `RayOrder`, `RayState`, `SampleScratch`, `SharedViews` | `transport.cu` |
| 14 | Ray setup and record access | `column_record`, `aerosol_record`, `sample_view`, `trace_ray`, `initialize_wave`, `initialize_source`, `first_source` | `transport_ray.cu` |
| 15 | Ground and boundary contributions | `ground_lookup`, `tropo_ground`, `strato_ground`, `fused_ground`, `first_light_ground`, `boundary_and_query` | `transport_ground.cu` |
| 16 | Corner shading and cache reuse | `reuse_neighbor`, `reuse_neighbors`, `reduce_corner_wave`, `add_corner`, `shade_warm_corners`, `corner_aerosol`, `shade_corners` | `transport_corners.cu` |
| 17 | Segment integration and sample accumulation | `column_depth`, `attenuate_sample`, `consume_sample`, `integrate_warm_batch`, `integrate_piece`, `integrate_segments` | `transport_segments.cu` |
| 18 | Cell storage, scheduling and projection | `SharedStorage`, `select_cell`, `initialize_layers`, `bind_shared`, `initialize_outputs`, `schedule_window`, `ordered_ray`, `project_completed_cell`, `publish_ray` | `transport_cells.cu` |
| 19 | Fast first-light integration | `FirstGround`, `first_ground_sum`, `first_ground_table`, `FirstWave`, `trace_fast_first_ray` | `transport_first.cu` |
| 20 | Fused launch and cell loops | `trace_queued_rays`, `accumulate_round`, `trace_cell_rays`, `finish_split_cell`, `finish_cell`, `run`, `sos_fused` | `transport_run.cu` |
| 21 | Ray projection | `projection_radiance`, `fl_project`, `AngularProjection`, `sh_project` | `projection.cu` |
| 22 | Column-record aerosol producer | `vp_copy4`, `vp_copy8`, `vp_copy_wait`, `vp_fill`, `sos_vprod_y`, `vp_record`, `vp_load_coefficients`, `vp_contract`, `vp_publish_records`, `sos_vprod` | `aerosol.cu` |
| 23 | Fast warm producers | `sh_coefficient`, `sh_query_ray`, `vp_c0cp_chunk`, `vp_load_plane`, `vp_contract_pair`, `vp_record_pair`, `vp_publish_pairs`, `sos_vprod_direct`, `sh_direction_table` | `fast_transport.cu` |
| 24 | Fast warm profile and trace arithmetic | `FastProfileParams`, `slim_profile`, `slim_logf`, `slim_expf_neg`, `SplitLog`, `TraceBlend`, `SlimSource` | `fast_math.cu` |
| 25 | Angular interpolation for warm rays | `ShSpline`, `ShFootprint`, `sh_footprint`, `sh_spline_row`, `sh_corners` | `fast_interpolation.cu` |
| 26 | Warm tensor interpolation | `SlimGrid`, `mix_slim`, `slim_dot`, `slim_moments`, `shade_slim` | `fast_shading.cu` |
| 27 | Fast warm ray consumer | `SlimBlock`, `SlimWarp`, `SlimRay`, `sos_fast_slim` | `fast_consumer.cu` |
| 28 | Chunk projection | `sos_slim_proj` | `chunk_projection.cu` |

Parts of the `Transport` struct in declaration order begin with record accessors and `sample_view`, followed by
"Ground sums of one sample" (`ground_lookup`, `tropo_ground`, `strato_ground`, `fused_ground`, `first_light_ground`),
"Boundary light and query output" (`boundary_and_query`), "Ray state, ray tracing and source start" (`RayState`,
`trace_ray`, `initialize_wave`, `initialize_source`), "Corner shading" (`reuse_neighbors`, `add_corner`, `shade_corners`),
"Attenuation, accumulation and segment integration" (`column_depth`, `consume_sample`, `integrate_piece`, `integrate_segments`),
"Cell selection and shared memory" (`select_cell`, `initialize_layers`, `bind_shared`, `initialize_outputs`),
"Ray order, cell projection and ray publication" (`schedule_window`, `ordered_ray`, `project_completed_cell`,
`publish_ray`), "Fast first-light ray" (`trace_fast_first_ray`) and "Cell loops and run"
(`trace_queued_rays`, `accumulate_round`, `trace_cell_rays`, `finish_split_cell`, `finish_cell`, `run`).

## Entry points

"Uses sections" lists earlier sections referenced by name across all preprocessor branches (an approximation: it can list a section too many and does not follow
a name the section also defines itself, such as an overload). "Host functions" lists every host function holding the entry-point name as a
string literal. The first four columns are generated; the fifth is hand-curated and verified to reference the name.

| Entry point | Section | Uses sections | Host functions | Tests that name it |
|---|---|---|---|---|
| `strato_lut_build` | 2 | 1 | `jobs/precompile.py::_compile`, `jobs/precompile.py::compile_specs`, `solve/source_solver.py::Kernel.strato_lut_kernel` | `tests/test_minor_absorber_spectra.py`, `tests/test_kernel_config.py` |
| `query_owners` | 7 | 1 2 4 6 | `solve/fast_transport.py::FastTransportMixin.prepare_hg_table`, `solve/fast_transport.py::FastTransportMixin.query_owners`, `solve/fast_transport.py::_FastPass._direction_table`, `solve/fast_transport.py::_fast_entries` | `tests/test_sh_footprint.py`, `tests/test_fused_host.py`, `tests/fused_host.cpp` |
| `hg_direction_table` | 7 | 1 2 4 6 | `solve/fast_transport.py::FastTransportMixin.prepare_hg_table` | `tests/first_ray.cpp` |
| `hg_bspline_prefilter` | 7 | 1 2 4 6 | `solve/fast_transport.py::FastTransportMixin.prepare_hg_table` | `tests/first_ray.cpp` |
| `hg_strato_direction_table` | 7 | 1 2 4 6 | `solve/fast_transport.py::FastTransportMixin.prepare_hg_table` | `tests/first_ray.cpp` |
| `hg_strato_bspline_prefilter` | 7 | 1 2 4 6 | `solve/fast_transport.py::FastTransportMixin.prepare_hg_table` | `tests/first_ray.cpp` |
| `sos_fused` | 20 | 1 3 4 5 8 13 14 18 19 | `solve/source_solver.py::Kernel.raw_kernel` | `tests/test_fused_host.py`, `tests/fused_host.cpp` |
| `fl_project` | 21 | 1 2 3 | `jobs/precompile.py::_compile`, `jobs/precompile.py::compile_specs`, `solve/source_solver.py::Kernel.fl_project_kernel` | `tests/test_fused_host.py`, `tests/fused_host.cpp`, `tests/test_projection_batches.py`, `tests/test_r17_port.py`, `tests/test_review_fixes.py` |
| `sh_project` | 21 | 1 2 3 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::_FastPass._project`, `solve/fast_transport.py::_fast_entries` | `tests/test_projection_batches.py`, `tests/test_fused_host.py`, `tests/fused_host.cpp` |
| `sos_vprod_y` | 22 | 1 2 3 8 | `solve/fast_transport.py::_FastPass._allocate`, `solve/fast_transport.py::_FastPass._produce`, `solve/fast_transport.py::_fast_entries`, `solve/ksplit.py::KsplitMixin.vprod_kernels` | `tests/test_profile_step.py`, `tests/test_fused_host.py`, `tests/fused_host.cpp` |
| `sos_vprod` | 22 | 1 2 3 8 | `solve/ksplit.py::KsplitMixin.vprod_kernels` | `tests/test_profile_step.py` |
| `sh_query_ray` | 23 | 1 2 3 4 5 8 9 11 22 | `solve/fast_transport.py::_FastPass._allocate`, `solve/fast_transport.py::_FastPass._execute`, `solve/fast_transport.py::_FastPass._produce`, `solve/fast_transport.py::_fast_entries` | `tests/test_fused_host.py`, `tests/fused_host.cpp` |
| `vp_c0cp_chunk` | 23 | 1 2 3 4 5 8 9 11 22 | `solve/fast_transport.py::_FastPass._allocate`, `solve/fast_transport.py::_FastPass._point_records`, `solve/fast_transport.py::_fast_entries` | `tests/test_direct_cells.py`, `tests/test_fused_host.py`, `tests/fused_host.cpp` |
| `sos_vprod_direct` | 23 | 1 2 3 4 5 8 9 11 22 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::_FastPass._produce`, `solve/fast_transport.py::_fast_entries` | `tests/test_fast_transport.py`, `tests/test_fused_host.py`, `tests/fused_host.cpp` |
| `sh_direction_table` | 23 | 1 2 3 4 5 8 9 11 22 | `solve/fast_transport.py::_FastPass._direction_table`, `solve/fast_transport.py::_fast_entries` | `tests/test_fused_host.py`, `tests/fused_host.cpp` |
| `sos_fast_slim` | 27 | 1 2 4 5 6 11 12 24 25 26 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::_FastPass._integrate`, `solve/fast_transport.py::_fast_entries` | `tests/test_fast_transport.py`, `tests/warm_ray.cpp`, `tests/test_fused_host.py`, `tests/fused_host.cpp` |
| `sos_slim_proj` | 28 | 1 3 21 | `solve/fast_transport.py::_FastPass._project`, `solve/fast_transport.py::_fast_entries`, `solve/ksplit.py::KsplitMixin.slim_proj_kernel` | `tests/test_projection_batches.py`, `tests/test_profile_step.py`, `tests/test_fused_host.py`, `tests/fused_host.cpp` |

Some launch sites call a compiled kernel through a variable. In `solve/transport_launch.py`,
`_launch_cell_ranges` runs `sos_fused` over one or more cell ranges. In `solve/ray_launch.py`,
`_launch_ray_ranges` runs `sos_fused` over a span of rays and `_project_ray_ranges` runs
`fl_project` after the span is complete. The split path uses `KsplitMixin.ksplit_cells` and
`KsplitMixin.slim_rays` for `sos_fused`, `solve/ksplit_execution.py::VisitorPass._produce`
for `sos_vprod_y` or `sos_vprod` and `KsplitMixin.slim_proj` for `sos_slim_proj`.

## Compile symbols

Every external preprocessor symbol reaching `kernel.cu` (entire table generated and checked):

- **Set by (pointers):** sites in `solve/`, `backends/` and `foundation/` with literal `-D` or `#define` strings.
- **Set by (flag list):** lists in `backends/flags.py` whose entries host code joins with `-D` at run time.
- **no host code:** neither of the above.
- **Default in the file:** `#define` value inside the symbol's `#ifndef` guard.
- **Sections:** sections naming the symbol (`none` if unused in code).

| Symbol | Set by | Default in the file | Sections |
|---|---|---|---|
| `AEROSOL_2L` | flag list: `backends/flags.py::KERNEL_FLAGS` | none | 1 |
| `AIR_END_KM` | `foundation/top.py::Domain.defines` | `TOP_KM` | 2 |
| `EXP_SECTION_CLOCKS` | flag list: `backends/flags.py::KERNEL_FLAGS` | none | 1 8 13 20 |
| `FAST_BATCH` | `backends/sh_layout.py::FastTransport.defines` | `1` | 1 8 12 18 19 27 |
| `FAST_FIRST` | `backends/sh_layout.py::FastTransport.defines` | none | 1 7 8 |
| `FAST_THREADS` | `backends/sh_layout.py::FastTransport.defines` | none | 7 12 23 27 28 |
| `FAST_VPROD_ON` | `backends/sh_layout.py::FastTransport.defines` | none | 1 12 21 22 23 24 25 26 27 28 |
| `FAST_WARM` | `backends/sh_layout.py::FastTransport.defines` | none | 1 8 |
| `FAST_WAVE_STRIDE` | `backends/sh_layout.py::FastTransport.defines` | `(2 * ((FW + 1) / 2))` | 1 7 9 23 25 26 27 |
| `FW` | `solve/transport_program.py::CompileTarget.strato_lut_program`, `solve/transport_program.py::CompileTarget.transport_options` | `15` | 1 2 4 7 8 9 10 11 14 15 16 17 18 19 20 21 22 23 26 27 28 |
| `GFG` | no host code | `8` | 1 10 |
| `GROUND_SH_GRID` | `solve/transport_program.py::CompileTarget.transport_program` | none | 10 |
| `GROUND_SH_L` | `solve/transport_program.py::CompileTarget.transport_program` | none | 2 8 10 |
| `HG_ANGLE_BINS` | `backends/sh_layout.py::FastTransport.defines` | none | 7 19 |
| `K_BOUNDARY` | `solve/transport_program.py::CompileTarget.transport_options` | none | 13 27 |
| `K_FIRST` | `solve/transport_program.py::CompileTarget.transport_options` | none | 1 8 13 14 22 28 |
| `K_PHASE` | `solve/transport_program.py::CompileTarget.transport_options` | none | 1 7 8 13 14 15 23 25 26 28 |
| `LAUNCH_RAY_LIMIT` | `solve/transport_program.py::CompileTarget.transport_program` | none | 1 8 21 |
| `LAYERED_AIR` | flag list: `backends/flags.py::KERNEL_FLAGS` | none | 1 4 5 6 16 17 24 26 27 |
| `LOWER_END_KM` | `foundation/top.py::Domain.defines` | `TOP_KM` | 2 |
| `LUT_ONLY` | flag list: `backends/flags.py::resolve_config` (role lut) | none | 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 |
| `PROD` | flag list: `backends/flags.py::KSPLIT_VARIANTS` (prod) | none | 1 |
| `PROFILE_INV` | `foundation/top.py::profile_kernel_defines` | `2.f` | 2 |
| `PROFILE_LAST` | `foundation/top.py::profile_kernel_defines` | `159` | 2 4 24 |
| `PROFILE_N` | `foundation/top.py::profile_kernel_defines` | `161` | 2 |
| `RECORD` | flag list: `backends/flags.py::KSPLIT_VARIANTS` (record) | none | 1 |
| `SH_ANGLE_BINS` | `backends/sh_layout.py::FastTransport.defines` | none | 1 6 7 21 23 25 26 27 |
| `SH_COMBINE` | `backends/cuda_source.py::kernel_source` | none | 1 8 |
| `SH_L` | `backends/cuda_source.py::kernel_source` | `32` | 1 3 9 16 18 21 22 23 |
| `SH_SPLINE_TAPS` | `backends/sh_layout.py::FastTransport.defines` | none | 25 |
| `SINV` | flag list: `backends/flags.py::KSPLIT_VARIANTS` (record, prod, slim, slimray, slimdump) | none | 1 8 20 22 28 |
| `SKIP_TAU` | no host code | `1e-7f` | 1 11 22 23 |
| `SLIM` | flag list: `backends/flags.py::KSPLIT_VARIANTS` (slim, slimray, slimdump) | none | 1 |
| `SLIM_RAYDUMP` | flag list: `backends/flags.py::KSPLIT_VARIANTS` (slimdump) | none | 8 28 |
| `SLIM_RAYS` | flag list: `backends/flags.py::KSPLIT_VARIANTS` (slimray) | none | 1 8 28 |
| `SOSFUSE2_DETERMINISTIC` | `solve/transport_program.py::CompileTarget.strato_lut_program`, `solve/transport_program.py::CompileTarget.transport_options` | none | none |
| `SOSFUSE2_FASTMATH` | flag list: `backends/flags.py::STAGE1_FLAGS` | none | 1 |
| `STRATO` | flag list: `backends/flags.py::KERNEL_FLAGS`; `backends/flags.py::resolve_config` (role lut) | none | 1 2 3 6 7 10 12 17 19 20 22 23 27 |
| `TOP_KM` | `foundation/top.py::profile_kernel_defines` | `80.f` | 2 4 |
| `TROPO_MIE` | flag list: `backends/flags.py::KERNEL_FLAGS` | none | 1 2 7 10 |
| `VP_PAIR_LANES` | `backends/sh_layout.py::FastTransport.defines` | none | 23 |
| `VP_STAGE_PLANE` | `backends/sh_layout.py::FastTransport.defines` | none | 23 |
| `VP_VISITOR_TILE` | `backends/sh_layout.py::FastTransport.defines` | none | 23 |
| `WARM_RAYSPLIT` | flag list: `backends/flags.py::KERNEL_FLAGS`; `backends/flags.py::KSPLIT_VARIANTS` (slimray) | none | 1 8 |
| `__CUDA_ARCH__` | no host code | none | 1 6 22 |

Hand-written notes:

- `solve/transport_program.py::CompileTarget.transport_options` and `CompileTarget.strato_lut_program` format flags with `-D`.
  `Kernel.setup` gets state-driven flags (`STRATO`, `TROPO_MIE`, `AEROSOL_2L`, `LAYERED_AIR`)
  from `solve/transport_constants.py::_state_features`. `Kernel.raw_kernel` appends
  `KSPLIT_VARIANTS` entries for split variants.
- `solve/engine.py` (`RIG_THREADS`) and `solve/ksplit_plan.py` (`SOSFUSE2_DETERMINISTIC`) define symbols for
  other compiled sources and are excluded here.
- `backends/configs/C3.json` and `backends/configs/C3_nostrato.json` both leave `kernel_flags` empty.

## CUDA programs built separately

| Program | Host entry point | Device code |
|---|---|---|
| Group point corners by cell, then ray and block | `solve/ksplit_plan.py::_PlanBuilder` | `backends/visitor_plan.cu` |
| Reduce squared source residuals and flag nonfinite values | `solve/source_iteration.py::_device_source_metrics` | `backends/source_metrics.cu` |
| Layered Rayleigh scattering | `solve/layered_rayleigh.py` | `solve/layered_rayleigh.cu` |
| Transport along curved rays | `solve/refracted_transport.py::ray_source` | `backends/refracted.cu`, assembled with shared transport code |

## Checks

Hand-written pointers to checks that read `kernel.cu` (see `docs/CHECKS.md` for full execution rules).

Without a CUDA device:

- `python -m pytest -q src/sosfuse2/tests/test_kernel_guide.py` validates this page against `kernel.cu`.
- `tests/test_r17_port.py` (`-k production_and_new_flags_parse`), `tests/test_kernel_static.py` and
  `tests/test_fast_transport.py` preprocess and parse selected flag combinations with `clang++` (not exhaustive).
- `python -m sosfuse2.tests.test_r17_port --print-main-digest <file>` hashes preprocessed tokens of `cases` (insensitive
  to comments and whitespace; covers only flag names, `FW`, `K_FIRST`, `K_PHASE`, `K_BOUNDARY` and `LAUNCH_RAY_LIMIT`).
- `tests/test_transport_fp32.py`, `tests/test_transport_stages.py`, `tests/test_kernel_support.py`,
  `tests/test_density_order.py`, `tests/test_direct_cells.py`, `tests/test_ksplit_host.py`,
  `tests/test_fused_host.py` and
  `tests/test_fast_transport.py` compile CUDA routines for the CPU with `clang++` and run them.
  The C++ test drivers include the assembled source from a temporary directory.
  `tests/cuda_host.py` selects the compiler flags. `tests/cuda_stub.h` defines the types used for
  syntax checks, including [CUDA vector alignment](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#built-in-vector-types).
  Use `tests/cuda_scalar.h` for independent calculations on one lane. Use `tests/cuda_warp.h`
  for shuffles, votes and barriers across the threads of a full or partial warp.
  `tests/cuda_block.h` runs multiple warps with shared storage and block barriers.
  `tests/cuda_launch.h` forwards Python's positional arguments using the parameter types
  of each CUDA entry point. `tests/test_fused_host.py` checks both the shared-memory
  allocation and complete first-light, warm and fast dispatches against NumPy.
  The warp tests cover first light, direction tables, slim integration and the refracted limb crossings in
  `tests/test_solar_refraction.py`. The CPU drivers run blocks serially. Use a GPU
  to check inter-block scheduling, device intrinsics and execution time.
- The separate shell solver in `solve/layered_rayleigh.py` computes complete-ray batches
  with `_ray_batches`. `_Transport.scatter` calls `layered_transport` for each batch,
  then reduces the ray rows by height. `tests/test_layered_transport.py` exercises the
  32- and 64-thread paths and compares the first order with an analytic azimuth integral.
  `tests/test_layered_observer.py` checks individual rays and solar chords.
- `tests/test_split_launch.py` runs both visitor sort paths and the residual reduction on host arrays
  with `tests/cuda_auxiliary.cpp`. It checks column recording, plan storage and chunk execution separately.
- `tests/test_projection_batches.py` runs `fl_project`, `sh_project` and `sos_slim_proj` on
  the CPU with a full block of threads. It compares all moments and fluxes with FP64
  sums across individual rays. `tests/projection_cell.cpp` runs one-warp cells through
  `Transport::run`, including sorted and split work, with a known boundary source.
  It checks the numerical result and ticket counts. GPU scheduling and cross-block
  memory visibility still require a device. The same module checks GPU repeatability with CuPy. One test in `tests/test_sh_footprint.py` also needs CuPy.

With a CUDA device (`docs/CHECKS.md`, section 2):

- `python -B -m sosfuse2.checks.reference_checks --all --out <dir>`: its `G-P` check compares CUDA outputs against stored NumPy
  baselines in `checks/reference_data/baselines/` without re-running NumPy.
- `python -B -m pytest -q -rs --pyargs sosfuse2.tests.test_upper_air sosfuse2.tests.test_option_combinations` compares
  CUDA against live NumPy at relative tolerance `rtol=1e-3` (verify in `-rs` output that CUDA cases ran).

The NumPy path never executes `kernel.cu` (`tests/cpu_replay.py`). Model-formula changes belong in both `kernel.cu` and
`backends/numpy_reference.py`, and updating stored `G-P` baselines requires maintainer approval (see the baselines and
anchors row of `AGENTS.md`). Implementation-only changes (summation order, lane mapping, record layout, transport path)
are judged against existing references and tolerances (`docs/CHECKS.md`). Because `tests/test_density_order.py` compares
host-compiled kernel code against operation-matched NumPy code, run the host-compiled tests after either kind of edit.

### Optional offline CUDA compilation

From a checkout installed with the test extra, run `python tools/check_cuda.py --list` to see the
available programs. On Linux x86-64 the following commands install the compiler and its Python
bindings and compile a selection without a CUDA device.

```sh
python -m pip install "cuda-bindings>=12.9,<13" "nvidia-cuda-nvrtc-cu12>=12.8,<13"
python tools/check_cuda.py --arch sm_80 first direct refracted-warm
python tools/check_cuda.py --arch sm_89 --resources angular angular-narrow angular-wide
python tools/check_cuda.py --arch sm_89 --jobs 4 --verbose
```

Omit the case names to compile all variants in the tool. Pick a real SM architecture supported
by the installed NVRTC. Each case supplies its own `CompileTarget`, independent of runner
environment variables and device profiles. The tool uses the production source and option builders, requests a
device binary (cubin), checks its size and maps diagnostics to the individual source files.
It also applies the CUDA 12 NVRTC execution-space and flush-to-zero defaults used by
[CuPy 13.6](https://github.com/cupy/cupy/blob/v13.6.0/cupy/cuda/compiler.py) and
[CuPy 14.0.1](https://github.com/cupy/cupy/blob/v14.0.1/cupy/cuda/compiler.py).
Use `--resources` for the assembler's per-kernel register counts, shared memory, stack and
spill bytes. Compare reports for the same architecture, options and compiler version.
It exits with a nonzero status on failure. This catches device compiler and assembler errors.
Numerical comparisons, resource limits at launch and synchronization on hardware still need
the GPU checks above.

## Changing a profile or extinction formula

Hand-written, non-exhaustive inventory of duplicated profile and extinction sites (a model change under `docs/MODEL.md`).
Repeat the searches below and confirm with the maintainer before relying on this list:

- **`kernel.cu` (single-height profile):** both `profile_at` definitions (sections "Profile evaluation and optical-depth
  integration" and "Fast warm profile and trace arithmetic") and `profile_value`.
- **`kernel.cu` (extinction sums):** `extinction_at`, plus inlined sums in `transport_first.cu` (`FirstWave::extinction`)
  and `fast_consumer.cu` (`SlimBlock::extinction`).
- **`kernel.cu` (coefficients × columns):** `boundary_and_query`, `initialize_wave`, `column_depth`,
  `FirstWave::shade`, `SlimRay::boundary`. Both `point` and `point_first` call `solar_columns`.
- **NumPy reference:** `backends/numpy_reference.py::profile_at`, `strato_profile`, `extinction_profile` and
  `sun_columns`.
- **Host solar-column table:** `rays/shell_segments.py::profiles` holds its own profile formulas;
  `precompute/host_cache.py::corrected_sun` and `solve/engine.py::EngineContext.prepare_cached_profile` install the
  table; `solve/source_solver.py::Kernel.setup` passes the same `sun_col` array to both NumPy and CUDA, so comparing the
  two backends does not test `sun_col`.
- **Host end columns:** `solve/source_solver.py::Kernel.density_end_columns` and `Kernel.strato_end_columns`
  call `solve/bundle_columns.py::end_columns`. The serial and parallel quadrature paths share
  `precompute/column_parallel.py::column_chunks`.
- **Homogeneous air shells (`-DLAYERED_AIR`, `atmosphere/profile_inputs.py::with_layers`):** `kernel.cu` `LayerWalk` divides
  each ray into pieces in `RaySegments::visit` for both `integrate_segments` and `sos_fast_slim`. The function
  `profile_at` returns the air of the current piece. In `point`, `layer_sun_column` replaces the solar-column table
  for air. The
  warm source takes the air of the emitting point instead of the node density `hr`. The walk takes the start shell,
  the first boundary above the tangent height with its distance above that height, and the length of the first piece
  from three extra floats per ray in `RayGeometry`: `solve/launch_budget.py::LaunchBudgetMixin.layer_rays` computes them in FP64
  (`solve/ray_bundle.py::layer_paths`) and widens the bundle's ray constants before the launch. The shell lengths
  are differences of half chords from that distance, never roots of an FP32 discriminant, and a ray that the host
  ends on the ground (the test of `rays/shell_segments.py::boundaries`) has the ground as that boundary, so the walk
  ends where the stored segments end. The device tail (`atmosphere/density.py::layer_buffer`) holds, after the
  boundaries and the air, the part of each FP64 boundary that its FP32 value drops; `AirLayers::between` adds it to
  every difference of boundaries, so a shell between boundaries that are not FP32 numbers keeps its FP64 thickness
  in the walk and in the solar column, and `grazing_square` sums the squared half chord of a solar ray without
  rounding a factor. `backends/numpy_reference.py` mirrors them in `split_layers` (FP64 roots),
  `layer_sun_column`, `sample`, `SimpsonPrefix.beta` and `_transport`. The warm passes run the direct kernels
  without point records (`sos_vprod_y`, `sos_fast_slim`, `sos_slim_proj`): the pieces of a ray have no number
  a record could carry, and a state with shells has no aerosol whose records they would hold
  (`solve/transport_launch.py::_prepare_fast_transport`, `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch`); the query and
  the fallback of the warm passes stay in `sos_fused -DFAST_WARM`. The fast first-light ray, the angular-table and
  query roles of `fast_transport.cu`, the split transport, MLX and the native CPU transport do not read shells and are refused
  (`solve/configuration.py::check_layer_backend`, `backends/sh_layout.py::FastTransport.select`, the
  `E_LAYERED_AIR_ROLE` check of `kernel.cu`). Known limit: `solar_cut` and the solar column take the ray start from
  the FP32 ray constants. For a ray within about 1e-7 rad of the solar axis two rays with the same constants can have
  solar tangent cuts tens of kilometres apart, so the device cut differs from the FP64 NumPy cut; at 1e-6 rad it still
  differs by more than the test tolerance. First-order radiance then differs by up to 0.5 % with an air density ratio
  of 10⁶ between two shells, and stays within the test tolerance with the case-E1 densities.
  `tests/test_layered_default.py::test_cuda_solar_grazing_against_numpy` compares the solar cut, the solar column past
  the cut and the first-order radiance with NumPy for each air case and angle. On a CUDA device the cut at 1e-8, 1e-7
  and 1e-6 rad and, with the density ratio of 10⁶, the column at 1e-8 rad and the radiance at 1e-8 and 1e-7 rad are
  outside the test tolerance; these 9 cases are strict expected failures, so a case that starts to agree fails the run
  until it is moved. The other 21 cases agree: the column and the radiance at 1e-6 rad, all three quantities at 1e-5
  and 1e-4 rad, with the case-E1 densities the column and the radiance at 1e-8 and 1e-7 rad, and with the density
  ratio of 10⁶ the column at 1e-7 rad. In a representative
  case-E1 shell-grid probe with a smooth density approximation, actual 12 × 16 incident directions within 1e-4 rad of
  the solar axis had solar-transmission differences of about 1e-5 or less and a maximum out-of-tolerance ray weight
  fraction below 1e-10; the related CUDA regression is
  `tests/test_layered_default.py::test_cuda_e1_near_solar_axis_transmission`.
- The Metal functions `density` and `strato_density` in `backends/metal/header.metal` implement table and
  analytic profiles. `panels.metal` and `first.metal` walk these profiles. `integrate.metal` and
  `first.metal` multiply extinction by columns. `first.metal` also reads the solar-column table.
  The observer counterpart is `query_prepare.metal`.
- On the host, `backends/mlx_boundary.py::_boundary_all` evaluates end columns.
  `backends/mlx_transport.py::WarmTransport` takes sample profiles and columns from `backends/numpy_reference.py`,
  reads node densities `hr` and `ha` from constants, and multiplies columns by extinction itself.
- **Native CPU transport (`backends/native/sh_cpu.cpp`):** `full_transport` evaluates analytic profiles (exponential
  air; exponential or `aerosol_two_layer` aerosol), sums extinction × column amounts and also reads host-supplied node
  densities `hr` and `ha` (`atmosphere/density.py::attach` replaces `hr` with air-table values when present).

Search patterns: in `kernel.cu`, `ext[`, `ray_ext[`, `sh_ext[`, `sun_col[`, `end_col[`, `profile_at`, `extinction_at`;
in Python, `sun_col`, `end_col`, `strato_ext`, `atmosphere/density.py`; in `backends/metal/` and `backends/mlx_*.py`, `density<`,
`strato_density`, `extinction[`, `ext[`, `np.exp(`; in `backends/native/sh_cpu.cpp`, `exp(`, `ext[`.

## Following a Metal launch

The MLX path starts in `backends/mlx_ops.py`. On Apple silicon see
[MLX coverage](ENVIRONMENT.md#experimental-mlx-transport-apple-silicon) for the supported configurations.
All file names in this section are relative to `backends/`.

| Task | Start on the host | Look in `metal/` |
|---|---|---|
| Compile a launch | `mlx_runtime.py::compile_kernel`, signatures in `mlx_warm_kernels.py` and `mlx_query_kernel.py` | `header.metal`, plus `query_helpers.metal` for observers |
| Prepare ray intervals and boundaries | `mlx_rays.py::CompactRays`, `mlx_boundary.py::_boundary_all` | `basis.metal`, `panels.metal`, `seg_prefix.metal` |
| Prepare phase tables | `mlx_constants.py::_ground_tables` | `hg_table.metal`, `mie_table.metal`, `strato_lut.metal` |
| Integrate and project a cell | `mlx_warm.py::_CellTile.run` | `first.metal` or `integrate.metal`, then `project.metal` |
| Group corner visits by source cell | `mlx_warm.py::_CellTile._visitors` and `_products` | `vp_count.metal`, `vp_scatter.metal`, `vp_blocks.metal`, `vp_vprod*.metal` |
| Query unweighted observer rays | `mlx_query.py::_Observer.run` | `query_prepare.metal`, `query_modes.metal`, `query_multiple.metal` |

MLX supplies the function signature and template constants. Each file other than the two headers
contains one kernel body. Keep the ordered names in the Python `SIGNATURES` dictionaries in sync
with the input and output lists at the call site. Register files in `foundation/dependencies.py::METAL_SOURCES`
(relative to the package root).

A cell tile keeps whole cells together. Launch grids use the live ray count while allocations use the
largest tile in the pass. An observer window can split one long ray. Its column prefix and compensated
sum travel into the next window. Only small complete packs can reuse the prepared node buffers.
The optical key covers profile and grid inputs. The current source stays outside that cache.

Run `python -m pytest -q src/sosfuse2/tests/test_mlx_preparation.py` for the source inventory
and host column checks. On Apple silicon with MLX, run `python -m pytest -q src/sosfuse2/tests/test_mlx*.py`
to exercise the kernels, tile boundaries, changed sources and profile switches.
