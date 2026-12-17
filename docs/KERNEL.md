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
python -m sosfuse2.tests.test_kernel_guide            # prints the map, the entry point comments and both generated tables
python -m pytest -q src/sosfuse2/tests/test_kernel_guide.py
```

## Editing and locating source lines

Start with the map in `backends/kernel/configuration.cu`. The File column below gives paths relative to
`backends/kernel/`. Each file starts at a section marker except the first, which also carries the map.
`foundation/paths.py::kernel_bytes` joins the files in `foundation/dependencies.py::CUDA_PARTS` order without
inserting separators. Keep the final newline in each file. Macros remain visible in later parts. Close every
conditional in the file that opens it. Each transport part has its own `#ifndef LUT_ONLY` around the code following the section
header. Keep the lookup table builder and its input checks in `profiles.cu` available to LUT builds.

To locate a compiler diagnostic, pass its one-based line number and the same SH order and combined-plane
setting used for compilation. For example, to find line 2400 in an order-16 build with the combined plane, run

```sh
python -c 'from sosfuse2.backends.sh_layout import kernel_location; print(kernel_location(2400, 16, True))'
```

The result is the package-relative path and one-based line in that file. Generated definitions and appended
refracted code fall outside the parts and raise `ValueError`.

When adding or moving a part, update `CUDA_PARTS` and the File column. The tuple supplies one row per part
in `FILES`. Package identity includes both the parts and the Python module that defines their order.
Refresh the map and entry comments with the command above and run the guide and identity tests.

## Editing a transport method

Use the Sections table to find the definition. The declarations and nested records live in
`transport.cu`. For a change inside a method, search for `Transport<Record>::` followed by its name.
For a signature change, edit the declaration and definition together. Keep the template parameter
list for the class before any method template parameters.

- Follow `sos_fused` and `run` in `transport_run.cu` to see which loop owns a ray.
- For the general path, start with `trace_ray` in `transport_ray.cu`. Each segment passes through
  `transport_segments.cu`, which calls the source and ground routines and the corner blend in
  `transport_corners.cu`. Compare the panel weights with `backends/numpy_reference.py::SimpsonPrefix`.
- Check `transport_first.cu` and `fast_consumer.cu` for specialized versions of the same calculation.
  The warm producer in `fast_transport.cu` shares `layer_live` in `profiles.cu` with the corner code.
- For a point rotation, compare `point`, `point_warm`, `point_first` and `point_m2` in `geometry.cu`
  with `backends/numpy_reference.py::sample`. Check the sample accessors if the fields change.

## How the file is compiled

Hand-written summary:

- `backends/sh_layout.py::kernel_source` returns `kernel.cu` and prepends `#define SH_L` and `#define SH_COMBINE` when
  requested (where `SH` denotes spherical harmonics).
- `solve/source_solver.py::Kernel.raw_kernel` compiles `sos_fused` using `solve/source_solver.py::Kernel.transport_options`
  (plus any extra options) and retains the source text and options. `Kernel.fl_project_kernel`,
  `solve/ksplit.py::KsplitMixin.vprod_kernels`, `solve/ksplit.py::KsplitMixin.slim_proj_kernel` and
  `solve/fast_transport.py::FastTransportMixin.table_kernel` compile additional entry points from that retained source
  and option set.
- `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels` compiles its listed entry points with its own layout
  options, and `solve/source_solver.py::Kernel.strato_lut_kernel` compiles the stratospheric look-up table (LUT) builder
  `strato_lut_build`.
- `backends/sh_layout.py::FastTransport.select` chooses a transport layout role (`none`, `warm` or `first`); `none`
  emits no layout symbol from `FastTransport.defines`.
- `jobs/precompile.py` precompiles programs via `Kernel.raw_kernel`, `Kernel.strato_lut_kernel`,
  `Kernel.fl_project_kernel`, `KsplitMixin.vprod_kernels` and `KsplitMixin.slim_proj_kernel`, omitting
  `FastTransportMixin.fast_vprod_kernels`.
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
| 2 | Scalar helpers, profile grid and phase tables | `clip`, `search`, `PROFILE_N`, `support_extended`, `outside_support`, `profile_value`, `aerosol_two_layer`, `ix`, `hg`, `strato_phase_node`, `strato_lut_build`, `mie_phase`, `kah`, `layer_live` | `profiles.cu` |
| 3 | Sample records and SH basis | `ProjectionSum`, `PointData`, `Sample`, `copy_point`, `sh_basis` | `samples.cu` |
| 4 | Profile evaluation and optical-depth integration | `ProfileParams`, `ExtinctionParams`, `RayGeometry`, `PathEdge`, `PathSegment`, `path_point`, `path_cell`, `solar_coordinate`, `profile_at`, `extinction_at`, `beta_at`, `simpson_piece` | `optical_depth.cu` |
| 5 | Quadrature point geometry | `point`, `WarmPoint`, `point_warm`, `SlimPoint`, `FastProfileParams`, `slim_logf`, `slim_expf_neg`, `point_slim`, `FirstPoint`, `point_first`, `PointM2`, `point_m2` | `geometry.cu` |
| 6 | Query owner cells and ground direction tables | `query_owners`, `hg_direction_table`, `hg_bspline_prefilter`, `HgSpline`, `ground_hg_at`, `hg_strato_direction_table`, `hg_strato_bspline_prefilter`, `ground_hg_strato_at`, `HG_TABLE_ON` | `direction_tables.cu` |
| 7 | Transport policy | `TransportPolicy` | `policy.cu` |
| 8 | Quadrature nodes and corner SH contraction | `quadrature_node`, `evaluate_point`, `warm_sh_pair`, `contract_corner`, `contract_corner_paired`, `reduce_scatter_corner`, `reuse_corner` | `quadrature.cu` |
| 9 | Ground phase sums | `tropo_phase`, `tropo_pair`, `ground_cubic`, `ground_sh_sums`, `gf_sums` | `ground.cu` |
| 10 | Sample views | `SelectType`, `FullSampleView`, `CompactSampleViewBase`, `SampleLane` | `sample_views.cu` |
| 11 | Fused transport | `ColumnRecord`, `TransportInputs`, `Transport`, `RayState`, `SampleScratch`, `SharedViews` | `transport.cu` |
| 12 | Ray setup and record access | `column_record`, `aerosol_record`, `sample_view`, `trace_ray`, `initialize_wave`, `initialize_source` | `transport_ray.cu` |
| 13 | Ground and boundary contributions | `ground_lookup`, `tropo_ground`, `strato_ground`, `fused_ground`, `first_light_ground`, `boundary_and_query` | `transport_ground.cu` |
| 14 | Corner shading and cache reuse | `reuse_fast_corner`, `shade_corners` | `transport_corners.cu` |
| 15 | Segment integration and sample accumulation | `attenuate_sample`, `consume_sample`, `integrate_segments` | `transport_segments.cu` |
| 16 | Cell storage, scheduling and projection | `select_cell`, `initialize_layers`, `bind_shared`, `initialize_outputs`, `schedule_window`, `ordered_ray`, `project_completed_cell`, `publish_ray`, `owning_cell` | `transport_cells.cu` |
| 17 | Fast first-light integration | `trace_fast_first_ray` | `transport_first.cu` |
| 18 | Fused launch and cell loops | `trace_queued_rays`, `accumulate_round`, `trace_cell_rays`, `finish_cell`, `run`, `sos_fused` | `transport_run.cu` |
| 19 | Ray projection | `projection_radiance`, `sh_basis_fast`, `fl_project` | `projection.cu` |
| 20 | Column-record aerosol producer | `vp_copy4`, `vp_copy8`, `vp_copy_wait`, `vp_fill`, `sos_vprod_y`, `vp_record`, `vp_load_coefficients`, `vp_contract`, `vp_publish_records`, `sos_vprod` | `aerosol.cu` |
| 21 | Fast warm producers | `sh_coefficient`, `sh_query_ray`, `vp_c0cp_chunk`, `vp_load_plane`, `vp_contract_pair`, `vp_record_pair`, `vp_publish_pairs`, `sos_vprod_direct`, `sh_project`, `sh_direction_table` | `fast_transport.cu` |
| 22 | Fast warm ray consumer | `ShSpline`, `ShFootprint`, `sh_footprint`, `sh_spline_row`, `sos_fast_slim` | `fast_consumer.cu` |
| 23 | Chunk projection | `sos_slim_proj` | `chunk_projection.cu` |

Parts of the `Transport` struct in declaration order begin with record accessors and `sample_view`, followed by
"Ground sums of one sample" (`ground_lookup`, `tropo_ground`, `strato_ground`, `fused_ground`, `first_light_ground`),
"Boundary light and query output" (`boundary_and_query`), "Ray state, ray tracing and source start" (`RayState`,
`trace_ray`, `initialize_wave`, `initialize_source`), "Corner shading" (`reuse_fast_corner`, `shade_corners`),
"Attenuation, accumulation and segment integration" (`attenuate_sample`, `consume_sample`, `integrate_segments`),
"Cell selection and shared memory" (`select_cell`, `initialize_layers`, `bind_shared`, `initialize_outputs`),
"Ray order, cell projection and ray publication" (`schedule_window`, `ordered_ray`, `project_completed_cell`,
`publish_ray`, `owning_cell`), "Fast first-light ray" (`trace_fast_first_ray`) and "Cell loops and run"
(`trace_queued_rays`, `accumulate_round`, `trace_cell_rays`, `finish_cell`, `run`).

## Entry points

"Uses sections" lists earlier sections referenced by name across all preprocessor branches (an approximation: it can list a section too many and does not follow
a name the section also defines itself, such as an overload). "Host functions" lists every host function holding the entry-point name as a
string literal. The first four columns are generated; the fifth is hand-curated and verified to reference the name.

| Entry point | Section | Uses sections | Host functions | Tests that name it |
|---|---|---|---|---|
| `strato_lut_build` | 2 | 1 | `jobs/precompile.py::main`, `jobs/precompile.py::one`, `solve/source_solver.py::Kernel.strato_lut_kernel` | `tests/test_b2_s2.py`, `tests/test_kernel_config.py` |
| `query_owners` | 6 | 1 2 4 5 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch`, `solve/fast_transport.py::FastTransportMixin.prepare_hg_table`, `solve/fast_transport.py::FastTransportMixin.query_owners` | `tests/test_sh_footprint.py` |
| `hg_direction_table` | 6 | 1 2 4 5 | `solve/fast_transport.py::FastTransportMixin.prepare_hg_table` | none |
| `hg_bspline_prefilter` | 6 | 1 2 4 5 | `solve/fast_transport.py::FastTransportMixin.prepare_hg_table` | none |
| `hg_strato_direction_table` | 6 | 1 2 4 5 | `solve/fast_transport.py::FastTransportMixin.prepare_hg_table` | none |
| `hg_strato_bspline_prefilter` | 6 | 1 2 4 5 | `solve/fast_transport.py::FastTransportMixin.prepare_hg_table` | none |
| `sos_fused` | 18 | 1 3 4 7 11 12 16 17 | `solve/source_solver.py::Kernel.raw_kernel` | `tests/test_kernel_static.py` |
| `fl_project` | 19 | 1 2 3 | `jobs/precompile.py::main`, `jobs/precompile.py::one`, `solve/source_solver.py::Kernel.fl_project_kernel` | `tests/test_projection_batches.py`, `tests/test_r17_port.py`, `tests/test_review_fixes.py` |
| `sos_vprod_y` | 20 | 1 2 3 7 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch`, `solve/ksplit.py::KsplitMixin.vprod_kernels` | `tests/test_profile_step.py` |
| `sos_vprod` | 20 | 1 2 3 7 | `solve/ksplit.py::KsplitMixin.vprod_kernels` | `tests/test_profile_step.py` |
| `sh_query_ray` | 21 | 1 2 3 4 7 8 19 20 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch` | none |
| `vp_c0cp_chunk` | 21 | 1 2 3 4 7 8 19 20 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch` | `tests/test_direct_cells.py` |
| `sos_vprod_direct` | 21 | 1 2 3 4 7 8 19 20 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch` | `tests/test_fast_transport.py` |
| `sh_project` | 21 | 1 2 3 4 7 8 19 20 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch` | `tests/test_projection_batches.py` |
| `sh_direction_table` | 21 | 1 2 3 4 7 8 19 20 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch` | none |
| `sos_fast_slim` | 22 | 1 2 4 5 7 8 21 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch` | `tests/test_fast_transport.py` |
| `sos_slim_proj` | 23 | 1 2 3 19 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch`, `solve/ksplit.py::KsplitMixin.slim_proj_kernel` | `tests/test_projection_batches.py`, `tests/test_profile_step.py` |

Hand-written launch sites that call compiled kernels without string literals: `sos_fused` in `solve/transport_launch.py`
(`_dispatch_transport`, `_launch_cell_ranges`, `_launch_ray_ranges`) and `solve/ksplit.py` (`KsplitMixin.ksplit_cells`,
`KsplitMixin.slim_rays`); `fl_project` in `solve/transport_launch.py::_project_ray_ranges`; `sos_vprod_y` and
`sos_vprod` in `solve/ksplit.py::KsplitMixin.vprod_launch`; and `sos_slim_proj` in `solve/ksplit.py::KsplitMixin.slim_proj`
and `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch`.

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
| `EXP_SECTION_CLOCKS` | flag list: `backends/flags.py::KERNEL_FLAGS` | none | 1 7 11 18 |
| `FAST_BATCH` | `backends/sh_layout.py::FastTransport.defines` | `1` | 1 7 16 17 22 |
| `FAST_FIRST` | `backends/sh_layout.py::FastTransport.defines` | none | 1 6 7 |
| `FAST_THREADS` | `backends/sh_layout.py::FastTransport.defines` | none | 6 21 22 23 |
| `FAST_VPROD_ON` | `backends/sh_layout.py::FastTransport.defines` | none | 1 19 20 21 22 23 |
| `FAST_WARM` | `backends/sh_layout.py::FastTransport.defines` | none | 1 7 |
| `FAST_WAVE_STRIDE` | `backends/sh_layout.py::FastTransport.defines` | `(2 * ((FW + 1) / 2))` | 1 6 8 21 22 |
| `FW` | `solve/source_solver.py::Kernel.strato_lut_kernel`, `solve/source_solver.py::Kernel.transport_options` | `15` | 1 2 4 6 7 8 9 12 13 14 15 16 17 18 19 20 21 22 23 |
| `GFG` | no host code | `8` | 1 9 |
| `GROUND_SH_GRID` | `solve/source_solver.py::Kernel.raw_kernel` | none | 9 |
| `GROUND_SH_L` | `solve/source_solver.py::Kernel.raw_kernel` | none | 2 7 9 |
| `HG_ANGLE_BINS` | `backends/sh_layout.py::FastTransport.defines` | none | 6 17 |
| `K_BOUNDARY` | `solve/source_solver.py::Kernel.transport_options` | none | 11 22 |
| `K_FIRST` | `solve/source_solver.py::Kernel.transport_options` | none | 1 7 11 12 20 23 |
| `K_PHASE` | `solve/source_solver.py::Kernel.transport_options` | none | 1 6 7 11 12 13 21 22 23 |
| `LAUNCH_RAY_LIMIT` | `solve/source_solver.py::Kernel.raw_kernel` | none | 1 7 19 |
| `LAYERED_AIR` | flag list: `backends/flags.py::KERNEL_FLAGS` | none | 1 4 5 14 15 22 |
| `LOWER_END_KM` | `foundation/top.py::Domain.defines` | `TOP_KM` | 2 |
| `LUT_ONLY` | flag list: `backends/flags.py::resolve_config` (role lut) | none | 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 |
| `PROD` | flag list: `backends/flags.py::KSPLIT_VARIANTS` (prod) | none | 1 |
| `PROFILE_INV` | `foundation/top.py::profile_kernel_defines` | `2.f` | 2 |
| `PROFILE_LAST` | `foundation/top.py::profile_kernel_defines` | `159` | 2 4 5 |
| `PROFILE_N` | `foundation/top.py::profile_kernel_defines` | `161` | 2 |
| `RECORD` | flag list: `backends/flags.py::KSPLIT_VARIANTS` (record) | none | 1 |
| `SH_ANGLE_BINS` | `backends/sh_layout.py::FastTransport.defines` | none | 1 5 6 21 22 |
| `SH_COMBINE` | `backends/sh_layout.py::kernel_source` | none | 1 7 |
| `SH_L` | `backends/sh_layout.py::kernel_source` | `32` | 1 3 8 14 16 19 20 21 |
| `SH_PAGE_CELLS` | `backends/sh_layout.py::FastTransport.defines` | none | none |
| `SH_SPLINE_TAPS` | `backends/sh_layout.py::FastTransport.defines` | none | 22 |
| `SINV` | flag list: `backends/flags.py::KSPLIT_VARIANTS` (record, prod, slim, slimray, slimdump) | none | 1 7 18 20 23 |
| `SKIP_TAU` | no host code | `1e-7f` | 1 16 20 21 22 |
| `SLIM` | flag list: `backends/flags.py::KSPLIT_VARIANTS` (slim, slimray, slimdump) | none | 1 |
| `SLIM_RAYDUMP` | flag list: `backends/flags.py::KSPLIT_VARIANTS` (slimdump) | none | 7 23 |
| `SLIM_RAYS` | flag list: `backends/flags.py::KSPLIT_VARIANTS` (slimray) | none | 1 7 23 |
| `SOSFUSE2_DETERMINISTIC` | `solve/source_solver.py::Kernel.strato_lut_kernel`, `solve/source_solver.py::Kernel.transport_options` | none | none |
| `SOSFUSE2_FASTMATH` | flag list: `backends/flags.py::STAGE1_FLAGS` | none | 1 |
| `STRATO` | flag list: `backends/flags.py::KERNEL_FLAGS`; `backends/flags.py::resolve_config` (role lut) | none | 1 2 3 5 6 9 15 17 18 20 21 22 |
| `TOP_KM` | `foundation/top.py::profile_kernel_defines` | `80.f` | 2 4 |
| `TROPO_MIE` | flag list: `backends/flags.py::KERNEL_FLAGS` | none | 1 2 6 9 |
| `VP_PAIR_LANES` | `backends/sh_layout.py::FastTransport.defines` | none | 21 |
| `VP_STAGE_PLANE` | `backends/sh_layout.py::FastTransport.defines` | none | 21 |
| `VP_VISITOR_TILE` | `backends/sh_layout.py::FastTransport.defines` | none | 21 |
| `WARM_RAYSPLIT` | flag list: `backends/flags.py::KERNEL_FLAGS`; `backends/flags.py::KSPLIT_VARIANTS` (slimray) | none | 1 7 |
| `__CUDA_ARCH__` | no host code | none | 1 5 20 |

Hand-written notes:

- `solve/source_solver.py::Kernel.transport_options` and `Kernel.strato_lut_kernel` format flags with `-D`.
  `Kernel.setup` appends state-driven flags (`STRATO`, `TROPO_MIE`, `AEROSOL_2L`, `LAYERED_AIR`), and `Kernel.raw_kernel` appends
  `KSPLIT_VARIANTS` entries for split variants.
- `solve/engine.py` (`RIG_THREADS`) and `solve/ksplit_plan.py` (`VP_PF`, `SOSFUSE2_DETERMINISTIC`) define symbols for
  other compiled sources and are excluded here.
- `backends/configs/C3.json` and `backends/configs/C3_nostrato.json` both leave `kernel_flags` empty.

## Checks

Hand-written pointers to checks that read `kernel.cu` (see `docs/CHECKS.md` for full execution rules).

Without a CUDA device:

- `python -m pytest -q src/sosfuse2/tests/test_kernel_guide.py` validates this page against `kernel.cu`.
- `tests/test_r17_port.py` (`-k production_and_new_flags_parse`), `tests/test_kernel_static.py` and
  `tests/test_fast_transport.py` preprocess and parse selected flag combinations with `clang++` (not exhaustive).
- `python -m sosfuse2.tests.test_r17_port --print-main-digest <file>` hashes preprocessed tokens of `cases` (insensitive
  to comments and whitespace; covers only flag names, `FW`, `K_FIRST`, `K_PHASE`, `K_BOUNDARY` and `LAUNCH_RAY_LIMIT`).
- `tests/test_transport_fp32.py`, `tests/test_transport_stages.py`, `tests/test_kernel_support.py`,
  `tests/test_density_order.py`, `tests/test_direct_cells.py` and `tests/test_ksplit_host.py` compile subsets of
  `kernel.cu` for the central processing unit (CPU) with `clang++` and run them.
- `tests/test_projection_batches.py` and one test in `tests/test_sh_footprint.py` require CuPy and skip otherwise.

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

## Changing a profile or extinction formula

Hand-written, non-exhaustive inventory of duplicated profile and extinction sites (a model change under `docs/MODEL.md`).
Repeat the searches below and confirm with the maintainer before relying on this list:

- **`kernel.cu` (single-height profile):** both `profile_at` definitions (sections "Profile evaluation and optical-depth
  integration" and "Quadrature point geometry") and `profile_value`.
- **`kernel.cu` (extinction sums):** `extinction_at`, plus inlined sums in `transport_first.cu` (`trace_fast_first_ray`)
  and `fast_consumer.cu` (`sos_fast_slim`).
- **`kernel.cu` (coefficients × columns):** `boundary_and_query`, `initialize_wave`, `attenuate_sample`,
  `trace_fast_first_ray`, `sos_fast_slim`; `point` and `point_first` read the solar-column table.
- **NumPy reference:** `backends/numpy_reference.py::profile_at`, `strato_profile`, `extinction_profile` and
  `sun_columns`.
- **Host solar-column table:** `rays/shell_segments.py::profiles` holds its own profile formulas;
  `precompute/host_cache.py::corrected_sun` and `solve/engine.py::EngineContext.prepare_cached_profile` install the
  table; `solve/source_solver.py::Kernel.setup` passes the same `sun_col` array to both NumPy and CUDA, so comparing the
  two backends does not test `sun_col`.
- **Host end columns:** `solve/source_solver.py::Kernel.density_end_columns` and `Kernel.strato_end_columns`.
- **Homogeneous air shells (`-DLAYERED_AIR`, `atmosphere/density.py::with_layers`):** `kernel.cu` `LayerWalk` divides
  every ray into pieces of one shell inside `integrate_segments` and in the ray loop of `sos_fast_slim`, `profile_at`
  returns the air of the current piece, `layer_sun_column` replaces the solar-column table for air in `point`, and the
  warm source takes the air of the emitting point instead of the node density `hr`. The walk takes the start shell,
  the first boundary above the tangent height with its distance above that height, and the length of the first piece
  from three extra floats per ray in `RayGeometry`: `solve/launch_budget.py::LaunchBudgetMixin.layer_rays` computes them in FP64
  (`solve/ray_geometry.py::layer_paths`) and widens the bundle's ray constants before the launch. The shell lengths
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
- **Apple silicon MLX backend (Metal strings; `docs/ENVIRONMENT.md`):** in `backends/mlx_warm_kernels.py`, `density` and
  `strato_density` in `HEADER` implement table and analytic profiles called by `PARALLEL_GEOMETRY` and
  `FIRST_INTEGRATE`; `INTEGRATE` and `FIRST_INTEGRATE` multiply extinction by columns, and `FIRST_INTEGRATE` reads the
  solar-column table. `PREPARE` in `backends/mlx_query_kernel.py` does the same for observer queries.
- **MLX host side:** `backends/mlx_warm.py::_boundary_all` evaluates profiles in NumPy for end columns;
  `backends/mlx_transport.py::WarmTransport` takes sample profiles and columns from `backends/numpy_reference.py`, reads
  node densities `hr` and `ha` from constants, and multiplies columns by extinction itself.
- **Native CPU transport (`backends/native/sh_cpu.cpp`):** `full_transport` evaluates analytic profiles (exponential
  air; exponential or `aerosol_two_layer` aerosol), sums extinction × column amounts and also reads host-supplied node
  densities `hr` and `ha` (`atmosphere/density.py::attach` replaces `hr` with air-table values when present).

Search patterns: in `kernel.cu`, `ext[`, `ray_ext[`, `sh_ext[`, `sun_col[`, `end_col[`, `profile_at`, `extinction_at`;
in Python, `sun_col`, `end_col`, `strato_ext`, `atmosphere/density.py`; in `backends/mlx_*.py`, `density<`,
`strato_density`, `extinction[`, `ext[`, `np.exp(`; in `backends/native/sh_cpu.cpp`, `exp(`, `ext[`.
