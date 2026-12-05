# The CUDA kernel source

`backends/kernel.cu` is one source text from which the host compiles many programs: each compilation passes a set of
preprocessor symbols and asks for one function by name. This page helps you find the part of the file a change touches
and the host code that names it. Paths are relative to `src/sosfuse2/` unless they start with `docs/`.

The file carries a map at its top, a marker line `// ---- name ----` at the start of each section, and a comment above
each entry point. `tests/test_kernel_guide.py` generates those comments from the code, checks the three tables of this
page against the code, and fails when they differ. The checks of this page run in a source checkout; an installed
package has no `docs/`, and they skip there. Its work ends there: it keeps the guide in step with the code and does not check that the
host code is right. The tables are checked as follows.

- Sections: the numbers and names, and that each identifier a row lists occurs in the code of that section. The
  paragraph on the parts of the `Transport` struct is checked too: its quoted names against the indented markers, in
  order, and its identifiers against the code of the section.
- Entry points: section, sections used, that the host functions listed are exactly those that hold the entry point
  name as a string constant, and that each listed test names it.
- Compile symbols: every cell.

The map and the entry point comments in `kernel.cu` state facts of that file alone: sections, preprocessor conditions
and sections used. The host functions that name an entry point are listed on this page, so renaming or moving one of
them changes this page and leaves the map and those comments as they are. Other comments in `kernel.cu` do name host
code; a change to any comment changes the text under which compiled programs are cached.

Apart from that paragraph, the text between the tables is written by hand and is not checked. Each of its statements was compared with the code
when it was written; when the code and this text disagree, the code is right.

```sh
python -m sosfuse2.tests.test_kernel_guide            # prints the map, the entry point comments and both generated tables
python -m pytest -q src/sosfuse2/tests/test_kernel_guide.py
```

## How the file is compiled

Written by hand.

- `backends/sh_layout.py::kernel_source` returns the file text and puts `#define SH_L` and `#define SH_COMBINE` lines in
  front of it when its arguments ask for them.
- `solve/source_solver.py::Kernel.raw_kernel` compiles `sos_fused` with the options of
  `solve/source_solver.py::Kernel.transport_options`, to which it can add more, and keeps the text and options. `Kernel.fl_project_kernel`,
  `solve/ksplit.py::KsplitMixin.vprod_kernels`, `solve/ksplit.py::KsplitMixin.slim_proj_kernel` and
  `solve/fast_transport.py::FastTransportMixin.table_kernel` compile other entry points from such a kept text and
  options.
- `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels` compiles the entry points it lists with its own
  layout options, and `solve/source_solver.py::Kernel.strato_lut_kernel` compiles `strato_lut_build`.
- `backends/sh_layout.py::FastTransport.select` picks the layout role of a transport program: `none`, `warm` or
  `first`. With `none`, `FastTransport.defines` passes no layout symbol.
- `jobs/precompile.py` compiles programs ahead of a run through `Kernel.raw_kernel`, `Kernel.strato_lut_kernel`,
  `Kernel.fl_project_kernel`, `KsplitMixin.vprod_kernels` and `KsplitMixin.slim_proj_kernel`. It does not call
  `FastTransportMixin.fast_vprod_kernels`.
- In `solve/transport_launch.py`, `_allocate_transport_outputs` allocates the full moment array for phase 0 and a
  one-element array for the other phases, and `_dispatch_transport` names the stages `launch_first` (first), `launch_ground` (phase 1), `launch_query` (phase 2)
  and `launch_warm` (the rest).

Which entry points a compilation holds follows from the "Compiled when" line of each entry point comment in
`kernel.cu`, which the test generates from the directives.

## Sections

The numbers are positions in the file and change when a section is added; refer to a section by its name.

| No. | Section | Names that occur there (a selection) |
|---|---|---|
| 1 | Compile-time configuration | `NCOMP`, `SLIM_ON`, `PROD_ON`, `REC_ON`, `FW`, `SH_L`, `K`, `SRC_ROWS`, `NMOM`, `KPAD`, `ACC_IN_GLOBAL`, `LPT_ACTIVE`, `SPLIT_ACTIVE`, `GF_ON`, `FL_SPLIT_ON`, `SECTION_BEGIN`, `SECTION_END`, `LMTable`, `ProfilePolicy` |
| 2 | Scalar helpers, profile grid and phase tables | `clip`, `search`, `PROFILE_N`, `support_extended`, `outside_support`, `profile_value`, `aerosol_two_layer`, `ix`, `hg`, `strato_phase_node`, `strato_lut_build`, `mie_phase`, `kah` |
| 3 | Sample records and SH basis | `ProjectionSum`, `PointData`, `Sample`, `copy_point`, `sh_basis` |
| 4 | Profile evaluation and optical-depth integration | `ProfileParams`, `ExtinctionParams`, `RayGeometry`, `PathEdge`, `PathSegment`, `path_point`, `path_cell`, `solar_coordinate`, `profile_at`, `extinction_at`, `beta_at`, `simpson_piece` |
| 5 | Quadrature point geometry | `point`, `WarmPoint`, `point_warm`, `SlimPoint`, `FastProfileParams`, `slim_logf`, `slim_expf_neg`, `point_slim`, `FirstPoint`, `point_first` |
| 6 | Query owner cells and ground direction tables | `query_owners`, `hg_direction_table`, `hg_bspline_prefilter`, `HgSpline`, `ground_hg_at`, `hg_strato_direction_table`, `hg_strato_bspline_prefilter`, `ground_hg_strato_at` |
| 7 | Compact point of the split ray consumer | `PointM2`, `point_m2` |
| 8 | Transport policy | `TransportPolicy` |
| 9 | Quadrature nodes and corner SH contraction | `quadrature_node`, `evaluate_point`, `warm_sh_pair`, `contract_corner`, `contract_corner_paired`, `reduce_scatter_corner`, `reuse_corner` |
| 10 | Ground phase sums | `tropo_phase`, `tropo_pair`, `ground_cubic`, `ground_sh_sums`, `gf_sums` |
| 11 | Sample views | `SelectType`, `FullSampleView`, `CompactSampleViewBase`, `SampleLane` |
| 12 | Fused transport | `ColumnRecord`, `TransportInputs`, `Transport`, `sos_fused` |
| 13 | Ray projection | `projection_radiance`, `sh_basis_fast`, `fl_project` |
| 14 | Column-record aerosol producer | `vp_copy4`, `vp_copy8`, `vp_copy_wait`, `vp_fill`, `sos_vprod_y`, `vp_record`, `vp_load_coefficients`, `vp_contract`, `vp_publish_records`, `sos_vprod` |
| 15 | Fast warm transport | `sh_coefficient`, `sh_query_ray`, `vp_c0cp_chunk`, `vp_load_plane`, `vp_contract_pair`, `vp_record_pair`, `vp_publish_pairs`, `sos_vprod_direct`, `sh_project`, `sh_direction_table`, `ShSpline`, `ShFootprint`, `sh_footprint`, `sh_spline_row`, `sos_fast_slim` |
| 16 | Chunk projection | `sos_slim_proj` |

Parts of the `Transport` struct, in order: before the first marker come the record accessors and `sample_view`; then
"Ground sums of one sample" (`ground_lookup`, `tropo_ground`, `strato_ground`, `fused_ground`, `first_light_ground`),
"Boundary light and query output" (`boundary_and_query`), "Ray state, ray tracing and source start" (`RayState`,
`trace_ray`, `initialize_wave`, `initialize_source`), "Corner shading" (`reuse_fast_corner`, `shade_corners`),
"Attenuation, accumulation and segment integration" (`attenuate_sample`, `consume_sample`, `integrate_segments`),
"Cell selection and shared memory" (`select_cell`, `initialize_layers`, `bind_shared`, `initialize_outputs`),
"Ray order, cell projection and ray publication" (`schedule_window`, `ordered_ray`, `project_completed_cell`,
`publish_ray`, `owning_cell`), "Fast first-light ray" (`trace_fast_first_ray`) and "Cell loops and run"
(`trace_queued_rays`, `accumulate_round`, `trace_cell_rays`, `finish_cell`, `run`).

## Entry points

"Uses sections" lists the earlier sections whose names the entry point's section uses. The match is by name over every
preprocessor branch, so it is an approximation: it can list a section too many, and it does not follow a name that the
section also defines itself, such as an overload. "Host functions" lists every host function that holds the entry
point name as a string constant, and no other. The first four columns are generated: the command above prints them.
Whether each call asks the compiler for the right name is host behaviour and outside the test. The last column is
chosen by hand; a test in it names the entry point.

| Entry point | Section | Uses sections | Host functions | Tests that name it |
|---|---|---|---|---|
| `strato_lut_build` | 2 | 1 | `jobs/precompile.py::main`, `jobs/precompile.py::one`, `solve/source_solver.py::Kernel.strato_lut_kernel` | `tests/test_b2_s2.py`, `tests/test_kernel_config.py` |
| `query_owners` | 6 | 1 2 4 5 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch`, `solve/fast_transport.py::FastTransportMixin.prepare_hg_table`, `solve/fast_transport.py::FastTransportMixin.query_owners` | `tests/test_sh_footprint.py` |
| `hg_direction_table` | 6 | 1 2 4 5 | `solve/fast_transport.py::FastTransportMixin.prepare_hg_table` | none |
| `hg_bspline_prefilter` | 6 | 1 2 4 5 | `solve/fast_transport.py::FastTransportMixin.prepare_hg_table` | none |
| `hg_strato_direction_table` | 6 | 1 2 4 5 | `solve/fast_transport.py::FastTransportMixin.prepare_hg_table` | none |
| `hg_strato_bspline_prefilter` | 6 | 1 2 4 5 | `solve/fast_transport.py::FastTransportMixin.prepare_hg_table` | none |
| `sos_fused` | 12 | 1 2 3 4 5 6 7 8 9 10 11 | `solve/source_solver.py::Kernel.raw_kernel` | `tests/test_kernel_static.py` |
| `fl_project` | 13 | 1 2 3 | `jobs/precompile.py::main`, `jobs/precompile.py::one`, `solve/source_solver.py::Kernel.fl_project_kernel` | `tests/test_projection_batches.py`, `tests/test_r17_port.py`, `tests/test_review_fixes.py` |
| `sos_vprod_y` | 14 | 1 2 3 8 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch`, `solve/ksplit.py::KsplitMixin.vprod_kernels` | `tests/test_profile_step.py` |
| `sos_vprod` | 14 | 1 2 3 8 | `solve/ksplit.py::KsplitMixin.vprod_kernels` | `tests/test_profile_step.py` |
| `sh_query_ray` | 15 | 1 2 3 4 5 8 9 12 13 14 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch` | none |
| `vp_c0cp_chunk` | 15 | 1 2 3 4 5 8 9 12 13 14 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch` | `tests/test_direct_cells.py` |
| `sos_vprod_direct` | 15 | 1 2 3 4 5 8 9 12 13 14 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch` | `tests/test_fast_transport.py` |
| `sh_project` | 15 | 1 2 3 4 5 8 9 12 13 14 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch` | `tests/test_projection_batches.py` |
| `sh_direction_table` | 15 | 1 2 3 4 5 8 9 12 13 14 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch` | none |
| `sos_fast_slim` | 15 | 1 2 3 4 5 8 9 12 13 14 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch` | `tests/test_fast_transport.py` |
| `sos_slim_proj` | 16 | 1 2 3 13 | `solve/fast_transport.py::FastTransportMixin.fast_vprod_kernels`, `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch`, `solve/ksplit.py::KsplitMixin.slim_proj_kernel` | `tests/test_projection_batches.py`, `tests/test_profile_step.py` |

Written by hand: these launches call the compiled function without naming the entry point. `sos_fused` is launched in
`solve/transport_launch.py` (`_dispatch_transport`, `_launch_cell_ranges`, `_launch_ray_ranges`) and in
`solve/ksplit.py` (`KsplitMixin.ksplit_cells`, `KsplitMixin.slim_rays`); `fl_project` in `solve/transport_launch.py::_project_ray_ranges`;
`sos_vprod_y` and `sos_vprod` in `solve/ksplit.py::KsplitMixin.vprod_launch`; `sos_slim_proj` in
`solve/ksplit.py::KsplitMixin.slim_proj` and in `solve/fast_transport.py::FastTransportMixin.fast_vprod_launch`.

## Compile symbols

Every symbol that reaches the file from outside. The whole table is generated and checked.

- "Set by" with pointers: every place in `solve/`, `backends/` and `foundation/` whose strings spell the symbol out as
  a `-D` option or a `#define` line.
- "Set by" with "flag list": the lists of `backends/flags.py` that hold the name. Host code joins such names to `-D` at
  run time, which cannot be read from the source text, so the table names the lists and not the functions.
- "no host code": neither of the two.
- "Default in the file": the value of a `#define` inside the symbol's own `#ifndef` block.
- "Sections": the sections whose code names the symbol; "none" means that no code of the file names it.

| Symbol | Set by | Default in the file | Sections |
|---|---|---|---|
| `AEROSOL_2L` | flag list: `backends/flags.py::KERNEL_FLAGS` | none | 1 |
| `AIR_END_KM` | `foundation/top.py::Domain.defines` | `TOP_KM` | 2 |
| `EXP_SECTION_CLOCKS` | flag list: `backends/flags.py::KERNEL_FLAGS` | none | 1 8 12 |
| `FAST_BATCH` | `backends/sh_layout.py::FastTransport.defines` | `1` | 1 8 12 15 |
| `FAST_FIRST` | `backends/sh_layout.py::FastTransport.defines` | none | 1 6 8 12 |
| `FAST_THREADS` | `backends/sh_layout.py::FastTransport.defines` | none | 6 15 16 |
| `FAST_VPROD_ON` | `backends/sh_layout.py::FastTransport.defines` | none | 13 14 15 16 |
| `FAST_WARM` | `backends/sh_layout.py::FastTransport.defines` | none | 1 8 |
| `FAST_WAVE_STRIDE` | `backends/sh_layout.py::FastTransport.defines` | `(2 * ((FW + 1) / 2))` | 1 6 9 15 |
| `FW` | `solve/source_solver.py::Kernel.strato_lut_kernel`, `solve/source_solver.py::Kernel.transport_options` | `15` | 1 2 4 6 8 9 10 12 13 14 15 16 |
| `GFG` | no host code | `8` | 1 10 |
| `GROUND_SH_GRID` | `solve/source_solver.py::Kernel.raw_kernel` | none | 10 |
| `GROUND_SH_L` | `solve/source_solver.py::Kernel.raw_kernel` | none | 2 8 10 |
| `HG_ANGLE_BINS` | `backends/sh_layout.py::FastTransport.defines` | none | 6 12 |
| `K_BOUNDARY` | `solve/source_solver.py::Kernel.transport_options` | none | 12 15 |
| `K_FIRST` | `solve/source_solver.py::Kernel.transport_options` | none | 1 8 12 14 16 |
| `K_PHASE` | `solve/source_solver.py::Kernel.transport_options` | none | 1 6 8 12 15 16 |
| `LAUNCH_RAY_LIMIT` | `solve/source_solver.py::Kernel.raw_kernel` | none | 1 8 13 |
| `LOWER_END_KM` | `foundation/top.py::Domain.defines` | `TOP_KM` | 2 |
| `LUT_ONLY` | flag list: `backends/flags.py::resolve_config` (role lut) | none | 1 2 |
| `PROD` | flag list: `backends/flags.py::KSPLIT_VARIANTS` (prod) | none | 1 |
| `PROFILE_INV` | `foundation/top.py::profile_kernel_defines` | `2.f` | 2 |
| `PROFILE_LAST` | `foundation/top.py::profile_kernel_defines` | `159` | 2 4 5 |
| `PROFILE_N` | `foundation/top.py::profile_kernel_defines` | `161` | 2 |
| `RECORD` | flag list: `backends/flags.py::KSPLIT_VARIANTS` (record) | none | 1 |
| `SH_ANGLE_BINS` | `backends/sh_layout.py::FastTransport.defines` | none | 5 6 15 |
| `SH_COMBINE` | `backends/sh_layout.py::kernel_source` | none | 1 8 |
| `SH_L` | `backends/sh_layout.py::kernel_source` | `32` | 1 3 9 12 13 14 15 |
| `SH_PAGE_CELLS` | `backends/sh_layout.py::FastTransport.defines` | none | none |
| `SH_SPLINE_TAPS` | `backends/sh_layout.py::FastTransport.defines` | none | 15 |
| `SINV` | flag list: `backends/flags.py::KSPLIT_VARIANTS` (record, prod, slim, slimray, slimdump) | none | 1 8 12 14 16 |
| `SKIP_TAU` | no host code | `1e-7f` | 1 12 14 15 |
| `SLIM` | flag list: `backends/flags.py::KSPLIT_VARIANTS` (slim, slimray, slimdump) | none | 1 |
| `SLIM_RAYDUMP` | flag list: `backends/flags.py::KSPLIT_VARIANTS` (slimdump) | none | 8 16 |
| `SLIM_RAYS` | flag list: `backends/flags.py::KSPLIT_VARIANTS` (slimray) | none | 1 8 16 |
| `SOSFUSE2_DETERMINISTIC` | `solve/source_solver.py::Kernel.strato_lut_kernel`, `solve/source_solver.py::Kernel.transport_options` | none | none |
| `SOSFUSE2_FASTMATH` | flag list: `backends/flags.py::STAGE1_FLAGS` | none | 1 |
| `STRATO` | flag list: `backends/flags.py::KERNEL_FLAGS`; `backends/flags.py::resolve_config` (role lut) | none | 1 2 3 5 6 10 12 14 15 |
| `TOP_KM` | `foundation/top.py::profile_kernel_defines` | `80.f` | 2 4 |
| `TROPO_MIE` | flag list: `backends/flags.py::KERNEL_FLAGS` | none | 1 2 6 10 12 |
| `VP_PAIR_LANES` | `backends/sh_layout.py::FastTransport.defines` | none | 15 |
| `VP_STAGE_PLANE` | `backends/sh_layout.py::FastTransport.defines` | none | 15 |
| `VP_VISITOR_TILE` | `backends/sh_layout.py::FastTransport.defines` | none | 15 |
| `WARM_RAYSPLIT` | flag list: `backends/flags.py::KERNEL_FLAGS`; `backends/flags.py::KSPLIT_VARIANTS` (slimray) | none | 1 8 |
| `__CUDA_ARCH__` | no host code | none | 1 5 14 |

Written by hand:

- Flag names are joined to `-D` in `solve/source_solver.py::Kernel.transport_options` and
  `solve/source_solver.py::Kernel.strato_lut_kernel`. `solve/source_solver.py::Kernel.setup` adds `STRATO`,
  `TROPO_MIE` and `AEROSOL_2L` to the flags of a kernel from the state, and `Kernel.raw_kernel` adds the names of a
  `KSPLIT_VARIANTS` entry when it is called with a variant.
- `solve/engine.py` (`RIG_THREADS`) and `solve/ksplit_plan.py` (`VP_PF`, `SOSFUSE2_DETERMINISTIC`) spell out symbols
  for other compiled sources; those are not rows here.
- `backends/configs/C3.json` and `backends/configs/C3_nostrato.json` both have an empty `kernel_flags` list.

## Checks

Written by hand. `docs/CHECKS.md` is the reference for what runs where; this section only points at the checks that
read `kernel.cu`.

Without a CUDA device:

- `python -m pytest -q src/sosfuse2/tests/test_kernel_guide.py` checks this guide.
- `tests/test_r17_port.py` (`-k production_and_new_flags_parse`) preprocesses and parses, with `clang++`, the programs
  its `cases` function builds; `tests/test_kernel_static.py` and `tests/test_fast_transport.py` parse further
  combinations. None of them builds every combination the host can ask for.
- `python -m sosfuse2.tests.test_r17_port --print-main-digest <file>` prints a digest of the preprocessed tokens of the
  programs of `cases`. An edit of comments or layout keeps it. `cases` defines the flag names, `FW`, `K_FIRST`,
  `K_PHASE`, `K_BOUNDARY` and `LAUNCH_RAY_LIMIT` only, so code compiled under any other symbol is outside the digest.
- `tests/test_transport_fp32.py`, `tests/test_transport_stages.py`, `tests/test_kernel_support.py`,
  `tests/test_density_order.py`, `tests/test_direct_cells.py` and `tests/test_ksplit_host.py` compile parts of the file
  with `clang++` for the host and run them.
- `tests/test_projection_batches.py` and one test of `tests/test_sh_footprint.py` need CuPy and skip without it.

With a CUDA device (`docs/CHECKS.md`, section 2):

- `python -B -m sosfuse2.checks.gate --all --out <dir>`. Its G-P check compares the kernel with NumPy results stored
  under `checks/gate_data/baselines/`; it does not run the NumPy code again.
- `python -B -m pytest -q -rs --pyargs sosfuse2.tests.test_upper_air sosfuse2.tests.test_option_combinations` compares
  CUDA results with NumPy results at `rtol=1e-3`; check in the `-rs` output that the CUDA cases ran.

The NumPy path does not execute `kernel.cu` (`tests/cpu_replay.py`). A change of a formula of the model belongs in
both `kernel.cu` and `backends/numpy_reference.py`, and the results stored for G-P then describe the old formula;
changing them needs the maintainer's approval (the "Gate baselines and anchors" row of `AGENTS.md`). A change of how the kernel computes the
same formula, such as its summation order or batching, is a different kind of change: `docs/CHECKS.md` says that
accumulation order, lane mapping, record layout and the transport path are judged against the references and
tolerances. `tests/test_density_order.py` compares host-compiled kernel code with operation-matched NumPy code, so run
the host-compiled tests after either kind of change.

## Changing a profile or extinction formula

Written by hand, and not a complete list. This is a change of the model (`docs/MODEL.md`), and the same quantities
are computed in several places inside and outside the kernel. The places below were found with the searches named at
the end; repeat the searches, and ask the maintainer before relying on the list.

- `kernel.cu`, profile of one height: two functions named `profile_at` (one in "Profile evaluation and optical-depth
  integration", one in "Quadrature point geometry") and `profile_value`.
- `kernel.cu`, extinction sum over the components and the stratosphere: `extinction_at`, and the sum written out
  again inside `trace_fast_first_ray` and inside `sos_fast_slim`.
- `kernel.cu`, extinction coefficients times column amounts: `boundary_and_query`, `initialize_wave`,
  `attenuate_sample`, `trace_fast_first_ray`, `sos_fast_slim`. `point` and `point_first` read the solar column table.
- NumPy reference: `backends/numpy_reference.py::profile_at`, `backends/numpy_reference.py::strato_profile`,
  `backends/numpy_reference.py::extinction_profile`, `backends/numpy_reference.py::sun_columns`.
- Host, solar column table: `rays/shell_segments.py::profiles` holds profile formulas of its own;
  `precompute/host_cache.py::corrected_sun` and `solve/engine.py::EngineContext.prepare_cached_profile` install the
  table; `solve/source_solver.py::Kernel.setup` hands the same `sun_col` array to the NumPy reference and to the
  kernel, so a comparison of the two does not test that table.
- Host, end columns for the kernel: `solve/source_solver.py::Kernel.density_end_columns` and
  `solve/source_solver.py::Kernel.strato_end_columns`.
- MLX backend, Metal source held in Python strings (`docs/ENVIRONMENT.md`, experimental MLX transport). In
  `backends/mlx_warm_kernels.py`: `density` and `strato_density` in the `HEADER` string are the profile of one height,
  with a table interpolation and analytic branches of their own; the `PARALLEL_GEOMETRY` and
  `FIRST_INTEGRATE` strings call them; the `INTEGRATE` and `FIRST_INTEGRATE` strings multiply the extinction
  coefficients by column amounts, and `FIRST_INTEGRATE` reads the solar column table. In
  `backends/mlx_query_kernel.py`, the `PREPARE` string does the same for observer queries.
- MLX backend, host side: `backends/mlx_warm.py::_boundary_all` evaluates the profile formulas again in NumPy to
  integrate end columns. `backends/mlx_transport.py::WarmTransport` takes sample profiles and columns from
  `backends/numpy_reference.py`, reads the node densities `hr` and `ha` from the constants, and multiplies the columns
  by the extinction coefficients itself.
- Native CPU transport, `backends/native/sh_cpu.cpp`: `runpart` and `full_transport` evaluate analytic profiles at
  ray points and sum extinction coefficients times column amounts. Both use an exponential for air; for the aerosol
  `runpart` uses an exponential and `full_transport` an exponential or `aerosol_two_layer`, a function of the same
  name as the one in `kernel.cu`. `source_interp` and
  `full_transport` also read the node densities `hr` and `ha` that the host passes in;
  `atmosphere/density.py::attach` replaces `hr` with values of the air table when the state has one.

Searches: in `kernel.cu`, `ext[`, `ray_ext[`, `sh_ext[`, `sun_col[`, `end_col[`, `profile_at` and `extinction_at`; in
the Python code, `sun_col`, `end_col`, `strato_ext` and `atmosphere/density.py`; in the `backends/mlx_*.py` files,
`density<`, `strato_density`, `extinction[`, `ext[` and `np.exp(`; in `backends/native/sh_cpu.cpp`, `exp(` and `ext[`.
