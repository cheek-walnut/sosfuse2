# The CUDA kernel source

The [kernel map](../src/sosfuse2/backends/kernel/README.md) links timing rows to the loops
worth editing. Each `.cu` file holds one kernel family and includes its shared helpers from
`common/`. Paths below are relative to `src/sosfuse2/` unless prefixed with `docs/`.

## Editing and locating source lines

Run `python tools/try_kernel.py` from the checkout root. The report gives the file and line
of each kernel under `backends/kernel/`. Two files define `sos_fused`. The report uses the
launch options to show the one that ran, or both if a row includes both paths.

`foundation/paths.py::bundle_cuda` expands local includes and emits `#line` markers so
NVRTC, `clang++` and profilers can report the original file and line. Host tests and
the compilation cache hash use the full bundle from `foundation/paths.py::kernel_bytes`.

When CuPy reports an NVRTC error referencing a synthetic program name,
`solve/transport_program.py::compile_entry` attaches a note mapping physical lines through the
embedded `#line` markers (`backends/cuda_source.py::note_compile_error`).

To look up a physical line, pass the exact source string to `source_locations`.
This example finds line 100 of the refracted ray program.

```python
from sosfuse2.backends.cuda_source import source_locations
from sosfuse2.solve.refracted_transport import ray_source

print(source_locations(ray_source(16), [100]))
```

When adding or moving a `.cu` or `.cuh` file, register it in `foundation/dependencies.py::CUDA_HEADERS`
or `CUDA_KERNELS` (which build `CUDA_PARTS` and `FILES`) and keep every `#if`/`#endif` balanced inside
the file that opens it.

## Following a CUDA launch

Start at `solve/source_solver.py::Kernel.launch`. For straight rays, `Kernel._prepare_launch`
binds constants, the source, the boundary and outputs in `solve/launch_state.py::LaunchInputs`.
The stages share device settings and compiled programs through `solve/kernel_context.py::KernelContext`.
`solve/transport_launch.py::execute` selects a plan and runs the kernels. A resource failure
discards the attempt and restarts at cell zero with the same inputs, outputs and accumulated table time.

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

- For fast multiple scattering, start at `SlimRay::integrate` in `fast_warm.cu`.
  `stage_batch` prepares nodes and midpoints. `consume_batch` advances the optical
  depth while the two half-warps shade even and odd nodes. `SlimWarp::aerosol`
  reads a spline table or four corner records from `fast_producers.cu`.
- For direct aerosol scattering, `sos_vprod_direct` in `fast_producers.cu` reads
  wavelength pairs. `sos_vprod` in `ksplit_producer.cu` transposes them into quads.
  Both call `vp_visit` in `common/visitors.cuh`. Each visitor is one ray in a cell.
  `vp_contract` sums degrees once per visitor. The two `vp_record` overloads sum
  azimuth orders sequentially for pairs and in a butterfly for quads.
- For fast first light, follow `FastFirst::trace_ray` in `first_light.cu` into
  `FirstBatch::consume`. Two programs compile this file: with `HG_ANGLE_BINS` the ray reads an angular table of
  ground light, without it every node sums the ground directions. Both share `FirstWave::shade`.
  `transport_launch.py::_select_transport_kernels` builds the table first and compiles the direct program
  only for a launch without one.
- For general transport and KSPLIT, follow `Transport::trace_ray` in `fused_transport.cu` through
  `integrate_segments` and `integrate_piece`. In `integrate_batch`, `consume_sample` shades the
  four corners with `shade_first_corners` or `shade_warm_corners` before applying attenuation.
  `FAST_WARM` takes a separate loop in `integrate_warm_batch`.
  For scheduling, `Transport::run` selects `trace_queued_rays` or `trace_cell_rays` in
  `common/fused_cells.cuh`. Both call the same `trace_ray`.
- For projection, `projection_radiance` in `projection.cu` stages four tensor rows,
  trace and ground flux for `fl_project`, `sh_project` and `sos_slim_proj`.
- For dynamic shared memory, keep `SharedStorage` (`common/panels.cuh`), `FastFirst::bind_shared`
  (`first_light.cu`), and `Transport::bind_shared` (`fused_transport.cu`) in step with
  `backends/sh_layout.py::general_shared_bytes` and `FastTransport.shared_bytes`.
  `tests/shared_layout.cpp` checks offsets and alignment on the CPU.
- For a kernel parameter change, compare the signature with `solve/transport_arguments.py`.
  `tests/test_transport_arguments.py` compares the Python argument names and scalar types with
  preprocessed CUDA declarations. `tests/test_fused_host.py` forwards actual `Kernel.launch`
  arguments to the compiled entry points on the CPU and compares against NumPy.

### Polarized aerosols

`AEROSOL_POL` is set by `solve/transport_constants.py::state_features` for a state solved with
`--polarization-model preserving`. `KernelConfig.general_only` then keeps every pass on `sos_fused`
and `fl_project`; `common/polarization.cuh` stops a build that combines the symbol with another transport.
The symbol adds 21 rows per aerosol layer after the scalar rows of the source and 21 rows after the
scalar moments, so the indices of the scalar rows do not change. A ray still has four components.
`Transport::shade_polarization` in `fused_transport.cu` adds the tensor of the scattered Q and U at each node.
The ground flux needs only the trace and skips it.
`PolProjection` recovers Q and U of the finished ray and gives its E and B moments to all three
projections: `accumulate_round`, `project_completed_cell` and `fl_project`. Compare
`backends/numpy_polarization.py`. The polarized cases of `tests/test_fused_host.py` run these passes
on CPU threads. Without the symbol the preprocessed source is the same as before the option existed.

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

On the host, `solve/refracted_transport.py::Rays.arguments` joins the launch
window, geometry, viewing classes and medium in declaration order. The class
index belongs to the full set of knots. Only the output and the crossing counts
start at the current ray window. `tests/test_refracted_launch.py` checks these
indices against the preprocessed declaration and exercises split windows on the CPU.
`_project_direct` and `solve/ray_launch.py` use the same `projection_arguments`
for `fl_project`.

## How the file is compiled

`solve/transport_program.py::CompileTarget._entries` selects the files for each pass.
`backends/cuda_source.py::kernel_source` prepends `SH_L` and `SH_COMBINE` when requested.

- In `solve/transport_program.py`, `CompileTarget` holds the harmonic order, physical flags,
  profile grid and deterministic setting. It shares source text across passes with the same
  order, combined-plane setting and entry files. `TransportProgram.select` combines this target with
  a pass, split variant and arithmetic flags. Its `key` and `attribute_name` distinguish
  the profile grid, harmonic order and arithmetic.
  `solve/kernel_context.py::KernelContext.transport_spec` supplies the live solver settings.
  `KernelContext.raw_kernel` compiles `sos_fused` and retains the source and options. `KernelContext.fl_project_kernel`,
  `solve/ksplit.py::SplitExecutor.vprod_kernels`, `solve/ksplit.py::SplitExecutor.slim_proj_kernel` and
  `solve/fast_transport.py::FastExecutor.table_kernel` compile additional entry points from that retained source
  and option set.
- `solve/fast_transport.py::_fast_entries` lists the functions needed by each producer.
  `FastExecutor.fast_vprod_kernels` compiles them from one source and option
  pair per layout. It checks current free memory even on cache hits.
  `solve/transport_launch.py::_prepare_fast_transport` returns a `FastPlan` with
  the proposed producer, resident arrays and cell ranges. `_compile_fast_pass`
  updates the ranges once the driver's local memory estimate is known.
  `transport_launch.execute` retries a resource failure from the first cell. Warm iteration
  can switch from an angular table to direct sums. A failed fast query falls
  back to the general kernel.
- `KernelContext.strato_lut_kernel` compiles the stratospheric look-up table (LUT) builder
  `strato_lut_build` from `CompileTarget.strato_lut_program`.
- `backends/sh_layout.py::FastTransport.select` chooses a layout (`none`, `warm` or `first`).
  `FastTransport.producer` specializes the warm path for direct or angular lookup.
- `solve/transport_arguments.py::_source_sidecar` selects one plane, two separate
  planes or the density-weighted combination. In `backends/sh_layout.py`,
  `pack_planes` writes consecutive planes with a padded mode dimension. Paired
  layouts put neighboring wavelengths in a `float2`. `pack_waves` keeps the wavelength
  dimension contiguous for fast transport. Both leave unused lanes zero.
- In `jobs/precompile.py`, `resolve_inputs` uses the runner's settings validator. `compile_specs`
  selects jobs using the same `backends/flags.py::ksplit_request` as the solver. Each worker calls
  `_compile` to populate the cache via `KernelContext.raw_kernel`, `KernelContext.strato_lut_kernel`,
  `KernelContext.fl_project_kernel`, `SplitExecutor.vprod_kernels` and `SplitExecutor.slim_proj_kernel`.
  Fast producers and refracted rays compile on first use.
- In `solve/transport_launch.py`, `allocate_transport_outputs` allocates the full moment array for phase 0 and a
  single-element array for other phases; `_dispatch_transport` labels stages `launch_first` (first scattering),
  `launch_ground` (phase 1), `launch_query` (phase 2) and `launch_warm` (all other warm launches).

## Files

Paths are relative to `backends/kernel/`.

### Kernel entry files

| File | Role | Entry points |
|---|---|---|
| `fast_warm.cu` | Fast multiple-scattering ray integrator (`SlimBlock`, `SlimWarp`, `SlimRay`, `ShSpline`, `shade_slim`, fastmath PTX/polynomials) | `sos_fast_slim` |
| `fast_producers.cu` | Aerosol source producers for `sos_fast_slim` (angular B-spline tables, direct SH contraction, sparse query owners) | `query_owners`, `sh_direction_table`, `vp_c0cp_chunk`, `sh_query_ray`, `sos_vprod_direct` |
| `first_light.cu` | Fast single-scattering ray integrator (`FastFirst`, `FirstBatch`, `FirstWave`, `FirstPoint`) and ground HG B-spline tables | `sos_fused` (`FAST_FIRST`), `hg_direction_table`, `hg_bspline_prefilter`, `hg_strato_direction_table`, `hg_strato_bspline_prefilter` |
| `projection.cu` | All ray-to-SH moment and ground-flux projectors (`projection_radiance`, `AngularProjection`) | `fl_project`, `sh_project`, `sos_slim_proj` |
| `ksplit_producer.cu` | Shared ray SH basis builder and KSPLIT column-record aerosol producer | `sos_vprod_y`, `sos_vprod` |
| `strato_lut.cu` | Standalone stratospheric Mie phase lookup table builder | `strato_lut_build` |
| `fused_transport.cu` | General / fallback / KSPLIT fused transport kernel (`Transport<Record>`) | `sos_fused` (general) |

### Shared headers

| File | Contents (a selection) |
|---|---|
| `common/config.cuh` | `NCOMP`, `FW`, `SH_L`, `K`, `SRC_ROWS`, `NMOM`, `KPAD`, `AERO_W`, `TRACE_MIN`, `ProfilePolicy`, `point_strato_*`, fastmath switches |
| `common/layers.cuh` | Opt-in `-DLAYERED_AIR` homogeneous shells (`AirLayers`, `grazing_square`, `layer_sun_column`, `LayerWalk`) |
| `common/profiles.cuh` | `clip`, `search`, `PROFILE_N`, support helpers, `profile_value`, `aerosol_two_layer`, `hg`, `strato_phase_node`, `PhaseKnot`, `mie_phase`, `tropo_phase`, `kah`, `LayerMask`, `ProfileParams`, `ExtinctionParams`, `profile_at`, `extinction_at` |
| `common/geometry.cuh` | `RayGeometry`, `PathEdge`, `PathSegment`, `PathPoint`, `PathCell`, `RaySegments`, `point_stencil`, `rotation_tensor`, `point_frame`, `solar_columns`, `RayFrame`, `first_source`, `PointData`, `Sample`, `WarmPoint`, `PointM2` |
| `common/harmonics.cuh` | `LMTable`/`LM`, `ProjectionSum`, `projection_column`, `sh_basis`, `projection_cosines`, `ground_weight`, `ProjectionRay`, `warm_sh_pair`, `contract_corner`, `contract_corner_paired`, `reduce_scatter_corner`, `reuse_corner` |
| `common/polarization.cuh` | Only with `-DAEROSOL_POL`: `PolModeTable`, `PolWeights`, `PolRay`, `PolProjection`, `PolScratch` |
| `common/panels.cuh` | `NodeWeights`, `quadrature_node`, `SampleLane`, `EndpointProfiles`, `PanelSample`, `PanelBounds`, `PairedPrefix`, `accumulate_pair`, `SharedStorage` |
| `common/visitors.cuh` | `vp_visit`, `vp_fill`, `vp_contract`, `vp_publish_records`, `vp_record`, asynchronous copies |
| `common/ground.cuh` | `tropo_pair`, `tropo_ground_sum`, `sum_ground_group`, `gf_sums`, `ground_sh_sums` |
| `common/policy.cuh` | `TransportPolicy`, `LPT_ACTIVE`, `SPLIT_ACTIVE`, `FL_SPLIT_ON`, `ACC_IN_GLOBAL`, `SECTION_*` |
| `common/fused_cells.cuh` | `FusedCells` schedules queued rays and whole or split cells, projects rays in `project_completed_cell` or `accumulate_round`, and merges partial sums in `finish_split_cell`. |

## Entry points

"Host functions" lists every host function holding the entry-point name as a string literal.

| Entry point | File | Host functions | Tests that name it |
|---|---|---|---|
| `strato_lut_build` | `strato_lut.cu` | `jobs/precompile.py::_compile`, `jobs/precompile.py::compile_specs`, `solve/kernel_context.py::KernelContext.strato_lut_kernel` | `tests/test_minor_absorber_spectra.py`, `tests/test_kernel_config.py` |
| `query_owners` | `fast_producers.cu` | `solve/fast_transport.py::FastExecutor.prepare_hg_table`, `solve/fast_transport.py::FastExecutor.query_owners`, `solve/fast_transport.py::_FastPass._direction_table`, `solve/fast_transport.py::_fast_entries` | `tests/test_sh_footprint.py`, `tests/test_fused_host.py`, `tests/fused_host.cpp` |
| `hg_direction_table` | `first_light.cu` | `solve/fast_transport.py::FastExecutor.prepare_hg_table` | `tests/first_ray.cpp` |
| `hg_bspline_prefilter` | `first_light.cu` | `solve/fast_transport.py::FastExecutor.prepare_hg_table` | `tests/first_ray.cpp` |
| `hg_strato_direction_table` | `first_light.cu` | `solve/fast_transport.py::FastExecutor.prepare_hg_table` | `tests/first_ray.cpp` |
| `hg_strato_bspline_prefilter` | `first_light.cu` | `solve/fast_transport.py::FastExecutor.prepare_hg_table` | `tests/first_ray.cpp` |
| `sos_fused` | `first_light.cu` (`FAST_FIRST`) / `fused_transport.cu` | `solve/kernel_context.py::KernelContext.raw_kernel` | `tests/test_fused_host.py`, `tests/fused_host.cpp` |
| `fl_project` | `projection.cu` | `jobs/precompile.py::_compile`, `jobs/precompile.py::compile_specs`, `solve/kernel_context.py::KernelContext.fl_project_kernel` | `tests/test_fused_host.py`, `tests/fused_host.cpp`, `tests/test_projection_batches.py`, `tests/test_r17_port.py`, `tests/test_review_fixes.py` |
| `sh_project` | `projection.cu` | `solve/fast_transport.py::FastExecutor.fast_vprod_kernels`, `solve/fast_transport.py::_FastPass._project`, `solve/fast_transport.py::_fast_entries` | `tests/test_projection_batches.py`, `tests/test_fused_host.py`, `tests/fused_host.cpp` |
| `sos_slim_proj` | `projection.cu` | `solve/fast_transport.py::_FastPass._project`, `solve/fast_transport.py::_fast_entries`, `solve/ksplit.py::SplitExecutor.slim_proj_kernel` | `tests/test_projection_batches.py`, `tests/test_profile_step.py`, `tests/test_fused_host.py`, `tests/fused_host.cpp` |
| `sos_vprod_y` | `ksplit_producer.cu` | `solve/fast_transport.py::_FastPass._allocate`, `solve/fast_transport.py::_FastPass._produce`, `solve/fast_transport.py::_fast_entries`, `solve/ksplit.py::SplitExecutor.vprod_kernels` | `tests/test_profile_step.py`, `tests/test_fused_host.py`, `tests/fused_host.cpp` |
| `sos_vprod` | `ksplit_producer.cu` | `solve/ksplit.py::SplitExecutor.vprod_kernels` | `tests/test_profile_step.py`, `tests/test_fused_host.py`, `tests/fused_host.cpp` |
| `sh_query_ray` | `fast_producers.cu` | `solve/fast_transport.py::_FastPass._allocate`, `solve/fast_transport.py::_FastPass._execute`, `solve/fast_transport.py::_FastPass._produce`, `solve/fast_transport.py::_fast_entries` | `tests/test_fused_host.py`, `tests/fused_host.cpp` |
| `vp_c0cp_chunk` | `fast_producers.cu` | `solve/fast_transport.py::_FastPass._allocate`, `solve/fast_transport.py::_FastPass._point_records`, `solve/fast_transport.py::_fast_entries` | `tests/test_direct_cells.py`, `tests/test_fused_host.py`, `tests/fused_host.cpp` |
| `sos_vprod_direct` | `fast_producers.cu` | `solve/fast_transport.py::FastExecutor.fast_vprod_kernels`, `solve/fast_transport.py::_FastPass._produce`, `solve/fast_transport.py::_fast_entries` | `tests/test_fast_transport.py`, `tests/test_fused_host.py`, `tests/fused_host.cpp` |
| `sh_direction_table` | `fast_producers.cu` | `solve/fast_transport.py::_FastPass._direction_table`, `solve/fast_transport.py::_fast_entries` | `tests/test_fused_host.py`, `tests/fused_host.cpp` |
| `sos_fast_slim` | `fast_warm.cu` | `solve/fast_transport.py::FastExecutor.fast_vprod_kernels`, `solve/fast_transport.py::_FastPass._integrate`, `solve/fast_transport.py::_fast_entries` | `tests/test_fast_transport.py`, `tests/warm_ray.cpp`, `tests/test_fused_host.py`, `tests/fused_host.cpp` |

Some launch sites call a compiled kernel through a variable. In `solve/transport_launch.py`,
`_launch_cell_ranges` runs `sos_fused` over one or more cell ranges. In `solve/ray_launch.py`,
`launch_ray_ranges` runs `sos_fused` over a span of rays and `project_ray_ranges` runs
`fl_project` after the span is complete. The split path uses `SplitExecutor.ksplit_cells` and
`SplitExecutor.slim_rays` for `sos_fused`, `solve/ksplit_execution.py::VisitorPass._produce`
for `sos_vprod_y` or `sos_vprod` and `SplitExecutor.slim_proj` for `sos_slim_proj`.

## Compile symbols

Five modules supply preprocessor symbols to the CUDA kernels.

- `backends/flags.py` (`KERNEL_FLAGS`, `KSPLIT_VARIANTS`, `STAGE1_FLAGS`)
- `solve/transport_program.py` (`CompileTarget.transport_options`, `transport_program`, `strato_lut_program`: `FW`, `K_FIRST`, `K_PHASE`, `K_BOUNDARY`, `LAUNCH_RAY_LIMIT`, `GROUND_SH_L`, `GROUND_SH_GRID`, `SOSFUSE2_DETERMINISTIC`)
- `backends/sh_layout.py` (`FastTransport.defines`: `FAST_*`, `HG_ANGLE_BINS`, `SH_ANGLE_BINS`, `SH_SPLINE_TAPS`, `VP_*`)
- `foundation/top.py` (`Domain.defines`, `profile_kernel_defines`: `PROFILE_*`, `TOP_KM`, `AIR_END_KM`, `LOWER_END_KM`)
- `backends/cuda_source.py::kernel_source` (`SH_L`, `SH_COMBINE`) and defaults in `backends/kernel/common/config.cuh` / `common/profiles.cuh`

Notes:

- `solve/transport_program.py::CompileTarget.transport_options` and `CompileTarget.strato_lut_program` format flags with `-D`.
  `Kernel.setup` gets state-driven flags (`STRATO`, `TROPO_MIE`, `AEROSOL_2L`, `LAYERED_AIR`, `AEROSOL_POL`)
  from `solve/transport_constants.py::state_features`. `KernelContext.raw_kernel` appends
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

See [CHECKS.md](CHECKS.md) for the full test procedure.

Without a CUDA device:

- `python -m pytest -q src/sosfuse2/tests/test_kernel_guide.py` checks `CUDA_PARTS` closure, compiler line mapping and offline CUDA diagnostics.
- `tests/test_r17_port.py` (`-k production_and_new_flags_parse`), `tests/test_kernel_support.py` and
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

The NumPy path runs independently of CUDA (`tests/cpu_replay.py`). Update model formulas in both `backends/kernel/` and
`backends/numpy_reference.py`. Updating stored `G-P` baselines requires maintainer approval (see the baselines and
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

- **Single-height profile** — `profile_at` in `common/profiles.cuh` and `fast_warm.cu`, plus `profile_value`.
- **CUDA (extinction sums):** `extinction_at`, plus inlined sums in `first_light.cu` (`FirstWave::extinction`)
  and `fast_warm.cu` (`SlimBlock::extinction`).
- **CUDA (coefficients × columns):** `boundary_and_query`, `initialize_wave`, `column_depth`,
  `FirstWave::shade`, `SlimRay::boundary`. Both `point` and `point_first` call `solar_columns`.
- **NumPy reference:** `backends/numpy_reference.py::profile_at`, `strato_profile`, `extinction_profile` and
  `sun_columns`.
- **Host solar-column table:** `rays/shell_segments.py::profiles` holds its own profile formulas;
  `precompute/host_cache.py::corrected_sun` and `solve/engine.py::EngineContext.prepare_cached_profile` install the
  table; `solve/source_solver.py::Kernel.setup` passes the same `sun_col` array to both NumPy and CUDA, so comparing the
  two backends does not test `sun_col`.
- **Host end columns:** `solve/transport_arguments.py::assemble_transport_arguments` calls `solve/bundle_columns.py::end_columns`. The serial and parallel quadrature paths share
  `precompute/column_parallel.py::column_chunks`.
- **Homogeneous air shells (`-DLAYERED_AIR`, `atmosphere/profile_inputs.py::with_layers`):** `LayerWalk` in `common/layers.cuh` divides
  each ray into pieces in `RaySegments::visit` for both `integrate_segments` and `sos_fast_slim`. The function
  `profile_at` returns the air of the current piece. In `point`, `layer_sun_column` replaces the solar-column table
  for air. The
  warm source takes the air of the emitting point instead of the node density `hr`. The walk takes the start shell,
  the first boundary above the tangent height with its distance above that height, and the length of the first piece
  from three extra floats per ray in `RayGeometry`: `solve/ray_bundle.py::layer_rays` computes them in FP64
  (`solve/ray_bundle.py::layer_paths`) and widens the bundle's ray constants before the launch. The shell lengths
  are differences of half chords from that distance, never roots of an FP32 discriminant, and a ray that the host
  ends on the ground (the test of `rays/shell_segments.py::boundaries`) has the ground as that boundary, so the walk
  ends where the stored segments end. The device tail (`atmosphere/density_profiles.py::layer_buffer`) holds, after the
  boundaries and the air, the part of each FP64 boundary that its FP32 value drops; `AirLayers::between` adds it to
  every difference of boundaries, so a shell between boundaries that are not FP32 numbers keeps its FP64 thickness
  in the walk and in the solar column, and `grazing_square` sums the squared half chord of a solar ray without
  rounding a factor. `backends/numpy_reference.py` mirrors them in `split_layers` (FP64 roots),
  `layer_sun_column`, `sample`, `SimpsonPrefix.beta` and `_transport`. The warm passes run the direct kernels
  without point records (`sos_vprod_y`, `sos_fast_slim`, `sos_slim_proj`): the pieces of a ray have no number
  a record could carry, and a state with shells has no aerosol whose records they would hold
  (`solve/transport_launch.py::_prepare_fast_transport`, `solve/fast_transport.py::FastExecutor.fast_vprod_launch`); the query and
  the fallback of the warm passes stay in `sos_fused -DFAST_WARM`. The fast first-light ray, the angular-table and
  query roles of `fast_warm.cu`, the split transport, MLX and the native CPU transport do not read shells and are refused
  (`solve/configuration.py::check_layer_backend`, `backends/sh_layout.py::FastTransport.select`,
  `solve/kernel_context.py::KernelContext._configure_wavelengths`). Known limit: `solar_cut` and the solar column take the ray start from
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

Search `backends/kernel/` for `ext[`, `ray_ext[`, `sh_ext[`, `sun_col[`, `end_col[`, `profile_at` and `extinction_at`.
In Python, look for `sun_col`, `end_col`, `strato_ext` and `atmosphere/density.py`. In `backends/metal/` and
`backends/mlx_*.py`, look for `density<`, `strato_density`, `ext[` and `np.exp(`. In `backends/native/sh_cpu.cpp`,
look for `exp(` and `ext[`.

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
