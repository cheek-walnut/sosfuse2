# Changelog

Release changes from 1.2.0 on, newest first. Versions 1.0.0 to 1.2.3 were published together, and earlier entries are
not reconstructed here. The 1.1.0 absorber changes (NO₂ and O₄) are described in `docs/VALIDATION.md`. From 1.6.0, full-grid runs can extend above the default 80 km boundary. The main change to default output came in 1.5.0: a state without a `density` block, run without density options, now uses `usstd76`/`usstd76`/`usstd` instead of `exp8`/`triangle`/`keep` (README, *Limitations*). In 1.2.3 the bundled `states_v2.json` states began including the stratospheric sulfate layer, and the CLI has no `--stratosphere off` option.

## Unreleased

Grids, defaults and tables do not change. Cache keys of package code change, so geometry, column and observer caches are rebuilt once.
Output signatures include the package code: a run into an output folder of 1.20.0 stops with `E_OUTPUT_IDENTITY`, so use a new `--work-root` or `--out-name`.

- **Repeated refusals** are decided in one function per rule: the air above 80 km (`E_SETTINGS_TOP`), refracted beams in a persistent service
  (`E_REFRACTION_BACKEND`), captured and received ray counts (`E_REPLAY_COUNT`), and the assets and bin count of a spectral block
  (`E_SPECTRAL_MISMATCH`). Every input refused before is still refused; some messages now name the counts or the file.
- **`--gpu-active auto`** counts the 5.1 GB split-launch floor in the unit of the free memory it divides. For a few free-memory sizes, such as
  20,400 to 21,200 MiB on the default profile, one more state is planned. Admission still reserves bytes per state as before.
- **File locks** on a source folder and on abandoned host-cache files are taken on files opened for both reading and writing, as an NFSv4
  client requires. Run folders and caches are still meant for a local disk.

## 1.20.0

Grids, defaults, output signatures and tables do not change. Cache keys of package code change, so the endpoint cache is rebuilt once.

- **One run file.** `--settings-json` now also takes a document with `"run_file": 1` and the sections `settings`, `state`, `execution`
  and `queue`, so a run needs one file instead of a settings file, options and variables. Files with grid settings alone
  work as before. `docs/ENVIRONMENT.md` lists the keys. Options win over the file.
- **28 tuning variables are retired.** Each has a key in the `execution` section, for example `ksplit` for `SOSFUSE2_KSPLIT`. They still work in this
  release, with a `W_SETTING_RETIRED` notice, and win over the file. The next release stops when one is set. Variables for folders,
  diagnostics and provenance stay.
- **Variable values** are read more evenly: spaces around them are ignored, so `SOSFUSE2_HOST_CACHE=' 0 '` now turns the cache off.
- **More commands take the file.** `stokes`, `radiance_table`, `tables_from_sources`, `reference_checks`, `solver_diagnostics`, `kernel_diagnostics` and
  `stratosphere_checks` read its execution values. `precompile` builds the kernels the file asks for.
- **`meta.json`** has a `run_inputs` block with each execution value and where it came from. `numerical_environment.overrides` keeps only diagnostic
  and thread variables.
- **Queues** write their resolved values to `logs/<run>/run_file.json`, which every state and the GPU service read. `plan_queue` puts the pool sizes in the
  plan instead of the printed command. Plans of earlier releases stop with `E_PIPELINE_PLAN`; make them again.
- **Options.** `--block-size` wins over the variable instead of stopping. `--persistent`, `--legacy`, `--keep-geometry` and `--fixed-boxes`
  have `--no-` forms.
- **Python.** Only `SolverSettings` keeps `from_environment`; its parts have `resolve`. `configuration.numerical_environment` is gone, and
  `queue_capacity.auto_workers` and `auto_gpu_active` take `settings` instead of `device`.

## 1.19.0

Radiance tables equal those of 1.18.1 for `clear_33` and `clear_34` on the full grid: alone, in a persistent queue, and with refraction. Cache keys of package code change, so geometry, column and observer caches are rebuilt once.

- **Fix.** The first-light and general transport kernels wait for all lanes of a warp before the next ray or sample
  overwrites its shared memory. CUDA does not promise that order without the barrier. Tables of the check states did
  not change, and neither did the time.
- **Faster on most GPUs.** Launches now aim for 2.5 s on every CUDA device, not only on the listed ones, which lets first
  light use its tabulated ray kernel. On a 24 GB GPU, `clear_34` from empty caches went from 237 s to 180 s, and first light from 19 s to
  1 s. Tables differ by at most 4e-7 relative from the undivided launches. `SOSFUSE2_LAUNCH_TARGET_SECONDS=0` restores them.
- **First light has two programs.** The kernel that reads the angular table of ground light no longer contains the
  direct sum over ground directions, which has its own program. A run compiles the direct one only if it needs it, and
  `precompile` builds both. On a 10 GB GPU the table kernel took 477 ms instead of 522 ms for one wavelength chunk of
  `clear_34`, with identical output.
- **CUDA sources.** Each kernel family now has its own file in `backends/kernel/` and shares headers
  in `common/`. The [kernel map](../src/sosfuse2/backends/kernel/README.md) links timing rows to the
  loops that do the work.
  In `fused_transport.cu` one node is shaded from top to bottom in `consume_sample`; queues, whole cells and projection
  are in `common/fused_cells.cuh`.
- **Linear polarisation by aerosols (optional).** `--polarization-model preserving` lets the packaged Mie
  aerosols scatter linearly polarised light, to degree 4 beyond single scattering. Aerosols still depolarise by default. `docs/MODEL.md`
  lists the supported states and grids. The option uses the general CUDA kernel; in one
  measured state at `L = 16` the source solve took 2.5 to 2.9 times as long.
- **CIE XYZ tables.** `python -m sosfuse2 xyz_table table.npz xyz.npz` reduces a spectral table to `X`, `Y`, `Z` and scotopic
  luminance in cd m⁻², on the same angle axes.
- **Try a kernel edit.** `python tools/try_kernel.py` saves a baseline, and after an edit of a `.cu`
  file shows the time of each kernel before and after, and whether the output still agrees. On a
  10 GB card the first run took about a minute and later runs 15 to 25 seconds.
- **Settings travel with the solve.** Transport, device, MLX and iteration settings are small
  dataclasses with a `from_environment` constructor, and `Kernel` receives them as arguments; its `flags`
  argument is gone. Variable names and defaults did not change. `create_configured` accepts them as `settings=`.
  `engine.create`, `ray_geometry.create`, `state_settings`, `validate_settings`, `restored_settings` and `load_source` need theirs and no longer fall back
  to the environment or skip a missing `cfg`; `numerical_environment` needs the environment it records.
- **Environment variables are read once.** Commands work on a copy of the environment and no longer write their options
  into it. `create_configured` without `settings` reads the environment when it is called, so a variable changed after
  that no longer affects the solver. A value that cannot be read is an error at the start of a run, also for a setting the run does not use.
- **Cache keys** of stratospheric columns include `SOSFUSE2_STRATO_HOST_NOPREFIX`, and those computed by the worker pool with
  `SOSFUSE2_COLUMN_METHOD=gl24` equal the ones computed without it (a few rays in a million differed in the last digits).
- **Refraction and homogeneous shells** refuse only settings that are on. `SOSFUSE2_KSPLIT_VERIFY=2` or
  `SOSFUSE2_FL_PROJECT=x`, which switch nothing on, no longer stop the run.
- **`precompile`** accepts the block sizes a run accepts, 128 and 256. It used to compile kernels for other values too.
- **Persistent queue.** The service solves with the settings of each request. Before, it used its own environment
  for `SOSFUSE2_DETERMINISTIC`, `SOSFUSE2_GROUND_SH_L`, the `SOSFUSE2_KSPLIT` variables and `SOSFUSE2_ANDERSON_HISTORY`,
  while `meta.json` recorded the values of the request. A plain queue uses one environment and gives the same tables.
- **Compile cache.** A single run, the queue and `precompile` now share one folder under
  `SOSFUSE2_COMPILE_CACHE`. The folder name changes, so kernels are compiled once more. With CuPy 14 the
  folder was created but stayed empty, and the kernels went to CuPy's own cache. They now go to the chosen folder.
- **Modules by task.** No two Python modules import each other any more, and a test keeps it
  that way. The solver has three levels: `solve/kernel_context.py` holds device state and compiled
  programs, the launch stages work on it, and `Kernel` in `solve/source_solver.py` assembles them.
  Launch budgets, fast transport and split transport are parts of the kernel instead of base classes.
- **Steps return their results.** A CUDA launch, a `run_state` solve and a queue no longer pass one
  object along for each step to modify. `solve/launch_state.py` and `jobs/run_chunks.py` show what each step produces.
- **Shorter files.** `jobs/run_state.py`, `jobs/pipeline.py`, `jobs/plan_queue.py`, `jobs/cache_store.py`
  and `checks/reference_checks.py` keep the commands. Their steps moved to modules named after what they do.
- **Imports.** Names outside the public API moved with their code. `solve/source_solver.py` still exports
  `Solver`, but other names must be imported from the module that defines them. Code that replaces
  `REFERENCE_DATA` or `RECORDS` of the reference checks must do so in `checks/reference_store.py`.
- **Smaller fixes.** A cache download that fills the disk reports `E_CACHE_DISK_FULL` instead of an `rclone` failure.
  `stokes` answers an unknown `--config` with a usage error.

## 1.18.1

Radiance tables from `run_state` equal those of 1.18.0 for `clear_34` on the full grid, alone and in a persistent queue. Cache keys of package code and CUDA programs change, so earlier caches are rebuilt.

- **Fewer internal checks.** Checks that repeat a condition an earlier step already
  guarantees, field-by-field checks of tables, Stokes archives, sources, caches and bundled
  assets that the engine wrote itself (after the identity or hash check, which stays), and
  wrappers that only renamed an exception Python raises on the next line are removed. A file
  damaged by hand now fails with the underlying Python error instead of an `E_` code. Checks of
  user input, of non-finite values, of results arriving out of order, of sources written by
  older versions and of unsupported physics combinations are unchanged.
- **CUDA source.** `#error` blocks for preprocessor combinations the host never builds are
  removed. The compiled code of every supported combination is unchanged.
- **Tests.** Tests that only exercised the removed checks, tests that compared documentation
  tables or source text with the code, the boundary literal inventory and the syntax check of
  retired kernel flags are removed.
- **Kernel guide.** [docs/KERNEL.md](KERNEL.md) is maintained by hand; its compile-symbol table
  is replaced by a list of the places that define those symbols, and `tools/refresh_kernel_guide.py`
  is removed.

## 1.18.0

Radiance tables from `run_state` equal those of 1.17.0 for `clear_34` on the full grid, alone and in a persistent queue. Cache keys of package code, CUDA programs and the native column library change, so earlier caches are rebuilt.

- **Transport.** The Python launcher now binds CUDA arguments by name and separates
  compilation, memory planning, ray queues and cell passes. The [kernel guide](KERNEL.md)
  maps each entry point to its callers and CPU tests. `tools/check_cuda.py` can compile
  the production sources with NVRTC on a machine without a GPU. The experimental MLX
  backend now reads its Metal source files from `backends/metal/`.
- **CUDA ground light.** The instrumented first-order kernel could write one float
  past the shared ground workspace for a single warp. Its phase interpolation records
  now fit the allocation at either float alignment.
- **Saved sources.** Table and Stokes queries validate the header and coefficient arrays
  from the same open file. They require real numeric coordinates and coefficients.
  Ambiguous state IDs fail with `E_STATE_ID`. The batch continues with other states.
- **Queue execution.** State plans reject malformed or ambiguous entries before
  scheduling. The column-cache plan checks stratospheric optical depths with the
  same rules as a solve. A kernel holding several states now sends only the active
  state's quadrature constants to the resident service.
- **Storage and diagnostics.** The runner publishes each completed source, table and
  metadata file by atomic replacement. A NumPy service waiting for a job slot reports
  JSON `null` for available GPU bytes. Mixed-precision observer angles now use separate
  elevation and azimuth hashes in the `query02` cache.
- **Reuse across versions.** The output format remains v6. Package hashes, CUDA programs
  and the native column library have new cache keys. Use a new output name or work root
  when a previous run has a different signature (`E_OUTPUT_IDENTITY`). Extra elevations
  require a source run with matching code hashes (`E_EXTRA_SOURCE`).
- **Precompiling.** `precompile` also builds the kernels of fixed launch splits, of the ground
  order and the warm ray-range kernels, so the first state after it compiles nothing new. Split
  modes the flags do not support stop with `E_KSPLIT_FLAGS` before compiling.
- **Queue plans.** A multi-GPU plan has one list per GPU, and its queues share the host between
  their preparation pools. A `--costs` file may list only some states' times; the others keep the profile's. An unreadable
  column cache entry counts as a miss, with the same checksum rule as a run. States with another
  tropospheric phase function are probed apart.
- **Refracted view paths.** A knot table builds its double-precision work arrays in parts,
  which bounds their memory.
- **Reading and packing outputs.** `load_stokes` refuses a record whose shape, dtype or
  compression disagrees with the stored arrays, and reads archives written by the `zstd` command
  with the `zstandard` package. Quantized tables and Stokes archives refuse coordinates that are
  not one-dimensional, planes of another dtype and polarisation codes at zero intensity.
  `verify_pack` refuses an unsupported table format, and `pack_output` compares the archived
  tables with the published ones. Batch tables check a new pack as `run_state` does.
- **Spectral blocks.** The bin edges must be stored beside their digest, also for channel
  weights, be one-dimensional and match the wavelength count.
- **Commands and tools.** `tables_from_sources` refuses an empty `--ids` and a nonpositive
  `--batch`. `tables_from_sources` and the walkthrough restore the caller's environment. Any
  spelling of zero turns the launch budget off. `numerical_checks` compares shape and dtype also
  under `python -O`. The MYSTIC comparison tools refuse repeated cases and seeds and stop when a
  comparison is missing or has no interval; the IPRT tools keep no earlier day record after an
  interrupted rerun.
- **Cache folders.** Local and remote folders follow one rule for temporary files, and lock and
  temporary files stay out of a loose endpoints unit.

## 1.17.0

Radiance tables from `run_state` equal those of 1.16.1 for the two full-grid states in [Tested configurations](TESTED.md).
Night-sky band averages and downward views from ground level change as listed under Fixes.

- **CUDA source layout.** The sections now live in separate files under `backends/kernel/`.
  `transport.cu` lists the state and method declarations. Definitions are grouped by task,
  with a separate file for the fast warm ray consumer. See `docs/KERNEL.md` for the map.
  Each part closes its own preprocessor branches and lists related code. Package provenance
  lists each part separately. The edited source changes the compilation cache key.

Changed behaviour

- **Table format v6.** Two keys change. The rest of the format follows v5. Readers still accept v3–v5 tables
  and saved sources with the required solve settings. When both spellings occur, the new key wins. A run with
  the same output name stops at an older signature (`E_OUTPUT_IDENTITY`). Use a new output name or work root.
  Earlier runs cannot supply extra elevations (`E_EXTRA_SOURCE`).
- **Reference checks.** Both old command forms still run and print the new name on standard error. The old
  Python module imports the same implementation. The old source commit variable is read only when the new
  one is unset. Update scripts that read the report or match error codes.

| Previous name | New name |
| --- | --- |
| `gate`, `checks/gate.py` | `reference_checks`, `checks/reference_checks.py` |
| `checks/gate_data/`, `paths.GATE` | `checks/reference_data/`, `paths.REFERENCE_DATA` |
| `--pregate`, `GATE_SOURCE_COMMIT` | `--precheck`, `CHECK_SOURCE_COMMIT` |
| `gate.json`, `gates` | `reference_checks.json`, `checks` |
| Last output line `GATE {…}` | `CHECK {…}` |
| `code_sha256` key `gate.py` | `reference_checks.py` |
| `baseline_exact_gate_pass` | `baseline_exact_check_pass` |
| `GateError`, `E_GATE_*` | `CheckError`, `E_CHECK_*` |
| `precompute/endpoint_contract.py` | `precompute/endpoint_identity.py` |
| `meta.json` → `contract`, `CONTRACT_VERSION` | `record_format`, `RECORD_FORMAT` |
| `source.npz` → `source_contract` | `source_record` |
| `signed_contract`, `extra_contract` | `signed_record`, `extra_record` |
| `spectral.check_meta_contract`, `spectral.check_contract`, `CONTRACTS` | `check_meta_record`, `check_same_spectral`, `KNOWN_FORMATS` |
| `E_SOURCE_CONTRACT`, `E_SPECTRAL_CONTRACT` | `E_SOURCE_RECORD`, `E_SPECTRAL_MISMATCH` |
| `E_PHYSICS_CONTRACT`, `E_PROVENANCE_CONTRACT` | `E_PHYSICS_UNKNOWN`, `E_PROVENANCE_FORMAT` |
| `E_GEOMETRY_CONTRACT_DRIFT` | `E_GEOMETRY_INPUT_DRIFT` |
| `E_CONVERGENCE_CONTRACT`, `E_STATES_CONTRACT` | `E_CONVERGENCE_TOL`, `E_STATES_GRID` |
| `E_INPUT_GATE`, `E_ENGINE_SIGNED_CONTRACT` | `E_INPUT_CHECK`, `E_ENGINE_SIGNATURE` |

- **Caches.** Geometry and column caches rebuild once on first use. Native builds with `-march=native`
  include the host CPU in the build key. If the CPU cannot be identified, reuse stays within the process.

Fixes

- **References.** Comparisons reject mismatched shapes and check the digest of the data they compare.
  Updating anchors requires all reference runs and pairs. Recording CUDA baselines requires both solves.
- **Shared caches and queues.** Cache transfers include only the named members of an endpoint set and
  preserve damaged local files. Concurrent writers use separate temporary files. A queue started directly
  with `CUDA_VISIBLE_DEVICES` and one planned by `plan_queue` now use the same default lock for the same device
  number; before, they used different locks and could run on one GPU together. Both need the same temporary
  directory, or a common `--gpu-lock`. A device number and a UUID still select different locks.
- **Stored sources.** Batch tables restore the saved density settings. Table and first-order outputs and
  their sidecars cannot overwrite the input source. Stokes readers reject arrays whose
  shapes disagree with the coordinates and quantized headers that disagree with the stored arrays. Published
  Stokes records keep the filenames of external optics tables without their absolute paths.
- **Radiance.** Night-sky band averages integrate the linear interpolant up to each band edge, including
  edges between samples. Downward views from ground level stop at the ground in the layered observer.
- **Inputs and records.** Fine spectra must match every point of the 0.1 nm grid. Known earlier digests of
  the standard ozone profile compare equal to the current digest. Invalid visibility values are rejected.
  Nonfinite observer diagnostics in the solve history are written as JSON `null`. Asset generators check
  their inputs and results before publishing output.
- **Queue plans.** Generated commands respect `CUDA_VISIBLE_DEVICES`, omit empty queues and keep single-layer
  geometry. The planner reports insufficient visible devices before starting work.
- **CPU limits.** An unreadable container CPU quota is ignored with the warning `W_CPU_QUOTA` in place of an uncoded
  error.
- **Solver checks.** Anderson mixing handles an all-zero source without dividing by zero. MLX transport
  rejects first-light calls when initialized without first light. Full-source diagnostics check the shape,
  floating-point type and finite values after conversion to FP32.

## 1.16.1

Changed behaviour

- **One cache key changes.** The code of `outputs/radiance_table.py` changed, so the observer-query host cache of
  1.16.0 is computed again on first use. The other cache keys are those of 1.16.0, and results are unchanged.

New

- **Command help and version.** `python -m sosfuse2 --version` (or `-V`) prints the package version. A word that is no
  command but is close to one (hyphens for underscores, capitals, a module path, a small typo, the start of a name)
  is still refused with exit status 2, and the refusal names that command. Every option of `pipeline`, `plan_queue`,
  `tables_from_sources`, `cache_store`, `precompile` and `radiance_table` has help text, and their usage lines name
  the command as `python -m sosfuse2 <command>`; the `--help` descriptions of `run_state` and `solver_diagnostics`
  say what the command solves and where it writes.

Fixes

- **Whole report files.** The queue summary `pipeline_summary.json` and the stratosphere report
  `strato_validation.json` are written beside their place under a name of their own and moved over the previous file
  in one step. A write or move that fails leaves the previous report whole and the file beside it is removed where possible, and two queues that
  end in one work root at the same time each leave a whole summary.
- **Queue summary with undecodable logs.** A state log holding bytes that are not UTF-8 no longer stops the queue
  before its summary is written; such bytes are read as replacement characters.
- **Refusals.** `radiance_table` with an `--out` that is the `--source` file stops with `E_TABLE_OUTPUT_IS_SOURCE`
  before the source is read, instead of writing the table over the source. `load_stokes` stops with
  `E_STOKES_ARCHIVE` when the coordinate arrays are not one-dimensional or the view elevations and azimuths differ
  in length, and with `E_STOKES_Q_HEADER` when the header of a quantized archive is not a JSON object.
  `cache_store pack-for-remote` given keys together with `--all` stops with `E_CACHE_ARGS` instead of packing every
  unit.

Tests

- New tests cover the commands above, the core count returned by the CPU-probe fallback, the source digests of the
  self-test record, and that no build exclude pattern drops a file under `tools/` from the source distribution. The CI
  shard weights were measured again.

## 1.16.0

Changed behaviour

- **Cache keys change.** Homogeneous shells now carry an optional absorption table, so the code that builds and reads
  density columns, the solar table and the CUDA kernel source changed: stored geometry, column and compile caches of
  1.15.0 are computed again, and output folders of 1.15.0 need a new folder. Results without absorption and without
  `chi_day_step_deg` are unchanged.

New

- **Absorbing homogeneous shells.** `atmosphere.density.with_layers` takes `absorption_km_inv` (one nonnegative
  coefficient per shell, in km⁻¹) with `absorption_wavelength_nm`. The coefficient attenuates every path piece and solar
  chord in the shell and adds no source; it uses the attenuation-only ozone slot of the kernel, which shells otherwise
  leave empty. A solve at another wavelength stops with `E_LAYERS_WAVELENGTH`; invalid coefficients stop with
  `E_LAYERS_ABSORPTION`. A state without absorption gives the same canonical state as before.
- **Daytime χ nodes.** The full-grid setting `chi_day_step_deg` (5, 2.5, 1.25, 0.625 or 0.3125) adds χ nodes at that
  spacing below 85° and keeps the existing nodes; the reduced grid refuses it with `E_SETTINGS_GRID`.
- **IPRT tools for cases E1 and E2.** `tools/iprt_e1/e1_default.py run --case e1|e2` solves either case with the default
  solver, using a separate daytime source (`--day-settings`, default `day_settings.json` at 5°) for SZA below 85°, and
  writes `stokes<SZA>.npz` (I, Q, U in the IPRT frame) beside `engine<SZA>.npz`. `judge` scores I, Q and U against the
  SMART-G file of the case, intensity MC files (E1 96°, E2 93° and 96°), a polarization MC file (E1 96°) or angle-tagged
  Stokes cells, with the four limits of `docs/VALIDATION.md`. `tools/iprt_e1/ladder.py` runs and compares the refinement
  pairs used to fix the settings. The folder adds the MC files `mc_qu96.csv`, `mc_e2_sza93.csv` and `mc_e2_sza96.csv`
  (CC0 1.0) and the E1 daytime setting `day_settings_e1.json`.

Fixes

- **Extreme shell air ratios.** Shells whose air ratio to the lowest shell would make the O₄ column overflow FP32
  now stop with `E_LAYERS_AIR`; 1.15.0 returned NaN for such states, with or without absorption.
- **Offline IPRT inputs.** With `offline=True` or `SOSFUSE2_OFFLINE=1`, a cached input with another digest now stops
  with `E_IPRT_SHA256` (got and expected digest); `E_IPRT_OFFLINE` is kept for a missing file.
- **IPRT judging.** E2 SZA 80° is reported apart and does not enter the overall verdict; `ladder.py` picks the
  daytime spacing per angle, as the published rule does, and checks that each rung ran its own settings and that the
  C32 and C64 runs reused the S0 source; `run` and `judge` accept the same daytime spacings; recorded digests are
  computed from the bytes that were scored; malformed `solve.json`, empty NPZ files and over-long CSV rows stop with a
  reason. The README commands reproduce Tables 9b and 9c.

Documentation

- **Validation.** `docs/VALIDATION.md` adds Tables 9b and 9c: the default solver against the case-E1 references at SZA
  30°–96° (I, Q, U) and the case-E2 references (I, Q, U to 90°, I at 93° and 96°). All scored rows pass the four limits;
  E2 SZA 80° is recorded as undecided because its daytime spacing did not converge under the rule fixed before the
  references were read. `docs/MODEL.md` describes `chi_day_step_deg`, and `tools/iprt_e1/README.md` the new files.

## 1.15.0

Changed behaviour

- **`stokes --observer-backend auto` stops where the CUDA check is unclear.** For a source solved on CUDA without
  refraction, `auto` now runs the device check of `run_state --backend auto` and stops with `E_BACKEND_AUTO` before the
  query when `nvidia-smi` names no visible device, CuPy is installed without `nvidia-smi` on `PATH`, or `nvidia-smi`
  names a device and CuPy is not installed. The command then exits with status 2 and the message, and `export_stokes`
  raises `ValueError`. Before, it chose the NumPy observer in these cases without saying why; that observer is much
  slower than the GPU one ([Performance](PERFORMANCE.md)). The message names `--observer-backend cupy` or
  `--observer-backend numpy`; when `nvidia-smi` names a device and CuPy is missing, it names the `gpu` extra or
  `--observer-backend numpy` instead. On a Mac, on a host with neither `nvidia-smi` nor CuPy or with an empty
  `CUDA_VISIBLE_DEVICES`, and for sources solved with NumPy or with refraction, `auto` chooses as before.
- **Refraction near the local horizontal.** Tables and Stokes output with refraction on change; with both refraction
  settings off, the changed code is not run. With `observer_refraction`, a curved view path now has knots above its
  start, a factor √2 apart in height from 1e-9 km up to about 0.27 km, so that the length stretch, which rises within
  metres to kilometres above a nearly horizontal start, is followed there. With `solar_refraction`, the direct-beam
  table interpolates its stored bending and columns with a cubic through four samples, held between the two samples it
  lies between; the dilution stays linear. New tests in exponential air on the 0.125 km height step compare the
  air-weighted view path and the direct-beam air column with fine integrals along the ray; the stored bending and the
  dilution are not asserted on their own. The view path is compared from 0.1 km at the elevations 1e-6°, 0.01°, 0.05°
  and 0.2° up to the third table row, where it agrees to 1e-3 (with knots only on the table rows it was up to 1.8 %
  short), and a view at 0° (the tangent limit) and one 1e-9° above it agree to 1e-4 (they differed by 1.8 %). At 1 km,
  the direct-beam air column with and without bending stays within 0.1 column units (km of air at surface density) of
  the traced ray at the nine directions 0, ±0.1°, ±0.2°, ±0.3° and ±0.45° from the local horizontal (where linear
  interpolation was off by about one unit); directions between them are not checked.
- **Existing `val_zero/` folders are measured once more.** A folder without `zero_identity.json`, as written by 1.14.1
  or earlier, is computed again on the first run of this version whose `--baseline` folder holds both files. That run
  needs the converged source (`--full-source` or `SOSFUSE2_FULL_SOURCE`), the O₄ asset prepared as in the README quick
  start and a C++ compiler; without the source, V1 fails with `E_FULL_SOURCE_INPUT` where it passed before, and without
  the O₄ asset the command stops with `E_O4_ASSET_MISSING`.
- **Persistent service failures in the queue summary.** A service that does not create its ready file within 30 s now
  stops the queue with `E_PERSISTENT_SERVICE_START_TIMEOUT` instead of `E_PERSISTENT_SERVICE_START`, which now means
  only a service that exits before it is ready. `pipeline_summary.json` has a new key `service_failure`: `stage`
  (`start` or `run`), `cause` (`exit` or `timeout`), the service's own `exit_code` (null after a timeout) and `reason`,
  the last `E_` code in the final 32 KiB of `GPU_SERVICE.log`; without one, `reason` is `E_CHILD_SIGNAL` or
  `E_CHILD_EXIT` after an exit and null after a timeout. When the queue sees the service exit while states run, it stops
  with `E_PERSISTENT_SERVICE_LOST` as before, gives that code to the states it stops and to those not started, and
  records the exit in `service_failure`. An end of the service after the last states, seen when the queue stops it, sets
  only `service_failure`: the summary `reason` stays null and the exit code follows the states. The queue counts such an
  end only when it can tell it from its own stop (SIGTERM, then SIGKILL after 2 s): the service had already exited when
  the queue looked just before the stop signal, or it ended with a status other than a stop signal that reached it.
  `service_failure` is null when the queue stopped a running service, when the queue did not use the persistent service,
  and when no service process could be started (the queue then stops with `E_PIPELINE_CONTROLLER` and the error is in
  `controller_detail`).
- **Non-finite observer boxes.** The source iteration stops with `E_NONFINITE_OBSERVER: <n> values before|after
  evaluation <k>` when a stopping box of the convergence monitor is NaN or infinite. Before, a box that stayed
  non-finite never met the tolerance, so the solve ran to the evaluation limit and ended with `E_NOT_CONVERGED`; a box
  that was non-finite in only some evaluations did not stop the solve. Recorded boxes of the extended top (−18°) are not
  checked and do not stop the solve.
- **O₄ grid check.** `atmosphere.minor_absorbers.fine_grid` raises `ValueError` (`E_FINE_GRID`) instead of `SystemExit`
  when `spectra_fine.json` does not hold the 360–840 nm grid at 0.1 nm. The asset generator and
  `prepare_minor_absorbers` still stop with that message; other errors in reading the file keep their type.
- **IPRT case E1 tool.** `tools/iprt_e1/e1_layered.py judge` scores only the published SMART-G file, as `e1_default.py`
  does: another file gives `verdict: UNDECIDED` with `E_E1_REFERENCE` and exit status 2 (before, the limits alone gave 0
  or 1). The digest and both solar zenith angles come from a single read of the file.
- **Test data root renamed (test-only).** The optional root for the packed full-grid geometry cache and run logs used by
  `test_plan_queue` and `test_column_parallel` is now `SOSFUSE2_TEST_DATA_ROOT`. The previous name is no longer read: a
  run that sets only that name skips those cases unless `SOSFUSE2_SKY_SOS_ROOT` supplies the data, and the skip message
  names the new variable. `docs/ENVIRONMENT.md` and `docs/CHECKS.md` list the new name.
- **Upgrading an output folder.** The code identity of a table (`code_hashes`) hashes every production module of the
  package, and this version changes several of them, so rerunning a state in an output folder written by 1.14.1 or
  earlier stops with `E_OUTPUT_IDENTITY`; use a separate output root.

Checks

- **Stratosphere V1 reuses only measurements this code recorded.** `checks/stratosphere_checks.py` now writes
  `val_zero/zero_identity.json` with a code identity, the sha256 of `selftest_values.npz` and `full_35_values.npz` and,
  for the full measurement, the sha256 of the converged source bytes it was computed from. A later run reuses one of
  these two files only when the record names the current code identity and the file's bytes and, when `--full-source` is
  given, the full measurement only when it was computed from a file with the same content; a source given only through
  `SOSFUSE2_FULL_SOURCE` is not compared. Before, a measurement file in `val_zero/` was reused whatever code or source
  had written it. Computing the full measurement reads the whole source once; with `--full-source`, a run that could
  reuse it first reads the whole source to hash it, so a changed source is read twice. The new option
  `--regenerate-zero` computes both files again. Nothing is computed when the `--baseline` folder lacks either file: V1
  fails with `E_BASELINE_MISSING` on the row of that file, and a file that the folder has is compared with the one in
  `val_zero/` as found, without the record or the lock. Other files in `val_zero/` are not read or changed. The code
  identity is a sha256 over the package entries that provenance hashes (`content_identity.package_hashes`), so most code
  changes, but not comment changes, cause one new computation. It does not cover the files in `checks/fixtures/` or the
  selftest reference that `SOSFUSE2_SKY_SOS_ROOT` selects; after changing them, run with `--regenerate-zero`.
- **Stratosphere V1 runs on one measurement folder take turns.** The reuse check, the computation, the record and the
  comparison run under an exclusive `flock` on `<name>.lock` next to the folder that `<out>/val_zero` resolves to, where
  `<name>` is that folder's name (`val_zero.lock` unless `val_zero` is a symlink to a folder of another name). A run
  waits at most one hour, then fails V1 with `E_ZERO_LOCK`, as it does when the lock cannot be opened or taken. An
  existing `val_zero` must be a folder or a symlink to one; anything else, such as a broken symlink, fails V1 with
  `E_ZERO_IO` before any lock file or folder is made. Once the lock is held, V1 resolves `<out>/val_zero` again; when it
  now names another folder, or the folder it named was replaced, V1 fails with `E_ZERO_LOCK` (`E_ZERO_IO` when it is no
  longer a folder or a symlink to one) and nothing is measured or recorded. A change after this second check is not
  detected. The lock covers V1 only; the later checks of the same `--out` do not take it. Runs on different hosts take
  turns only on file systems whose `flock` works across hosts.
- **Stratosphere V1 failure reasons.** V1 fails with `E_BASELINE_SAME_PATH` before anything is written in `val_zero`
  when `--baseline` is the measurement folder (the same path after resolving symlinks, or the same existing folder, as
  with names that differ only in letter case) or its `selftest_values.npz` or `full_35_values.npz` is one of the two
  measurement files (a symlink to it or a hard link). The new code `E_ZERO_IO` covers a measurement that cannot be read
  for the reuse check and an `OSError` while the measurements are computed or they or their record are written; an
  unreadable record only means the measurements are computed again. A lock or computation failure fails V1 and every
  file row with its reason, and the other checks still run and write `strato_validation.json`; before, an `OSError`
  there ended the command. In the comparison, a measurement or baseline file that cannot be read, is not an NPZ archive
  or has an entry that is not an array or does not decompress fails only its own row with `E_ZERO_IO` instead of ending
  the command. Other exceptions of the computation still end the command.
- **Full source checks.** The full-grid check (`validate.full_queries`, used by the stratosphere V1 and by
  `solver_diagnostics --validate-mac`) reads the converged source once and reports the sha256 of the bytes it loaded, so
  a source replaced during the run is not recorded with the new file's hash. Its `source`, `h` and `chi` arrays are now
  read and checked before the geometry is built: a file that is not an NPZ archive, or whose `source`, `h` or `chi` is
  missing, does not decompress or is not a numeric array (an object array there is refused; other entries of the archive
  are not read), stops with `E_FULL_SOURCE_INPUT` (`the full source lacks <arrays>` for missing ones) instead of an
  exception after the geometry is built. A file that cannot be read stops with it before the geometry as before. The
  file's bytes are held in memory while its arrays are loaded.
- **Baseline log and selftest record.** `checks/gate_data/baselines/BASELINE_LOG.md` is shortened: earlier entries are
  omitted and the remaining lines are condensed. Baseline files, `manifest.json` and `anchors.json` are unchanged.
  `checks/fixtures/selftest_ref_simpson_meta.json` no longer records `generated_commit` or `previous.decision`; the
  source files of the record are identified by `numerical_sha256`, and the pinned `selftest_ref_simpson.npz` and its
  identity check are unchanged.

Fixes

- **MLX and homogeneous shells.** When a dispatch reaches the MLX transport, constants of a state with homogeneous
  shells stop with `E_LAYERS_BACKEND`, also when a solver is built without `create_configured` and also when another
  constant of the same call would fall back to NumPy, as `docs/ENVIRONMENT.md` states. The shell check comes before the
  other checks of the constants, so `E_LAYERS_BACKEND` also comes first when another constant of the same call has an
  error of its own (for example `E_PROFILE_N_MISMATCH`). Without MLX installed the wrappers still stop first with
  `E_MLX_UNAVAILABLE`.
- **Launch budget advice.** With homogeneous shells, an `E_LAUNCH_BUDGET` for a cell of observer sightlines (final
  outputs and convergence monitors) advises fewer path nodes per sightline or fewer sightlines per cell instead of fewer
  incoming directions.
- **Night sky.** `Site` refuses a non-finite or non-positive `pressure_hpa`. `night_sky`, and `airglow` unless
  `atmosphere=False`, refuse a non-finite or negative `water_mm` or `aerosol_mag_1um` and a non-finite
  `aerosol_exponent` with `E_NIGHTSKY_ATMOSPHERE`. With `aerosol_mag_1um=0` the aerosol optical depth is zero for any
  finite exponent (before, a steep negative exponent could make it NaN).

Documentation

- **Guides and README.** Stokes output: positive relative azimuth is counterclockwise from the Sun as seen from above
  (also in `meta.reference`); the quantized `Q/I` and `U/I` bound is an absolute rounding error in the ratio after
  clipping to [−1, 1]; the axes are named as in `meta['axes']` (`solar_elevation_deg`, `view`, `wavelength_nm`); an
  existing `--out` stops with `E_STOKES_OUTPUT_EXISTS`. `query_n` changes the observer queries only; the convergence
  monitors keep 24 nodes on the full grid and 6 on the reduced grid. `radiance_table` can switch the view path of a
  stored refracted source. `docs/ENVIRONMENT.md` lists the transports and switches refused with refraction, `refraction`
  as a `KSPLIT` reason and as a reason for the `KSPLIT` default of `0`, the queue modes that refuse shells or refraction
  (checked on the resolved backend, grid and worker count), `E_PIPELINE_MODE`, `E_RSS_BUDGET` and
  `E_PIPELINE_RSS_BUDGET`, and the `atmosphere` reader of `SOSFUSE2_OFFLINE`; it no longer says that the pipeline writes
  `timings-*.json` and `benchmark.json`, which come from `checks/solver_diagnostics.py`. `docs/CHECKS.md`: one `gate
  --gf` run checks the accumulation mode that `SOSFUSE2_DETERMINISTIC` selects; checking both modes takes two runs. The
  README gives the case E1 result of the default solver with homogeneous shells (1.13.0) and lists Python 3.11 as
  unsupported. `docs/MODEL.md`: an extended top takes its `usstd76` density block from the states file or from the three
  density options, a tabulated external profile cannot extend it, homogeneous shells extend it to their last boundary,
  which must equal `top_km` (`E_LAYERS_TOP`), and an unknown settings key stops with `E_SETTINGS_KEYS`.
  `docs/KNOWN_FAILURES.md` names the CUDA test with expected failures since 1.13.0 and how many of its cases are strict,
  and `docs/KERNEL.md` lists those cases and no longer says that rays at 1e-6 rad agree. `docs/NIGHT_SKY.md` gives the
  solar-flux range of the solar-cycle clamp from the bundled climatology and the luminance of the PALACE example behind
  the 0.1 % agreement (1.3883 × 10⁻⁴ cd m⁻², integrated over 360–830 nm), and `night_sky` takes a geometric
  (unrefracted) direction.
- **Model description.** `docs/MODEL.md` also names the archive arrays `view_elevation_deg` and `relative_azimuth_deg`
  of a Stokes archive, says that `--storage quantized` does not take `--dtype f8` (`E_STOKES_DTYPE`) and that
  `observer_directions` is `exact` whenever the NumPy observer is used, and gives `β₄₅₀` = 0.030255 km⁻¹, the scaling of
  `ρ_R` to the 0–80 km column of `exp(−h / 8 km)` (`ρ_R(0)` is 0.946 for `usstd76`), the factor 0.9152 that
  `rayleigh_column` `usstd` applies, the fixed extra polar cuts around the limb, the spectral settings keys
  (`E_SPECTRAL_MODE`) and the source field alone as what the 35 monitoring radiances evaluate. Its section on scattering
  orders no longer says that single scattering vanishes at 10° sunward elevation by SZA 105°; it stays at 3–7 % there up
  to 108°. `docs/MODEL.md` and `docs/CHECKS.md` describe the new `E_NONFINITE_OBSERVER`,
  `E_PERSISTENT_SERVICE_START_TIMEOUT` and `service_failure`, `docs/CHECKS.md` describes the V1 command of
  `checks/stratosphere_checks.py`, and `docs/ENVIRONMENT.md` and `docs/MODEL.md` say that the message of
  `E_BACKEND_AUTO` names what to pass.
- **Figures in the README and guides.** `docs/PERFORMANCE.md` no longer quotes a Monte Carlo cost multiple that
  `docs/VALIDATION.md` does not contain, and separates the 76 s wall time per state of the pre-1.1.0 kernel from its
  53–57 s of GPU kernel time. The headroom estimate lists its assumptions: the table's limits give 1.38× with
  `sos_slim_proj` unchanged, 1.72× needs a limit of about 4.9× for it, and the earlier 1.50× and the wall-time range
  built on it are replaced by 1.28–1.49× (1.75–2.18× with zero host gaps). `docs/MODEL.md` drops the measured truncation
  shifts for `clear_37`, the measured size of the log-blend nonlinearity and the A- and B-band optical depths, and
  `docs/VALIDATION.md` drops the per-wavelength means over the 48 SZA 93° cases, because their data are not in the
  repository. The `clear_02` rows are tied to `assets/states_v1.json`, the reproduction section gives the command for
  the 200 km rows, and the 1.14.0 times are marked as not comparable with the 1.10.0 times. `docs/NIGHT_SKY.md` gives
  the point-sampling loss and band-mean ratio for the 45 default spectral bands (26 % and 5.4× for the example spectrum)
  and for 45 equal-width bands (43 % and 6.0×). The README sentence on colour validation now matches
  `docs/VALIDATION.md` (only the purple-light timing and six chromaticities against unmatched states), and two last
  digits are corrected: the Korkin benchmark agreement is within 0.28 % (peak 0.2728 %), and the upper end of the Δv′
  range for NO₂ and O₄ together in Table 4 is +0.0064.
- **Tested configurations.** The 1.14.1 installed-package row of `docs/TESTED.md` now says that the full suite ran; it
  listed the `persistent` and `r17` exclusion of earlier releases, but the recorded run deselected no tests.
- **Public Python API.** The 1.x API table lists `sosfuse2.outputs.stokes` with `export_stokes`, which the `stokes`
  command calls to write a Stokes archive (the row names `observer_backend` and `E_BACKEND_AUTO`), and `load_stokes`,
  which reads it. The README writes the archive with the command and reads it in Python with `load_stokes`.
  `atmosphere.density.with_layers` is experimental and outside the 1.x API policy.

Tests

- **New and changed tests.** A host build of `solve/layered_rayleigh.cu` checks `ray()` and `sunlight()` against FP64
  evaluations (needs `clang++`), and `layered_observer._source` is checked with an xz component. Also tested: `query_n`
  from the settings through `create_configured` to the packed sightlines, both digests of the default PROFILE identity,
  the absolute azimuth convention of the night-sky coordinates and the layered launch caps of each phase. The signature
  test of layered states compares the signed heights with the heights the solver is built on, and checks that every
  shell boundary is one of them. The test of the MLX switches also checks that a state run stops on an invalid value
  before it signs the run, creates its output folder or prepares its grid. The CUDA Stokes comparison names the `cupy`
  observer for its three CUDA archive writes instead of `auto`, so it does not stop with `E_BACKEND_AUTO` on a CUDA host
  whose device check is unclear; the `auto` choice keeps its own tests. A test of the direct-beam table checks that
  components cut at a shell keep no column below zero, refracted or straight, and a column of exactly zero on straight
  rays that stay above the shell; it does not bound a column from above
  (`test_direct_table_columns_of_cut_components_are_not_negative`). `test_column_parallel` looked up the packed geometry
  under a name that `test_plan_queue` does not define; it now uses the current geometry signature, as `test_plan_queue`
  does. New tests hold rules of earlier releases that no test checked: unknown, duplicate and non-runnable state ids
  (`E_STATE_ID`), one lock per GPU of a multi-GPU plan, each explicit switch in the recorded numerical environment, the
  manifest, digest and member-name checks of the cache store, the accepted `SOSFUSE2_KSPLIT` and `SOSFUSE2_BLOCK_SIZE`
  values, the floor of the numerical comparison, and the input checks of the MYSTIC comparison scripts
  (`docs/validation/mystic/test_harness.py`).
- **Grazing-ray test cases.** The CUDA comparison of grazing solar rays with homogeneous shells
  (`tests/test_layered_default.py::test_cuda_solar_grazing_against_numpy`) now reports each air case, angle and quantity
  (solar cut, solar column, first-order radiance) on its own, and adds rays 1e-6 rad from the solar axis. On a CUDA
  device 9 of its 30 cases are outside the tolerance and are strict expected failures: the solar cut at 1e-8, 1e-7 and
  1e-6 rad with either air, and with the density ratio of 10⁶ the column at 1e-8 rad and the first-order radiance at
  1e-8 and 1e-7 rad. The other 21 cases are checked: the column and the radiance at 1e-6 rad, every quantity at 1e-5 and
  1e-4 rad, with the case-E1 densities the column and the radiance at 1e-8 and 1e-7 rad, and with the density ratio of
  10⁶ the column at 1e-7 rad. Only a failed comparison counts as an expected failure; an error while compiling or
  preparing the probe is reported as errors and fails the run. Before, the whole test was one strict expected failure; a
  run without a CUDA device now reports 30 skipped cases where it reported one.
- **Stokes tests check the stated bounds.** The `stokes_q/1` codec test now checks the 2e-4 relative error of `I` on a
  slice whose `ln(I)` range is 26.199, just inside the 26.2 limit, including two values next to a midpoint between
  quantization steps, and that a range of 26.201 is refused; before, it checked a narrow slice only. Lossless archives
  are compared value for value with the query (`f4` after one cast from `f8`), not within 1e-3 of the peak. The host
  test of the CUDA path also checks that an exact query with reused ray bundles still launches on the device.
- **Night-sky tests.** The airglow checks against the PALACE example spectrum hold the agreement stated in
  `docs/NIGHT_SKY.md`: 0.35 % in each of the five intervals between 360 and 750 nm (stated as about 0.3 %) and 0.1 % in
  luminance; they allowed 1 % before. The zodiacal table test compares all 182 values of Table 17 of Leinert et al.
  (1998), its eight empty cells and both table axes with a second copy of the table kept in the test; it replaces a
  smoothness check that allowed neighbouring cells to differ by up to a factor of 2.5.

Corrections

- **Earlier entries.** 1.14.0, *Stokes output changed format*: the `Q/I` and `U/I` rounding error is an absolute error
  of at most 0.5/32767 ≈ 1.53e-5 in the ratio after clipping to [−1, 1], not 1.5e-5. 1.13.1, *Refusals and records*: a
  stored source whose array does not match its wavelength axis stops with `E_SOURCE_SHAPE`, and one whose wavelength
  axis differs from the wavelengths of the table with `E_SOURCE_WAVELENGTH`, not with `E_SOURCE_CONTRACT`; a damaged
  source archive stops with `E_SOURCE_CONTRACT` as stated. 1.13.0, *Opt-in refraction*: a stored source is queried with
  the same `solar_refraction`, and `radiance_table --observer-refraction` or `--no-observer-refraction` selects the view
  path. Besides MLX, the persistent service and kernel flags, refraction also refuses a ground SH degree and any of
  `SOSFUSE2_KSPLIT`, `SOSFUSE2_KSPLIT_VERIFY`, `SOSFUSE2_DETERMINISTIC`, `SOSFUSE2_FASTMATH`, `SOSFUSE2_FMAD` and
  `SOSFUSE2_FL_PROJECT` set to a value other than empty or `0`. 1.13.0, *Refusals before preparation*: `pipeline`
  refuses shells in every queue mode except the legacy queue with one worker (`--legacy --workers 1`, or `--legacy` when
  the automatic count is 1), including the GPU lock it takes by default without `--legacy`, not only with `--gpu-lock`
  or `--persistent`. 1.9.0: the speedup of a 200 km, degree-24 state without the stratosphere is about 14 times, not 13:
  `docs/PERFORMANCE.md` gives 1,863 s and 136.8 s, a ratio of 13.6.

## 1.14.1

- **Log-blended against linear source interpolation.** `docs/VALIDATION.md` adds a section that compares the engine's
  log-blended source interpolation with linear interpolation for state A at 555.8 nm on three grids that halve every
  height and `χ` interval (44 × 75, 87 × 149 and 173 × 297). The difference between the two rules shrinks by a factor of
  about four per refinement (observed order 1.77–2.06 at the Figure 1 pixel and seven monitoring directions). At SZA
  99°–108° it is −2.0 % to −5.1 % on the default grid, where log-blended radiance lies 0.24–0.81 % below the finest grid
  and linear radiance 1.6–4.2 % above it. Table 23 of `docs/VALIDATION.md` is new; the table of engine versions is now
  Table 24. The data are in `docs/validation/interp_rule_grid_556nm.csv`.
- **Nonlinear interpolation in the model description.** `docs/MODEL.md` (*Iteration*) separates the two reasons why
  iterates are not scattering orders and states three leading-order properties of the log blend: positive homogeneity,
  its interpolation error, and the excess when two sources are interpolated together. *Scattering orders in twilight*
  notes the error of the third-and-higher share.
- Apart from the version number, the package code is unchanged.

## 1.14.0

- **Stokes output changed format (breaking for direct readers).** `stokes` now stores `I`, `Q` and `U` as float32
  without compression by default and no longer stores `DoLP` or `AoLP_deg`. Read every archive with
  `sosfuse2.outputs.stokes.load_stokes(path)`, which returns `I`, `Q`, `U`, `DoLP` and `AoLP_deg` in one shape for
  the new formats and for archives written by 1.13.1 and earlier. Scripts that call `np.load(out)['DoLP']` must
  switch to `load_stokes`. `--dtype f8` keeps double precision, `--compress zlib|zstd` compresses (`zstd` uses the
  `zstd` program, Python 3.14 `compression.zstd` or the `zstandard` package, and stops with `E_ZSTD_MISSING` without
  one), and `--storage quantized` writes the `stokes_q/1` encoding: `ln(I)` in 16 bits per solar elevation (relative
  rounding error at most 2e-4) and `Q/I`, `U/I` in 16 bits (rounding error at most 1.5e-5), zlib by default. A slice
  whose `ln(I)` range is too wide for that bound stops with `E_STOKES_Q_RANGE`; use the default lossless format there.
- **Stokes queries on CUDA.** A source solved on CUDA without refraction is now queried on the GPU when CUDA is
  available on the querying host (`--observer-backend auto`, the default; `numpy` keeps the NumPy observer, which also serves refracted sources).
  By default the GPU uses the tabulated angular approximation that the radiance table already uses; `--exact`
  evaluates each direction directly. Against the exact query the tabulated one differed by at most 6.9e-6 of the
  peak `I` in four bundled states. Sightlines are prepared in blocks, ray bundles are built with array operations
  and reused across wavelength chunks, and `--view-file` reads one `EL AZ` pair per line (many `--view` options
  parse slowly). `--view` is no longer required when `--view-file` is given. `--geometry-cache` and `--batch` set the
  shared geometry folder and the solar elevations per query bundle. Times are in [Performance](PERFORMANCE.md).
- **Faster refraction.** With `solar_refraction` and `observer_refraction` on, the host reuses view-ray classes,
  knots and combined coefficients across solar elevations within a chunk and builds the refracted ground values only
  for lit rays. The device skips shadow-boundary probes on segments that are wholly lit or dark, shares the
  wavelength-independent straight-ray geometry across lanes with a secant search, and builds one rotation per curved
  sightline node. Refraction-off tables are unchanged; refraction-on tables moved by at most a few parts in 1e6.
- **Tables from extended-top sources.** `python -m sosfuse2.outputs.radiance_table` on a stored source solved with
  density options (for example a 200 km top) stopped with `E_SETTINGS_TOP`, because the bundled state has no
  `density` block. A bundled state without one now takes the density options its source was solved with; a state
  that names its own density keeps it and is still compared with the source.

## 1.13.1

- **SZA 96° scoring for IPRT case E1 is now distributed.** `tools/iprt_e1/mc_sza96.csv` holds the unguided Monte Carlo
  values and standard errors for the 324 directions (CC0 1.0), and `e1_default.py judge --reference` scores SZA 96°
  with the registered limits and reports χ². Applied to the 1.13.0 engine output it gives the published values
  (+0.024 / 0.296 / 0.410 / 0.116 %, χ² 351.4 on 324 degrees of freedom). The judge reports an undecided result (exit
  status 2) when a cell's relative SE exceeds 0.20 % or the file does not match its SHA-256.
- **Grazing solar rays with homogeneous shells.** The known FP32 limit within about 1e-7 rad of the solar axis is
  unchanged. A probe on the case-E1 shell grid bounds its effect there (solar-transmission differences of about 1e-5
  or less), and a CUDA test covers near-axis incoming directions under both compile option sets (`docs/KERNEL.md`).
- **Layered first-order launches.** Ray-mode launches now cap the first-order work in each shell cell they cross, as
  cell-range launches already did, so one launch stays within the time budget. Case-E1 output checks are in
  [Tested configurations](TESTED.md).
- **Refusals and records.** Baseline writes (`--bless`, `--bless-numpy`, `--record-baselines`) are refused outside a
  writable source checkout. A stored source whose array does not match its wavelength axis, or a damaged source
  archive, stops with `E_SOURCE_CONTRACT`. Truncated FITS headers are refused. A failed density attach restores the
  previous state. Timed refraction launches record their windows in the kernel events.
- **Tests.** Two layered tests that failed on Linux CI in 1.13.0 now check the legacy profile digest only on the
  platform that recorded it and compare a near-zero path length with an absolute tolerance; no solver output changed.
  Gate tests run from an installed package. Same-device CUDA comparisons use the repeat tolerance `rtol = 1e-5`
  (`docs/CUDA_REPRODUCTION.md`). The MC reference file is kept byte-exact on checkout (`.gitattributes`).

## 1.13.0

- **Opt-in refraction.** The settings `solar_refraction` and `observer_refraction` (default `false`) bend the direct
  solar beam to every scattering point and to the ground, and the observer's line of sight. Paths between scattering
  points stay straight. One device thread follows each ray and wavelength lane in FP32 (`backends/refracted.cu`,
  `solve/refracted_transport.py`); the shadow boundary is searched on the device and view rays of one class share
  their knots. Tables and sources carry a `refraction` record, and a stored source is queried only with the same
  refraction settings. The opt-in needs US Standard Atmosphere air without an external profile and the standalone
  NumPy or default CUDA transport (no MLX, persistent service, kernel flags or split-transport switches); other
  combinations stop with `E_REFRACTION_*`. With both settings off,
  results are unchanged. Measured effects are in the README, *Limitations*.
- **Homogeneous shells in the default solver.** An external profile with `kind: 'layers'`
  (`atmosphere.density.with_layers`) keeps air constant inside each shell. The device divides every path piece at the
  shell boundaries and at the solar tangent points, the solar column is a sum of chords, the emitting point takes the
  air of its shell, and source heights include the shell boundaries. The warm passes run the direct kernels of
  sections 14–16. The setting `query_n` sets the observer nodes per path piece. Shells need one wavelength, pure
  Rayleigh air, a black surface and the same transports as refraction; other states stop with `E_LAYERS_*`.
- **IPRT case E1 with the default solver.** In a pre-registered run with the case-E1 shells, the default solver passes
  all four limits at SZA 93° against SMART-G and at SZA 96° against a new unguided Monte Carlo run
  ([Validation](VALIDATION.md#default-solver-with-homogeneous-shells-1130)). `tools/iprt_e1/e1_default.py` runs the case
  with `default_settings.json` and scores SZA 93°.
- **Launch division.** Warm cell-range launches put cells side by side up to the multiprocessor count when their blocks
  fit, so one slow cell no longer serialises a launch. Radiance and source arrays are unchanged.
- **Repeat checks.** `gate --stage` in deterministic mode passes on the repeat tolerance (`rtol = 1e-5`) and records
  whether output hashes agree as a diagnostic. Anchor rows of extended runs are checked at `1e-5`. A repeat comparison of
  empty arrays fails with `E_REPEAT_EMPTY`.
- **Refusals before preparation.** Queue modes that cannot run a state stop before preparation: shells with
  `--gpu-lock` or `--persistent`, refraction with `--persistent`. `profile_mean` ozone temperature with shells stops
  with `E_LAYERS_OZONE_PROFILE`. `LAYERED_AIR` is an automatic kernel flag and cannot be set in a configuration.
- **Known limit.** Within about 1e-7 rad of the solar axis, the FP32 ray constants of the shell walk do not fix the
  solar tangent cut. With an air density ratio of 10⁶ between two shells, first-order radiance of such rays differs
  from NumPy by up to 0.5 %; with case-E1 densities it stays within the test tolerance (`docs/KERNEL.md`).
- **Upgrading an output folder.** The code identity of a table changes with the version. Rerunning a state in an output
  folder written by an earlier release stops with `E_OUTPUT_IDENTITY`; choose a new output folder.
  [Release test results](TESTED.md#release-1130)

## 1.12.1

- **Night-sky time check.** `nightsky.geometry.julian_date` and `mean_solar_time` checked only that a datetime had a
  `tzinfo`. A `tzinfo` whose `utcoffset()` returns `None` leaves the datetime naive, and the conversion to UTC then read
  it as the host's local time, so `night_sky` returned components for the wrong time. Such a datetime now stops with
  `E_NIGHTSKY_TIME`. Results for datetimes with a UTC offset are unchanged.
- **Documentation.** The README and the guides in `docs/` are rewritten in shorter technical English, with acronyms
  defined at first use and repetition merged. Statements were checked against the code and corrected where they
  differed: incident-direction intervals follow the shadow-cylinder rings, the angular path projects with
  `sh_project`, the fixed ozone columns are at 213, 233 and 253 K, the `gpu` extra lists all its wheels,
  `prepare_minor_absorbers` needs `--download` or `--cia`, Anderson history stays on the host under
  `SOSFUSE2_DETERMINISTIC=1`, aerosol optical depth is constant below 400 nm in the night-sky floor, the zodiacal range
  boundary is at 15 degrees, and the Koomen et al. (1952) DOI is corrected. Measured values and conclusions are
  unchanged.
- **Tests and tools.** New night-sky tests cover band edges, month and hour ends, solar flux scaling, zodiacal colour at
  60 degrees and the sun-side gap. `tools/cuda_compare.py` reads the package version instead of a fixed number.
- **Solver and tables.** Solver, transport and table code are unchanged from 1.12.0 apart from the version string.
  [Release test results](TESTED.md#release-1121)

## 1.12.0

- **Default radiance and convergence.** The default full-grid CUDA check reproduced the 1.11.1 result.
  The maximum relative radiance difference from the fixed G-F table was 7.944e-6, with 8, 7 and 7 source
  evaluations across the three wavelength chunks. Every value of the standalone `clear_34` table equals the 1.11.1
  table. The solver and table code are unchanged. [Release test results](TESTED.md#release-1120)
- **Night-sky components.** The new package `sosfuse2.nightsky` computes three components that the radiance tables do
  not contain, for one time, place and line of sight: airglow from the PALACE v1.0 climatology for Cerro Paranal,
  zodiacal light from Table 17 of Leinert et al. (1998), and the faint-starlight term of the La Palma sky-brightness
  formula. The result is on air wavelengths from 360 to 830 nm in steps of 0.02 nm, in the unit of the tables, with
  functions for band means, luminance and magnitudes. It is a post-processing step: the solver and the table code do
  not use it, and table values are unchanged. [Night-sky components](NIGHT_SKY.md)
- **New asset.** `assets/airglow_palace_v1.npz` holds the PALACE line, continuum and variability data between 360 and
  830 nm under CC BY 4.0 (`THIRD_PARTY.md` §14). `tools/nightsky/build_airglow_asset.py` rebuilds it from the three
  published data files and records their SHA-256 digests.
- **Checks of the new package.** For the annual night mean at the zenith it reproduces the example spectrum
  distributed with PALACE to about 0.3 % in five intervals between 360 and 750 nm, and its luminance to 0.1 %. The
  zodiacal table equals the printed Table 17 in all 182 tabulated cells.
- **Package layout.** `nightsky` is an eleventh layer in `docs/ARCHITECTURE.md`. No other layer imports it. The
  `code_hashes` of a table written by this version have keys for its three files.
- **Upgrading an output folder.** As with every release, the code identity of a table changes with the version.
  Rerunning a state in an output folder written by an earlier release stops with `E_OUTPUT_IDENTITY`; choose a new
  output folder.

## 1.11.1

- **Default radiance and convergence.** The default full-grid CUDA check reproduced the 1.11.0 result.
  The maximum relative radiance difference from the fixed G-F table was 7.944e-6, with 8, 7 and 7 source
  evaluations across the three wavelength chunks. Every value of the standalone `clear_34` table equals the 1.10.6
  table. [Release test results](TESTED.md#release-1111)
- **Upgrading an output folder.** The results of the release checks are unchanged, but the moved code has a new
  identity. Rerunning a state in an output folder written by an earlier release stops with `E_OUTPUT_IDENTITY`; choose
  a new output folder. The query cache, whose key includes `jobs/pipeline_execution.py`, is rebuilt on use.
- **Host code of a CUDA launch.** The code is divided by topic. `solve/source_solver.py` keeps `Kernel`, its constants
  and its compiled programs. `solve/transport_launch.py` holds the steps of one launch, `solve/launch_budget.py` the
  launch sizing, `solve/fast_transport.py` the direction tables and the fast launch, `solve/sh_sidecar.py` the SH
  sidecars and `solve/ksplit_plan.py` the KSPLIT visitor plan. The methods are still reached through `Kernel`. The
  `code_hashes` of a table written by this version have keys for the five new files.
- **Anderson history.** `Solver.solve` keeps the earlier iterates in `_AndersonHistory` and `_Ring` of
  `solve/source_iteration.py`. The mixing formula is unchanged. The arrays of one history update are released when the
  update ends; previously the stacked residual array stayed allocated during the next transport evaluation. A solve that
  fails also clears its per-wavelength lists.
- **Queue controller and persistent service.** `jobs/pipeline.py::run_queue` is divided into `queue_environment`,
  `ServiceProcess`, `Children` and `record_events`, and the service of `jobs/pipeline_execution.py` into
  `ResidentService` and `GpuPieces`. A service whose process cannot be created now closes its log.
- **Kernel guide.** `backends/kernel.cu` gains a map of its sections, a marker line at the start of each section and a
  comment above each entry point. Its preprocessed tokens are unchanged. `docs/KERNEL.md` lists the sections, the entry
  points with the host functions that name them, and the compile symbols; `tests/test_kernel_guide.py` keeps the
  comments and the tables in step with the code. Compiled programs are cached under the source text, so the first run
  with this version compiles them again.
- **Task table and tests.** `AGENTS.md` has new rows for the command-line run of one state, the queue and its plan,
  Anderson acceleration, CUDA launch steps, the shared cache store, Stokes spectra, the kernel guide, density profile
  tables and spectral sampling. The stratosphere host test imports `Kernel` directly, the plan test reads the commands
  that `plan_queue` builds, and the LUT role test reads every module of `solve/`. New tests cover the Anderson history
  on a stand-in for device arrays (`tests/device_double.py`), the field list of a launch, the queue controller and the
  persistent service.
- **Documentation.** The README's limitation on refraction gives the change in zenith total radiance in a backward
  Monte Carlo run that bends every ray path. `docs/CHECKS.md` says what G-P and G-F compare.

## 1.11.0

- **Default radiance and convergence.** The default full-grid CUDA check reproduced the 1.10.7 result.
  The maximum relative radiance difference from the fixed G-F table was 7.944e-6, with 8, 7 and 7 source
  evaluations across the three wavelength chunks. [Release test results](TESTED.md#release-1110)
- **Homogeneous-shell Rayleigh solver (opt-in).** `sosfuse2.solve.layered_rayleigh.solve_layers` (CUDA) and
  `sosfuse2.solve.layered_observer.query` solve polarised Rayleigh scattering in homogeneous spherical shells, the input
  of IPRT case E1, without smoothing the shell boundaries into a profile table. No command or default run calls them,
  and the default full-grid check is unchanged. `tools/iprt_e1` runs case E1 with the settings fixed before the
  run and scores it against the SMART-G result file. [Validation](VALIDATION.md#iprt-spherical-test-case-e1)
- **Reusing saved sources.** A source is rebuilt on the built-in grid only when every recorded grid count, quadrature
  setting, refinement and block size matches that grid. Other sources are restored from their recorded settings.
  Previously a source with Legendre order 32, the order of the built-in grids, could be rebuilt on the built-in grid
  even when its other grid settings differed.
- **Settings read at the start of a run.** Invalid `SOSFUSE2_MLX` and `SOSFUSE2_MLX_TILE_SAMPLES` values stop a run
  before any host evaluation. The command that makes tables from stored sources reads its numerical settings before
  it replays a packed table.
- **Unreadable optics tables.** An external optics table that cannot be read when its digest is computed now raises
  `E_OPTICS_TABLE_READ` instead of `E_SOURCE_OPTICS`.
- **Stratosphere checks.** When an output directory lacks the zero-layer measurements in `val_zero/`, the stratosphere
  check computes them with the NumPy writers, which needs `g++` or `clang++`, before comparing them with the fixed pair.
  The full-grid measurement takes its converged source from `--full-source` or `SOSFUSE2_FULL_SOURCE`. Without one, V1
  fails with `E_FULL_SOURCE_INPUT` and the other checks still run.
- **Ray-geometry workers.** The workers' source-file check now covers `rays/column_table.py` and
  `atmosphere/slant_columns.py`, so a change to either file stops a worker before it computes cells.
- **Documentation and tests.** The MYSTIC input description gives 257 Legendre moments (degrees 0–256). The plan
  and launch test instructions use `pytest --pyargs`. Repeated-preparation tests state their relative tolerance of 1e-3.

## 1.10.7

- **Default radiance and convergence.** The default full-grid CUDA check reproduced the 1.10.6 result.
  The maximum relative radiance difference from the fixed G-F table was 7.944e-6, with 8, 7 and 7 source
  evaluations across the three wavelength chunks. [Release test results](TESTED.md#release-1107)
- **Linear polarisation from a saved source.** The new `stokes` command uses NumPy to write I, Q, U, degree of linear
  polarisation and polarisation angle at selected solar elevations and sightlines. The archive records the viewing
  axes and the meridian used to define Q and U. The default table still stores total radiance.
- **Reusing external optics.** Saved sources record SHA-256 digests for active external tropospheric and stratospheric
  optics tables. Both table commands check those digests when reusing a source. If a file changed in place or an old
  source lacks a required digest, `E_SOURCE_OPTICS` asks for a new solve. Sources using only bundled optics still work.
- **Grid and numerical settings.** When the state runner selects the reduced NumPy grid automatically, it prints
  `W_REDUCED_GRID`. The table metadata and completion record identify that grid. New table metadata records the column
  methods and explicit environment settings for the solve or query. Invalid MLX and KSPLIT settings now raise errors.
  The default CUDA memory fallback still permits unsplit transport. The strict-mode error explains how to enable it.
- **Python API and tests.** The architecture guide lists the proposed 1.x API and the stopping settings for a direct
  `Solver.solve()` call and the state runner. Shared atmosphere, cache and observer routines now follow the package's
  layer order. Tests check the import paths, Stokes output, source reuse, grid reporting and numerical settings.
- **Reproducing the checks.** A tool assembles and verifies a G-F bundle around the separate fixed reference table.
  A second tool compares CUDA arithmetic settings on two devices. An optional, manually triggered CI workflow checks
  CUDA against NumPy at widths of 1 and 15 wavelengths. The guides cover building a wheel, proposed platform support,
  inputs for the validation tables and the conditions behind the published performance measurements.
- **Scope of the model comparisons.** The validation guide identifies the engine version used for each comparison.
  The refined-grid luminance estimate uses corrections at three wavelengths. The model notes explain how log
  interpolation affects scattering-order estimates and when a truncated aerosol phase function becomes negative.
  The README quantifies refraction for direct single scattering and identifies the night-sky floor omitted at Paranal.
- **Backward Monte Carlo reference.** The README and validation guide now link to the separately published solver
  used for the reference spectra and luminance comparisons. [spherical-backward-mc v0.1.0](https://github.com/cheek-walnut/spherical-backward-mc/tree/v0.1.0)

## 1.10.6

- **Phase 2 queries choose their arithmetic by use.** Radiance-table rays read the angular direction table, and
  observer monitor rays contract the coefficients directly, however many rays a launch carries. Before, a launch switched
  between the two at a ray-count threshold, so the persistent service, which groups rays differently from a sequential
  run, could use a different arithmetic for the same ray. Table first-order scattering follows the same rule. A table
  and an observer query of the same direction can still differ by the interpolation error of the table. Memory and
  launch-time limits can still move a launch to another kernel, as before.
- **Partial corner pairs in the angular table query.** The query reads two table rows at each of two heights. When only
  one row of a pair has a table, the missing row now contributes zero; before, the query skipped the pair when its first
  row was missing and read through a null row pointer when its second row was missing. This can happen only if the
  kernel that marks visited cells and the query round a cell boundary differently, which we have not observed. With both
  rows present, the query reads the same rows as before. A new CUDA test makes one row of each pair missing and compares
  the table query with direct contraction.
- **Default GPU lock and silent fallbacks.** Without `--gpu-lock`, the pipeline now locks a file in the temporary
  folder with the user id in its name, instead of one `sosfuse2_gpu.lock` shared by all users of that folder; the
  commands written by the plan queue for several GPUs use the same per-user names. Users who share one GPU pass the
  same `--gpu-lock` file to all of their runs. Two fallbacks that dropped the reason now warn with the exception type:
  `W_PACKAGE_METADATA` when the installed package record cannot be read, and `W_PLAN_CPU_PROBE` when the CPU probe of
  the plan queue fails. Unused names were removed and the remaining broad exception handlers are documented.
- **Paranal top by scattering order.** In the two Paranal solves of 1.10.5, the first-order term gives
  83 % of the zenith luminance rise at −8° with the 200 km top and 96.5 % to 98.3 % of its reduction of the slope step,
  while multiple scattering gives most of the rise from −10° on. *Measured twilight brightness* in `docs/VALIDATION.md`
  gives the split, computed from `docs/validation/paranal_top_km.csv` without new solves.

## 1.10.5

- **Eight states on a finer grid.** The eight bundled states of Table 20 were solved again at three wavelengths with the
  1.9.0 package, on a grid of 117 height nodes and a 0.25° solar zenith angle step with an Anderson tolerance of 1e-5.
  Against the backward Monte Carlo (MC), the mean MC / engine − 1 for luminance becomes −0.003 % at SZA 99° and
  +0.003 % at 108°, with +0.21 % at 102° and +0.22 % at 105° remaining (the default grid gives +0.25 % to +0.98 % from
  99° to 108°). Table 22 of `docs/VALIDATION.md` is new; the table of engine versions is now Table 23. The data are in
  `docs/validation/backward_mc_states_grid.csv`.
- **Paranal slope step.** Solving `clear_89` at Paranal with 80 km and 200 km tops, with first-order scattering exported,
  shows that the change of slope of the zenith luminance at −8° solar elevation comes almost entirely from the handover
  from first-order to multiple scattering. It appears with both tops and is larger with the default 80 km top. A 200 km
  top raises the zenith luminance by 9.3 % at −8° and 18 % at −15°. The data are in `docs/validation/paranal_top_km.csv`.
- **Packaging and links.** The sdist now includes `tools/`. Two old entries now point to *Experimental MLX transport
  (Apple silicon)* in `docs/ENVIRONMENT.md` and to `docs/TESTED.md`. Apart from the version number, the package code is
  unchanged.

## 1.10.4

- **Backward Monte Carlo reference.** A backward Monte Carlo (MC) solver written for these comparisons, which shares no
  code with the engine and reads the same per-layer MYSTIC input, joins Figure 1 at six solar zenith angles from 93° to
  108° (solar elevations −3° to −18°). At the Figure 1 pixel, the MC / engine ratio averaged over the 30 wavelengths
  lies within 0.08 % of 1 at SZA 93° and 96°, and 0.39 % to 0.85 % above 1 from 99° to 108°. For state A at 555.8 nm, a
  height grid of 117 nodes with a 0.25° solar zenith angle step brings the engine within about one MC standard error
  from SZA 99° to 108°. The
  new section *Backward Monte Carlo reference (1.10.4)* of `docs/VALIDATION.md` describes the MC and its checks (Table 19), the
  eight bundled states at SZA 99° to 108° (Table 20) and the engine grids (Table 21); the table of engine versions is
  now Table 22. The data are in `docs/validation/backward_mc_spectra.csv`, `backward_mc_states.csv`,
  `backward_mc_93_luminance.csv` and `engine_grid_mc_556nm.csv`.
- **Bundled states in deeper twilight.** Panel (d) of Figure 3 compares the MC with the 1.9.0 `point` tables of the
  eight states on the default grid at six pixels from SZA 99° to 108°. MC / engine − 1 averages +0.25 % at 99° and +0.65 % to +0.98 % from
  102° to 108°, and the difference varies between states and pixels by more than the Monte Carlo noise.
- **More MYSTIC runs in Figure 1.** New seeds on the same input files add 32 runs to each SZA 93° cell and 64 to each
  SZA 99° cell, and raise the SZA 102° cells from 46 to 213 runs and the SZA 105° cells from 212 to 416 or 417. At SZA
  93°, the inverse-variance mean MYSTIC / engine ratio is now 0.9988 ± 0.0003, 4.3 standard errors below 1 (0.9976 ±
  0.0011 from the earlier runs alone). The MC agrees with MYSTIC at that angle, and giving the observer level its own 0.1 km layer in the
  MC input moves the MC to within 0.03 % of the engine, so part of the offset lies in the layering of the shared input.
  At SZA 102° and 105°, the means are now 1.0052 ± 0.0040 and 1.0049 ± 0.0051 (1.0085 ± 0.0088 and 1.0022 ± 0.0073
  before). Tables 1 and 2, `mystic_compare.csv`, `mystic_compare_102.csv` and `mystic_compare_105.csv` are updated.
- **Figure 1 layout.** Panel (a) shows the absolute spectra of the engine, the MC and MYSTIC at the six solar zenith
  angles (MYSTIC up to 105°), and one panel per angle gives the difference of each reference from the engine. Apart from
  the version number, the package code is unchanged.

## 1.10.3

- **Figure 1 reaches solar zenith angle 105°.** MYSTIC runs at SZA 105° (solar elevation −15°) join the same-input
  comparison: 6,360 runs on the input of the other angles, compared with the −15° row of the same 1.9.0 engine table.
  The inverse-variance mean MYSTIC / engine ratio over 30 wavelengths is 1.0022 ± 0.0073, with per-wavelength standard
  errors of 3.4–4.4 %. Tables 1 and 2 of `docs/VALIDATION.md` gain a 105° row, and the data are in
  `docs/validation/mystic_compare_105.csv`.
- **Figure 1 layout.** The figure, also the README figure, no longer overlays the spectra on a logarithmic axis, where
  differences of a few per cent were too small to see. Each solar zenith angle has its own panel on a linear axis, with
  both spectra divided by the engine's 30-wavelength mean, and a sixth panel gives the mean ratio at each angle.
  The package code is unchanged.

## 1.10.2

- **Tests on Linux x86-64.** The numerical equivalence check used by the tests now allows rounding noise down to
  1e-12 of each array's largest value. Entries that cancel to nearly zero (about 1e-20 beside 2e-4) are rounded
  differently by the compiled host library and the NumPy path on x86-64, which made three host-cache and sun-method
  tests fail there. Results and tolerances of the engine are unchanged.

## 1.10.1

- **Upgrading an output folder.** Although the NumPy reference run produced identical table arrays and convergence
  results, moving production code changed its identity and cache keys. Rerunning in an output folder written by an
  earlier release, including 1.9.x, stops with `E_OUTPUT_IDENTITY`. Choose a new output folder; affected caches rebuild
  on use.
- **Finding the code to change.** `solve/configuration.py` resolves a state's settings, `solve/build.py` assembles its
  solver, and `jobs/run_storage.py` handles output, resume checks and locks. Each solver receives its kernel at
  creation, and each packed geometry cache receives its worker setting at creation. Previews import the renderer as an
  ordinary module, and production files and the caches they affect are registered in `foundation/dependencies.py`.
- **Checking a first change.** The [contributor guide](../CONTRIBUTING.md) links the walkthrough to a test for each
  task. CI runs the required offline CPU check before fetching the IPRT inputs.

## 1.10.0

- **CUDA transport.** Stratospheric first scattering and Anderson history can remain on the GPU. Warm phase 0 requires
  fewer passes per transport point and uses a centred quadratic angular lookup, while ground and table queries retain
  the cubic lookup. Phase 2 accelerates table queries on the GPU and uses two-sample transport for table first
  scattering.
- **Host preparation.** Workers share read-only geometry by file offset and reuse wavelength-independent ray paths.
  Stratospheric table columns can be prepared in parallel, and the next wavelength group prepares while the current
  group solves. A C99 library accelerates column integrals when a C compiler is available.
- **Apple silicon.** Experimental MLX transport now supports observer and table queries, a reflecting ground, the
  stratospheric aerosol layer and extended domains up to 200 km. See the [timings](PERFORMANCE.md#release-1100) for
  the CUDA production grid and the MLX small grid, and [tested configurations](TESTED.md) for reference comparisons.

## 1.9.3

- **Checks that passed without comparing.** `gate --stage` stops with `E_GATE_SOLVE` when both solves fail or a sample
  is empty, and in deterministic mode (`SOSFUSE2_DETERMINISTIC=1`) it also requires the two runs to give the same
  outputs. Checking a CUDA-only fixed state with results of another backend stops with `E_GATE_CONFIG`.
  `--bless` applies the fixed references to its second run too, and a pair of empty arrays no longer passes. The hash
  of the check files now enters the identity of a staged run, so results staged with an earlier version cannot be used
  with `--bless --staged`.
- **Cache integrity.** Each aerosol column of the endpoint cache (`aerosol/<name>.f4`) has a `.f4.sha256` marker, and a
  column whose length does not match its endpoints is refused. The cache store moves columns as checked pairs: a stored
  pair that differs from the local one is reported as `E_CACHE_CONFLICT`, a push reads each column payload back at most
  once, and a stored endpoint archive must name the requested key in its manifest. Large-grid preparation stops with
  `E_VPROD_CELL_RANGE` on a record outside the cell range. The geometry, host, sun-column, query and stratospheric
  attachment cache keys change, so the first run after upgrading prepares them again.
- **Records and archives.** The `meta.json` inside a `pack` archive leaves out absolute paths, process IDs and the GPU
  entry, and the archive's tar members carry no owner names or IDs; the loose `meta.json` beside the table keeps them.
  A rerun marks the previous record incomplete before it replaces any file, and writes `source.npz` through a temporary
  file.
- **Options.** `--block-size` given alone is recorded in the signed settings (`settings.kernel`), and both table
  commands restore it from the source. `--block-size` and `SOSFUSE2_BLOCK_SIZE` that disagree stop with
  `E_KERNEL_BLOCK_SIZE` in every entry point. `precompile --cache` is no longer overridden by `SOSFUSE2_COMPILE_CACHE`,
  and `--config NAME` refuses a name with a path separator. `tables_from_sources` treats a process as a running state
  solve only when Python runs the solver as its script or `-m` module, including solves started without `--id` or
  `--work-root`, so an editor or `git diff` naming the file no longer hides a state from the batch.
- **Validation scripts.** The MYSTIC scripts in `docs/validation/mystic` stop with `E_ENGINE_MISSING` when a requested
  engine result is missing (`--allow-partial` relaxes this), refuse to resume plans started with earlier scripts (their
  results can still be collected), and check recomputed means and standard errors to 1e-6 relative.
  `tests/test_tropo_mie.py --static --out <dir>` passes when both kernels preprocess and records token differences instead of
  requiring identical tokens.
- **Deep-twilight figures.** Figure 1 of `docs/VALIDATION.md`, now also the README figure, adds MYSTIC at solar zenith
  angle 102° (Tables 1 and 2 gain a 102° row). New figures show the noise of single MYSTIC runs up to SZA 105° (Figure 2),
  the second-order comparison against a direct quadrature with the engine side solved again using 1.9.2 and
  `usstd76`/`usstd76`/`usstd`
  (Figures 4 and 5, which replace the 1.2.3 values of Tables 10 and 11), and the colour of the stratospheric layer on the
  sunward sky (Figure 7). The earlier Figures 2 and 3 are now Figures 3 and 6. `docs/MODEL.md` gains *Scattering orders
  in twilight* with three figures. Each new or updated figure has its data in `docs/validation/` and is drawn by
  `docs/validation/plot_deep_twilight.py` or `plot_validation.py`.
- **Polarisation and colour.** The zenith-polarisation section now states that the depth of the dip, its recovery and the
  ratio between wavelengths rest on treating aerosol scattering as unpolarising. The purple-light section adds a first
  comparison of chromaticities with Lee and Hernández-Andrés (2003), and *Open checks* records our reading that the
  remaining colour difference depends mainly on the stratospheric layer.

## 1.9.2

- **Shorter README.** The README now keeps installation, a first run, validation and limitations in brief, the test
  tiers, the package layout and the licence. The tables of verified configurations moved to the new `docs/TESTED.md`, the
  tolerances of the numeric checks to `docs/CHECKS.md`, the work root, the prepared data, the production queue
  settings, the kernel compilation cache and the experimental MLX transport to `docs/ENVIRONMENT.md`, the module notes
  after the package layout to `docs/ARCHITECTURE.md`, and the full note on optics tables outside the package to
  `docs/PROVENANCE_V3.md`. The upgrade notes on 1.2.3, 1.5.0 and 1.6.0 moved to the top of this file. Moved paragraphs keep their wording apart from links, cross-references and small clarifications.
- **Quick start.** It shows how to read the table with NumPy, states what the reduced grid holds and where the
  preparation commands download to, and gives the command for one full-resolution state on CUDA. The density
  limitation names the keys and options of the three density choices.
- The 1.6.1 and 1.6.0 rows of the verified configurations name the excluded test module `test_r17_port`.
- Apart from the version number, the package code is that of 1.9.0.

## 1.9.1

- **MYSTIC figures from 1.9.0.** The engine side of Figures 1 and 2 in `docs/VALIDATION.md`, with
  `docs/validation/mystic_compare.csv` and `docs/validation/mystic_states.csv`, now comes from 1.9.0. The MYSTIC runs
  are those of the earlier records, because their input files are the same when written from the 1.9.0 export. The
  1.9.0 engine values differ from the earlier ones by at most 5.6e-7 relative in Figure 1 and 2.0e-6 relative in
  Figure 2. Tables 1 and 2 keep their values,
  and four values of Table 7 and the 96-case mean move by one unit in the last printed digit.
- **Versions behind the comparisons** records what we solved again for 1.9.0, including the `clear_34` command of
  `docs/PERFORMANCE.md` against its 1.6.1 table, and *Reproducing the figures and the records* explains how the 1.9.0
  tables were read against the recorded MYSTIC input.
- **Documentation checked against the 1.9.0 code.** The README, `docs/MODEL.md`, `docs/ENVIRONMENT.md`,
  `docs/ARCHITECTURE.md`, `docs/CHECKS.md`, `docs/KNOWN_FAILURES.md`, `docs/PERFORMANCE.md`, `docs/VALIDATION.md`,
  `docs/PROVENANCE_V3.md`, `docs/WALKTHROUGH.md`, `docs/validation/mystic/README.md`, `src/sosfuse2/assets/README.md`,
  `THIRD_PARTY.md` and the 1.9.0 entry below now describe what the code does. Among the corrections: a C++ compiler is
  needed only by the full CPU reference check and by tests, `--block-size` goes to the kernel without being exported, the
  persistent-queue tests skip on a socket path that is too long, the MLX modules are listed in the backend layer, and
  Table 8 names the 1.2.3 tables it comes from.
- Apart from the version number, the package code is that of 1.9.0.

## 1.9.0

Transport

- Outside the KSPLIT transport and without the `EXP_SECTION_CLOCKS` or `WARM_RAYSPLIT` kernel flags, warm phase 0 and 1
  at spherical-harmonic degree 16, 24 and 32 run in bounded, record-free chunks. Each cell's warm
  source is evaluated once on a periodic angular grid (a cubic B-spline direction table) and the quadrature points read
  it by interpolation instead of contracting every coefficient. When the table does not fit in memory, or with
  `SOSFUSE2_DETERMINISTIC=1`, the transport contracts the coefficients directly or uses the fused kernel. The choice is
  made per launch from ray density, table cost, determinism and free memory, and a resource failure restarts the pass
  on the next path.
- Stratospheric states with 15 wavelengths per launch use the same path: the combined coefficients carry the stratospheric component, the
  stratospheric extinction enters the Simpson nodes, midpoints and segment ends, and direction tables are built only for
  heights where the tropospheric aerosol or the stratospheric layer is active.
- First-light phase 0 evaluates batches of points in parallel and reads a tabulated Henyey-Greenstein ground
  quadrature where it applies.
- The visitor plan, the device memory estimate and the division of cells into launches follow one work model. One cell above the
  pre-launch work cap stops with `E_LAUNCH_BUDGET`.
- In the warm phase of the stratospheric and fast warm kernels with 15 wavelengths per launch, thin layers (aerosol or stratospheric density at most 1e-7 of the
  Rayleigh density) are skipped consistently on grids of up to 128 heights.
- On a 10 GB GPU, a 200 km, degree-24 state without the stratosphere solves about 13 times faster than with 1.8.0 and a
  stratospheric state about 4.5 times faster (`docs/PERFORMANCE.md`).

Precision

- CUDA ray geometry, spherical harmonics, moments and ground flux are FP32; the kernel source has no `double` and no
  two-word emulation. Ray and segment constants are prepared in FP64 on the host and passed as single words; projection
  sums are compensated.
- The Anderson history, its products and the mixing are FP32; the regularized Gram system of at most four rows is
  solved in FP64 on the host.
- Approximate exponential and logarithm operations in the warm kernel are used only when FASTMATH is on:
  `SOSFUSE2_FASTMATH=1`, or unset under a device profile whose defaults include it (the `cuda` profile does).
  `SOSFUSE2_FASTMATH=0` keeps the standard operations.
- Tables of the checked states agree with 1.8.0 within about 1e-6 of each solar elevation's maximum. Without
  `SOSFUSE2_DETERMINISTIC=1`, repeated runs and releases are compared numerically (`rtol=1e-3` for tables); they are not
  promised to be equal byte for byte.

MLX (experimental)

- `SOSFUSE2_MLX=1` with the `numpy` backend runs the transport on Apple silicon through MLX for the configuration it
  covers: no stratosphere, no extended upper domain, a black surface and a Henyey-Greenstein troposphere without a Mie
  table. Other configurations use the NumPy reference path. Without the variable nothing changes.
- With `SOSFUSE2_MLX=1` and no `mlx` package, a run stops with `E_MLX_UNAVAILABLE`.
- On macOS the command line reaches the reduced grid only, and no bundled state is in the covered configuration; the
  full-grid transport passes run with MLX only from Python through `TransientGeometry` (*Experimental MLX
  transport (Apple silicon)* in `docs/ENVIRONMENT.md`).
- The MLX modules are part of the code identity: editing them changes `code_hashes` and the output signature.

## 1.8.0

Running

- `run_state` needs no argument. `--id` defaults to `clear_34` and `--work-root` to `./work`. `--backend auto`, the new
  default, selects `cupy` when `nvidia-smi` names a visible device and `numpy` on a machine without CUDA, and prints the
  choice; the NumPy backend turns the reduced grid on by itself. A machine where the choice is unclear stops with
  `E_BACKEND_AUTO`: `nvidia-smi` without an answering device, CuPy without `nvidia-smi`, or a device without CuPy
  installed. `pipeline --column-cache-plan` reads the states file alone and looks for no device. `pipeline` has the same defaults for `--states`, `--work-root` and `--backend` and still requires
  `--ids` or `--plan`. A command typed in full behaves as before.
- `run_state` and `pipeline` accept `--config NAME`, `--ground-sh 0|16|24|32`, `--device-profile NAME`,
  `--compile-cache DIR` and `--attach-cache DIR|off`. Each sets the variable it replaces for that run and takes
  precedence over it; the variables keep working. `docs/ENVIRONMENT.md` lists the options first and orders the variables
  by who sets them.
- `E_STATE_ID` names the state and the states file.

Corrections

- NumPy backend: the ground boundary computes the end columns of the selected profiles and of the stratospheric layer
  by the selected column method (`SOSFUSE2_COLUMN_METHOD`) instead of always walking GL24, as the CUDA backend does.
  Only states with a nonzero albedo and a method other than `gl24` change. The fixed NumPy references have zero albedo
  and are unchanged.
- A warm ray-range pass with a projected single launch (`SOSFUSE2_KERNEL_FLAGS` with `WARM_RAYSPLIT`,
  `SOSFUSE2_FL_PROJECT=1`, `SOSFUSE2_KSPLIT=0`) no longer stops with `KeyError`.
- The attach cache key of the stratospheric ground geometry includes `rays/incoming_quadrature.py` and
  `rays/shell_segments.py`. Attach caches are rebuilt once.
- `--extra-elevations` holds the source job's `<out>/.worker.lock` shared for its whole run. Before, a rerun of the
  source under the same name could rewrite `source.npz` while the derived job read it, so the arrays used and the
  recorded `source_sha256` could come from different files. A derived job now stops with `E_EXTRA_SOURCE` while a worker
  writes the source, a rerun of the source started during a derived job stops with `E_OUTPUT_BUSY`, and several derived
  jobs can still read one source at once. A lock file that the user cannot write, or one on a read-only mount, is held
  through a read-only handle.
- `Solver.query` restores the active-lane mask when the transport raises, so a later `apply()` on the same solver keeps
  its inactive lanes.
- The counting sort of the split kernel reads the cell-range error before `vp_scatter` runs, so a record outside the
  cell range stops with `E_VPROD_CELL_RANGE` before that kernel indexes its counters with it. The key sort used for
  larger grids is unchanged.
- The column workers compare `atmosphere/density.py`, `atmosphere/stratosphere.py` and `precompute/column_parallel.py`
  with the parent as well (`E_COLUMN_WORKER_SOURCE_DRIFT`).
- `asset_tools/iprt.fetch` writes to a temporary file of its own in every thread; two threads fetching one input at the
  same time could fail with `FileNotFoundError`.
- Cache store: a pull reports `E_CACHE_LOCAL_PARTIAL` for a mirror build that kept its completion marker and lost
  `layout.json` or an array, where it reported the build as present, and publishes no aerosol column under such a
  build (`E_CACHE_ORPHAN`). A manifest whose rows are not `[name, bytes, sha256]`, or that lists no file, is
  `E_CACHE_MANIFEST` for that unit instead of an internal error that ended the whole pull.
  When a push cannot write the endpoints tar of a geometry key for lack of disk space, finds another copy stored
  first, or finds the stored tar refused, it keeps the aerosol columns of that key back and lists them under
  `orphans`; before, they were uploaded without the build they need. A push that ends on a transfer error reports as
  before.

Checks

- Checks that could pass without comparing now fail: the A6 verdict includes the ground reference comparison and
  needs a sample, the A2 command exits 1 on FAIL, the Mie judgement needs a finite control and names the control it
  used, and an empty baseline pair is not a pass. `test_tropo_mie` refuses `--gpu` together with `--recheck`.
- The offline skip of the tests applies only when `E_IPRT_OFFLINE` is the error itself or the error line of a quoted
  traceback.
- `gate --bless` refuses runs that are not CUDA runs or lack `solve.json` (`E_GATE_CONFIG`). A solve child that ends
  without an `E_` code leaves the last line of its log as the reason (`E_GATE_CHILD`). `gate --all --reuse` lists the
  checks it did not run under `not_run`.
- MYSTIC comparison scripts: the extraction requires a CUDA run and, for tables of 1.7.0 and later, ground order 24
  recorded for every solve; the public CSV requires the 44 view rows of A0 that its header states (`E_PUBLIC_GRID`). `bake_engine.sh` clears `SOSFUSE2_FMAD` and
  `SOSFUSE2_FASTMATH` inherited from the shell.
- The tests of the files that took 20 s or longer carry the marker `heavy`; `-m "not heavy"` runs the others in a few
  minutes, and the public CI runs that selection first (`quick`, after fetching the IPRT inputs once) and the full
  shards after it.

Documentation

- `docs/MODEL.md` states when an empty extension above 80 km reproduces the 80 km result for a stratospheric layer: a
  layer with mass near 80 km changes the value of the top node. A test fixes that behaviour; the numbers are unchanged.
- `README.md` names the reference of each check: G-A compares two solves of one run and the repeat check compares
  runs of one build, neither against a fixed reference. The gate commands are written in full.
- `docs/PROVENANCE_V3.md` says which writers sign a table, what the signature covers, what reading a table checks and
  the full conditions under which `--extra-elevations` reuses a stored source.
- `README.md` lists as a limitation that `outputs/radiance_table` and `jobs/tables_from_sources` do not notice a
  changed optics table outside the package when its path is the same. `docs/VALIDATION.md` states that 1.8.0 reuses
  the comparisons recorded for 1.7.0.
- `docs/validation/mystic/README.md`: the merge example lists real arguments, the profile name of releases before
  1.6.0 is noted, and the settings pairs that the extraction accepts are listed.

The code identity changes, so reusing earlier outputs or saved sources can fail the existing identity checks
(`E_OUTPUT_IDENTITY`, `E_EXTRA_SOURCE`), staged runs from different code cannot be blessed, and geometry
and host caches are rebuilt on first use.

## 1.7.1

- `tests/test_bake_tolerance.py::test_solve_arguments_cross_process` starts `run_state` with `--threads` set to the usable
  CPUs and allows 300 s per run. With `--threads 1`, which since 1.7.0 also bounds the BLAS threads and the preparation
  pools, a run took longer than the earlier 120 s limit on 4-CPU Linux CI machines. The package code is unchanged.

## 1.7.0

- `jobs/run_state.py --threads N` also sets each preparation-pool variable that is unset or blank
  (`SOSFUSE2_COLUMN_WORKERS`, `SOSFUSE2_SUN_WORKERS`, `SOSFUSE2_GROUND_WORKERS`, `SOSFUSE2_GEOMETRY_WORKERS`) to N
  for that run, in a solve, with `--geometry-only` and with `--extra-elevations`. Nonblank values take precedence,
  and the previous values are restored when the run ends. Without `--threads`, the preparation-pool variables are
  left unchanged.
  `jobs/pipeline.py` sets all four variables before it starts `run_state`, so pipeline pool sizes are unchanged.
- Running `jobs/run_state.py` directly now sets `OMP_NUM_THREADS` and the related thread variables from `--threads`
  (default 2) before NumPy is imported. Before, NumPy was already loaded at that point, so OpenBLAS ignored them and
  used every CPU. Runs started by `jobs/pipeline.py` already had these variables set and are unchanged.
- `run_state.run` and `SourceSolver.launch` are split into step helpers in the same files. The GPU checks give the same
  values as 1.6.1. The code identity changes, so reusing earlier outputs or saved sources can fail the existing identity
  checks (`E_OUTPUT_IDENTITY`, `E_EXTRA_SOURCE`), and staged runs from different code cannot be blessed.
- `Solver` moved from `solve/source_solver.py` to `solve/source_iteration.py`. `sosfuse2.solve.source_solver.Solver`
  still names the same class, so existing imports keep working. A `Solver` pickled by this version names the new
  module and cannot be loaded by 1.6.x, and VRAM trace sites inside `Solver` name the new module. The code identity
  changes as for the step-helper split.
- The `meta.json` of a run that solves the source field records in `timings[i].ground_sh_order`, for each chunk, the
  order of the ground convolution table that the CUDA kernel used. It is 0 without a ground table and with the NumPy
  backend. Outputs that reuse saved sources, such as `--extra-elevations`, have no `timings`.
- `checks.validate` reports `record_id` `selftest-record-2` next to the unchanged `decision` when the pinned selftest
  record matches its SHA and decision, and `null` otherwise.
- `tests/test_option_combinations.py` checks the selection and rejection of the 200 km settings example in
  `docs/MODEL.md`. On a CUDA machine it compares at `rtol=1e-3` the NumPy and CUDA tables of a small 200 km fixture
  that shares the example's upper air, stratospheric layer, L, tolerance, history and ground order (not its grid or
  albedo), and `SOSFUSE2_OPTION_SMOKE_SLOW=1` also runs the example's solve grid through `run_state` on CUDA, on a test
  state for one wavelength, two solar elevations and 2×2 directions.
- Figure 1 and Tables 1 and 2 of `docs/VALIDATION.md` now compare the installed 1.7.0 package with MYSTIC on the 1.7.0
  input of state A, with NO₂ and O₄, instead of a 1.0.0 research build. `docs/validation/mystic_compare.csv`,
  `mystic_vs_engine.png` and the README summary are updated, and a new Table 19 lists the engine version behind each
  comparison.
- `docs/MODEL.md` gives one settings example that raises the resolution options together: a 200 km top, 59 height
  nodes up to 80 km, two refinement windows in `χ`, Legendre degree 24 and an Anderson tolerance of 2e-4, with the
  command and the errors that stop such a run. The package defaults are unchanged.
- `README.md` and `docs/VALIDATION.md` are shorter. The shortening changes no reported result.

## 1.6.1

- Fix a 1.6.0 regression where `run_state` could stop with `E_VRAM_FREE` at the second wavelength chunk on a 10 GB GPU.
- Restore the stratospheric source-width, spherical-harmonic mismatch, and kernel syntax report tests as regular passing checks.
- When the loose first-order table is missing, compare the maximum absolute radiance difference at each solar elevation with 0.1% of the maximum absolute packed radiance at that elevation.
- Restore the archived table on agreement. On disagreement, keep the pack intact and report `E_PACK_TABLE_MISMATCH` with the table and the differing axes or the maximum normalized difference and its solar elevation.
- When zstd decompression and tar reading both fail, report the tar exception alongside the zstd exit status and diagnostic.
- `E_OUTPUT_IDENTITY` names the affected path. For an output from earlier code, use a separate output root or inspect and move the old output.
- The signature mismatch message now labels the stored output format as `stored format=` in place of `stored contract=`.

## 1.6.0

- The default profile for unlisted CUDA devices is now `cuda`; use `plan_queue --cost-profile cuda` for its cost estimates. The former device profile name and the former alias for `split` are rejected.
- Use `cache_store pack-for-remote` to create a cache archive for another machine. It replaces the former command.
- The device profile key is part of the code identity of the reference checks, so runs staged by an
  earlier release are refused with `E_GATE_CONFIG` and need to be staged again. Upstream file keys in validation evidence
  records start with `upstream/`, and the cache archive event of `cache_store` is `pack_for_remote`.
- For `--validate-mac`, pass the converged source NPZ with `--full-source` or set `SOSFUSE2_FULL_SOURCE`.
  The research checkout alone no longer selects the file.
- `anderson_tol` sets the relative convergence tolerance (default 1e-3). Loading a saved source without a recorded solve
  tolerance raises `E_SOURCE_TOL`. Rerun the solve to regenerate the source.
- Geometry cache keys now use the current source hashes. Existing geometry caches are rebuilt on first use.
- `jobs.tables_from_sources` checks the identity of an existing output before skipping it. An output whose recorded
  signature or source digest does not match, including one written by an earlier code version, is refused with
  `E_OUTPUT_IDENTITY` and left unchanged; write the new tables to a separate output root.
- Published selftest and reference check records omit machine details and recording times. The FX-A description now explains
  its CUDA tolerance check. Wavelength and cache tests accept optional data and scripts through environment variables.
- The calculation boundary and profile grid share a domain definition. The default boundary remains 80 km. Full-grid
  settings can extend it with a Rayleigh air profile or a vacuum above 80 km. See [Model](MODEL.md#calculation-boundary).
- The optional `export_first_order` setting saves single-scattering radiance, including direct-light ground reflection.
- CUDA transport uses named stages and compile-time policies for feature selection and component support. The NumPy path
  uses the same component support boundaries. A host-compiled test checks the direct convolution with ground spherical
  harmonics (SH) off.
- KSPLIT column records hold six floats (24 B per sample point). The consumer computes the path weight and carries it
  in the 112 B `PointM2` layout. The layout is defined once in CUDA and once in Python. A host-compiled test checks
  the column producer and consumer round trip.
- Host RSS ceilings and automatic worker sizing in the pipeline and planner now account for visible Linux cgroup
  memory limits. The ceiling uses 80 % of usable RAM below 24 GB on Linux. `SOSFUSE2_RSS_GB` overrides both the ceiling
  and the per-process default. See [Host RSS limits](ENVIRONMENT.md#host-rss-limits).
- KSPLIT decisions record why the mode was selected, including when it resolves directly to 0. Memory estimates include
  named byte counts in KSPLIT decisions and in persistent-service admission events. A memory fallback warns on stderr
  with the requested and effective modes, peak, solo budget, reason and up to two largest items. The pipeline collects
  the decision and fallback event in its summary and prints the warning.
- The compile and endpoint cache keys include the calculation domain. Extended domains rebuild cached aerosol
  columns with the same upper support boundary as a fresh calculation.
- The RSS policy no longer checks for marker directories in the user's home directory.
- A kernel that first reads prepared constants configures its wavelength count and KSPLIT mode from that state.
- `SOSFUSE2_ANDERSON_HISTORY=host` stores Anderson history in host memory and stages it one wavelength at a time.
- `SOSFUSE2_VRAM_TRACE=1` adds CuPy pool allocation events, out-of-memory diagnostics and `vram_trace` metadata.
- `SOSFUSE2_FIELD_RESERVE_MIN` lets the persistent service admit a lone state with a reduced field reserve when
  the requested reserve does not fit. When the minimum is configured, admission records include the estimate in
  `timings[i].vram_admission` and the reserve decision in `timings[i].field_reserve`, where `i` is the chunk index.
- The profile-table memo keeps nine entries per process, enough for the four legacy profiles,
  four corrected profiles and one stratospheric profile that a cell can use together.
- The `geometry_parallel` phase records `result=fallback` with a reason when the serial writer
  takes over for an unsupported callback or for fewer than two cells with multiple workers requested.

## 1.5.2

- **`flags_env` and other JSON files.** `python -m sosfuse2 flags_env devices` read the device profile file, which sits
  in the same folder as the kernel configurations, and stopped with a `KeyError` traceback. A JSON there that is not a
  kernel configuration now stops with `E_CONFIG_UNKNOWN` and lists the kernel configurations.
- **Tests.** The diagnostics density test restores the environment it changes (the thread defaults set when
  `checks.solver_diagnostics` is imported and the cache paths under the test's temporary folder), so later tests do not
  inherit those changes. When the column cache queue fails, the test shows the tail of the queue log with the exit code.
- **Wording.** Comments, messages and test docstrings describe hosts by platform (macOS, Linux, a host without CUDA)
  and retain the same error codes.
- **Related codes.** The README names Eradiate and twilight, with their references in `docs/REFERENCES.md`.
- **Continuous integration.** The packaged tests run in four shards for each platform and Python version, each shard
  with pytest-xdist; `docs/CHECKS.md` describes the split and the coverage check. The tests themselves are unchanged.
- The numerical code is that of 1.5.0.

## 1.5.1

- **MYSTIC comparison scripts.** `docs/validation/mystic` holds the scripts that produce the data of Figure 2
  (`mystic_states.csv`) with the installed package: the shared optical input, the libRadtran 2.0.6 build, the MYSTIC
  input files and runs, the engine tables, the comparison and the CSV. Its `README.md` gives the commands, the
  requirements and a small configuration, and *Reproducing the figures and the records* in `docs/VALIDATION.md` states
  what they reproduce.
- **`mystic_states.csv` header.** It said that every state used the seeds 11..26 and that runs sharing a seed might be
  correlated. The random seed of a run is its seed label plus 10,000 times the index of its state, pixel, solar zenith
  angle and wavelength, so no two runs share a seed. It also called both aerosol phase functions Henyey-Greenstein;
  the stratospheric one is given by the 33 Legendre moments of the engine's sulfate table, as `docs/VALIDATION.md`
  now states too. The header also names the device profile of the engine tables (the default CUDA profile, with the stage-1 kernel
  options FMAD and FASTMATH). The data rows are unchanged.
- The package code is that of 1.5.0.

## 1.5.0

- **Default atmosphere.** A state without a `density` block and without density CLI options now uses
  `density_profile: usstd76`, `ozone_profile: usstd76`, `rayleigh_column: usstd`. To reproduce the configuration used
  through 1.4.0, explicitly set **all three** to `exp8`, `triangle`, `keep`. Fully specified configurations retain
  their optical values. Partial blocks, among them empty blocks and blocks that hold only `profile_step_km` or
  `external_profile`, and partial CLI selections stop with `E_DENSITY_PARTIAL`; the state and CLI values are counted
  together. The first default run downloads two IPRT inputs
  if they have not been prepared with `python -m sosfuse2 generate_density_profile`.
- **Saved results.** Sources and caches made from states without a density block in 1.4.0 are not reused. Sources must
  record the density configuration; a missing or different configuration gives `E_SOURCE_DENSITY` before optical amounts
  are compared, and a source without a readable `source_contract` gives `E_SOURCE_CONTRACT`. Sources made from states
  that specify all three options are still read. Both table commands now write `density` in `meta.json`; in 1.4.0 and
  earlier they did not write it for any configuration, so a table of theirs without the record may come from any
  configuration. A spectral configuration pinned to triangle ozone conflicts with the new default and gives
  `E_SPECTRAL_OZONE_PROFILE_MISMATCH`.
- **Preparation and diagnostics.** Selftests and the offline walkthrough explicitly use exp8/triangle/keep.
  IPRT offline errors explain the default's input requirement and the explicit analytic alternative.
  Required O₄ loading under an uncreatable work root now reports `E_O4_ASSET_MISSING` instead of `E_WORK_ROOT`.
  The new error codes are `E_DENSITY_PARTIAL`, `E_SOURCE_DENSITY`, `E_CONFIG_UNKNOWN` and `E_GATE_TEMPLATE`.
- **Issues from 1.4.0.** Metadata-only O₄ identity reads no longer create a work root. Host-cache stale warnings count
  only other-key files older than the temporary-file cleanup cutoff, so newly created entries do not warn.
  The optional NO₂ reproduction test compares the computation identity of the regenerated asset instead of its byte
  hash. The runner test now accepts the current provenance format. A missing kernel configuration gives `E_CONFIG_UNKNOWN`,
  and a reference-run template that fails to import gives `E_GATE_TEMPLATE` with its cause, instead of uncoded exceptions.
- **Smaller fixes.** An O₄ asset that is not a JSON object and a truncated O₄ download give their coded errors
  (`E_O4_ASSET_INVALID`, `E_O4_DOWNLOAD`), a missing home directory for the rclone default gives
  `E_CACHE_RCLONE_MISSING`, launch cell counts accept ASCII digits only, temporary attach-cache files are named per
  process, and the `test` extra requires pytest 9.

## 1.4.0

1.4.0 moves the modules into ten folders by layer (`docs/ARCHITECTURE.md`) and adds a command entry point,
`python -m sosfuse2 <command>`, and a walkthrough. No compatibility modules remain at the old names, so code that
imports `sosfuse2.<old name>` or runs `python -m sosfuse2.<old name>` has to use the new names. Output folders written
by 1.3.x are not resumed and caches are rebuilt (**Compatibility** below).

- **Module names.** The table at the end of this section lists every module that moved; names are relative to
  `sosfuse2`. The folders `accepted/` and `host/` are gone.
- **Data and kernel files.** `kernel.cu` and `native/` are in `backends/`, the three JSON files of `configs/` in
  `backends/configs/`, `fixtures/` in `checks/fixtures/`, and `gate/` in `checks/gate_data/`. `paths.CONFIGS`,
  `paths.GATE`, `paths.NATIVE` and `paths.FIXTURES` point at the new places, and `paths.KERNEL_CU` is new.
  `paths.ACCEPTED` points at `solve/`, which holds `engine.py` together with the other solve modules. `assets/` and
  `paths.ASSETS` are unchanged.
- **Renamed functions.** Three functions were renamed so that no function shares its name with a folder or a new module:
  `checks/gate.py::outputs` is `pinned_hashes` (the recorded key `outputs` is unchanged),
  `backends/numpy_reference.py::extinction` is `extinction_profile`, and `checks/solver_diagnostics.py::run_state` is
  `probe_state`. The host protection constant moved to `foundation/host_limits.py::PROTECTION_MARKERS` and kept its value.
- **Device profile `split`.** The profile for a card with a short launch budget (split launches,
  `backends/configs/devices.json`) is named `split`. In 1.4.0, `SOSFUSE2_DEVICE_PROFILE` and
  `plan_queue --cost-profile` also accepted its 1.3.x name. The key in `backends/configs/devices.json` and in `plan_queue.COST_PROFILES` is `split`. The keys `slots`, `source`,
  `state_rss_gb` and `strato_launch_pause_ms` were removed from every profile, and `memory_source` and
  `requires_split_source` of this profile are now `memory_note` and `requires_split_note`. Run metadata and check reports
  record `split`. Its CUDA baselines moved to the folders of the recomputed GPU toolchain and configuration keys (`7de21e0b57f543b1`,
  `0fbb3921b0dbe0eb`, `e8ee3bcaaf06747b`); the array files and their SHA-256 are unchanged, and
  `baselines/BASELINE_LOG.md` lists the old and new keys.
- **Moved definitions.** `CIA_SHA` and `RULES_VERSION` are defined in `atmosphere/minor_absorbers.py`, and the O₄
  generator imports them from there. The memory monitor `monitor` is in `foundation/host_limits.py`. Four upward imports
  disappear with these two moves. `package_hashes`, `package_info`, `ACCEPTED_SOURCES`, `HOST_MODULES` and `DATA_ASSETS`
  are defined in `foundation/content_identity.py` and stay importable from `jobs/run_state.py`; `outputs/pack_state.py`
  no longer defines `HERE`.
- **Bytecode side effect.** Importing `atmosphere/minor_absorbers.py` no longer imports the O₄ generator, so it no
  longer sets `sys.dont_write_bytecode = True`.
- **Parallel geometry.** The import hook in `sosfuse2/__init__.py` that swapped in the parallel `PackedCache` is gone.
  `solve/ray_geometry.py` imports `solve/ray_geometry_parallel.py` as its last statement, so an error in the adapter
  now surfaces at import time.
- **Command entry point.** `python -m sosfuse2` lists the commands, and `python -m sosfuse2 <module name>` runs that
  module with the same arguments and exit code. An unknown command exits with 2 before any calculation code is imported.
  The commands are `run_state`, `radiance_table`, `tables_from_sources`, `pipeline`, `plan_queue`, `cache_store`,
  `precompile`, `prepare_minor_absorbers`, `gate`, `solver_diagnostics`, `kernel_diagnostics`, `stratosphere_checks`,
  `available_cpus`, `generate_density_profile`, `generate_minor_absorbers`, `generate_strato_optics`,
  `generate_tropo_optics`, `strato_states`, `flags_env`, `pipeline_execution` (internal) and `walkthrough`. Seven of
  them run modules that had another name in 1.3.x: the state runner is now `run_state`, `table_fast` is `radiance_table`,
  `run_fuse` is `solver_diagnostics`, `gate_flags` is `kernel_diagnostics`, `validate_strato` is `stratosphere_checks`,
  `host.host_cores` is `available_cpus` and `configs.flags_env` is `flags_env`. The direct form
  `python -B -m sosfuse2.<layer>.<module>` works as before.
- **Walkthrough.** `python -m sosfuse2 walkthrough` solves a small reduced state with the NumPy backend and shows the
  three main calls with the input and output of each; `--write` regenerates `docs/WALKTHROUGH.md`.
- **Documentation.** `AGENTS.md` lists the files to open first for each kind of task, `docs/ARCHITECTURE.md` describes
  the layers, and `docs/ENVIRONMENT.md` lists the environment variables. New tests keep these in step with the code:
  `tests/test_layers.py` (import direction), `tests/test_names.py` (names), `tests/test_entry_points.py` (commands),
  `tests/test_walkthrough.py` and `tests/test_docs_pointers.py`.
- **Validation figures.** The README figure is now the eight-state comparison with MYSTIC at SZA 93° and 96°
  (`docs/validation/mystic_states.png`). `docs/VALIDATION.md` adds Figure 2, Figure 3 and Table 14, the Paranal ratio
  from −5° to −15° with and without a night-sky floor, adds a column with all three US Standard Atmosphere options to
  Table 13, and corrects the SZA 93° range of the eight-state comparison to −0.30 % to +0.77 %. Tables 14 to 17 of 1.3.4
  are now Tables 15 to 18. The figure scripts `plot_mystic_states.py`, `plot_paranal_twilight.py` and `figure_style.py`
  and the CSVs `mystic_states.csv` and `paranal_twilight.csv` are in `docs/validation/`.
- **Provenance keys.** The keys of `code_hashes` carry the folder, so signatures and cache keys differ from 1.3.x
  (`docs/PROVENANCE_V3.md`); caches are rebuilt on first use. The entries of `paths.PRODUCTION_MODULES`,
  `solve/engine.py::SOURCE_FILES` and `precompute/endpoint_contract.py::UPSTREAM` carry the folder as well.
- **Content identity.** `foundation/content_identity.py` (rule identifier `sosfuse2-identity-2`) hashes Python sources
  without comments and docstrings, C and CUDA sources without comments, JSON files without their note keys, and numeric
  assets without their per-asset description fields. Changes of spacing inside a line or of indentation still change the
  identity, while trailing whitespace and blank lines do not. Prose in settings and fixture JSON moved to `notes`
  keys. State identity omits the description and label keys `description`, `note`, `notes`, `note_*`, `*_note`, `group`,
  `role`, `holdout`, `out_of_axis_range` and `q2d_override` while keeping the `settings`, `parameters`, `stratosphere`
  and `density` blocks whole. Numeric assets record a computation identity apart from the SHA-256 of the file bytes; a
  spectral block is checked against that computation identity, so whitespace, indentation and description changes pass
  while changed numbers are rejected. The density profile and the external source files keep their byte pins, and the
  earlier hashes are registered so that older records still match.
- **Minor absorber hashes.** `atmosphere/minor_absorbers.py::load` returns the computation identity of the asset under
  `sha256` and the SHA-256 of the file bytes under the new key `raw_sha256`. Up to 1.3.4 `sha256` was the byte hash, so
  code that compares it with a file checksum has to read `raw_sha256`. `canonical_hashes` in the same module maps the
  byte hash of the present asset, or a registered earlier one, to the identity, so records that carry byte hashes under
  `minor_absorber_sha256` or under the `asset_sha256` of a minor absorber entry still match.
- **Provenance format v5.** The runner, the table tools, the column, geometry, host, sun-table, attach, query and block
  caches and the baseline code identity use the `sosfuse2-identity-2` rules, so every cache key changes once and is rebuilt
  on first use. Tables are written with provenance format v5, setting `contract: "v5"` in `meta.json`
  (`jobs/run_state.py` `CONTRACT_VERSION`).
- **CUDA memory pool and admission.** Up to 1.3.4 the runner, the solver diagnostics and the persistent service capped
  the CuPy default memory pool at min(20 GiB, free − 1 GiB), and the service used the same cap as its admission
  capacity, so a state needing more than 20 GiB failed admission on any card with `E_PERSISTENT_VRAM_ADMISSION`. The cap
  is now `backends/device_profile.pool_limit_bytes(free)`, which is the free device memory minus 1 GiB, or
  `SOSFUSE2_POOL_LIMIT_GIB` in GiB when that is smaller; a value that truncates to less than one byte is rejected, and
  the pool shortage error reads `E_VRAM_FREE: need at least 4 GiB free`. The admission reserve is
  `device_profile.reserved_field_bytes`, set by `SOSFUSE2_FIELD_RESERVE` fields per state with default 30. A smaller
  reserve admits larger states or more states at once, though because admission is a reservation, too small a value
  turns a wait into an out-of-memory error during the solve. When several pipeline processes share one GPU, each sizes
  its pool from the free memory it sees at startup, so set `SOSFUSE2_POOL_LIMIT_GIB` to divide a card among them.
  Neither variable is part of any identity, and numerics are unchanged.
- **Grid rules in the settings.** `h_refine` accepts `b<m>a<k>`, which splits each height interval at or below 13 km
  into m parts and each interval above into k parts, and `b<m>a<k1>.<k2>.<k3>.<k4>.<k5>`, which gives the five intervals
  above 13 km their own counts, with m and k from 1 to 12. The names `none`, `mid` and `below13mid_above13thirds` are
  aliases of `b1a1`, `b2a2` and `b2a3` and give the same heights as before. `chi_step_deg` also takes 0.125, and the
  optional `chi_refine_deg` `[lo, hi]` adds the midpoint of every node pair inside that range of the 85–110° solar
  zenith grid. Both ends must be nodes of that grid. `nr` and `nchi` are filled from the rules when omitted and must
  match them when given, while the reduced grid stays fixed. Settings without `chi_refine_deg` give the same grids as
  before.
- **G-F reference.** `gate --gf` always requires `--reference <table.npz>` and stops with `E_GATE_BASELINE_MISSING`
  without an existing file (`checks/gate.py` `gf`). `checks/gate_data/baselines/manifest.json` records only the file
  name under `gf.reference` (`gf_L19s3_tau0p01_aod0p4_g0p65_e2620f6f90c39dcb.npz`) together with its radiance SHA-256.
  G-F still requires the upstream bake template through `SOSFUSE2_SKY_SOS_ROOT` and stops with
  `E_GATE_CONFIG` without it.
- **Table tools, checks and assets.** `jobs/tables_from_sources` records `tolerance` 0.001 and `convergence_scope`
  `<=0.1%` where it previously recorded 0.005 and `<=0.5%`, which did not match the solve settings.
  `outputs/radiance_table` and `jobs/tables_from_sources` default to `states_v2.json`. `checks/stratosphere_checks`
  reports `peak_rss_bytes` in bytes on Linux, where it previously wrote the kibibyte count at 1024 times too small, and
  no longer writes `risk_class`. `assets/states_v1_usstd.json` no longer has its top-level `derived_from` and `decision`
  keys, unused keys were removed from `backends/configs/devices.json`, four unreferenced baseline `.npz` files were
  removed, CPU replay regression tests were added, and comments and strings were cleaned up across the modules.
- **Compatibility.** v3 and v4 tables are still read, whereas readers of 1.3.4 and earlier stop on v5 tables with
  `E_PROVENANCE_CONTRACT`, so a consumer that reads new tables needs 1.4.0 first. Because 1.4.0 moved the modules,
  renamed the device profile and changed the identity rules of `foundation/content_identity.py`, the code hashes of
  every table change. Output folders and saved sources written by 1.3.4 or any earlier version are therefore not resumed
  or extended: resuming an older output folder stops with `E_OUTPUT_IDENTITY` and reports the stored format version, and
  computing extra elevations from older saved sources stops with `E_EXTRA_SOURCE`, so a solve that should continue needs
  a new output folder. `outputs/radiance_table` and `jobs/tables_from_sources` keep reading older sources. Staged reference
  runs made with earlier code stop at `gate --bless --staged` with `E_GATE_CONFIG` and have to be staged again. Runs with
  the default CUDA and `mac` profiles are affected in the same way as `split` runs.
- **Known issues.** Reading the metadata of a table whose O₄ asset digest is not a registered earlier byte hash, as in
  tables written by 1.4.0, looks up the local O₄ asset and so resolves and creates the work root, which 1.3.4 did not
  need for this read. The work root is `SOSFUSE2_WORK_ROOT`, or else `$XDG_CACHE_HOME/sosfuse2` or `~/.cache/sosfuse2`.
  Where that directory cannot be created the read stops with `E_WORK_ROOT`, so set `SOSFUSE2_WORK_ROOT` to a writable
  directory. Building a host cache entry in a folder that already holds entries of other keys prints
  `RuntimeWarning: HOST_CACHE_STALE n=… bytes=…`. `python -m sosfuse2 walkthrough` shows the warning in an empty work
  root, where those entries were written by the same run, and the results are unaffected. The 1.4.0 version of
  `docs/KNOWN_FAILURES.md` documented a failing optional reproduction test, and tier 3 of `docs/CHECKS.md` names a
  research test that fails.

| Old module | New module |
|---|---|
| `accepted.engine` | `solve.engine` |
| `air_wavelength` | `atmosphere.air_wavelength` |
| `arithmetic` | `backends.arithmetic` |
| `cache_store` | `jobs.cache_store` |
| `column_cache` | `precompute.column_cache` |
| `column_parallel` | `precompute.column_parallel` |
| `column_table` | `rays.column_table` |
| `compile_cache` | `backends.compile_cache` |
| `components` | `atmosphere.components` |
| `configs.flags_env` | `backends.flags_env` |
| `density` | `atmosphere.density` |
| `device_profile` | `backends.device_profile` |
| `fused` | `solve.source_solver` |
| `gate` | `checks.gate` |
| `gate_flags` | `checks.kernel_diagnostics` |
| `generate_density_profile` | `asset_tools.generate_density_profile` |
| `generate_minor_absorbers` | `asset_tools.generate_minor_absorbers` |
| `generate_strato_optics` | `asset_tools.generate_strato_optics` |
| `generate_tropo_optics` | `asset_tools.generate_tropo_optics` |
| `geometry` | `solve.ray_geometry` |
| `geometry_contract` | `precompute.endpoint_contract` |
| `geometry_cpu` | `solve.ray_geometry_cpu` |
| `geometry_parallel` | `solve.ray_geometry_parallel` |
| `ground_parallel` | `precompute.ground_parallel` |
| `ground_sh` | `solve.ground_sh` |
| `host.host_cores` | `foundation.available_cpus` |
| `host.pack_state` | `outputs.pack_state` |
| `host_cache` | `precompute.host_cache` |
| `host_limits` | `foundation.host_limits` |
| `iprt` | `asset_tools.iprt` |
| `kernel_config` | `backends.flags` |
| `ksplit` | `solve.ksplit` |
| `mie` | `asset_tools.mie` |
| `minor_absorbers` | `atmosphere.minor_absorbers` |
| `numerical_checks` | `checks.numerical_checks` |
| `ozone_temperature` | `atmosphere.ozone_temperature` |
| `paths` | `foundation.paths` |
| `pipeline` | `jobs.pipeline` |
| `pipeline_execution` | `jobs.pipeline_execution` |
| `plan_queue` | `jobs.plan_queue` |
| `precompile` | `jobs.precompile` |
| `prepare_minor_absorbers` | `asset_tools.prepare_minor_absorbers` |
| `provenance` | `checks.validation_evidence` |
| `ray_columns` | `rays.ray_columns` |
| `rayleigh` | `atmosphere.rayleigh` |
| `reference` | `backends.numpy_reference` |
| `run_fuse` | `checks.solver_diagnostics` |
| `run_gpu_state_v3` | `jobs.run_state` |
| `sh_layout` | `backends.sh_layout` |
| `solver_columns` | `rays.shell_segments` |
| `solver_core` | `solve.engine_core` |
| `solver_legacy` | `rays.incoming_rings` |
| `solver_optics` | `atmosphere.extinction` |
| `solver_poly` | `rays.zenith_interpolation` |
| `solver_render` | `outputs.preview_functions` |
| `solver_sky` | `rays.incoming_quadrature` |
| `spectral` | `atmosphere.spectral` |
| `strato_parallel` | `solve.strato_sh_aux` |
| `strato_states` | `asset_tools.strato_states` |
| `stratosphere` | `atmosphere.stratosphere` |
| `sun_parallel` | `precompute.sun_parallel` |
| `table_fast` | `outputs.radiance_table` |
| `table_q` | `outputs.quantized_table` |
| `tables_from_sources` | `jobs.tables_from_sources` |
| `testing` | `checks.testkit` |
| `timers` | `foundation.timers` |
| `tropo_mie` | `atmosphere.tropo_mie` |
| `tropo_profile` | `atmosphere.tropo_profile` |
| `validate` | `checks.validate` |
| `validate_strato` | `checks.stratosphere_checks` |
| `verify_tol` | `solve.ksplit_tolerance` |

## 1.3.4

1.3.4 changes documentation only; the code, the assets and the tables are those of 1.3.2.

- `docs/VALIDATION.md` adds two sections: *Grids in solar zenith angle and in height*, which changes the grid in solar
  zenith angle from 0.5° to 0.25° and the number of height nodes from 44 to 39 and 20, and recomputes the comparison with
  MYSTIC for the new grid in solar zenith angle; and *Error of the band approximation*, which compares the 45-band tables
  with `point` tables of 4, 2, 1 and 0.5 nm spacing in one bundled state.
- *Convergence of the path quadrature and of the Legendre order* adds the comparison of order 24 with order 16 for the
  eight bundled states of the MYSTIC comparison. The statement that the cause of the difference from MYSTIC at SZA 93°
  was not found is replaced by what the new grid measurements explain, and *Open checks* is updated, with a new item on
  the height grid in deep twilight.
- README *Validation* adds that the grid of 0.25° in solar zenith angle removes part of the difference from MYSTIC.

## 1.3.3

1.3.3 changes documentation only; the code, the assets and the tables are those of 1.3.2.

- `docs/VALIDATION.md` adds seven sections: eight bundled states against MYSTIC at six pixels and solar zenith angles
  93° and 96°; the convergence of the path quadrature and of the Legendre order; the IPRT spherical test case E1, whose
  limits the default quadrature does not meet on the layered profile of the case; second-order scattering against a
  direct quadrature at solar elevations −6° to −18°; a Rayleigh atmosphere against SASKTRAN2 at −9° to −18°; measured
  twilight brightness (Koomen et al. 1952; Patat et al. 2006); and the timing of the purple light (Lee and
  Hernández-Andrés 2003). The introduction and *Open checks* follow.
- README *Validation* summarises the comparison of the bundled states and no longer says that their stratospheric layer
  is not compared with MYSTIC.
- README *Limitations* corrects the statement on measured twilight brightness. The range of 1.4 to 2.1 times holds for
  the Maryland and Paranal measurements, and Sacramento Peak gives 2.9 to 3.2 times. The two states that reproduce the
  purple light differ in the density profile and in the stratospheric optical depth and share the ozone profile and the
  Rayleigh column. The clause on the ratio growing as the Sun goes down is removed.
- `docs/REFERENCES.md` adds Ramon et al. (2019).

## 1.3.2

1.3.2 fixes the preview images and the metadata of the legacy batch path and leaves the kernel, the solver and
`table.npz` as they are in 1.3.1. The state runner, `host/pack_state` and `tables_from_sources` are hashed production
sources, so provenance hashes differ from 1.3.1, and resuming an output saved by 1.3.1 stops with `E_OUTPUT_IDENTITY`
(use a fresh work root).

- The preview images of tables off the 15-band grid now weight each band by its width from `bin_edges_nm`. Previously
  every band was scaled by 15/len(wl), so on the 45-band product grid, which splits ten of its 11.75 nm bands into 5.875
  nm halves, the narrow bands counted 1.78 times and the wide ones 0.89 times their share and G came out about 30 %
  high. Against a direct CIE 1931 integral of a product table, the preview chromaticity moves from 0.044–0.047 to
  0.004–0.005 in xy; the change between the old and new previews is ΔE76 13–16 (median). Tables without a spectral block
  keep the old weights.
- `tables_from_sources` and `table_fast` record the computed stratosphere for sources on the legacy wavelength grid
  (no spectral block, the legacy wavelengths), which they rebuild with the legacy solver. They wrote
  `unsupported_parameters: ["stratosphere_tau550"]` with the requested `stratosphere.status` and no
  `parameters_computed` or `stratosphere_computed`.
- The `--geometry-only` prefetch attaches the stratospheric geometry through the same private overlay as a worker, so a
  prefetch and a worker of one key no longer write the same `<key>.tmp.npz` in a shared `STRATO_ATTACH_CACHE`. The
  prefetch writes no `attach_cache` PHASE record; the worker's record then reads as a hit.
- `test_pipeline_persistent` waits 2400 s by default (`PERSISTENT_TEST_DEADLINE`, was 60 s), the value the public CI
  already set.
- README *Limitations* states that the default exp(−h / 8 km) density row is 1.4 to 2.1 times too bright against
  measured twilight between −6° and −12°, and explains how to select the US Standard Atmosphere rows. The default is
  unchanged.

## 1.3.1

1.3.1 changes the planner and the batch writer and leaves the kernel and the solver as they are in 1.3.0. `plan_queue`
and `tables_from_sources` are among the hashed production sources, so provenance hashes differ from 1.3.0, and resuming
an output saved by 1.3.0 stops with `E_OUTPUT_IDENTITY` (use a fresh work root).

- `plan_queue` counts every GPU against the CPU budget: GPUs x workers per GPU x column workers above
  `pipeline.cpu_budget()` now stops with `E_PLAN_CPU_BUDGET`, whereas previously only workers x column workers was
  compared. A plan that asked for more than the host has, for example two GPUs with four workers and two column workers
  on eight cores, is now refused.
- The plan lists the `ground_aerosol01` host cache with the key the producer builds and an unmeasured cost. Its extra
  unmeasured item can change which state represents a group and the order and GPU assignment of the states.
- `tables_from_sources` takes `<out>/.worker.lock` for each state and looks again for a finished table and pack once it
  holds the lock. A batch and a worker can no longer write the same output; the one that comes second skips, or stops
  with `E_OUTPUT_BUSY`.
- Tests: the joint-walk case is pinned to `SOSFUSE2_COLUMN_METHOD=gl24` and is no longer a known failure (the default
  table method differs from the 24-point walk by up to 7.5e-4 on rays that start on a shell and run horizontally, and is
  within 3.3e-5 of the exact method there), so the expected outcome is 3 `xfailed`. `test_tropo_profile` keeps
  only `--host`: `--static` and `--paths` are removed (the kernel text and the three-wavelength grid they relied on are
  gone), and it stops with `E_NO_CHECK` when no check is requested. The host-built check of the two-layer aerosol branch
  of `point()` that `--static` carried has no replacement. The persistent-service test skips with
  `E_SOCKET_PATH_TOO_LONG` when `TMPDIR` is too long for its socket.
- Tests without the IPRT inputs: a test session used to refuse the download in every case, so a fresh installation saw
  the tests that need the `usstd76` density asset fail with `E_IPRT_OFFLINE`. The session now fetches the two files
  first unless `SOSFUSE2_OFFLINE` is set, and when they cannot be fetched, those tests skip with that reason.

## 1.3.0

1.3.0 reorganises the CPU reference engine and the kernel source and keeps the physics of 1.2.3. After the upgrade the
sun-table, column, geometry and host caches are rebuilt once on first use, and provenance hashes differ from 1.2.3: the
hashed source files changed and the sun-table identity is now version 3. The code generated from `kernel.cu` differs
from 1.2.3 in one place. Under `SOSFUSE2_FASTMATH` the two `expf` calls of the two-layer aerosol profile now use the
intrinsic, as the rest of the kernel already did, so tables of two-layer aerosol states built with that flag change in
the last bits.

The CPU solver files (`solver_*.py`) are now ordinary imported modules, so an edit to one takes effect only after the
process restarts. `accepted.engine.create()` still returns `(solver, context, settings)`, and the second value is an
`EngineContext` where it used to be a scope dict: read its attributes, such as `context.b` and `context.Solver`.
Indexing it by one of its ten former scope-dict keys still works in 1.3.0 and raises a `DeprecationWarning`. `engine.definitions`
and the `HOST_ORIGINAL_GROUND` key are gone, code that reached into the solver functions through `__globals__`,
`__code__` or `__closure__` no longer works, and `column_table.aerosol` requires an explicit profile descriptor
(`E_COLUMN_AER_DESCRIPTOR`).

`pipeline --threads 0` now stops with `E_PIPELINE_CPU_BUDGET`, and a non-positive `table_fast` batch stops with
`E_TABLE_BATCH`. When the central region of a preview is black, its exposure is taken from the lit pixels of the whole
image.

## 1.2.3

1.2.3 enables the background stratospheric layer in all 64 bundled `states_v2.json` states. The physics code, sampled
optical depths and 21 km layer centre are unchanged; `states_v1.json` retains its previous default. Runs using the
default v2 states now include the layer when `--stratosphere` is omitted, so default tables of 1.2.3 differ from those
of 1.2.2.

The changed `states_v2.json` asset hash changes every new table's provenance signature, even for runs that use another
state file, because the bundled asset is always hashed. Existing tables remain readable; signatures and saved-source
reuse must still satisfy the provenance checks described in `docs/PROVENANCE_V3.md`. To reproduce the earlier output,
copy the state file, set each desired state's `stratosphere.status` to `disabled`, and pass that copy via `--states`;
the CLI has no `--stratosphere off` option.

## 1.2.2

1.2.2 added the GPU stall measurement of the release kernel to `docs/PERFORMANCE.md` and changed nothing else.

## 1.2.1

1.2.1 added `docs/PERFORMANCE.md`.

## 1.2.0

1.2.0 replaced the source-text adapters of the engine loader with keyword-only hooks, moved the packaged tests into
`sosfuse2/tests`, reformatted the Python sources to one statement per line and rewrote the documents. Up to 1.2.2 the
physics is that of 1.1.0: the tables carry new `code_hashes` since 1.2.0, and a comparison of 1.2.0 with 1.1.1 found no
difference in the prepared arrays or the final tables. That comparison does not extend to 1.2.3. It is recorded in
`docs/TESTED.md` (*Tested configurations*).
