# Checks: what runs where

For the required offline central processing unit (CPU) check (`tests/test_offline_cpu.py`) and change-specific commands, see [Your first change](../CONTRIBUTING.md).

The numerical checks fall into three tiers by host capability. `G-P` compares reduced-fixture radiance and final source fields after a fixed number of transport applications against NumPy references; `G-T` checks recorded anchors; and `G-F` checks a converged full-grid solve against a fixed radiance table and compares cold and warm radiance and source arrays in both accumulation modes.

## Tolerances of the numeric checks

`G-P`, the fixed CUDA comparison, `G-T`, `G-H`, and `G-F` validate against fixed references at the tolerances below (relative tolerance `rtol`, absolute tolerance `atol`). `G-R` logs hash and numerical differences without blocking. `G-A` and repeat runs (`--stage`) compare two solves of the same build rather than a fixed reference.

| Check | Compares | Tolerance |
|---|---|---|
| G-R | CUDA outputs vs the baseline of the matching toolchain and configuration, or the canonical baseline | None; differences logged, non-blocking |
| G-P | CUDA kernel vs NumPy golden (fixed number of apply steps) | Radiance `rtol = 1e-3` (plus `--atol`, default 0); final source relative Euclidean (`L2`) norm ≤ `1e-3` per wavelength |
| CUDA | Nonzero-albedo fixture (no NumPy golden) vs fixed CUDA baseline: radiance after fixed apply steps and, when solved, the table | `rtol = 1e-3` (plus `--atol`, default 0) |
| G-T | Anchor radiances (`checks/gate_data/anchors.json`) | Ratchet, recorded |
| G-A | Approximate fixture vs exact fixture of the same run (which must pass its own check): radiance after fixed apply steps and, when solved, the table | `rtol = 1e-3` (plus `--atol`, default 0); approximate solve must converge in no more evaluations than exact |
| G-H | Reduced selftest vs recorded values | Per case |
| G-PS | Three persistent-service tests on CUDA (parity, no state mixing, interleaving) | Pass or fail |
| Repeat (`--stage`) | Same build, fresh runs in separate folders (two by default); also runs G-H and G-PS | `rtol = 1e-5`, maximum difference recorded |
| G-F | Full-grid fixed table solved cold then warm (requires fixed reference and pipeline arguments) | Cold radiance vs fixed radiance `rtol = 1e-3`; cold vs warm radiance and source `rtol = 1e-5` (`atol = 0` for both) |

Accumulation order, lane mapping, record layout, and transport path may evolve between releases and are evaluated against these references and tolerances. `src/sosfuse2/checks/gate_data/baselines/` stores the baseline log and reference manifest.

Set `SOSFUSE2_DETERMINISTIC=1` to disable dynamic per-launch path selection on the same CUDA graphics processing unit (GPU). It disables the angular direction table and tabulated first-light ground phase and keeps host-staged Anderson history off the GPU, forcing transport to evaluate coefficients directly or use the fused kernel (current kernel accumulations already use a fixed order). Repeat runs pass by the numerical tolerance above; output hash differences are recorded but do not block. Experimental Apple silicon MLX transport ignores this variable and makes no determinism guarantee.

## 1. Any machine, no GPU, no upstream research checkout (public CI)

Public continuous integration (CI) runs the required offline CPU check first and downloads International Polarized Radiative Transfer (IPRT) inputs for the full suite only after that check passes. The full suite allows skips for optional inputs and hardware.

For state-setup or storage changes, `tests/test_run_boundaries.py` verifies folder-independent settings resolution and array storage/reuse, and `tests/test_identity_runner.py::test_interleaved_runner_kernels` solves two NumPy states with different settings across an intervening stand-in device kernel and compares the second state's arrays and evaluation count against a fresh process. See the [task table](../AGENTS.md) for area-specific commands.

```sh
pip install ".[test]"            # from a checkout of the tagged commit; the package is not on PyPI
python -B -m pytest -q -p no:cacheprovider --pyargs sosfuse2
```

When `SOSFUSE2_SKY_SOS_ROOT` is unset, tests requiring upstream research inputs skip at function or fixture level (pointing `SOSFUSE2_SKY_SOS_ROOT` at a checkout missing a record fails rather than skips). CUDA-only modules (`test_C_registers`, `gate` CUDA paths) and 9 cases requiring the unpackaged `strato_colors` research module also skip. The suite substitutes a synthetic oxygen collision-induced absorption (O₄) table in an isolated temporary root without downloading HITRAN data, so optional source-reproduction tests (`SOSFUSE2_HITRAN_CIA`, `SOSFUSE2_BIRA_DIR`) skip when neither variable is set.

Pass a module path to run one file, e.g. `python -B -m pytest -q -p no:cacheprovider --pyargs sosfuse2.tests.test_names`. Structure tests (`tests/test_layers.py`, `tests/test_names.py`, `tests/test_entry_points.py`, `tests/test_structure_imports.py`) run in tier 1, whereas `tests/test_docs_pointers.py` and the two `docs/KERNEL.md` tests in `tests/test_kernel_guide.py` skip outside a source checkout because `AGENTS.md` and `docs/` are absent from installed wheels.

The test session downloads the two IPRT inputs into the work root (`SOSFUSE2_WORK_ROOT` or `$XDG_CACHE_HOME/sosfuse2`) if absent and regenerates the density asset with platform-independent arithmetic (`density.ASSET_SHA256`), retrying up to three times (`E_IPRT_DOWNLOAD`). Under `SOSFUSE2_OFFLINE=1` or on download failure, the session continues without IPRT inputs; `usstd76`-dependent tests skip on `E_IPRT_OFFLINE` and print the fetch command `python -B -c "from sosfuse2.asset_tools import iprt; iprt.inputs()"`. Other failures remain errors.

Fresh-environment verification outside the source tree also runs one reduced NumPy solve after the README one-time O₄ and density steps (`python -m sosfuse2.asset_tools.prepare_minor_absorbers --download` and `python -m sosfuse2 generate_density_profile`). Without O₄ preparation the solve stops with `E_O4_ASSET_MISSING`; without pre-fetched density it downloads IPRT inputs on first use or stops with `E_IPRT_OFFLINE` under `SOSFUSE2_OFFLINE=1`:

```sh
python -B -m sosfuse2.jobs.run_state --id clear_34 --reduced --backend numpy --threads 2 --work-root <dir>
```

This command uses bundled `states_v2.json`, where the background stratospheric layer is enabled by default even when `--stratosphere` is omitted (`tests/test_strato_runner.py::test_bundled_v2_stratosphere_enabled_by_default` verifies all 64 states). To disable the layer, pass a state file with it disabled via `--states`; there is no `--stratosphere off` flag.

On macOS, persistent-queue runs (`pipeline --persistent`, `test_r17_port`, `test_pipeline_persistent`) open a Unix socket under the temporary root, where macOS limits socket paths (including null terminator) to 104 bytes. Keep `TMPDIR` short (the default `/var/folders/...` suffices; `SOSFUSE2_TEST_SCRATCH` sets a separate scratch root for test outputs). Longer paths stop `pipeline --persistent` with `E_PERSISTENT_SERVICE_START`, while socket tests check path length first and skip with `E_SOCKET_PATH_TOO_LONG`. The five class tests in `test_pipeline_persistent` share a 4-state non-persistent baseline queue and a 2-state persistent queue (some cases launch extra queues), alongside two standalone tests: `test_cuda_single_ray_and_service_bundle` (CUDA only) and `test_field_reserve_reaches_chunk_metadata` (solving one state), totalling 7 tests. Each queue waits up to `PERSISTENT_TEST_DEADLINE` (default 2400 s) on NumPy unless `PERSISTENT_TEST_BACKEND` overrides the backend.

Public CI sets `PERSISTENT_TEST_DEADLINE=2400` (CUDA `G-PS` in tier 2 uses 900 s for three of those cases) and splits the suite into four shards per platform and Python version. Each shard runs files in parallel (`pytest-xdist` with `--dist loadfile`, one worker per CPU). `.github/ci/ci_shard.py` assigns whole files using measured timings in `.github/ci/shard_weights.json`, giving unlisted new files the median weight so they still run once, and `shard-coverage` verifies that every collected test appears in exactly one shard.

Long-running test files (20 s or more serially, listed in `HEAVY_FILES` in `tests/conftest.py`) carry the `heavy` marker. `python -B -m pytest --pyargs sosfuse2 -m "not heavy"` finishes in a few minutes; public CI runs it first in the `quick` job before launching the full four-shard matrix.

A C++ compiler (`g++` or `clang++`) is needed only for checks and tests: it compiles the CPU spherical-harmonics helper `backends/native/sh_cpu.cpp` once into the work root for `checks/solver_diagnostics.py --validate-mac` (stopping with `E_COMPILER_MISSING` if absent) and when the stratosphere check computes missing zero-layer measurements in `val_zero/`.

The kernel syntax and preprocess tests need a C++ compiler, `clang++` or `clang` on `PATH`: `test_ground_fused`, `test_sh_l`, `test_kernel_config`, `test_section_clocks_adversarial`, `test_profile_step`, the frozen kernel variant check in `test_strato_adversarial`, `test_ground_sh`, `test_density_order`, `test_kernel_static`, `test_identity`, `test_regressions_110`, `test_r17_port`, `test_layered_default`, `test_kernel_support`, `test_ksplit_host`, `test_fast_transport`, `test_direct_cells`, `test_extended_top` (also accepts `g++`), and the spherical-harmonic mismatch and static report checks in `test_strato_delta_adversarial`. These tests skip when the required compiler is absent—most reporting `E_TOOL_MISSING` via `sosfuse2.checks.testkit.require_tool`, while three cases in `test_regressions_110` and one in `test_r17_port` check `clang++` directly. Runtime CUDA kernels compile via NVIDIA Runtime Compilation (NVRTC) and do not require `clang`.

The optional `unifdef` tool enables the layered-kernel preprocessing check in `test_layered_default`.

Expected tier-1 outcome: `0 failed` (see [Known failures](KNOWN_FAILURES.md) for environment-dependent skips). The +1 unit-in-the-last-place (ULP) tests of trace interpolation, on-grid samples, and `atan2` run on all platforms.

## 2. CUDA machine (CuPy, CUDA 12), no upstream research checkout

```sh
pip install ".[gpu,test]"        # from a checkout of the tagged commit; not on PyPI
python -m sosfuse2.asset_tools.prepare_minor_absorbers --download   # once: fixtures use the O₄ asset (README, Quick start)
python -B -m sosfuse2.checks.gate --all --out <dir>          # G-R per GPU toolchain and kernel config, G-P vs NumPy, G-T anchors, G-A approximate vs exact, G-H reduced selftest, G-PS persistent service
python -B -m sosfuse2.checks.gate --stage --out <dir>        # repeat runs, rtol 1e-5
```

Two additional installed CUDA test modules verify extended domains and option combinations at `rtol = 1e-3`:

- `python -B -m pytest -q -rs --pyargs sosfuse2.tests.test_upper_air` — compares extended-domain radiances against NumPy at 1 wavelength and at 15 wavelengths with split-transport mode `KSPLIT = 3`; confirm both CUDA cases ran.
- `SOSFUSE2_OPTION_SMOKE_SLOW=1 python -B -m pytest -q -rs --pyargs sosfuse2.tests.test_option_combinations` — compares NumPy and CUDA on a small 200 km fixture matching the options (not grid or albedo) of the `docs/MODEL.md` settings example, and runs `run_state` on CUDA for the example solve grid (71 heights, 109 solar-zenith `χ` nodes, Legendre degree 24, tolerance `2e-4`) on one wavelength, two solar elevations, and 2 × 2 directions; confirm both CUDA cases ran.

Install the `gpu` extra rather than CuPy alone: it provides the CUDA 12 runtime libraries loaded by CuPy (`NVRTC`, CUDA runtime, `cuBLAS`, `cuSOLVER`, `cuSPARSE`, and `nvJitLink`). The Anderson step forms products on the GPU or host depending on history placement, configuration, deterministic mode, and free memory, and solves the small regularised Gram system in 64-bit floating-point (FP64) on the host.

Fixtures (`checks/gate_data/fixtures.json`) and baselines (`checks/gate_data/baselines/`) ship with the package. `--bless` moves no fixed reference; it records the SHA-256 digest, difference, GPU toolchain/configuration key, and verdict. Only `--bless`, `--bless-numpy`, and `--record-baselines` write to `checks/gate_data/baselines/`, requiring a writable source checkout (`E_GATE_CONFIG` on an installed package or read-only checkout).

Every top-level run writes its report to `<out>/gate.json` and execution records (such as `manifest.json` and `BASELINE_LOG.md` from a passing `G-F` run) under `<out>/records/`. Because `gate.code_identity()` hashes the generated `usstd76` density asset, the first run on a host downloads pinned SHA-256 IPRT inputs unless already cached in the work root.

See [Reproducing CUDA results](CUDA_REPRODUCTION.md) for manual CI setup and two-device comparison, [proposed bundle layout](VALIDATION_BUNDLE.md) for validation calculations, and [distribution guide](DISTRIBUTION.md) for local builds and platform support.

## 3. Full-grid CUDA comparison and optional research tests

See [the G-F bundle guide](../tools/gf/README.md) to stage and run a standalone reference bundle supplying the pipeline arguments expected by the release 1.14.1 checker. The reference NumPy zipped archive (NPZ) is supplied separately (omitted from wheel and source distribution [`sdist`]), with its radiance SHA-256 pinned in `checks/gate_data/baselines/manifest.json`.

Alternatively, supply the pipeline template from an upstream research checkout:

```sh
SOSFUSE2_SKY_SOS_ROOT=/path/to/research-checkout python -B -m sosfuse2.checks.gate --gf --reference <table.npz> --out <dir>
```

Error codes: `E_GATE_BASELINE_MISSING` (missing table), `E_GATE_CONFIG` (missing template), `E_GATE_TEMPLATE` (template import failure), and `E_GATE_MANIFEST_SHA` (radiance hash mismatch).

This tier also runs research tests (`test_cache_store`, `test_v14_runner`, section-clock checks, and others) that verify deployment in the upstream repository and never execute in tier 1. `gate --gf` and bake-template tests (`test_cache_store`, G-F cases in `test_gate`) require a research checkout importing release 1.4.0 module names. For `test_cache_store`, point `SOSFUSE2_TEST_BAKE_DRIVER` and `SOSFUSE2_TEST_BAKE_PLANNER` to the driver and planner scripts (cases skip if unset or missing; see [test environment variables](ENVIRONMENT.md#variables-of-the-tests-only)). Upstream `test_ozone_temperature` cases require the checkout manifest's assets; `test_v14_runner` accepts the current provenance format (1.4.0 expected `v3` and failed); and `test_strato_delta_adversarial` skips when its retained harness output is absent and otherwise expects source shape `(40, 10 + 2 * sh_count(L), 1)` with `L` read from `meta['settings']['L']`. Optional `SADDLE_DATA_ROOT` supplies the packed full-grid geometry cache and run logs for `test_plan_queue` and `test_column_parallel` (skipping when absent from both `SADDLE_DATA_ROOT` and `SOSFUSE2_SKY_SOS_ROOT`), while CPU-budget, host-cache (`test_plan_queue`), and batch-writer lock (`test_regressions_110`) tests need no external data.

### Local test inputs

Place a `plan_queue` object in `.sosfuse2-test-inputs.json` inside each data root with relative directory paths `geometry_cache`, `run_logs`, and `cache_root` plus profile name `cost_profile` (for the optional second case, add `secondary_states` relative to the research checkout and `secondary_logs` relative to the data root). In the checkout's copy, set relative paths for `section_clocks.evidence_dir`, `section_clocks.checker`, and `v14.harness_dir`.

Checkouts running spectral tests also require a `spectral` object:

```json
{"spectral": {"ozone_raw": "data/ozone.dat", "solar_raw": "data/solar.nc",
              "builder": "scripts/build.py", "bake_checker": "scripts/check.py"}}
```

If either raw file is absent, tests fall back to the stored self-check; if both exist, `builder` is required, and a configured checkout also requires `bake_checker`. For `--runs`, add `legacy_commit` (40 or 64 lowercase hexadecimal digits), `legacy_archive` (list of paths to archive), and `legacy_runner` (path relative to the unpacked tree).

## Contributing hooks

Pre-commit hooks `gitleaks` and `check-machine-paths` are local maintainer tools (`language: system`). External contributors only need `pre-commit run public-identifiers`, a built-in `pygrep` check across all text files.
