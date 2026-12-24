# sosfuse2

`sosfuse2` computes clear-sky spectral radiance through deep twilight in a horizontally uniform spherical-shell
atmosphere. It models polarised Rayleigh scattering, a tropospheric aerosol layer, a stratospheric sulfate layer
(enabled in the bundled v2 states), absorption by ozone (O₃), nitrogen dioxide (NO₂) and oxygen collision pairs (O₄),
and a Lambertian ground. Anderson mixing converges the scattering source field on a height–angle grid so that one solve
covers all solar elevations in a table (by default +6° to −18°). Comparisons with independent transport codes cover
selected states, viewing directions, wavelengths and solar elevations ([Validation scope](docs/VALIDATION.md)).

The package provides a NumPy central processing unit (CPU) reference and an optional Compute Unified Device Architecture
(CUDA) kernel compiled at run time via CuPy and NVIDIA Runtime Compilation (NVRTC). It also ships numeric tolerance
checks against fixed references and records Secure Hash Algorithm 256-bit (SHA-256) provenance for every table written
by `run_state` and `tables_from_sources` (input signature, code hashes and asset hashes).

## Can you make it faster?

With an NVIDIA GPU and the [GPU install](#install), run this once to save a baseline, then again after
editing a CUDA loop.

```sh
python tools/try_kernel.py
```

The slowest kernel comes first, with its file and line. The [kernel map](src/sosfuse2/backends/kernel/README.md)
points to the loops behind each row. See [Make a kernel faster](CONTRIBUTING.md#make-a-kernel-faster)
for setup. No GPU at hand? The [measured table](docs/PERFORMANCE.md#where-the-kernels-stand) shows what
limits each kernel, and `sos_vprod` and first light [run on a CPU](src/sosfuse2/backends/kernel/README.md#check-on-a-cpu).
Ideas are welcome as issues too.

## Start here

For a first contribution, see [Your first change](CONTRIBUTING.md).

1. Input: an atmospheric state from `src/sosfuse2/assets/states_v2.json` and grid settings resolved in
   `src/sosfuse2/solve/configuration.py`.
2. Assembly: `create_configured` (`src/sosfuse2/solve/build.py`) builds the solver for that state.
3. Iteration: `Solver.solve` (`src/sosfuse2/solve/source_iteration.py`) converges the source field.
4. Observation: `make_table` (`src/sosfuse2/outputs/radiance_table.py`) evaluates the radiance table from the converged
   field.
5. Example: `python -m sosfuse2 walkthrough` runs a small offline solve through steps 2–4.

To follow one ray from Python into CUDA, start with the [kernel guide](docs/KERNEL.md#editing-a-transport-method).
It maps each CUDA entry point to its source file, callers and CPU tests. The
[Metal guide](docs/KERNEL.md#following-a-metal-launch) follows the corresponding MLX path.

For production runs, `src/sosfuse2/jobs/run_storage.py` checks existing outputs, acquires locks and writes arrays.
The [task table](AGENTS.md) pairs each area with its test command.

![Engine, backward Monte Carlo and MYSTIC radiance spectra at solar zenith angles 93° to 108°, and the difference of each reference from the engine at each angle](docs/validation/mystic_vs_engine.png)

The figure compares engine 1.9.0 with two Monte Carlo (MC) references on identical optical inputs at the sunward pixel
(20.25° view elevation, 0.5° relative azimuth): MYSTIC (libRadtran 2.0.6) and an independent backward MC code sharing no
code with the engine ([spherical-backward-mc](https://github.com/cheek-walnut/spherical-backward-mc/tree/v0.1.0)). Solar
zenith angles (SZA) from 93° to 108° in 3° steps correspond to solar elevations from −3° to −18°. Radiance is normalised
by solar irradiance (L/E₀) at 30 wavelengths. Panel (a) shows absolute spectra spanning roughly seven orders of
magnitude; panels (b)–(g) show each reference minus the engine at each angle.

MYSTIC reaches SZA 105° and agrees with the backward MC at every angle it covers, with per-wavelength standard errors of
at most 1 % up to SZA 99°, 2.5 % at 102° and 3.3 % at 105° (requiring 416 or 417 runs of 25 million photons per
wavelength at 105°). Its inverse-variance mean ratio to the engine ranges from 0.9988 ± 0.0003 (SZA 93°) to 1.0052 ±
0.0040 (SZA 102°). Averaged equally over the 30 wavelengths, the backward MC lies within 0.08 % of the engine at SZA 93°
and 96°, and 0.39 % to 0.85 % above it from 99° to 108°. Giving the observer altitude its own 0.1 km layer in the MC
input brings 93° within 0.03 %. At 555.8 nm for this state, refining the engine to 117 height nodes and a 0.25° SZA step
brings it within about one MC standard error from 99° to 108°.

Beyond SZA 105°, [docs/VALIDATION.md](docs/VALIDATION.md) pairs the backward MC with two partial checks: direct
quadrature of second-order scattering and SASKTRAN2 for a molecular atmosphere. The eight-state comparison at 93° and
96° (mean ratio minus 1 of +0.10 %, root mean square 0.63 % over 96 cases) appears in Figure 3 of
[docs/VALIDATION.md](docs/VALIDATION.md), with backward MC results at SZA 99°–108° in panel (d). Scripts in
`docs/validation/mystic` reproduce the MYSTIC runs.

## Install

`sosfuse2` requires Unix (it uses `resource`), Python ≥ 3.12 (3.11 is unsupported), NumPy ≥ 2.0, Pillow and `zstd` on
`PATH` (missing `zstd` stops state packing as `.tar.zst` with `E_ZSTD_MISSING`). The NumPy reference runs in 32-bit
floating-point (FP32) flush-to-zero mode, supported on Darwin arm64, Linux arm64 and Linux x86_64; unsupported platforms
such as macOS x86_64 stop with `E_FTZ_UNSUPPORTED`.

A C++ compiler is required only for checks and tests; an optional C99 compiler accelerates host column integrals. On
CUDA machines, NVRTC compiles kernels on first use ([kernel cache guide](docs/ENVIRONMENT.md#kernel-compilation-cache)).
On Apple silicon, users can enable experimental
[MLX transport and table queries](docs/ENVIRONMENT.md#experimental-mlx-transport-apple-silicon) (using Apple's MLX
array framework).

`sosfuse2` is not on the Python Package Index (PyPI). Install it in a virtual environment from a tagged checkout:

```sh
pip install .                 # from a checkout of the tagged commit; or `pip install <sdist>` outside the source tree
pip install ".[test]"         # + pytest
pip install ".[gpu,test]"     # + CuPy (CUDA 12) and the NVIDIA runtime/NVRTC/cuBLAS/cuSOLVER/cuSPARSE/nvJitLink wheels
```

## Quick start

Install the package, prepare the O₄ and density data once, and run one reduced-resolution solve on NumPy. Preparation
writes to the asset cache `SOSFUSE2_WORK_ROOT` (default `$XDG_CACHE_HOME/sosfuse2` or `~/.cache/sosfuse2`), which every
solve reads regardless of `--work-root`; missing density data are generated on first use.

```sh
pip install ".[test]"
python -m sosfuse2.asset_tools.prepare_minor_absorbers --download
python -m sosfuse2 generate_density_profile
python -m sosfuse2 run_state --backend numpy
```

All `run_state` arguments are optional. The last command expands to `python -B -m sosfuse2.jobs.run_state --id clear_34
--reduced --backend numpy --work-root ./work`. The NumPy backend always solves the reduced grid; selecting NumPy
(directly or via `--backend auto`) without `--reduced` prints `W_REDUCED_GRID` to stderr. Both the final `pack_done`
record and `meta.json` mark the run `mode="reduced-validation"` and record whether the runner enabled it. Passing
`--threads 2` also sets each preparation pool to two processes unless the run file gives its size. Because O₄ data are neither
bundled (`THIRD_PARTY.md`) nor downloaded during a solve, a missing or stale cache stops with `E_O4_ASSET_MISSING` or
`E_O4_ASSET_STALE`.

Outputs `table.npz` and `meta.json` are written to `./work/out/clear_34/`. `meta.json` records `record_format: "v6"`, the
state, backend, tolerance settings, `code_hashes` for fixed production modules, solver sources and data assets, and their
`signature` ([docs/PROVENANCE_V3.md](docs/PROVENANCE_V3.md)). The reduced-grid table is a software check containing one
wavelength (550 nm), solar elevations −3° and −6° and 4 × 6 view directions
([The radiance table](docs/MODEL.md#the-radiance-table)):

```python
import numpy as np

t = np.load('work/out/clear_34/table.npz')
radiance = t['radiance']  # W m^-2 sr^-1 nm^-1; axes: solar elevation, view elevation, relative azimuth, wavelength
print(t['solar_elevation_deg'], t['view_elevation_deg'], t['relative_azimuth_deg'], t['wavelength_nm'])
```

To extract linear Stokes spectra (intensity I and linear polarisation components Q, U) at the zenith and a second
sightline, query the saved source on the CPU:

```bash
python -m sosfuse2 stokes --source work/tmp/clear_34/source.npz --prepare work/stokes-prep \
    --sun -3 -6 --view 90 0 --view 35 50 --out sky-stokes.npz
```

Each `--view` specifies elevation and relative azimuth in degrees (`--view-file` reads many pairs from a text file).
`--out` must not exist yet (`E_STOKES_OUTPUT_EXISTS` otherwise). The archive's `meta` field records
axes, reference frame and scattering assumptions. Read the archive with
`load_stokes`, which also derives the degree and angle of linear polarisation:

```python
from sosfuse2.outputs.stokes import load_stokes

s = load_stokes('sky-stokes.npz')  # I, Q, U, DoLP, AoLP_deg; axes: solar elevation, sightline, wavelength
```

A source solved on CUDA without refraction is queried on the GPU when CUDA is available, and a refracted source uses the NumPy observer; options for exact directions, storage and compression are listed in
[Model](docs/MODEL.md#the-radiance-table).

Full-resolution tables require CUDA and the `gpu` extra: `python -m sosfuse2 run_state --backend cupy --work-root
./work-cuda` solves `clear_34` on the full grid. A separate work root is required because `meta.json` signs the backend
and grid, and a mismatched signature in the same output folder stops with `E_OUTPUT_IDENTITY`. Running
`python -B -m sosfuse2.jobs.pipeline` with `--ids` or `--plan` executes a production queue with overlapped preparation.

See [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) for cache locations, offline use, bundled states, `--backend auto`
selection, production queues, device memory and host limits.

## Why a spherical-shell solver

At solar elevations of −6° and −9°, direct sunlight illuminates the zenith only above the Earth's shadow at roughly
35 km and 79 km altitude, respectively. Plane-parallel models lack this shadow, whereas spherical Monte Carlo codes
suffer sampling noise in deep twilight. Solving directly for a scattering source field on a spherical shell produces
noise-free tables of 100 × 180 directions and 45 bands across all solar elevations in one solve. See
[docs/MODEL.md](docs/MODEL.md) for physics, grids and iteration, and [docs/PERFORMANCE.md](docs/PERFORMANCE.md) for
graphics processing unit (GPU) timing profiles.

## Validation

On identical optical inputs at 30 single wavelengths, 1.9.0 tables for eight bundled states were compared with MYSTIC
(libRadtran 2.0.6) at six pixels and SZA 93° and 96°, isolating transport accuracy from input physics. At 93°, luminance
agrees within 0.8 % (−0.30 % to +0.77 %) across all 48 state–pixel pairs, with MYSTIC 0.18 % to 0.35 % brighter on
average up to 20.25° view elevation. At 96°, the 95 % luminance-difference interval excludes 0 in 2 of 48 pairs, as
expected by chance. This MYSTIC build reproduces the 120 cells of the spherical Rayleigh benchmark of Korkin et al.
(2020) within 0.28 %, and at the two sunward pixels at 93° our backward MC matches the eight-state mean MYSTIC luminance
within 0.05 %.

From SZA 99° to 108°, the same eight states and six pixels were compared against the backward MC. The mean relative
difference `MC / engine − 1` is +0.25 % at 99° and +0.65 % to +0.98 % at 102°–108°, showing that default-grid tables are
low at deep-twilight angles by more than MC noise and vary by state and pixel. A combined refinement (117 height nodes,
0.25° SZA step, tighter iteration tolerance) solved at 493.2, 555.8 and 618.5 nm—with refined-to-default ratios
interpolated between those wavelengths and held constant outside to adjust the 30-wavelength luminance—reduces mean
differences to −0.003 % at 99°, +0.21 % at 102°, +0.22 % at 105° and +0.003 % at 108°. This three-wavelength adjustment
estimates refinement impact rather than establishing per-direction, per-wavelength or physical accuracy. The backward MC
has an independent MYSTIC check for one state and pixel; other MC values were checked by repeating with a differently
refined sampling guide ([Table 22 and method](docs/VALIDATION.md#backward-monte-carlo-reference-1104)).

[docs/VALIDATION.md](docs/VALIDATION.md) also documents the 1.1.0 physics changes, sensitivities to the fixed choices
under *Limitations*, a qualitative comparison of stratospheric aerosol input against measured zenith polarisation
(Ugolnikov et al. 2004), deeper-twilight partial checks down to −18° (second-order direct quadrature and Rayleigh
SASKTRAN2), further MYSTIC tests and measured twilight brightness.

In International Polarized Radiative Transfer (IPRT) spherical test case E1 at SZA 93° and 96°, the default solver run
on the case's homogeneous shells (from 1.13.0) passes all four pre-registered limits, at 93° against SMART-G and at 96°
against an unguided Monte Carlo run, chosen because SMART-G and MYSTIC differ from each other by more than the limits
there ([Table 9a](docs/VALIDATION.md#default-solver-with-homogeneous-shells-1130); `tools/iprt_e1/e1_default.py`
reproduces the run). On a profile table instead of shells, engine 1.2.3's default quadrature misses our pre-set error
limits (attributed to the case's discrete layers); the separate opt-in homogeneous-shell solver passes all four limits
against SMART-G at 93° and misses 2 of 4 at 96°. The numeric checks in [docs/CHECKS.md](docs/CHECKS.md) verify stability
against fixed references across refactors and hardware, not physical accuracy.

## Limitations

- **Density and twilight brightness:** The default density configuration (`usstd76`/`usstd76`/`usstd` for
  `density_profile`, `ozone_profile` and `rayleigh_column`, via a state's `density` block or `--density-profile`,
  `--ozone-profile` and `--rayleigh-column`) still deviates from measurements. At solar elevations −6° / −9° / −12°,
  `clear_89` model-to-measurement ratios are 1.00 / 1.05 / 0.87 in Maryland, 1.67 / 1.45 / 1.23 at Sacramento Peak and
  0.88 / 0.75 / 0.59 at Cerro Paranal without a night-sky floor ([docs/VALIDATION.md](docs/VALIDATION.md), Table 13, last
  column). Command-line interface (CLI) options merge over the state's `density` block; omitting any of the three stops
  with `E_DENSITY_PARTIAL`.
- **NO₂:** Uses a fixed Air Force Geophysics Laboratory (AFGL) profile shape, 220 K cross sections and a 0.207 Dobson
  unit (DU) default column (`parameters.no2_du`), omitting spatial/temporal variation and photochemistry.
- **O₄ and omitted absorbers:** O₄ scales as squared air density with temperature-independent 293/287 K cross sections
  over roughly 297–654 nm (zero above that range on the 360–840 nm fine grid); temperature dependence is untested. O₂ A-
  and B-band collision-induced absorption (CIA), monomer O₂ lines and water vapour are excluded
  ([Processes not modelled](docs/MODEL.md#processes-not-modelled)).
- **Rayleigh scattering:** Cross sections follow Bodhaine et al. (1999) in vacuum wavelengths anchored to the 450 nm air
  optical depth; phase depolarisation stays fixed at 0.03. NO₂ and O₄ contribute extinction only.
- **Stratospheric aerosol:** Bundled states use a fixed Gaussian sulfate layer (centre 21 km, standard deviation
  σ = 3 km, 550 nm optical depth 0.002–0.006), which does not track observed stratospheric loading.
- **Polarisation:** Default tables store total radiance only. Optional Stokes spectra propagate Rayleigh polarisation at
  every order and treat aerosols as completely depolarising. For the packaged Mie aerosols,
  `--polarization-model preserving` adds linear polarisation by aerosols up to degree 4 ([docs/MODEL.md](docs/MODEL.md)).
- **Atmospheric refraction:** Rays are straight by default. The opt-in `solar_refraction` bends direct sunlight and
  `observer_refraction` also bends the observer's line of sight; paths between scattering points remain straight.
  For direct single scattering alone (point Sun, US Standard Atmosphere
  molecular scattering and extinction, dry standard-air dispersion, 200 km top, 0.1 km observer), bending solar and
  viewing rays raised radiance at 1.35° view elevation and 0.5° relative azimuth by 12.2 % at 550 nm and −8° geometric
  solar elevation (spanning +8 % to +73 % at 550 nm, −6 % to +36 % at 450 nm and +21 % to +137 % at 700 nm from −6° to
  −18°), and by 49 % near zenith (89.55° view elevation) at −8° and 550 nm (from about 0.06 % of the near-horizon value).
  For all-order total radiance, an unpublished version of our backward Monte Carlo that bends every ray path, with the
  refractive index of the US Standard Atmosphere, was run for one test atmosphere with tropospheric and stratospheric
  aerosol and a surface albedo of 0.38. Seen from 0.1 km, zenith radiance at 555.8 nm rose by 14.8 %, 16.0 %, 10.9 % and
  24.3 % at geometric solar elevations of −6°, −8°, −12° and −18° (standard errors 0.1 to 0.8 percentage points).
- **Deep-twilight grid bias:** From −9° to −18°, default-grid tables lie 0.25 % to 1 % below backward MC on average over
  eight states and six pixels, varying by state and pixel ([docs/VALIDATION.md](docs/VALIDATION.md), Table 20); the
  three-wavelength refinement estimate reduces this mean bias (Table 22).
- **80 km default top:** The default atmosphere ends at 80 km and omits scattering above it. At Paranal in `clear_89`,
  extending the top to 200 km raises zenith luminance by 9 % at −8° and 18 % at −15° solar elevation and reduces the
  slope change at −8°
  ([Measured twilight brightness (Koomen et al. 1952; Patat et al. 2006)](docs/VALIDATION.md#measured-twilight-brightness-koomen-et-al-1952-patat-et-al-2006)).
- **Numerical vs physical error:** Tolerance checks bound changes from fixed model references and
  [docs/VALIDATION.md](docs/VALIDATION.md) quantifies discretisation sensitivity; neither bounds physical error.
- **Colour validation:** Modelled twilight colours have not been compared with observations under matched conditions
  (Lee and Hernández-Andrés 2003; Lee 2026).
  [docs/VALIDATION.md](docs/VALIDATION.md#timing-of-the-purple-light-lee-and-hernández-andrés-2003) compares only the
  timing of the purple light (with a state that was fitted to those observations) and six sunward chromaticities read
  from figures of Lee and Hernández-Andrés (2003) against unmatched bundled states.
- **External optics digests:** Stored sources record the SHA-256 digest of each active external optics table; reuse with
  a modified table or missing digest raises `E_SOURCE_OPTICS` and an unreadable table raises `E_OPTICS_TABLE_READ`
  ([Optics tables outside the package](docs/PROVENANCE_V3.md#optics-tables-outside-the-package)).
- **Experimental MLX:** [Accuracy checks](docs/TESTED.md) compare MLX against the NumPy reference.
- **CUDA fallback:** A warm CUDA launch unable to use the angular direction table (e.g., under
  deterministic mode) contracts coefficients directly or falls back to the fused kernel, which can run many times
  slower ([docs/ENVIRONMENT.md](docs/ENVIRONMENT.md#production-queues-and-checks)).

## Tests and checks

After editing, run the area test from [AGENTS.md](AGENTS.md) and the offline CPU check in
[CONTRIBUTING.md](CONTRIBUTING.md). For release verification, select the tier matching available hardware:

| Available inputs and hardware | Checks |
|---|---|
| CPU and the installed package | [Packaged tests and public CI](docs/CHECKS.md#1-any-machine-no-gpu-no-upstream-research-checkout-public-ci) |
| CUDA GPU and prepared O₄ data | [Reference fixtures and repeat checks](docs/CHECKS.md#2-cuda-machine-cupy-cuda-12-no-upstream-research-checkout) |
| CUDA GPU, research checkout and reference table | [Full-grid table comparison](docs/CHECKS.md#3-full-grid-cuda-comparison-and-optional-research-tests) |

With the source distribution on Linux, you can also [compile CUDA programs without a GPU](docs/KERNEL.md#optional-offline-cuda-compilation)
to check specializations and inspect register and memory use.

Continuous integration (CI) skips and host limits are documented in [docs/KNOWN_FAILURES.md](docs/KNOWN_FAILURES.md).

## Package layout

```
src/sosfuse2/
  foundation/     paths and work root, content identity, host limits, timers
  atmosphere/     densities, profile inputs, optical coefficients and native_columns.c
  rays/           spherical ray segments, incoming-direction quadrature, columns
  precompute/     reusable CPU arrays and their caches
  backends/       NumPy reference, CUDA sources in kernel/ and standalone .cu files,
                  native/sh_cpu.cpp, experimental MLX backend with sources in metal/, device configs
  solve/          state settings, solver assembly, transport and source iteration
  outputs/        source replay, radiance tables, Stokes spectra, previews, packs
  nightsky/       airglow, zodiacal light and faint starlight to add to a table value (docs/NIGHT_SKY.md)
  jobs/           state runner, production queue, planner, cache store, walkthrough
  checks/         numeric checks (reference_checks.py, reference_data/), diagnostics, fixtures/, testkit.py
  asset_tools/    generators of the data assets, O₄ preparation
  assets/         data (see assets/README.md)
  tests/          the packaged tests (pytest --pyargs sosfuse2)
docs/             ARCHITECTURE.md, CHANGELOG.md, CHECKS.md, CUDA_REPRODUCTION.md, DENSITY_PROFILE.md, DISTRIBUTION.md,
                  ENVIRONMENT.md, KERNEL.md, KNOWN_FAILURES.md, MODEL.md, NIGHT_SKY.md, PERFORMANCE.md, PROVENANCE_V3.md,
                  REFERENCES.md, TESTED.md, VALIDATION.md (+ validation/ data and figure scripts), VALIDATION_BUNDLE.md,
                  WALKTHROUGH.md
tools/            try_kernel.py, check_cuda.py, cuda_compare.py, gf/, iprt_e1/, mlx/, nightsky/ (sdist only)
```

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) documents layer roles, import rules and cross-cutting topics.

## Related codes

libRadtran (Mayer and Kylling 2005; Emde et al. 2016) includes the MYSTIC MC solver (Mayer 2009) with 1D spherical-shell
geometry (Emde and Mayer 2007) and polarisation (Emde et al. 2010). SCIATRAN (Rozanov et al. 2014) models coupled
atmosphere–ocean transfer. SASKTRAN (Bourassa et al. 2008) solves spherical geometry with a successive-orders mode
(Zawada et al. 2015), and Min and Duan (2004) and Lenoble et al. (2007) present vector successive-orders solvers.
Eradiate (Leroy et al. 2026) uses Mitsuba 3 for plane-parallel and spherical polarised MC ray tracing. `twilight` (Mahdi
2026) computes deep-twilight radiance by backward MC in a spherical refracting atmosphere with a human visibility model.

`sosfuse2` is narrower: it targets one spherical-shell geometry, iterates a source field without photon sampling noise,
and produces radiance tables and optional linear Stokes spectra. See [docs/REFERENCES.md](docs/REFERENCES.md) for full
citations.

## Maintenance

Research code published as used: versions 1.0.0–1.2.3 were released together and 1.3.0 onward individually.
[docs/CHANGELOG.md](docs/CHANGELOG.md) lists changes since 1.2.0, maps 1.3.x module paths to the 1.4.0 layer layout and
explains how to reproduce earlier output; [docs/TESTED.md](docs/TESTED.md) records release checks. Issues and pull
requests are read as part of ongoing research without a support commitment or release schedule. Physics changes alter
provenance hashes, so tables from different versions are not interchangeable.

## Licence

Code is MIT (`LICENSE`) and project-generated data are CC0 1.0 (`src/sosfuse2/assets/README.md`). Third-party notices
appear in `THIRD_PARTY.md` (installed with the wheel). International Commission on Illumination (CIE) colour tables are
CIE standard data under CC BY-SA 4.0, obtained via Mitsuba 3 and colour-science (both BSD-3-Clause). NO₂ data are CC BY
4.0 with Royal Belgian Institute for Space Aeronomy (BIRA-IASB) attribution; airglow data are CC BY 4.0 from Paranal
Airglow Line And Continuum Emission (PALACE) v1.0 (Noll et al. 2025); O₄ data are prepared locally and not bundled. Fine
solar and ozone spectra are resampled from Total and Spectral Solar Irradiance Sensor 1 (TSIS-1) Hybrid Solar Reference
Spectrum (HSRS) v2 (Laboratory for Atmospheric and Space Physics, LASP) and Institute of Environmental Physics (IUP)
Bremen cross sections under their citation terms; LOWTRAN 7 validation values are a U.S. Government work. All licences
appear in the wheel's licence expression. Please cite the project (`CITATION.cff`) and the data sources in
`THIRD_PARTY.md`.
