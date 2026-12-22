# Provenance records from v3 through v6

A radiance table written by `jobs/run_state.py` or `jobs/tables_from_sources.py` includes `record_format`,
`signature` and `code_hashes` in `meta.json`. Standalone tables from `outputs/radiance_table.py` omit
`code_hashes` and include `signature` only when solar refraction is enabled.

## Changes in v6

The table format key in `meta.json` changed from `contract` to `record_format`. The JSON member of
`source.npz` changed from `source_contract` to `source_record`. Everything else follows v5.
New solves write only the new names; packing an older output again keeps its stored key. Readers of tables, packs and sources (including Stokes queries)
use the new key when present, even if the old one is also present. Only an absent key allows fallback.
Reading an old file leaves it in place. Resuming a run and adding elevations still require matching
signed inputs. A v5 output directory with the same name fails with `E_OUTPUT_IDENTITY` and a v5
source job cannot be extended (`E_EXTRA_SOURCE`). Use a new output name or work root for a new solve.

## Reader rule

Readers accept signed tables in provenance formats `v3` through `v6` (`atmosphere/spectral.py`, listed next to `E_PROVENANCE_FORMAT`).

`spectral.check_meta_record` validates a narrower subset than the full record: it checks that a signed table carries a known format version, a known physics identity matching the table's spectral block, and a well-formed `optics_state` (without verifying agreement with the state parameters). It does not recompute `signature`, compare `code_hashes` against the installed package, or inspect table arrays (`read_table` takes no metadata). Full `code_hashes` checks occur when a job resumes or reuses prior work (`E_OUTPUT_IDENTITY`, `E_EXTRA_SOURCE`; see *Signature inputs*). Format-specific key rules are:

- **v3**: `code_hashes` uses repository-relative keys (see *Keys*). Tables are read in place without re-baking or re-signing. For manual cross-version comparison, map `v3` keys via *Keys* and compare digests only where both formats hash the input identically.
- **v4**: `code_hashes` uses package-relative keys, so comparisons match by logical key rather than file location.
- **v5 and v6** (`solve/configuration.py` `RECORD_FORMAT`, re-exported by `jobs/run_state.py`): `code_hashes` uses package-relative keys including layer directories, with content digests computed by `foundation/content_identity.py` under rule identifier `sosfuse2-identity-2`.
- **Other values on signed tables**: any other format value on a `meta.json` containing `signature` raises `E_PROVENANCE_FORMAT` in `spectral.check_meta_record`.
- **Unsigned derived tables**: a derived table without `signature` is not a signed provenance record. Upstream merge tools write descriptive text in the format field; the v3–v6 rules apply to the signed source tables rather than the merged table, and readers do not open those source tables. An unsigned merged table may be paired with a signed table (as in the product twilight/day pair).

## Keys

The `v4` through `v6` column lists keys written since release 1.4.0 (`v5`), which include layer folders; `v4` tables from 1.3.4 and earlier omit the layer folder (for example `sosfuse2/paths.py`). In the `v3` column, `<source>` denotes the repository-relative source directory in the upstream checkout.

| v3 (`code_hashes` key) | v4 through v6 key | Note |
|---|---|---|
| `<source>/<module>.py` (all `*.py`, including tests: 141 keys) | `sosfuse2/<layer>/<module>.py` for `paths.PRODUCTION_MODULES`, derived from `FILES` in `foundation/dependencies.py` | Tests and `checks/testkit.py` are not provenance inputs in v4 through v6 |
| — (not hashed) | `sosfuse2/solve/__init__.py` and `sosfuse2/solve/engine.py` (`content_identity.ACCEPTED_SOURCES`, 2) | Engine module and package initialiser; central processing unit (CPU) solver modules (`rays/`, `atmosphere/extinction.py`, `solve/engine_core.py`, `outputs/preview_functions.py`) are in `PRODUCTION_MODULES` |
| — | `sosfuse2/foundation/__init__.py`, `sosfuse2/foundation/available_cpus.py`, `sosfuse2/outputs/pack_state.py` (`content_identity.HOST_MODULES`), `sosfuse2/backends/native/sh_cpu.cpp` | Host helpers and native CPU kernel source |
| C99 source in the density module | `sosfuse2/atmosphere/native_columns.c` | Native column integration has its own source key. The compiled library also depends on the C compiler flags. |
| `<source>/kernel.cu` | `sosfuse2/backends/kernel.cu`; since 1.17.0 one key per file, `sosfuse2/backends/kernel/<part>.cu` | Parts in the order of `CUDA_PARTS` in `foundation/dependencies.py` |
| Metal strings in the MLX Python modules | `sosfuse2/backends/metal/<name>.metal` | Each body and shared header in `METAL_SOURCES` has its own source key. The Python modules still identify the signatures and launch code. |
| CUDA strings in Python | `sosfuse2/backends/visitor_plan.cu`, `sosfuse2/backends/source_metrics.cu` | The split visitor plan and the source residual reduction each have a separate source key. |
| — | `sosfuse2/backends/refracted.cu` | CUDA source for refracted transport |
| — | `sosfuse2/solve/layered_rayleigh.cu` | CUDA source of the opt-in homogeneous-shell solver (since 1.11.0) |
| `<source>/assets/<data>` (when used by the block) | `sosfuse2/assets/<data>` for `DATA_ASSETS`, always | `v3` hashed fine spectral assets only when the spectral block used them |
| `<source>/assets/usstd76_profile.json` | `sosfuse2/assets/usstd76_profile.json` — logical key (`density.ASSET_KEY`) | Generated in the work root on first use from SHA-256-pinned International Polarized Radiative Transfer (IPRT) inputs; hashed whenever the density configuration reads it (including default `usstd76`/`usstd76`/`usstd`) |
| `<source>/assets/strato_*.json`, `tropo_*.json` (state dependent) | `sosfuse2/assets/...` (state dependent); `run_state` keys out-of-package tables as `external/stratosphere/<file name>` or `external/troposphere/<file name>` | `stratosphere.path_label`, `tropo_mie.path_label` |
| `assets/spectra_fine.json` (spectral block `asset` label) | Unchanged `assets/spectra_fine.json` | Kept for block-signature compatibility; also listed as `sosfuse2/assets/spectra_fine.json` |
| Upstream geometry helper | Removed | Not an engine input |

Keys are serialised in sorted order, and every entry in the fixed lists must exist; a missing file raises `E_PACKAGE_FILE_MISSING`. Since release 1.10.1, `paths.PRODUCTION_MODULES` is derived from `foundation/dependencies.py`; see [Moving or adding a file](ARCHITECTURE.md#8-moving-or-adding-a-file) to register new files and cache dependencies.

## Superseded asset digests

The `usstd76` ozone profile asset (`density.ASSET_KEY`) is regenerated from IPRT inputs and pinned by `density.ASSET_SHA256`. When the generator's arithmetic changes without altering formulas, inputs, or normalisation, the prior digest is retained in `density.ASSET_SHA256_SUPERSEDED`. Spectral-block checks (`ozone_temperature.same_profile_identity`, called by `spectral.check_asset`, `resolve`, and `representative`) treat any digest in that set as the same logical asset and reject unknown digests with `E_OZONE_T_ASSET_SHA` (reading table metadata alone does not invoke these checks). New tables and re-resolved blocks always write the current digest.

| Digest | Generator | Reason superseded |
|---|---|---|
| `a7ccf7b1…` | `float64`/NumPy | Differed by 1 unit in the last place (ULP) between `arm64` and `x86_64` (6 values, ≤ 1.9e-15 relative), preventing a cross-platform pin; replaced by the `decimal` generator (`05dfeb6e…`), which matched byte-for-byte on both platforms within ≤ 4.7e-15 relative for air and ≤ 1.2e-15 for ozone. |

The current `usstd76_profile.json` generator uses Python `decimal` (`libmpdec`), providing identical C arithmetic across CPython builds regardless of `libm` or single-instruction multiple-data (SIMD) width (its `power()` is almost always correctly rounded, without affecting cross-platform reproducibility). Digest `05dfeb6e…` matched on `arm64` (CPython 3.14) and `x86_64` (CPython 3.12); other interpreters were not tested. All expressions, constants, inputs, and normalisations remain unchanged from `a7ccf7b1…`, and the arithmetic shifts lie nine orders of magnitude below the `1e-6` prepared-quantity tolerance used when the asset was replaced. `v3` tables record `ozone_profile.asset_sha256 = a7ccf7b1…`, whereas `v4` through `v6` tables record `05dfeb6e…`; spectral-block checks accept both.

## Signature inputs (v6)

`jobs/run_metadata.py` (`signed_record`) signs a dictionary containing `record_format`, `physics`, `optics_state`, `state`, `backend`, `reduced`, `settings`, `polarization_model`, `tolerance`, `code_hashes`, and `grid` (plus `derived` when reusing a source) via:

```python
hashlib.sha256(json.dumps(signed, sort_keys=True, allow_nan=False).encode()).hexdigest()
```

This digest identifies job inputs only: table arrays and stored source bytes are excluded, and a table built from a stored source records the source digest separately as `source_sha256`. `jobs/tables_from_sources.py` (`signature_of`) signs its own dictionary: `physics`, `optics_state`, `state`, `backend`, `reduced`, wavelengths, solar elevations, view shape, `tolerance`, `code_hashes`, and `settings` (when provided).

`package_version` and `package_commit` sit outside the signed dictionary (though the version literal in source enters `code_hashes`):
- `package_version` is the installed distribution metadata version when it describes the loaded package, `sosfuse2.__version__` when metadata belongs to another installed copy, or `null` in-tree without an install.
- `package_commit` resolves in order from: `SOSFUSE2_PACKAGE_COMMIT`; `direct_url.json` (`vcs_info.commit_id` from a `pip` or `uv` version-control-system [VCS] install) when the distribution's `sosfuse2/__init__.py` matches this package; the Git `HEAD` of the checkout owning `src/sosfuse2` (ignoring consumer checkouts holding an installed copy); or `null`. `reference_checks.commit()` records the same value unless overridden by `CHECK_SOURCE_COMMIT`.

Baseline updates (`reference_checks.code_identity`) hash `package_hashes()` excluding the modules of the reference command (`check_exclude` in `foundation/dependencies.py::FILES`, including its compatibility module), plus `checks/reference_data/fixtures.json`, `backends/configs/{C3,C3_nostrato,devices}.json`, and the ozone asset under its logical key.

A derived table (`--extra-elevations`) reuses a stored source only if the source job is complete, its `record_format`, `physics`, `id`, `settings`, `backend`, `polarization_model`, `mode`, and `code_hashes` match, its density profile is recorded, its requested and computed optical states match, and `radiance_table.load_source` checks pass (including `E_SOURCE_DENSITY` and `E_SOURCE_TOL`). After table creation, the derived density record must match the source job's, and rows at −3° and −6° must agree within `1e-5` of the row maximum (`E_EXTRA_ANCHOR`). `package_version` and `package_commit` are recorded without affecting reuse. During execution, a derived job holds a shared lock on `<out>/.worker.lock`: it stops with `E_EXTRA_SOURCE` while a writer holds the lock, allows concurrent derived readers, and blocks concurrent source reruns (`E_OUTPUT_BUSY`). Only an unwritable source folder without a lock file is read unlocked.

## v3 to v4: signatures, caches and regression evidence

Because keys differ and additional inputs are hashed, every `v4` signature differs from `v3` for the same job. `ray_geometry.identity` and the column and host caches also use package-relative keys, triggering a one-time cache rebuild.

As regression evidence, production state `L19s3_tau0p01_aod0p15_g0p65` baked from the installed package on an NVIDIA graphics processing unit (GPU) agreed with its `v3` table on all 20,250,000 entries within relative tolerance (`rtol`) `1e-5` (the tables were byte-identical, an observation rather than a requirement).

## v4 to v5: identity rules

Release 1.4.0 introduced content identity. The rule `sosfuse2-identity-2` lives in `foundation/content_identity.py`, which removes note keys from JSON and per-asset description fields from numeric assets. `foundation/source_text.py` removes comments and docstrings from Python and comments from C, C++, CUDA and Metal. Trailing whitespace and blank lines are ignored, whereas intra-line spacing and indentation remain significant. Comments inside f-string replacement fields remain in the identity, a comment line immediately after a line continuation (`\`) becomes a blank line, and an inline C block comment becomes a single space.

State identity omits `description`, `note`, `notes`, `note_*`, `*_note`, `group`, `role`, `holdout`, `out_of_axis_range`, and `q2d_override`, while retaining `settings`, `parameters`, `stratosphere`, `density`, and all other top-level keys (including `REPORT`, `sampling`, and `supported_physics`). Numeric assets record a computation identity separate from raw file SHA-256 so spectral-block checks accept formatting or description edits while rejecting numerical changes. The density profile (`atmosphere/density.py`) and external source pins in `atmosphere/iprt.py` (compatibility name `asset_tools/iprt.py`), `atmosphere/minor_absorbers.py` (oxygen collision-induced absorption, O₄, `CIA_SHA`), and `asset_tools/generate_minor_absorbers.py` (nitrogen dioxide, NO₂, `BIRA_SHA`) retain byte pins, with earlier hashes registered for backward matching. `SOSFUSE2_POOL_LIMIT_GIB` and `SOSFUSE2_FIELD_RESERVE` do not enter any identity.

Release 1.4.0 moved modules into layer folders, updating `code_hashes` keys and switching output format to `v5`. Readers continue to load `v3` and `v4` tables, whereas readers from 1.3.4 and earlier reject `v5`. Every cache key updated once and rebuilds on first use. Earlier output folders and saved sources cannot be resumed or extended (`E_OUTPUT_IDENTITY`, `E_EXTRA_SOURCE`), though `outputs/radiance_table` and `jobs/tables_from_sources` still read older sources that record their density configuration (from 1.5.0 onward, sources lacking it stop with `E_SOURCE_DENSITY`). On `E_OUTPUT_IDENTITY` from an earlier build, use a new output root or inspect and move the old directory at the reported path.

Since release 1.6.0, `source_record.anderson_tol` must match both saved and requested solve tolerances; regenerate sources lacking this field (`E_SOURCE_TOL`).

Before sharing run records publicly, verify them locally and redact local installation paths in `timings[].solve_worker.file`, `source_done`'s `worker.file`, and `solve_failed`'s `engine_file`.

## Folder layout of 1.4.0

Moving modules into layer folders (`docs/ARCHITECTURE.md`) added the layer name to `code_hashes` keys (for example `sosfuse2/jobs/run_state.py`), updating signatures, geometry/column/host cache keys, and baseline code identity. Caches rebuild automatically on first use. The O₄ asset keeps its recorded generator name `sosfuse2.generate_minor_absorbers` as part of its physical identity.

## Tag map

Research release `v0.1.1` corresponds to public `sosfuse2` `v1.0.0`.

When the seven solver modules moved into `src/sosfuse2/`, the production manifest included all seven while the format stayed at `v4`. Geometry, host, and column caches received new key versions, and the optics module entered table and baseline hashes only. That release read earlier `v4` tables but required fresh sources.

## Optics tables outside the package

`source_record.external_optics_sha256` inside `source.npz` (NumPy zipped archive) stores the raw-file SHA-256 of each active out-of-package optics table under `external/stratosphere/<file name>` and `external/troposphere/<file name>`. Both table commands verify these digests before reusing a source, and `tables_from_sources` includes them in signed `code_hashes` (including when validating existing outputs). A modified file or an older source missing a required digest raises `E_SOURCE_OPTICS` (re-solve the source); an unreadable table raises `E_OPTICS_TABLE_READ`. Older sources using only bundled tables or disabled layers require no external digest.
