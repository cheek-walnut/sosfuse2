# Walkthrough: one state from input to radiance table

This example shows the program flow with O4 absorption and the stratospheric aerosol layer disabled. It does not test the accuracy of the default atmosphere.

Regenerate this page with `python -m sosfuse2 walkthrough --write`. The *observed* sections come from running the calculation. The *static map* lists the corresponding source files and functions.

## Input (observed)

State `walkthrough` uses the parameters of `clear_34` in `assets/states_v2.json` with O4 and the stratospheric layer disabled. `atmosphere/components.py: canonical_state` resolves NO2 to 0.207 DU and turns O4 off.
The example uses exp8/triangle/keep to run without downloads. The default is usstd76/usstd76/usstd.

```json
{
 "id": "walkthrough",
 "parameters": {
  "aod550": 0.18337254589159704,
  "angstrom": 1.3683032900094987,
  "ssa": 0.8691209029965102,
  "scale_height_km": 2.7862038277089596,
  "g": 0.7055958860553802,
  "ozone_du": 416.5821407735348,
  "albedo": 0.6682608602102846,
  "stratosphere_tau550": 0.003971404064446688,
  "o4": false
 },
 "group": "clear_background",
 "description": "clear_34 parameters, O4 off, stratosphere disabled",
 "stratosphere": {
  "status": "disabled"
 },
 "runnable": true,
 "density": {
  "density_profile": "exp8",
  "ozone_profile": "triangle",
  "rayleigh_column": "keep"
 }
}
```

The runner selects the settings with `solve/configuration.py: settings_for` and `--reduced`, then applies `resolve_settings`.

```json
{
 "nr": 4,
 "h_refine": "none",
 "chi_step_deg": null,
 "nchi": 10,
 "nmu": 1,
 "nphi": 2,
 "path_n": 4,
 "L": 16,
 "anderson_tol": 0.001,
 "interpolation": "log",
 "observer_km": 0.1,
 "wavelengths": 1,
 "wavelengths_nm": [
  550.0
 ],
 "solar_elevation_deg": [
  -3.0,
  -6.0
 ],
 "view_shape": [
  4,
  6
 ]
}
```

The command starts in an empty work root with `SOSFUSE2_OFFLINE=1`, one worker for each preparation pool (`SOSFUSE2_COLUMN_WORKERS`, `SOSFUSE2_SUN_WORKERS`, `SOSFUSE2_GROUND_WORKERS`, `SOSFUSE2_GEOMETRY_WORKERS`) and the BLAS/OpenMP thread variables pinned. Other `SOSFUSE2_*` variables are removed.

## Three boundaries (observed)

`jobs/walkthrough.py: run_example` uses the reduced NumPy path. The state runner and this example share the command defaults, cell preparation, solver and table axes. Only the state runner packs a run archive.

| # | call | what came out |
|---|---|---|
| 1 | `solve/build.py: create_configured`, then the cell fill | NumPy backend, 1 wavelength (550 nm). Heights 0, 0.1, 8, 80 km, 10 solar zenith nodes (0, 60, 85, 90, 93, 96, 105, 110, 140, 180 deg), 40 cells. Quadrature nmu 1, nphi 2, path_n 4. SH order L 16 (153 scalar coefficients), 982 rays in the cells |
| 2 | `solve/source_iteration.py: Solver.solve` | Source field shape (40, 163, 1) (cell, source slot, wavelength). 12 evaluations, tolerance 0.001, converged yes. Last observer change 3.96e-04, last source change 2.28e-04 |
| 3 | `outputs/radiance_table.py: make_table` | Table shape (2, 4, 6, 1) (solar elevation, view elevation, relative azimuth, wavelength). All values finite, minimum 1.284e-05, maximum 0.003163 W m^-2 sr^-1 nm^-1 |

The table below shows radiance in the azimuth column nearest the sun (relative azimuth 15 deg), in W m^-2 sr^-1 nm^-1. The tests compare the complete table with `jobs/run_state.py` at rtol 1e-3.

| solar elevation | view 78.75 deg | view 56.25 deg | view 33.75 deg | view 11.25 deg |
|---|---|---|---|---|
| -3 deg | 3.0547e-04 | 5.0828e-04 | 1.0735e-03 | 3.1631e-03 |
| -6 deg | 1.4924e-05 | 2.7430e-05 | 7.7560e-05 | 2.1654e-04 |

## Static map of the code

Inside the boundaries, in the order the code reaches them. The last column names the boundary above where the outcome is shown.

| # | step | what happens | where | shown |
|---|---|---|---|---|
| 1 | input | Read the example state. | `jobs/walkthrough.py: example_state`<br>`jobs/run_options.py: prepare` | input |
| 2 | state | Fill in the component amounts the state leaves out (NO2 column, O4 switch). | `atmosphere/components.py: canonical_state` | input |
| 3 | grid | Choose the small calculation grid and the view directions. | `solve/configuration.py: settings_for`<br>`solve/configuration.py: resolve_settings` | input |
| 4 | assembly start | Create the per-state engine context and solver. | `solve/engine.py: create` |  |
| 5 | density | Build the height profiles of air, ozone and the minor absorbers. | `atmosphere/density_profiles.py: build` |  |
| 6 | sun path | Prepare the table of slant columns towards the sun. | `rays/shell_segments.py: SunGeometry`<br>`precompute/host_cache.py: sun_geometry` |  |
| 7 | optical coefficients | Turn wavelength and amounts into extinction and scattering coefficients. | `atmosphere/extinction.py: coefficients` |  |
| 8 | assembly done | Attach density, aerosol and layer data to the solver. | `solve/build.py: create_configured` | 1 |
| 9 | cells | Register the endpoint cache and build the rays for every cell. | `jobs/geometry_lease.py: register_geometry`<br>`solve/ray_geometry_cpu.py: prepare_cache`<br>`solve/ray_geometry.py: filled_transient`<br>`solve/endpoint_cells.py: TransientGeometry.cell` | 1 |
| 10 | segments | Cut each ray at the spherical shell boundaries. | `rays/shell_segments.py: boundaries` |  |
| 11 | columns | Integrate the component columns along each ray and pack the rays. | `rays/ray_columns.py: integrate`<br>`solve/endpoint_cells.py: pack` |  |
| 12 | solve start | Start the fixed-point iteration from a zero source field. | `solve/source_iteration.py: Solver.solve` | 2 |
| 13 | first scattering | Single scattering of direct sunlight (computed once, by the first apply). | `solve/source_iteration.py: Solver.initialize` |  |
| 14 | apply | One update of the source: ground reflection, then atmospheric scattering. | `solve/source_iteration.py: Solver.apply` |  |
| 15 | transport | NumPy transport along the rays of one cell. | `backends/numpy_reference.py: transport` |  |
| 16 | convergence | Mix the next source (Anderson); stop when the observer and source changes are within the tolerance. | `solve/source_iteration.py: Solver.boxes`<br>`solve/anderson.py: AndersonHistory.update`<br>`solve/source_iteration.py: Solver.solve` | 2 |
| 17 | radiance table | Turn the converged source into radiance for every view direction. | `outputs/radiance_table.py: make_table` | 3 |
| 18 | summary | Write this page from the observed record. | `jobs/walkthrough.py: render` |  |

## Production paths this example does not run

Each pointer names the function or module where the path starts. Several functions return at once because the path is off (stratosphere, troposphere, spectral block, KSPLIT setting, one-worker pools).

- full grids and the grid rules (`solve/configuration.py: refined_heights`, `solve/configuration.py: refined_chi`): the reduced grid is fixed; the same grid without --reduced is refused with E_SETTINGS_GRID.
- CUDA transport (`backends/kernel/fast_warm.cu`, `solve/source_solver.py: Kernel.launch`): the NumPy backend is used.
- endpoint residency on the device (`solve/ray_geometry.py: TwoLayerGeometry.prepare`): the endpoint cache is built but the reduced solve reads its rays from TransientGeometry; nothing is uploaded.
- parallel preparation with more than one worker (`precompute/sun_parallel.py`, `precompute/column_parallel.py`, `precompute/ground_parallel.py`, `solve/ray_geometry_parallel.py`): every preparation pool is pinned to one worker and takes its serial path.
- KSPLIT split launches (`solve/ksplit.py`, `backends/flags.py: ksplit_setting`): CUDA only.
- stratospheric aerosol layer (`atmosphere/stratosphere.py: attach`): disabled in the example state.
- O4 absorption (`asset_tools/prepare_minor_absorbers.py`): O4 is off, so the run needs no prepared O4 asset (the empty work root has none).
- tropospheric Mie phase and two-layer aerosol (`atmosphere/tropo_mie.py: attach`, `atmosphere/tropo_profile.py: engine_hooks`): the example state has neither; aerosol scattering is Henyey-Greenstein with an exponential profile.
- spectral bands and wavelength chunks (`atmosphere/spectral.py: block`): one wavelength, 550 nm.
- signature, archive and verification (`jobs/run_metadata.py: signed_record`, `outputs/pack_state.py: pack_state`, `outputs/product_archive.py: verify_pack`): the table is saved as table.npz without a production signature, archive or verification.
- queue and persistent service (`jobs/pipeline.py`, `jobs/pipeline_execution.py`): one state in one process.

## Regenerate

```
python -m sosfuse2 walkthrough --write
```
