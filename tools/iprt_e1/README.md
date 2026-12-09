# IPRT case E1 with the homogeneous-shell solver

This tool reproduces the case E1 comparison in [Validation](../../docs/VALIDATION.md#iprt-spherical-test-case-e1).
It solves the 49 homogeneous shells of the case with the opt-in solver in `sosfuse2.solve.layered_rayleigh`. It then
evaluates ground-level radiance at SZA 93° and 96° with `sosfuse2.solve.layered_observer`. The settings were fixed
before the run and are in `settings.json`.

`run` needs a CUDA device and the `sosfuse2[gpu]` dependencies. It fetches the official optical depth file of the case
once, as the test session does, and writes `engine93.npz`, `engine96.npz` and `solve.json` to the output folder.

```sh
python tools/iprt_e1/e1_layered.py run --out e1
```

`judge` compares those files with the SMART-G result file for case E1. SMART-G's `auxdata.py` lists a public
share for that file (<https://docs.hygeos.com/s/i4QaxtpjSfjwtNk>, path `phase3/smartg_ref_res/iprt_phase3_e1.nc`).
The file we compared has SHA-256 `59e2a36a869ddfc88ea70e9d767d5bbdd578638dbf8895144296480f2d5fb199`. Reading it needs
`h5py` or `netCDF4`, which sosfuse2 does not install.

```sh
python tools/iprt_e1/e1_layered.py judge --out e1 --smartg iprt_phase3_e1.nc
```

The report gives, for each solar zenith angle, the mean of r = engine / SMART-G − 1, the 95th percentile and the
largest value of |r|, and the mean |r| over the antisolar horizon, all in percent. Each value is shown with its
limit, and the report records whether the file matches the published digest. The exit status is 0 only when both
angles meet all four limits. With the published file it is 1, because SZA 96° does not meet them. Any other file is
not scored: the report gives `verdict: UNDECIDED` with reason `E_E1_REFERENCE`, and the exit status is 2.

## The default source iteration with homogeneous air layers

`e1_default.py` runs the same case through the default source iteration and observer query of sosfuse2. The 49
shells enter as homogeneous air layers (`sosfuse2.atmosphere.density.with_layers`): the transport divides every path
at the shell boundaries, takes the air of the shell on each piece and evaluates the solar column in closed form. Source
iteration, interpolation, incoming quadrature and projection are those of every other state. The warm passes run
the fast transport kernels of sections 14–16 of `kernel.cu` (`sos_vprod_y`, `sos_fast_slim`, `sos_slim_proj`), without
aerosol point records because the case has no aerosol, and fall back to `sos_fused` (`-DFAST_WARM`) only when the
device lacks resources; `solve.json` lists the kernel kinds that ran. With one wavelength the query runs in
`sos_fused` (`-DFAST_WARM`) and first order in the general kernel; the aerosol records and angular tables of section
15, the 15-wavelength specializations and the split transport are not part of this run.

```sh
python tools/iprt_e1/e1_default.py run --out e1_default
python tools/iprt_e1/e1_default.py judge --out e1_default --smartg iprt_phase3_e1.nc
python tools/iprt_e1/e1_default.py judge --out e1_default --reference tools/iprt_e1/mc_sza96.csv
```

`run` needs a CUDA device. The grid and quadrature settings are in `default_settings.json`; the tool adds the case
itself (450 nm, 120 km top, observer at the ground, SZA 93° and 96°). It writes `engine93.npz`, `engine96.npz` (keys
`vza`, `az`, `piL`, `first`, `multiple`), `source.npz`, `settings_resolved_input.json` and `solve.json`, which records the settings, the kernels that
ran, the iteration history and the SHA-256 of both output files. `judge --smartg` scores SZA 93° against SMART-G;
`judge --reference` scores SZA 96° against the MC CSV. Both use the four limits above. The 96° report also gives χ²,
324 degrees of freedom and its upper-tail probability; for directions over the maximum limit it reports the registered
simultaneous uncertainty interval (factor 3.784). These uncertainty reports do not change the verdict. Its exit status
is 0 when all four limits are met, 1 when one is not, and 2 when an input is missing or incomplete, a cell has relative
SE above 0.20 %, or the reference does not match its published SHA-256. `run --source e1_default/source.npz` queries a stored source again without solving; `source.npz` records the
settings that made it, and only `query_n` may differ (`E_E1_SOURCE` otherwise).

### SZA 96° Monte Carlo reference

[`mc_sza96.csv`](mc_sza96.csv) is project-generated data under CC0 1.0 (see `LICENSE`). Its SHA-256 is
`f7eb986d609a76af6ea9c50e3b17fa2b68483db20d74a23e67cbdbe55063a864`. The columns are `vza_deg` (view zenith
angle in degrees), `vaa_deg` (relative view azimuth in degrees), `pi_l_over_e0` (π times radiance divided by
extraterrestrial solar irradiance, sr⁻¹), and `se_pi_l_over_e0` (one standard error in the same units). Rows follow
ascending VZA 0, 9, 18, 26, 34, 41, 48, 54, 60, 65, 70, 74, 78, 81, 84, 86, 88, 89°, with ascending VAA 0–180° in
10° steps for each VZA; the zenith occurs only at VAA 0°. There are 324 rows.

The reference was generated with unpublished backward MC code, without guidance from the engine, for case E1 at
450 nm, SZA 96°, observer at the ground, 49 homogeneous shells, pure Rayleigh scattering and a black surface.
Independent streams used seed components `[20261203, 96, vza, vaa, 0]`; path counts per direction were fixed from
an earlier run to target 0.15 % relative SE. Each CSV value and SE is π times the corresponding MC mean and SE.
The recorded source-cell digest is `6af3d3f639868fcf06f4050fdfe60ecac07732c6a51b734b25630c280358474d`:
SHA-256 over each source filename, a zero byte and its raw JSON bytes, concatenated in the CSV direction order.
