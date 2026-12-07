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
angles meet all four limits. With the published file it is 1, because SZA 96° does not meet them.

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
```

`run` needs a CUDA device. The grid and quadrature settings are in `default_settings.json`; the tool adds the case
itself (450 nm, 120 km top, observer at the ground, SZA 93° and 96°). It writes `engine93.npz`, `engine96.npz` (keys
`vza`, `az`, `piL`, `first`, `multiple`), `source.npz`, `settings_resolved_input.json` and `solve.json`, which records the settings, the kernels that
ran, the iteration history and the SHA-256 of both output files. `judge` scores SZA 93° against the SMART-G file with
the four limits above. Its exit status is 0 when all four are met, 1 when one is not, and 2 when an input is missing
or incomplete or the reference is not the published file (SHA-256); SZA 96° is not scored against the stored SMART-G
values. `run --source e1_default/source.npz` queries a stored source again without solving; `source.npz` records the
settings that made it, and only `query_n` may differ (`E_E1_SOURCE` otherwise).
