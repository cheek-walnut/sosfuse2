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
