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

## The default source iteration for E1 and E2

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
python tools/iprt_e1/e1_default.py run --case e1 --out e1_default --day-settings tools/iprt_e1/day_settings_e1.json
python tools/iprt_e1/e1_default.py run --case e2 --out e2_default --sza 30 60 80 87 90 93 96
python tools/iprt_e1/e1_default.py judge --case e1 --out e1_default --smartg iprt_phase3_e1.nc
python tools/iprt_e1/e1_default.py judge --case e2 --out e2_default --smartg iprt_phase3_e2.nc
```

The default solver uses separate daytime and twilight sources per case. E1 uses 450 nm and SZA 30°, 60°, 80°, 87°, 90°, 93° and 96°.
E2 uses 320 nm and, by default, the first five angles; the command above adds `--sza … 93 96` so that the same run
also writes SZA 93° and 96° for the MC references. Run all angles of a case in one call, because each run rewrites
`solve.json` in its output folder. The second layer table of E2 gives vertical absorption optical depth per shell.
Both cases use a ground observer and a 120 km top. Twilight results use `default_settings.json` and live in
the output root. SZA 30°, 60° and 80° use `--day-settings` and live in its `day/` subdirectory. Each
`solve.json` records the source SHA-256 for every queried SZA. The judge reports the source path, hash
and daytime step for each angle. An older standalone MC intensity file can lack a source record.
To query a stored source with a different final `query_n`, pass `--source` for twilight and
`--day-source` for day. A day-only invocation also accepts `--source`. The absorption wavelength and profile must match for E2.

For each SZA, `engine<SZA>.npz` holds `vza, az, piL, first, multiple`. The companion
`stokes<SZA>.npz` holds I, Q and U in πL/E₀ units and separates the first and multiple orders.
The viewing azimuth is clockwise from the Sun. The zenith uses VAA 0°. The SZA 60°, VZA 60°, VAA 0° cell
also has a NumPy first-order calculation. It contributes to all applicable statistics.

The judge compares 324 ground directions per SZA. For each component X it reports the signed mean of
100(X−Xref)/Iref, the 95th percentile and maximum absolute residual, and the mean absolute residual in
the 24 antisolar horizon directions. Limits in percent are 0.20 (absolute mean), 0.50, 1.00 and 0.50.
At E1 96°, the bundled MC file supplies I. SMART-G Q,U statistics appear under
`informational_smartg_96`. Only a polarization MC reference can decide those components.
For case E2 the judge reports SZA 80° under `undecided_angles` and leaves it out of the verdict, because its daytime
spacing did not converge under the rule fixed before the references were read (see
[Validation](../../docs/VALIDATION.md#default-solver-cases-e1-and-e2-at-sza-3096-1160)). A selection with no other
angle reports `verdict: UNDECIDED` with reason `E_IPRT_DAY_GRID`.
Exit codes are 0 for pass, 1 for a missed limit and 2 for incomplete, invalid or insufficiently precise inputs.

### CSV references

Each file uses πL/E₀ units and supplies all 324 directions once per selected angle.

| Reference | CSV header | Use |
|---|---|---|
| Intensity MC | `vza_deg,vaa_deg,pi_l_over_e0,se_pi_l_over_e0` | I only, including χ² and its degrees of freedom. E1 96° requires the published SHA-256 below. E2 93° and 96° report the supplied SHA-256 with `reference_pinned: false`. Each relative standard error must be positive and at most 0.20%. |
| Polarization MC | `vza_deg,vaa_deg,pi_q_over_e0,se_pi_q_over_e0,pi_u_over_e0,se_pi_u_over_e0,pi_i_over_e0,se_pi_i_over_e0` | E1 96° Q,U in the IPRT frame. Normalize each signed residual by that row's MC I. Standard errors must be finite and nonnegative, with max(σQ,σU)/I ≤ 0.20% in every cell. The report records the supplied SHA-256. |
| Stokes cells | `sza_deg,vza_deg,vaa_deg,I,Q,U` | Angle-tagged I,Q,U with positive I and finite signed Q,U. E1 96° requires the component-specific MC files above. |

An angle-free MC CSV defaults to SZA 96°. An intensity-only comparison reads `engine<SZA>.npz`.
The polarization and Stokes comparisons also read `stokes<SZA>.npz` and verify the output hashes in
`solve.json`. For a joint E1 run, supply both the SMART-G file and the polarization MC CSV.

```sh
python tools/iprt_e1/e1_default.py judge --out e1_default --reference tools/iprt_e1/mc_sza96.csv
python tools/iprt_e1/e1_default.py judge --case e2 --out e2_default --sza 93 --reference tools/iprt_e1/mc_e2_sza93.csv
python tools/iprt_e1/e1_default.py judge --case e2 --out e2_default --sza 96 --reference tools/iprt_e1/mc_e2_sza96.csv
python tools/iprt_e1/e1_default.py judge --out e1_default --sza 96 --reference tools/iprt_e1/mc_qu96.csv
python tools/iprt_e1/e1_default.py judge --out e1_default --smartg iprt_phase3_e1.nc --reference tools/iprt_e1/mc_qu96.csv
python tools/iprt_e1/e1_default.py judge --case e2 --out e2_default --sza 90 --reference stokes_cells.csv
```

`ladder.py <case> <rung> --out <case-root>` runs an engine-only refinement. `rung=compare` reads the
completed runs and reports per-component p95 and maximum changes relative to the coarser total intensity.
The limits are 0.05% and 0.10%. Run S0 before C32 and C64, which query the same source. `compare` rejects a
rung whose recorded settings differ from the registered rung (`E_LADDER_GRID`), and a C32 or C64 run whose source
SHA-256 differs from the one S0 recorded (`E_LADDER_SOURCE`).
Run `day5`, `day2.5`, `day1.25`, `day0.625` and `day0.3125` for each case. They keep all twilight settings and add
daytime nodes. For each daytime angle, the first adjacent pair passing both limits for all three components supplies
`day_candidate_by_sza` (the coarser spacing). E1 takes one spacing for all daytime angles (`day_rule: common`): the
first pair passing at every daytime angle supplies `day_candidate_step_deg`. E2 takes one spacing per angle
(`day_rule: per_angle`), and SZA 80°, where every pair was compared and none passes, is recorded as undecided;
if one of its pairs could not be compared, the comparison is incomplete. The bundled `day_settings.json`
is the 5° starting candidate and the E2 daytime setting. For a 2.5° candidate, pass
`--day-settings <case-root>/day2.5/settings.json`.
An incomplete comparison reports the affected angle and reason, with exit status 2.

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

### Further Monte Carlo references

Three more files are project-generated data under CC0 1.0 (see `LICENSE`), made with the same unpublished backward MC
code, without guidance from the engine, on the 324 directions and in the row order of `mc_sza96.csv`. Path counts per
direction were set from a separate pilot stream, which is not part of the values; directions whose relative SE was still
above target got further independent streams, combined by path-weighted means (variance Σ n² σ² / N²).

| File | Case | Columns | SHA-256 | Largest relative SE |
|---|---|---|---|---|
| [`mc_qu96.csv`](mc_qu96.csv) | E1, 450 nm, SZA 96°, Q, U and I in the IPRT frame | polarization MC header above | `edbe3f8be7c55d6c550c63cc086577f08baaf2aeef2abc97ba4cb617c0103f50` | 0.160 % (max(σQ, σU) / I) |
| [`mc_e2_sza93.csv`](mc_e2_sza93.csv) | E2, 320 nm, SZA 93°, I | intensity MC header above | `9fb9036ab8ae38a8e91e6a4412a0b31994992df8ac659beaebcc8bd6f37ad955` | 0.169 % |
| [`mc_e2_sza96.csv`](mc_e2_sza96.csv) | E2, 320 nm, SZA 96°, I | intensity MC header above | `28b0d03087fa51ec28c39307c60eeb1c1ef7ee54faba8e94d64245d0d512de6f` | 0.187 % |

E2 adds the case's absorption table to the E1 set-up (ground observer, black surface, 120 km top). The E2 runs used
seed components `[20261208, SZA, vza, vaa, stream]` with stream 0 for the main run and streams 2 and 3 for the further
runs at SZA 96°; the E1 Q, U run used `[20261209, 96, vza, vaa, stream]` with streams 0, 2 and 3. The judge records each supplied SHA-256; E2 files are not pinned (`reference_pinned: false`).

`day_settings_e1.json` is the daytime setting of the E1 scores in [Validation](../../docs/VALIDATION.md#default-solver-cases-e1-and-e2-at-sza-3096-1160)
(χ nodes every 2.5° below 85°); E2 daytime scores use the bundled `day_settings.json` (5°).
