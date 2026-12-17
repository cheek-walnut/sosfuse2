# Validation

`sosfuse2` computes clear-sky radiance through deep twilight in a simplified spherical-shell atmosphere ([Model assumptions](MODEL.md)). The comparisons below test transport accuracy on shared optical inputs against independent solvers, discretisation convergence, and selected aspects of the physical model against observations.

Figure 1 compares `sosfuse2` (solved with release 1.9.0; originally run with 1.0.0 physics and repeated with 1.7.0) against MYSTIC (the Monte Carlo solver of libRadtran) and our own backward Monte Carlo (MC) reference ([spherical-backward-mc](https://github.com/cheek-walnut/spherical-backward-mc/tree/v0.1.0)) for one atmospheric state (state A) at one sunward pixel (20.25° elevation, 0.5° relative azimuth), viewed from 0.1 km above the ground. Separate MYSTIC runs cover solar zenith angles (SZA) of 93°, 96° and 99° (solar elevations −3°, −6° and −9°), plus 102° (−12°, from release 1.9.3) and 105° (−15°, from 1.10.3); release 1.10.4 added MYSTIC runs at 93°, 99°, 102° and 105° and backward MC references at all six angles from 93° to 108° (−18°). State A combines tropospheric aerosol (550 nm optical depth `aod550` 0.0551, Ångström exponent 1.889, single-scattering albedo 0.898, Henyey–Greenstein asymmetry parameter `g` 0.683, scale height 1.0 km), a 224.75 Dobson-unit (DU) ozone column, a Gaussian stratospheric sulfate layer (centre 19 km, standard deviation `σ` 3 km, 550 nm vertical optical depth `τ550` 0.0037) and a Lambert surface of albedo 0.376.

![Engine, backward Monte Carlo and MYSTIC radiance spectra at SZA 93° to 108°, and the difference of each reference from the engine at each angle](validation/mystic_vs_engine.png)

Figure 1. State A at the sunward pixel (20.25° elevation, 0.5° relative azimuth). (a) Radiance divided by extraterrestrial solar irradiance, `L/E₀`, from the engine (lines), backward MC (filled markers) and MYSTIC (open markers) at SZA 93° to 108°, spanning about seven orders of magnitude. (b)–(g) Percentage difference of each reference from the engine per SZA, with one-standard-error (SE) bars (MC in colour, MYSTIC in grey). MYSTIC ends at SZA 105°. Relative SEs are 0.04 % to 0.11 % (93°–96°) and 0.13 % to 0.79 % (99°–108°) for MC, and 0.13 % to 0.99 % (up to 99°), 2.0 % to 2.5 % (102°) and 2.5 % to 3.3 % (105°) for MYSTIC. Data: `docs/validation/backward_mc_spectra.csv`, `docs/validation/mystic_compare.csv` (93°–99°), `docs/validation/mystic_compare_102.csv`, `docs/validation/mystic_compare_105.csv`. Script: `docs/validation/plot_validation.py`.

Subsequent sections broaden the scope:
- [Stratospheric aerosol input and zenith polarisation (Ugolnikov et al.)](#stratospheric-aerosol-input-and-zenith-polarisation-ugolnikov-et-al) checks the stratospheric input qualitatively against measured zenith polarisation.
- *NO₂ and O₄ in 1.1.0: engine against MYSTIC on the same input* tests a 1.1.0 development build against MYSTIC across two states (neither in the 64 bundled states of `states_v2.json`, both placing the stratospheric layer at 19 km rather than 21 km) and 12 state–direction–SZA combinations (sunward, zenith, antisolar; SZA 93°–99°) for NO₂ and O₄ colour and luminance shifts, plus absorber-free absolute differences without a pass/fail threshold.
- [Bundled states against MYSTIC (1.9.0)](#bundled-states-against-mystic-190) compares eight bundled states at six pixels against MYSTIC (SZA 93° and 96°) and the backward MC (SZA 99° to 108°).
- Two numerical sections examine quadrature and Legendre-order convergence and the International Polarized Radiative Transfer (IPRT) spherical test cases E1 and E2.
- Below −15° solar elevation, single MYSTIC runs carry little signal (Figure 2) and −15° alone took 12,492 runs. We therefore cover deep twilight down to −18° with the all-order backward MC, second-order direct quadrature and a pure-Rayleigh comparison against SASKTRAN2.
- Later sections compare against measured twilight brightness and purple-light timing, test SZA and height grids, measure band-approximation error against `point` tables, verify the backward MC reference, and compare log-blended against linear source interpolation under grid refinement.

All same-input MYSTIC comparisons used monochromatic `point` mode rather than default band mode. For Figure 1 and all CUDA (NVIDIA graphics processing unit, GPU) runs from [Bundled states against MYSTIC (1.9.0)](#bundled-states-against-mystic-190) onwards (except one repeat turning it off), we enabled `SOSFUSE2_DETERMINISTIC=1` (off by default). In earlier releases this flag fixed only accumulation order; from 1.9.0 it also disables the CUDA angular direction table, tabulated first-light ground phase and GPU arithmetic for host-staged Anderson history. Engine tables come from release 1.9.0 (Figures 1 and 3), 1.9.2 (Figures 4, 5 and 7) and earlier releases elsewhere, and each comparison applies to its recorded version and settings ([Versions behind the comparisons](#versions-behind-the-comparisons)). The 1.9.0 Apple silicon GPU backend (MLX) section compares MLX transport against NumPy references and does not read `SOSFUSE2_DETERMINISTIC`.

## Same-input comparison with MYSTIC (1.9.0)

MYSTIC (libRadtran 2.0.6; Mayer 2009; Emde et al. 2016) was run in a one-dimensional (1D) spherical-shell atmosphere with polarisation and backward tracing. Because both codes read identical optical inputs, differences isolate transport and numerics.

With its own molecular absorption disabled, MYSTIC read the engine's state A input with NO₂ (0.207 DU) and O₄ in 0.5 km layers up to 80 km plus the 0.1 km observer level: per-layer Rayleigh scattering, ozone, NO₂ and O₄ absorption optical depths, both aerosol layers with their phase functions, and surface albedo. Both codes used a 6371 km Earth radius, a 0.03 Rayleigh depolarisation factor, completely depolarising aerosol scattering (only the scalar phase-function element `P₁₁` passed to MYSTIC) and no refraction. These files match the state A two-absorber inputs of *NO₂ and O₄ in 1.1.0: engine against MYSTIC on the same input*, regenerated with 1.7.0 (differing in at most four absorption optical depths per file, by at most 4.4e-16 relative, so earlier input checks carry over); exported from 1.9.0, all 126 input files are byte-identical.

We solved state A with installed 1.9.0 on CUDA in `spectral_mode` `point` at the centres of 30 equal bins over 360–830 nm, with ozone fixed at 233 K, the default grid, Legendre order 16, 80 km top, `SOSFUSE2_DETERMINISTIC=1`, `SOSFUSE2_BLOCK_SIZE=256`, `SOSFUSE2_FMAD=0` and `SOSFUSE2_FASTMATH=0`. MYSTIC ran each wavelength with unit solar irradiance, yielding `L/E₀` directly. We divide engine radiance by the point solar irradiance; for colour, we multiply MYSTIC `L/E₀` by that irradiance and apply the point colour weights to both codes. This comparison tests neither default band mode nor temperature-dependent ozone ([Error of the band approximation](#error-of-the-band-approximation)).

Up to 1.6.1, this section compared a 1.0.0-physics build (legacy spectral inputs, `λ⁻⁴` Rayleigh law, no NO₂ or O₄) against MYSTIC with the same photon counts and seeds, yielding MYSTIC / engine ratios of 0.984–1.010, 0.989–1.022 and 0.958–1.063 at SZA 93°, 96° and 99° (`docs/validation/mystic_compare.csv` in 1.6.1). Releases 1.7.0–1.9.0 published the 1.7.0 engine column; 1.9.0 differs from it by at most 5.6e-7 relative on the same MYSTIC runs, leaving Tables 1 and 2 unchanged.

Across the 90 cells at SZA 93°–99° (3 angles × 30 wavelengths), the initial dataset combined 2 or 4 seeded MYSTIC runs per cell (260 runs, 2,074,640,958 photons; seeds and counts inherited from 1.0.0, which added runs at 99° and in 10 of 30 cells at 96° to target relative SEs of 1 % at 93°–96° and 2.5 % at 99°). Release 1.10.4 added 32 runs of 600,000 photons per 93° cell and 64 runs of 5,000,000 photons per 99° cell with new seeds on the same inputs, totalling 3,140 runs and 12,250,640,958 photons. Each cell value is the photon-weighted mean; SE is the photon-weighted combination of MYSTIC's `mc_std` for the initial 260 runs and the larger of that combination and inter-run scatter for the added runs (combining formula in the `docs/validation/mystic_compare.csv` header).

Releases 1.9.3 and 1.10.3 added SZA 102° (−12°) and 105° (−15°) using the same input procedure and the corresponding rows of the 1.9.0 table, with no SE target and SE taken as the larger of combined `mc_std` and run scatter (because single deep-twilight runs often collect only a few photon paths; Figure 2):
- **SZA 102°:** 46 seeded runs of 5,000,000 photons per cell, raised in 1.10.4 to 213 runs (6,390 runs, 3.2 × 10¹⁰ photons).
- **SZA 105°:** 212 seeded runs of 25,000,000 photons per cell, raised in 1.10.4 to 416 or 417 runs (12,492 runs, 3.1 × 10¹¹ photons; 35 runs found no contributing path and count as zero). Small samples initially read low before sampling rare large contributions: the inverse-variance mean ratio rose from 0.9253 ± 0.0259 (13 runs/wavelength) and 0.9641 ± 0.0195 (26 runs) to within 0.7 SE of 1 from 53 to 212 runs while per-cell SE scaled as the inverse square root of run count. The 1.10.4 runs alone give 1.0050 ± 0.0074, and all runs together give 1.0049 ± 0.0051.

Table 1 lists the MYSTIC / engine ratios (blue: `< 450 nm`, red: `> 600 nm`); its final column measures MYSTIC precision against the SE target rather than code agreement.

| SZA | ratio min / median / max | blue / red mean ratio | MYSTIC relative SE | cells within target |
|---:|---|---|---|---|
| 93° | 0.9952 / 0.9988 / 1.0036 | 1.0003 / 0.9987 | 0.13–0.22 % | 30 of 30 (1 %) |
| 96° | 0.9836 / 0.9998 / 1.0126 | 0.9992 / 1.0005 | 0.68–0.99 % | 30 of 30 (1 %) |
| 99° | 0.9812 / 1.0034 / 1.0153 | 0.9983 / 1.0050 | 0.79–0.96 % | 30 of 30 (2.5 %) |
| 102° | 0.9603 / 1.0079 / 1.0397 | 1.0069 / 1.0068 | 1.96–2.46 % | no target |
| 105° | 0.9462 / 1.0048 / 1.0622 | 0.9900 / 1.0092 | 2.46–3.27 % | no target |

Table 1. Radiance ratio MYSTIC / engine at the five solar zenith angles.

We computed Commission Internationale de l'Éclairage (CIE) 1976 uniform chromaticity coordinates `u′` and `v′` from the 30-wavelength spectrum using the point colour weights (solar irradiance × CIE 1931 colour-matching functions per bin). With `Δ` = MYSTIC − engine, we estimated SE from 200 random draws of the MYSTIC spectrum within its per-wavelength SE (engine fixed, wavelengths independent because each cell uses separate seeds; Table 2).

| SZA | engine u′, v′ | MYSTIC u′, v′ | Δu′ ± SE | Δv′ ± SE |
|---:|---|---|---|---|
| 93° | 0.198197, 0.472516 | 0.198183, 0.472564 | −0.000014 ± 0.000046 | +0.000048 ± 0.000063 |
| 96° | 0.184588, 0.442920 | 0.184600, 0.442590 | +0.000013 ± 0.000313 | −0.000331 ± 0.000485 |
| 99° | 0.184929, 0.442375 | 0.184941, 0.442685 | +0.000012 ± 0.000270 | +0.000311 ± 0.000453 |
| 102° | 0.180683, 0.431971 | 0.179720, 0.431581 | −0.000963 ± 0.000698 | −0.000390 ± 0.001203 |
| 105° | 0.178416, 0.429220 | 0.178119, 0.430336 | −0.000297 ± 0.000979 | +0.001116 ± 0.001642 |

Table 2. Chromaticity of the sunward pixel in both codes.

Every ratio lies within 0.5 % of 1 at SZA 93° (SE 0.13–0.22 %), within 1.7 % at 96° (SE `< 1 %`) and within 0.981–1.015 at 99° (SE 0.8–1.0 %, all cells below 1 % after the 1.10.4 runs, compared with the legacy 2.5 % target from 1.0.0). All six chromaticity differences at 93°–99° lie within 1 SE. Inverse-variance mean ratios are 0.9988 ± 0.0003 at 93° (4.3 SE below 1; 0.9999 ± 0.0007 below 450 nm and 0.9986 above), 0.9999 ± 0.0015 at 96° and 1.0025 ± 0.0016 at 99°. The backward MC agrees with MYSTIC at 93° and traces part of that 0.12 % offset to the shared 0.5 km bottom layer ([Backward Monte Carlo reference (1.10.4)](#backward-monte-carlo-reference-1104)). Across those 90 cells, five deviate by more than 2 SE and one exceeds 3 SE (largest `|ratio − 1| / ratio_se` = 3.01 at 461.83 nm, SZA 93°), against 4.1 and 0.24 expected for independent normal deviates.

At SZA 102°, ratios span 0.960–1.040 (SE 2.0–2.5 %, inverse-variance mean 1.0052 ± 0.0040), with 0 of 30 cells exceeding 2 SE and colour differences within 1.4 SE. At SZA 105°, ratios span 0.946–1.062 (SE 2.5–3.3 %, inverse-variance mean 1.0049 ± 0.0051), with 3 cells exceeding 2 SE (largest 2.14 at 775.17 nm), none exceeding 3 SE, and both colour differences within 1 SE. Over all 150 cells, eight exceed 2 SE and one exceeds 3 SE (expected: 6.8 and 0.41).

These SEs reflect MYSTIC Monte Carlo noise alone and exclude engine, layering and input uncertainty; errors in shared inputs (ozone cross section, Mie table, solar spectrum, colour-matching functions or Rayleigh optical-depth law) cancel in the ratio. This comparison covers one state and one pixel down to −15° solar elevation.

Below −15°, single MYSTIC runs lose signal rapidly (SZA 105° already required 12,492 runs). Running `clear_43` and `clear_80` at two pixels with 250,000 photons per run under the set-up of [Bundled states against MYSTIC (1.9.0)](#bundled-states-against-mystic-190), the median single-run relative SE grows from 6.7 % (sunward) and 10.5 % (antisolar) at SZA 96° to 31–32 % at 99° and 82–99 % at 102°; at 105°, 82 % of sunward runs and 88 % of antisolar runs return zero radiance (Figure 2). From −6° to −18° solar elevation we therefore compare all scattering orders against the backward MC ([Backward Monte Carlo reference (1.10.4)](#backward-monte-carlo-reference-1104)), second-order scattering against direct quadrature and a pure molecular atmosphere against SASKTRAN2.

![Relative standard error of single MYSTIC runs and the share of runs without signal at SZA 96° to 105°](validation/mystic_noise.png)

Figure 2. Single-run MYSTIC noise (250,000 photons, two seeds × 30 wavelengths) for `clear_43` and `clear_80`. (a) Reported relative SE per non-zero run (dots) and medians (lines) at sunward (20.25° / 0.5°) and antisolar (10.35° / 179.5°) pixels; 100 % denotes a single contributing photon path. (b) Share of runs returning no radiance. Data: `docs/validation/mystic_noise.csv`. Script: `docs/validation/plot_deep_twilight.py`.

## MYSTIC build check

To verify our libRadtran build and its spherical 1D mode, we ran the same `uvspec` binary (SHA-256 `d0c5ff763780e13455a95f4eaaa7c5ea936d9f1cbdf1d3eeb4c2a9439b42abb8`, identical to the state A tree) on the conservative Rayleigh spherical-shell benchmark over a black surface of Korkin et al. (2020), comparing 120 top-of-atmosphere cells (optical depths 0.25 and 1; SZA 0°, 70.47°, 84.26°; relative azimuths 0° and 180°; single-scattering and total radiance; 30 cells per optical depth and mode; 1,690,000 photons, one seed per cell).

Absolute deviations from the tabulated MYSTIC values peak at 0.2728 % (mean 0.0643 %), with 0 of 120 cells exceeding 3 SE (combining our run SE with the authors' per-group Monte Carlo accuracy). The benchmark tables are not distributed in this repository.

Three limits apply: (1) because the benchmark's vertical structure was not tabulated, we tested two candidates on three cells and selected a uniform 0–100 km shell by matching the table (an exponential 8 km scale-height profile was off by 4.2 % and 5.7 % at two cells and 99.99 % low at the third); (2) the benchmark omits polarisation, aerosol, absorption and surface reflection, so it tests neither MYSTIC's polarised mode nor the state A inputs; and (3) viewing geometry is top-of-atmosphere rather than ground-based.

## Stratospheric aerosol input and zenith polarisation (Ugolnikov et al.)

This qualitative check of the stratospheric sulfate input was run in MYSTIC (not in the engine) using the 1.0.0 state A optical input (the Figure 1 input up to 1.6.1) and reading the returned linear Stokes components `I`, `Q` and `U`.

Viewing the zenith across SZA 90°–99° and 30 wavelengths, we computed the degree of linear polarisation, `DoLP = √(Q² + U²)/I`, adding runs at SZA 93°–96° and five wavelengths where twilight features appear. Resulting DoLP SEs are 0.001–0.006 (SZA 91°–94°), 0.006–0.011 (95°) and 0.011–0.022 (96°).

In published V-band (550 nm) and R-band (700 nm) zenith twilight measurements (Ugolnikov et al. 2004), V-band DoLP stays nearly constant down to about −5° solar elevation before falling, whereas R-band DoLP shows day-to-day differences down to −3° that then nearly vanish before a multiple-scattering drop after −5°. Later work attributes these signals to stratospheric aerosol scattering growing with wavelength up to 35 km (Ugolnikov and Maslov 2018a) and depolarisation near 20 km (Ugolnikov and Maslov 2018b).

Our MYSTIC runs exhibit two features, the second contingent on the unpolarised-aerosol assumption:
1. DoLP falls after SZA 95°: at 555.8 nm it stays at 0.71–0.73 from 90° to 95° and drops to 0.66 ± 0.01 at 96° (values at 97° and beyond are too noisy to read; 0.60 ± 0.06 at 97°).
2. The stratospheric layer depresses R-band DoLP where observations show day-to-day variation, producing a dip and recovery (whereas measurements describe a day-dependent reduction rather than a dip): at 696.8 nm, DoLP is 0.776 (91°), 0.725 (93°), 0.712 ± 0.003 (94°), 0.755 ± 0.007 (95°) and 0.695 (96°); at 743.8 nm, 0.782 (91°), 0.700 ± 0.003 (94°) and 0.769 ± 0.007 (95°).

Zeroing the stratospheric column over SZA 91°–96° (at 555.8, 696.8 and 743.8 nm) removes the dip and recovery: at 743.8 nm, DoLP becomes 0.840, 0.861, 0.859, 0.849, 0.820 and 0.774 (peaking at 92°–93° before falling steadily). Layer depolarisation (with minus without) is −0.058, −0.086, −0.132, −0.149 and −0.051 at 743.8 nm (91°–95°), and at most −0.073 at 555.8 nm (93°, about half the 743.8 nm peak).

No quantitative comparison of absolute DoLP or dip depth is possible because published data appear only as figures for different sites, dates and aerosol loads. Moreover, because aerosol scattering uses only `P₁₁` (complete depolarisation), whereas Mie theory for the layer gives single-scattering `-P₁₂/P₁₁` = 0.53 (555.8 nm), 0.68 (696.8 nm) and 0.72 (743.8 nm) at 93° scattering angle (same sign as Rayleigh), the depths above are first-order upper limits in magnitude, and the 95° recovery and wavelength ratio may not survive a full phase-matrix calculation. We did not invert the stratospheric optical depth with Ugolnikov and Maslov (2019) or compare it with the 0.0037 input.

## Input physics added in 1.1.0

Through release 1.0.0, the engine omitted NO₂ and O₄ absorption and scaled Rayleigh optical depth as a pure wavelength power law. Because same-input comparisons cancel input choices, we ran paired MYSTIC simulations with and without each constituent using libRadtran's own cross sections and profiles (with the item-off run representing 1.0.0). These runs motivated the three 1.1.0 physics additions—NO₂, O₄ and the Bodhaine et al. (1999) Rayleigh cross section (`docs/MODEL.md`, *Constituents*). All values in this section compare MYSTIC pairs rather than MYSTIC against the engine. For scale, solver changes are checked against a 95th-percentile Euclidean chromaticity distance `Δu′v′` of 2.9e-4 and a photopic luminance `Y` root-mean-square (RMS) change of 0.122 %. All three effects were measured for one state (O₄ and Rayleigh at SZA 96°; NO₂ at SZA 93°–99°); band-mean spectra, other states and other directions were not tested with libRadtran inputs.

### NO₂

libRadtran's Air Force Geophysics Laboratory (AFGL) `afglus` profile holds 5.57e15 cm⁻² (0.207 DU) of NO₂, giving a vertical optical depth of about 3e-3 over 370–430 nm. Paired same-seed MYSTIC runs (8 seeds × 500,000 photons × 30 wavelengths per pixel) keep photon paths nearly identical for precise ratios (with / without) and differences (`Δ` = with − without; `ΔY` is the relative change in `Y` under point colour weights; Table 3).

| view | SZA | blue mean ratio | ΔY | Δu′ | Δv′ |
|---|---:|---:|---|---|---|
| sunward 20° | 93° | 0.927 | −1.40 ± 0.01 % | +0.00117 ± 0.00001 | +0.00351 ± 0.00002 |
| sunward 20° | 96° | 0.924 | −1.83 ± 0.03 % | +0.00107 ± 0.00003 | +0.00480 ± 0.00006 |
| sunward 20° | 99° | 0.900 | −2.07 ± 0.12 % | +0.00133 ± 0.00012 | +0.00624 ± 0.00042 |
| zenith | 93° | 0.926 | −1.59 ± 0.01 % | +0.00094 ± 0.00001 | +0.00469 ± 0.00003 |
| zenith | 96° | 0.917 | −2.15 ± 0.04 % | +0.00086 ± 0.00006 | +0.00600 ± 0.00014 |
| zenith | 99° | 0.914 | −1.2 ± 1.4 % | +0.0005 ± 0.0018 | +0.0092 ± 0.0013 |
| antisolar 10° | 93° | 0.920 | −1.67 ± 0.02 % | +0.00133 ± 0.00002 | +0.00454 ± 0.00005 |
| antisolar 10° | 96° | 0.919 | −2.11 ± 0.02 % | +0.00107 ± 0.00003 | +0.00550 ± 0.00018 |

Table 3. Effect of the `afglus` NO₂ column in paired MYSTIC runs.

Across all eight pixels, NO₂ lowers blue radiance and raises `v′` by 0.0035 to 0.0092 (12 to 32 times the solver colour tolerance), so omitting NO₂ in 1.0.0 produced a bluer sky. The shift grows with SZA and varies by about ±25 % across directions at fixed SZA. At the zenith at SZA 99°, rare high-order paths dominate the low blue radiance and decorrelate the pair, enlarging errors, yet `Δv′` remains 7 SE from zero. Two independent seeds at SZA 96° sunward yield `Δv′ = +0.0049 ± 0.0006`, consistent with the paired `+0.00480 ± 0.00006`. Because stratospheric NO₂ varies by a factor of several with season, latitude and twilight chemistry, one column does not set the effect for any particular sky (rough column scaling is expected but unmeasured). Release 1.1.0 exposes the column as `parameters.no2_du` (default 0.207 DU).

### O₄

libRadtran computes O₄ absorption from the O₂ profile, reaching peak vertical optical depths of 8.3e-3 at 477.5 nm and 7.4e-3 at 571.5 and 634.2 nm. At SZA 96° sunward (two independent runs × two seeds × 9 million photons/wavelength), O₄ scales MYSTIC radiance by 0.966, 0.939, 0.964 and 0.913 at 477.5, 571.5, 587.2 and 634.2 nm (~1 elsewhere), shifting colour by `Δu′ = −0.0013 ± 0.0004` and `Δv′ = −0.0007 ± 0.0006`. Because the 30 point wavelengths hit narrow O₄ band centres, a smaller band-mean shift is expected; we did not measure band means in MYSTIC and report the engine's band-grid shift in [Size of the 1.1.0 changes on the production grid](#size-of-the-110-changes-on-the-production-grid).

### Rayleigh optical-depth law

Release 1.0.0 derived its 550 nm Rayleigh optical depth from the IPRT 450 nm US Standard Atmosphere table times `(450/550)⁴` and scaled it as `(550/λ)⁴` (wavelength `λ`). By contrast, Bodhaine et al. (1999) in libRadtran (`crs_model rayleigh Bodhaine`) departs from exact `λ⁻⁴` scaling: in a Discrete Ordinates Radiative Transfer (DISORT) direct-beam calculation on `afglus`, the Bodhaine / 1.0.0 vertical optical-depth ratio is 1.031 at 368 nm, 1.000 at 446 nm and 0.957 at 822 nm.

Scaling only the engine's Rayleigh optical depth to Bodhaine (keeping 0.03 depolarisation) shifts SZA 96° sunward MYSTIC radiance by an inverse-variance mean ratio of 0.9892 ± 0.0020 (5.4 SE from 1): 0.9825 ± 0.0033 below 420 nm and above 700 nm, and 0.9917 ± 0.0030 over 450–650 nm, while colour stays within 1 SE (`Δu′ = +0.0001 ± 0.0004`, `Δv′ = +0.0001 ± 0.0006`). Release 1.1.0 evaluates Bodhaine at vacuum wavelength, retains the 1.0.0 coefficient at 450 nm and keeps the 0.03 phase-function depolarisation factor (`src/sosfuse2/atmosphere/rayleigh.py`), giving ratios of 1.032 at 368 nm, 1 at 450 nm and 0.958 at 822 nm.

## NO₂ and O₄ in 1.1.0: engine against MYSTIC on the same input

We tested whether the engine and MYSTIC produce the same colour and luminance shifts from NO₂ and O₄ on identical per-layer optical inputs, isolating absorption transport through the spherical shell, slant paths, Earth shadow and multiple scattering (not the cross sections or profiles; `SOSFUSE2_BIRA_DIR` and `SOSFUSE2_HITRAN_CIA` asset checks are documented in `docs/CHECKS.md`).

Using a 1.1.0 development build on CUDA in `point` mode at 30 wavelengths (367.8–822.2 nm) with 233 K ozone and shared point colour weights (single-wavelength MYSTIC cannot reproduce default band means), we solved two states on the production grid before the 1.1.0 transport interpolation rule change (`docs/MODEL.md`, *Multiple scattering*). We did not re-solve these states for 1.1.0: that rule change moves the full-grid reference state by at most 3.7e-6 relative (far below the 1e-4 tolerance; [Size of the 1.1.0 changes on the production grid](#size-of-the-110-changes-on-the-production-grid)), and the 1.9.0 solution of state A with both absorbers (Figure 1) matches the development build within 5.6e-7 relative at the sunward pixel at SZA 93°, 96° and 99°.

Both states use `usstd76` density and ozone profiles: state A (defined above) and state B (`aod550` 0.168, Ångström exponent 1.62, single-scattering albedo 0.954, `g` 0.753, scale height 2.53 km, 307.4 DU ozone, surface albedo 0.559, stratospheric sulfate `τ550` 0.0022 at centre 19 km, `σ` 3 km). We sampled 12 pixels: state A sunward (20.25°, 0.5°) and zenith at SZA 93°, 96° and 99°, plus antisolar (10°, 180°) at 93° and 96°; state B sunward and antisolar at 94° and 96°. Each state was run in four variants—`00` (neither absorber, Bodhaine Rayleigh only), `10` (0.207 DU NO₂), `01` (O₄) and `11` (both)—defining `Δ` as variant minus `00` for `u′` and `v′` and `Y_variant / Y_00 − 1` for `Y`.

Across 960 exported layer entries, molecular optical depths agree with the engine to 1.8e-15 relative, and a DISORT direct-beam run reproduces total vertical optical depth to 3.9e-7. All variants share identical inputs apart from molecular absorption. Pairing MYSTIC random seeds with `00` (500,000 photons/seed/wavelength) yields precise differences; we started with 8 seeds, doubled unresolved cases to 16 and raised zenith SZA 96° to 32 (23,040 runs, 35.2 central processing unit (CPU)-hours of `uvspec`).

We tested `D = Δ_engine − Δ_MYSTIC` against `tolerance = max(0.1 |Δ_MYSTIC|, 1e-4)` (in `u′`, `v′` or relative `Y`, `Y_rel`), using the 95 % Student t interval of `D` across paired seeds (MYSTIC sampling error only): pass if wholly inside `±tolerance`, fail if wholly outside, unresolved otherwise (Table 4).

| variant | MYSTIC Δu′ | MYSTIC Δv′ | MYSTIC ΔY | pass | fail | unresolved |
|---|---|---|---|---:|---:|---:|
| NO₂ (10) | +0.0003 to +0.0014 | +0.0037 to +0.0077 | −1.4 to −2.6 % | 30 | 0 | 6 |
| O₄ (01) | −0.0007 to −0.0022 | −0.0005 to −0.0015 | −1.0 to −2.8 % | 13 | 0 | 23 |
| both (11) | −0.0010 to +0.0002 | +0.0033 to +0.0064 | −3.0 to −4.9 % | 23 | 0 | 13 |

Table 4. Outcome of the paired comparison over the 12 pixels.

Of 108 values (12 pixels × 3 variants × 3 quantities), 66 pass (`Y` 30/36, `u′` 19, `v′` 17), 0 fail and 42 remain unresolved where MYSTIC intervals stayed wider than the tolerance (mostly small O₄ colour shifts hitting the 1e-4 floor, giving no evidence of discrepancy). Across the 41 values with MYSTIC relative SE `≤ 2 %`, `Δ_engine / Δ_MYSTIC` spans 0.971 to 1.048 (`docs/validation/b2_tier1_effects.csv`). At 16 seeds, zenith SZA 96° initially failed once (engine O₄ `Δv′` = 0.72× MYSTIC); at 32 seeds MYSTIC gave `Δv′ = −0.00100 [−0.00121, −0.00080]` against engine `−0.00094` (unresolved, `Y` passes), showing that 16-seed deep-twilight t intervals can understate scatter.

Outside the paired test, variant `00` provides an absolute absorber-free comparison across the 12 pixels (Table 5), reading the engine at the nearest table pixel (sunward coincides; zenith sits at 89.55° elevation; antisolar sits at 10.35° elevation, 179.5° azimuth; SE from seed scatter).

| state | view | SZA | seeds | MYSTIC/engine per wavelength, min / median / max | Y MYSTIC/engine | Δu′ (MYSTIC − engine) | Δv′ |
|---|---|---:|---:|---|---|---|---|
| A | sunward | 93° | 16 | 0.993 / 0.999 / 1.004 | 0.9988 ± 0.0004 | −0.00001 ± 0.00005 | +0.00015 ± 0.00009 |
| A | sunward | 96° | 16 | 0.970 / 0.999 / 1.022 | 0.9987 ± 0.0031 | +0.00000 ± 0.00035 | +0.00094 ± 0.00065 |
| A | sunward | 99° | 16 | 0.939 / 1.019 / 1.079 | 1.0049 ± 0.0196 | +0.00002 ± 0.00130 | −0.00096 ± 0.00350 |
| A | zenith | 93° | 16 | 0.987 / 0.999 / 1.006 | 0.9973 ± 0.0012 | +0.00017 ± 0.00019 | −0.00038 ± 0.00026 |
| A | zenith | 96° | 32 | 0.961 / 0.996 / 1.031 | 0.9916 ± 0.0056 | +0.00065 ± 0.00044 | −0.00086 ± 0.00104 |
| A | zenith | 99° | 16 | 0.684 / 0.971 / 1.203 | 0.9546 ± 0.0220 | −0.00178 ± 0.00274 | +0.00047 ± 0.00609 |
| A | antisolar | 93° | 16 | 0.967 / 0.976 / 0.995 | 0.9771 ± 0.0010 | −0.00049 ± 0.00009 | −0.00108 ± 0.00017 |
| A | antisolar | 96° | 16 | 0.980 / 1.004 / 1.038 | 1.0138 ± 0.0052 | −0.00020 ± 0.00048 | +0.00224 ± 0.00089 |
| B | sunward | 94° | 16 | 0.990 / 1.000 / 1.008 | 1.0021 ± 0.0017 | −0.00024 ± 0.00015 | +0.00047 ± 0.00021 |
| B | sunward | 96° | 16 | 0.966 / 0.999 / 1.023 | 1.0018 ± 0.0046 | −0.00118 ± 0.00051 | +0.00051 ± 0.00083 |
| B | antisolar | 94° | 16 | 0.970 / 0.991 / 1.004 | 0.9945 ± 0.0016 | −0.00014 ± 0.00020 | −0.00022 ± 0.00025 |
| B | antisolar | 96° | 16 | 0.964 / 1.007 / 1.057 | 0.9955 ± 0.0040 | +0.00094 ± 0.00046 | −0.00187 ± 0.00087 |

Table 5. Absolute same-input comparison of the 1.1.0 engine without NO₂ and O₄ (variant 00).

At the sunward pixel (exact direction match), `Y` ratios span 0.9987–1.0049. At state A antisolar SZA 93°, the 0.977 ± 0.001 ratio (24 SE from 1) comes mostly from the 0.35° view-elevation offset: four additional MYSTIC seeds at the engine's pixel direction gave 0.995 ± 0.002 (`Δu′ = +0.0001 ± 0.0002`, `Δv′ = −0.0002 ± 0.0003`) versus 0.980 ± 0.001 at the original direction. Other zenith and antisolar pixels were not rerun at exact table directions.

## Size of the 1.1.0 changes on the production grid

We compared the full-grid reference state (`usstd76` density and ozone, `aod550` 0.4, Ångström exponent 1.0, single-scattering albedo 0.92, `g` 0.65, scale height 1.2 km, 300 DU ozone, black surface, stratospheric sulfate `τ550` 0.01 at 19 km) in default band mode on the production grid against its 1.0.0 table (Table 6). Across all solar-elevation rows, `Y` RMS is the cosine-of-view-elevation-weighted RMS relative luminance change over pixels with `Y ≥ 1 %` of their row mean; worst row is the largest single-elevation RMS, and `Δu′v′` is the per-pixel chromaticity shift.

| change against 1.0.0 | Y RMS | worst row | Δu′v′ 95th percentile | Δu′v′ maximum |
|---|---:|---|---:|---:|
| Bodhaine Rayleigh only | 0.45 % | 0.85 % (−4°) | 7.0e-4 | 1.55e-3 |
| and NO₂ (0.207 DU) | 2.40 % | 3.97 % (−18°) | 1.25e-2 | 1.35e-2 |
| and O₄ | 1.67 % | 2.07 % (−12°) | 2.75e-3 | 3.05e-3 |
| and both (the 1.1.0 default) | 4.04 % | 6.18 % (−18°) | 1.08e-2 | 1.17e-2 |

Table 6. Change of the full-grid reference state against its 1.0.0 table.

NO₂ dominates the colour shift and O₄ offsets part of it; these differences reflect distinct physical models, so 1.0.0 and 1.1.0 tables are not interchangeable. Table 6 predates the 1.1.0 transport interpolation rule change, which moved the 1.1.0 default radiance by at most 3.7e-6 relative across +6° to −18° (elements `≥ 1e-3` of each row maximum), leaving `Δu′v′` unchanged at 1.08e-2 (95th) and 1.17e-2 (max); the other three rows were not re-solved.

## Sensitivity to fixed choices in 1.1.0

We tested two fixed 1.1.0 model choices at the paired-comparison pixels (Table 4) against the solver tolerances of `Δu′v′` 2.9e-4 and 0.122 % in `Y`.

**Cross-section temperature.** The engine uses 220 K NO₂ cross sections everywhere and 233 K ozone in `point` mode (default band mode averages ozone over the US Standard Atmosphere temperature profile, `docs/MODEL.md`, *Ozone*, not tested here). Using 16 paired MYSTIC seeds across the 10 pixels excluding SZA 99°, we compared fixed temperatures against per-layer US Standard Atmosphere midpoint temperatures (keeping O₄ fixed), interpolating NO₂ between the 220 K and 294 K data of Vandaele et al. (1998) and ozone between the Serdyuchenko columns, clamped outside each table. Per-layer temperatures shift `u′` by −2.3e-5 to −4.8e-5, `v′` by −5.1e-5 to −8.0e-5 and `Y` by −0.004 % to −0.026 %, with 95 % upper bounds of 1.8e-4 for `|Δu′v′|` (0.61× tolerance) and 0.040 % for `|ΔY|` (0.33×). Because the 294 K NO₂ data end at 666.6 nm, NO₂ remained at 220 K above that wavelength (the bundled asset holds 220 K only); an estimate (not a bound) of the omitted tail is at most 0.028 % in `Y`.

**Rayleigh depolarisation.** The phase function fixes the depolarisation factor at `δ = 0.03`, whereas Bodhaine et al.'s King factor `F(λ)` corresponds to `δ(λ) = 6(F − 1)/(7F + 3)` (denoted `ρ_n` by Bodhaine et al. and `δ` in `docs/MODEL.md`), spanning 0.0305 at 360 nm to 0.0276 at 830 nm. Paired MYSTIC runs decorrelated because changing the phase function alters photon paths (extrapolating a two-pixel pilot required ~25,000 seeds). Scaling each engine spectrum across the 12 pixels by the single-scattering Rayleigh phase-function ratio (`δ(λ)` over 0.03) at scattering angles 0°, 60°, 90°, 120° and 180° yields maximum shifts of 3.9e-5 in colour (0.14× tolerance) and 0.083 % in `Y` (0.68×). This single-scattering scaling estimates the magnitude but does not bound multiple scattering, which we did not measure.

## Bundled states against MYSTIC (1.9.0)

We compared installed release 1.9.0 against MYSTIC on eight of the 64 bundled states in `states_v2.json` (`clear_37`, `clear_43`, `clear_62`, `clear_66`, `clear_68`, `clear_80`, `clear_86` and `clear_87`), retaining their 21 km stratospheric layer, NO₂ and O₄, and adding `density_profile: usstd76`, `ozone_profile: usstd76` and `rayleigh_column: usstd` (absent from the bundled files). Both codes read identical optical inputs (`point` mode, 30 wavelengths, 233 K ozone). Engine tables used two non-default switches (`SOSFUSE2_GROUND_SH_L=24` and `SOSFUSE2_DETERMINISTIC=1`) and were evaluated at six table pixels at SZA 93° and 96° (96 state–pixel–SZA cases; Table 7).

MYSTIC (libRadtran 2.0.6) received 0.1 km layers from 0 to 3 km and 0.5 km layers above (in an earlier two-state test, refining layers below 3 km from 0.5 km to 0.1 km raised MYSTIC luminance at 1.35° elevation by 0.11 % to 0.88 % at SZA 93°), with 257 Legendre moments (degrees 0–256) for tropospheric Henyey–Greenstein aerosol and 33 for stratospheric sulfate. All 46,080 runs finished (16 seeds × 250,000 photons × 30 wavelengths per case). These MYSTIC runs date from release 1.2.3: all 1,976 input files exported from 1.9.0 are identical, and 1.9.0 engine radiances match 1.2.3 within 2.0e-6 relative across the 96 cases (shifting four Table 7 entries and the 96-case mean by one unit in the last printed digit). Table 7 summarises `Y_MYSTIC / Y_engine − 1` and its 95 % Student t interval over the 16 seeds (MYSTIC sampling error alone).

| pixel (elevation / azimuth) | SZA 93°: mean [min, max] (%) | intervals excluding 0 | median SE (%) | SZA 96°: mean [min, max] (%) | intervals excluding 0 | median SE (%) |
|---|---|---:|---:|---|---:|---:|
| 1.35° / 0.5° | +0.352 [+0.144, +0.775] | 6 of 8 | 0.12 | +0.464 [−0.229, +1.624] | 0 of 8 | 0.30 |
| 1.35° / 89.5° | +0.175 [−0.001, +0.344] | 1 of 8 | 0.13 | +0.391 [−0.600, +1.949] | 0 of 8 | 0.90 |
| 10.35° / 179.5° | +0.209 [−0.093, +0.551] | 4 of 8 | 0.15 | +0.045 [−1.027, +0.777] | 0 of 8 | 0.90 |
| 20.25° / 0.5° | +0.203 [−0.029, +0.527] | 4 of 8 | 0.11 | +0.075 [−0.604, +1.196] | 1 of 8 | 0.52 |
| 30.15° / 90.5° | −0.066 [−0.305, +0.091] | 0 of 8 | 0.16 | −0.073 [−0.946, +0.518] | 0 of 8 | 0.95 |
| 60.75° / 179.5° | −0.081 [−0.251, +0.046] | 0 of 8 | 0.18 | −0.439 [−3.318, +1.047] | 1 of 8 | 1.35 |

Table 7. `Y_MYSTIC / Y_engine − 1` in per cent over the eight states: mean, minimum, maximum, states with 95 % intervals excluding 0, and median SE.

Across all 96 cases, `Y_MYSTIC / Y_engine − 1` has mean +0.105 %, RMS 0.629 % and maximum magnitude 3.318 % (`clear_68` at 60.75° / 179.5°, SZA 96°, SE 1.53 %). At SZA 93°, all 48 cases lie within −0.30 % to +0.77 %. Chromaticity differences (MYSTIC minus engine) span −0.00060 to +0.00028 in `u′` and −0.00070 to +0.00045 in `v′` at 93° (median SE 0.00015 and 0.00025), and −0.0024 to +0.0024 in `u′` and −0.0054 to +0.0026 in `v′` at 96° (median SE 0.00086 and 0.0014).

![Engine and MYSTIC radiance and luminance ratios for eight bundled states at SZA 93° and 96°, and backward Monte Carlo luminance ratios at SZA 99° to 108°](validation/mystic_states.png)

Figure 3. Engine 1.9.0 (12 source nodes per path segment, Legendre order 16, `SOSFUSE2_GROUND_SH_L=24`) and MYSTIC (libRadtran 2.0.6) at 30 wavelengths (368–822 nm) for eight of 64 bundled states at SZA 93° and 96° (−3° and −6°), with 16 seeds × 250,000 photons. (a) `L/E₀` of `clear_87` (418 DU, largest ozone column) at 20.25° / 0.5° (MYSTIC SE `≤ 0.47 %` at 93°, `≤ 2.8 %` at 96°; dip near 600 nm is the ozone Chappuis band). (b) MYSTIC / engine ratios for the eight states (grey) and mean ±1 SE (per-state seed scatter combined in quadrature divided by 8). (c) Luminance ratios at six pixels for `clear_37`, `clear_43`, `clear_62`, `clear_66`, `clear_68`, `clear_80`, `clear_86` and `clear_87` (left to right) with 95 % Student t intervals over 16 seeds, black mean bars and a grey band marking the (a)/(b) pixel. Over 96 cases, `ratio − 1` has mean +0.10 % and RMS 0.63 %: at 93°, all 48 cases span −0.30 % to +0.77 % (mean +0.13 %, RMS 0.26 %, 15 of 48 exclude 1, 1.35° / 0.5° mean +0.35 %); at 96°, maximum is −3.32 % (`clear_68`, 60.75° / 179.5°, SE 1.53 %), 2 of 48 exclude 1 (2.4 expected), and RMS 0.85 % matches MC noise. (d) Backward MC / engine luminance ratios at SZA 99°, 102°, 105° and 108° for the same states and pixels (95 % Student t intervals over eight runs, black equal-weight means, grey band for the Figure 1 pixel; [Backward Monte Carlo reference (1.10.4)](#backward-monte-carlo-reference-1104), Table 20; data: `docs/validation/backward_mc_states.csv`).

At SZA 93°, mean MYSTIC luminance exceeds the engine by 0.18 % to 0.35 % at the four pixels up to 20.25° elevation (6 of 8 states exclude 0 at 1.35° / 0.5°). Refining the SZA grid from 0.5° to 0.25° cuts the 1.35° / 0.5° mean from +0.352 % to +0.195 %, leaving +0.13 % to +0.20 % at the two sunward pixels ([Grids in solar zenith angle and in height](#grids-in-solar-zenith-angle-and-in-height)). At SZA 96°, MC noise (median case SE 0.89 %) masks any offset of that size: 2 of 48 intervals exclude 0 (2.4 expected by chance), and the +0.46 % ± 0.21 % mean at 1.35° / 0.5° is not significant across six pixels.

Raising path-segment source nodes from 12 to 24 or multiple-scattering Legendre order `L` from 16 to 24 changes the 96-case mean / RMS / maximum absolute difference against the same MYSTIC runs from +0.105 % / 0.629 % / 3.318 % to +0.080 % / 0.622 % / 3.334 % (24 nodes) and +0.089 % / 0.633 % / 3.310 % (order 24), shifting any SZA 93° pixel mean by at most 0.04 percentage points. Repeating the 12-node, order-16 solve without `SOSFUSE2_DETERMINISTIC=1` on our 10 GB GPU (where both runs used split-transport factor `KSPLIT` = 3) produced elementwise identical tables; unsplit solves and individual disabled paths were not tested. This comparison spans eight states, six pixels and two SZAs in `point` mode with the three US Standard Atmosphere options; shared input errors cancel.

## Convergence of the path quadrature and of the Legendre order

The default engine integrates source paths with 12 nodes per piece and expands multiple-scattering phase functions to Legendre order `L = 16` (`docs/MODEL.md`). Using both switches from the previous section, we raised each setting individually and compared full tables against default runs.

On four bundled states (`clear_34`, `clear_37`, `clear_43`, `clear_80`) in default band mode with the legacy `exp8` configuration (`exp8`/`triangle`/`keep`, default through 1.4.0), we measured cosine-weighted `Y` RMS over pixels reaching `1e-3` of their row maximum and unweighted 95th-percentile `Δu′v′`. Raising source nodes from 12 to 24 yields `Y` RMS 0.007 % to 0.048 %, maximum pixel `Y` shift 0.212 % and 95th-percentile `Δu′v′` `≤ 1.2e-4`; 12 to 48 nodes gives `Y` RMS `≤ 0.050 %` and maximum shift 0.216 %. In `clear_43` (largest shift), 24 to 48 nodes moves no pixel by more than 0.009 % at −3°, −6° and −12°.

Table 8 reports maxima over the eight states of the previous section (1.2.3 `point` tables, three US Standard Atmosphere options), taking the unweighted 30-wavelength mean relative radiance change over all positive-radiance pixels (different states supply different entries).

| solar elevation | 24 against 12 source nodes: net mean / 95th percentile of \|change\| / largest \|change\| | order 24 against 16: net mean / 95th percentile of \|change\| / largest \|change\| |
|---:|---|---|
| 0° | 0.016 / 0.028 / 0.042 % | 0.012 / 0.632 / 1.215 % |
| −3° | 0.018 / 0.028 / 0.034 % | 0.011 / 0.320 / 0.481 % |
| −6° | 0.042 / 0.062 / 0.086 % | 0.015 / 0.480 / 0.676 % |
| −9° | 0.074 / 0.121 / 0.207 % | 0.026 / 0.869 / 1.271 % |
| −12° | 0.128 / 0.155 / 0.235 % | 0.024 / 0.877 / 1.206 % |

Table 8. Table radiance change when one setting is raised. The net mean is the magnitude of the signed pixel mean.

At 12 nodes, source quadrature is converged to ~0.2 % per pixel. Raising `L` from 16 to 24 shifts single pixels by up to 1.3 % when aerosol `g` is 0.78–0.80, redistributing radiance across directions (net mean `≤ 0.03 %`, mean absolute change 0.08 %–0.25 %); at the six MYSTIC pixels, luminance shifts by −0.35 % to +0.29 %, below MYSTIC SE in 93 of 96 cases.

Under the Table 6 metrics (`Y ≥ 1 %` of row mean, cosine-weighted `Δu′v′`), comparing `L = 32` against 16 on the four band-mode states gives `Y` RMS of 0.160 % (`clear_37`) and 0.158 % (`clear_43`)—above the 0.122 % tolerance—versus 0.024 % (`clear_80`) and 0.022 % (`clear_34`), with 95th-percentile `Δu′v′ ≤ 2.9e-4` in all four; default order remains 16 (in band mode, `L = 24` took 2.1 times as long as `L = 16`). Under the same metrics for the eight 1.2.3 `point` states (`L = 24` vs 16), `Y` RMS and 95th-percentile `Δu′v′` are: `clear_37` (`g` 0.797: 0.163 %, 3.2e-4), `clear_87` (0.792: 0.130 %, 2.7e-4), `clear_43` (0.780: 0.127 %, 1.7e-4), `clear_62` (0.759: 0.088 %, 1.5e-4), `clear_86` (0.749: 0.076 %, 1.1e-4), `clear_66` (0.738: 0.049 %, 9.4e-5), `clear_80` (0.755: 0.027 %, 6.2e-5) and `clear_68` (0.653: 0.004 %, 1.0e-5). The three highest-`g` states (0.780–0.797) exceed 0.122 % (and `clear_37` exceeds 2.9e-4), with `Y` RMS peaking at −11° in every state. These self-comparisons do not measure error against an external reference.

## IPRT spherical test case E1

IPRT spherical intercomparison case E1 specifies a non-absorbing, aerosol-free polarised Rayleigh atmosphere at 450 nm over a black surface, composed of homogeneous shells up to 120 km (1 km thick below 25 km, 2.5 km from 25 to 50 km, 5 km above). We compared ground-level total radiance at SZA 93° and 96° across 324 directions (viewing zenith angle, VZA, up to 89°) against stored SMART-G results (Ramon et al. 2019) and 56-seed vector MYSTIC runs, fixing four pre-registered limits on `r = engine / reference − 1` per SZA: `|mean r| ≤ 0.20 %`, 95th percentile of `|r| ≤ 0.50 %`, `max |r| ≤ 1.00 %` and mean `|r|` near the antisolar horizon `≤ 0.50 %`.

Because the default solver linearly interpolates a profile table rather than accepting homogeneous layers, we sampled the layers at 0.125 km spacing (smoothing boundaries) and ran release 1.2.3 (NO₂ and O₄ off, 80 km top cutting optical depth 2.35e-6, 12 source and 24 output nodes per line-of-sight piece; Table 9).

| engine setting | SZA 93°: mean of r / 95th percentile of \|r\| / largest \|r\| (%) | SZA 96°: mean of r / 95th percentile of \|r\| / largest \|r\| (%) |
|---|---|---|
| 12 source nodes, 24 output nodes (default) | +0.114 / 2.655 / 3.193 | −1.630 / 4.119 / 4.953 |
| 24 source nodes, 24 output nodes | −1.419 / 1.757 / 1.899 | −2.306 / 4.610 / 5.554 |
| 48 source nodes, 24 output nodes | −0.937 / 1.437 / 1.587 | −1.755 / 4.111 / 5.059 |
| 96 source nodes, 24 output nodes | −1.008 / 1.475 / 1.615 | −2.241 / 4.559 / 5.498 |
| 48 source nodes, 96 output nodes | −0.142 / 0.363 / 0.501 | −1.415 / 3.141 / 4.133 |

Table 9. Engine against SMART-G in case E1 with the layered profile.

With default settings, the engine misses the limits (only the SZA 93° mean passes, through cancellation between −0.5 % to −0.7 % near zenith and +1.5 % to +2.4 % near the horizon; antisolar-horizon mean `|r|` is 2.30 % at 93° and 0.53 % at 96°). Against MYSTIC, defaults give +0.119 / 2.623 / 3.147 % (93°) and −1.695 / 4.152 / 6.693 % (96°). Tightening iteration tolerance from 1e-3 to 2e-4 changes directions by at most 0.010 %, refining SZA spacing from 0.5° to 0.25° by at most 0.23 %, and doubling angular quadrature by at most 0.015 %; by contrast, the first two source-node doublings shift the mean by 0.5–1.5 %, and 48 to 96 nodes still moves it by 0.07 % (93°) and 0.49 % (96°).

On a continuous US Standard Atmosphere profile, the same refinements change radiance across both SZAs by at most 0.043 % (12 → 24 source), 0.005 % (24 → 48), and at 12 source nodes 0.013 % (24 → 48 output) and 0.006 % (48 → 96), attributing the E1 sensitivity to unaligned quadrature across layer boundaries. On the layered profile, 48 source / 96 output nodes gives −0.142 / 0.363 / 0.501 % at 93° (fourth limit unevaluated; chosen post hoc, so not a pre-specified pass). At 96°, doubling output nodes from 48 to 96 at 12 source nodes (omitted from Table 9) still moves mean `r` by 1.1 percentage points, and SMART-G and MYSTIC differ by 2.0 % (95th percentile), leaving 96° undecided for the default solver. The continuous profile differs from SMART-G by −0.72 / 1.03 / 1.26 % (93°) and −2.75 / 4.50 / 5.26 % (96°), reflecting the atmospheric change rather than solver error. Release 1.3.0 matched 1.2.3 across all 342 grid directions at both SZAs (the 324 directions count zenith once) under default settings and with 24 source nodes, 0.25° SZA spacing and doubled angular quadrature.

### Homogeneous-shell solver (opt-in)

The separate opt-in solver (`sosfuse2.solve.layered_rayleigh` and `sosfuse2.solve.layered_observer`) handles conservative polarised Rayleigh scattering over a black surface with the 49 case-E1 shells kept strictly homogeneous. We pre-registered five settings in turn against the four limits above: two stopped before producing radiance and three completed. Scored against SMART-G as registered, all three passed all four limits at SZA 93° and missed two of the four limits (95th percentile and largest `|r|`) at SZA 96°.

The finest completed setting splits each shell into 6 source heights, using a 0.0625° SZA step through twilight, a target of 144 zenith × 128 azimuth incident directions, and 12 source and 16 observer quadrature nodes per path piece. Values below list `mean r` / 95th percentile of `|r|` / `max |r|` / antisolar-horizon mean `|r|`:

- Against SMART-G: −0.001 / 0.223 / 0.368 / 0.117 % (SZA 93°) and −0.007 / 1.194 / 2.332 / 0.490 % (SZA 96°).
- Against MYSTIC (not used in registered scoring): +0.004 / 0.289 / 0.421 / 0.123 % (SZA 93°) and −0.073 / 1.517 / 2.832 / 0.820 % (SZA 96°).

Scored against SMART-G, case E1 therefore passes at SZA 93° and misses two of the four SMART-G-based criteria at SZA 96° (against MYSTIC, SZA 96° also exceeds the antisolar-horizon limit). At SZA 96°, the stored SMART-G relative standard deviation has a median of 0.64 % across the 324 directions; for an exact solver, that noise alone would place `|r| > 0.5 %` in about 117 directions and `> 1 %` in about 32 (observed: 111 and 25). At the largest-difference direction (VZA 54°, antisolar, +2.33 % above SMART-G), the engine is 0.63 % below MYSTIC and 0.22 % below the unguided MC of [Backward Monte Carlo reference (1.10.4)](#backward-monte-carlo-reference-1104). Rather than alter limits post hoc, we leave the SMART-G-scored SZA 96° test as a miss on those two criteria.


The released observer integral differs from the registered runs by splitting path pieces at each unit of optical depth and by not treating a ground-level horizontal view as entering the ground; on case E1 its radiances match the registered run within 1e-13 relative. `tools/iprt_e1` reproduces the run and scoring.

### Default solver with homogeneous shells (1.13.0)

From 1.13.0 the default solver accepts homogeneous shells (`external_profile` with `kind: 'layers'`, `sosfuse2.atmosphere.density.with_layers`). The device divides every path piece at the shell boundaries and at the solar tangent points, the solar column is a sum of exact chords, and the warm passes run the production direct kernels (`docs/KERNEL.md`, homogeneous air shells). The run is the one of the default product: the same source iteration, launch division and observer query, with the 49 case-E1 shells instead of a profile table. Scope: one wavelength, pure Rayleigh, black surface (a state with aerosol, absorbers or stratospheric particles is refused).

We fixed the case setting and the scoring before running it: heights `b4a6` with nodes 85–120 km and the shell boundaries, a 0.125° SZA step, 12 source and 32 observer nodes per path piece, 12 × 16 incident directions and an iteration tolerance of 1e-4 (`tools/iprt_e1/default_settings.json`). Five refinement pairs had to agree before the reference values were opened, each within a 95th percentile of 0.05 % and a maximum of 0.10 % per SZA: height grid, SZA step, source nodes, observer nodes (16 → 32 → 64) and incident directions (12 × 16 → 24 × 32 on a coarser grid). The largest 95th percentile was 0.015 % (SZA step at 93°). SZA 93° is scored against SMART-G and SZA 96° against a new 324-cell run of the unguided backward Monte Carlo reference (median relative standard error 0.137 %), because at 96° SMART-G and MYSTIC differ from each other by more than the limits. The registration was revised four times before scoring, each time before the run it governed: twice for code changes found in review, once to measure the incident-direction pair on a coarser grid after the fine pair could not finish in its time limit, and once to score the production warm kernels. Output hashes were recorded before the references were read.

| SZA · reference | mean `r` | 95th percentile of `\|r\|` | max `\|r\|` | antisolar-horizon mean `\|r\|` | result |
|---|---|---|---|---|---|
| 93° · SMART-G | −0.003 % | 0.223 % | 0.360 % | 0.116 % | pass |
| 96° · unguided MC | +0.024 % | 0.296 % | 0.410 % | 0.116 % | pass (χ² 351 for 324 cells) |

Table 9a. Default solver with homogeneous shells against the pre-registered references in case E1 (release 1.13.0 code).

Not used in scoring: at 96° the same engine output differs from SMART-G by +0.008 / 1.202 / 2.355 / 0.491 % and from MYSTIC by −0.058 / 1.501 / 2.851 / 0.823 % (`mean r` / 95th percentile / maximum / antisolar-horizon mean), the same spread by which the new MC run differs from those two references. The default solver and the opt-in solver of the previous section differ by at most 0.010 % (93°) and 0.030 % (96°) per direction. [`tools/iprt_e1`](../tools/iprt_e1/README.md) reproduces the run and both scores; it includes the 96° MC cell values and their standard errors.

### Default solver, cases E1 and E2 at SZA 30–96° (1.16.0)

From 1.16.0 homogeneous shells can carry absorption (`absorption_km_inv` with `absorption_wavelength_nm` in `with_layers`): the shell's absorption coefficient attenuates every path and solar chord and adds no source. This covers case E2, which adds an ozone absorption table to the E1 atmosphere at 320 nm. `tools/iprt_e1/e1_default.py` also writes I, Q and U at the ground for both cases (Q, U in the IPRT frame) and judges each component with the four limits of the previous sections; Q and U residuals are divided by the reference I in the same direction. Twilight angles (SZA 87°–96°) query the twilight source of the previous section. Daytime angles (30°, 60°, 80°) query a separate source with χ nodes added below 85° (`chi_day_step_deg`).

We fixed the daytime spacing before reading the references. The rule takes the coarser spacing of the first pair among 5°, 2.5°, 1.25°, 0.625° and 0.3125° whose changes in I, Q and U stay within a 95th percentile of 0.05 % and a maximum of 0.10 % at every daytime angle. For E1 the first passing pair was 2.5° against 1.25° (`tools/iprt_e1/day_settings_e1.json`). For E2 no pair passed at SZA 80°: the 95th-percentile change in I fell by 35–47 % with each halving of the spacing (0.267, 0.158, 0.103 and 0.055 %), slower than first order, while SZA 30° and 60° passed at the first pair. Before the references were read, the E2 rule was changed to one spacing per angle: 5° at SZA 30° and 60°, and SZA 80° recorded as undecided with its scores given for information. The scores of SZA 80° are therefore not a pass or a fail.

The references are the SMART-G files of both cases up to SZA 93° (E1) and 90° (E2) and new unguided backward MC runs where SMART-G is too noisy for the limits: E1 Q and U at 96° (SMART-G σQ / I and σU / I exceed 0.5 % in 20 and 12 cells) and E2 I at 93° and 96° (median SMART-G relative SE 0.32 % and 1.6 %). Every MC cell has a relative SE at most 0.20 % ([`tools/iprt_e1`](../tools/iprt_e1/README.md#further-monte-carlo-references)); E1 I at 96° uses the MC file of Table 9a.

| SZA | component | reference | mean | 95th percentile | max | antisolar-horizon mean | result |
|---|---|---|---|---|---|---|---|
| 30° | I | SMART-G | −0.006 % | 0.034 % | 0.054 % | 0.007 % | pass |
| 30° | Q | SMART-G | +0.003 % | 0.018 % | 0.029 % | 0.006 % | pass |
| 30° | U | SMART-G | −0.003 % | 0.017 % | 0.047 % | 0.006 % | pass |
| 60° | I | SMART-G | −0.010 % | 0.037 % | 0.060 % | 0.012 % | pass |
| 60° | Q | SMART-G | −0.003 % | 0.014 % | 0.036 % | 0.006 % | pass |
| 60° | U | SMART-G | −0.003 % | 0.020 % | 0.036 % | 0.004 % | pass |
| 80° | I | SMART-G | −0.033 % | 0.082 % | 0.111 % | 0.036 % | pass |
| 80° | Q | SMART-G | −0.014 % | 0.041 % | 0.051 % | 0.014 % | pass |
| 80° | U | SMART-G | −0.001 % | 0.018 % | 0.041 % | 0.003 % | pass |
| 87° | I | SMART-G | −0.008 % | 0.045 % | 0.070 % | 0.015 % | pass |
| 87° | Q | SMART-G | −0.003 % | 0.023 % | 0.062 % | 0.008 % | pass |
| 87° | U | SMART-G | 0.000 % | 0.023 % | 0.042 % | 0.006 % | pass |
| 90° | I | SMART-G | −0.007 % | 0.073 % | 0.115 % | 0.035 % | pass |
| 90° | Q | SMART-G | −0.002 % | 0.044 % | 0.068 % | 0.017 % | pass |
| 90° | U | SMART-G | 0.000 % | 0.036 % | 0.068 % | 0.015 % | pass |
| 93° | I | SMART-G | −0.003 % | 0.223 % | 0.360 % | 0.116 % | pass |
| 93° | Q | SMART-G | +0.001 % | 0.124 % | 0.207 % | 0.062 % | pass |
| 93° | U | SMART-G | −0.001 % | 0.101 % | 0.171 % | 0.058 % | pass |
| 96° | I | MC (1.13.0 file) | +0.024 % | 0.296 % | 0.410 % | 0.116 % | pass |
| 96° | Q | MC | +0.021 % | 0.285 % | 0.508 % | 0.097 % | pass |
| 96° | U | MC | +0.005 % | 0.176 % | 0.369 % | 0.068 % | pass |

Table 9b. Default solver against the case-E1 references at SZA 30°–96°, I, Q and U (release 1.16.0 code; `mean` is the signed mean of 100 (X − X_ref) / I_ref).

| SZA | component | reference | mean | 95th percentile | max | antisolar-horizon mean | result |
|---|---|---|---|---|---|---|---|
| 30° | I | SMART-G | −0.030 % | 0.052 % | 0.060 % | 0.026 % | pass |
| 30° | Q | SMART-G | 0.000 % | 0.015 % | 0.029 % | 0.006 % | pass |
| 30° | U | SMART-G | −0.006 % | 0.023 % | 0.031 % | 0.007 % | pass |
| 60° | I | SMART-G | −0.078 % | 0.112 % | 0.135 % | 0.104 % | pass |
| 60° | Q | SMART-G | −0.021 % | 0.042 % | 0.054 % | 0.028 % | pass |
| 60° | U | SMART-G | −0.006 % | 0.022 % | 0.036 % | 0.007 % | pass |
| 80° | I | SMART-G | −0.317 % | 0.644 % | 0.716 % | 0.332 % | undecided (score not used) |
| 80° | Q | SMART-G | −0.066 % | 0.148 % | 0.211 % | 0.055 % | undecided (score not used) |
| 80° | U | SMART-G | +0.004 % | 0.049 % | 0.071 % | 0.013 % | undecided (score not used) |
| 87° | I | SMART-G | −0.006 % | 0.122 % | 0.188 % | 0.057 % | pass |
| 87° | Q | SMART-G | +0.003 % | 0.084 % | 0.121 % | 0.043 % | pass |
| 87° | U | SMART-G | +0.004 % | 0.074 % | 0.109 % | 0.043 % | pass |
| 90° | I | SMART-G | −0.006 % | 0.272 % | 0.426 % | 0.147 % | pass |
| 90° | Q | SMART-G | −0.001 % | 0.179 % | 0.257 % | 0.098 % | pass |
| 90° | U | SMART-G | +0.006 % | 0.139 % | 0.233 % | 0.093 % | pass |
| 93° | I | MC | −0.029 % | 0.274 % | 0.417 % | 0.140 % | pass |
| 96° | I | MC | −0.014 % | 0.288 % | 0.628 % | 0.136 % | pass |

Table 9c. Default solver against the case-E2 references at SZA 30°–96° (release 1.16.0 code). At SZA 93° and 96° only I has a reference; χ² against the MC is 309 (93°) and 342 (96°) for 324 cells.

The E2 SZA 80° deficit (−0.317 % mean I) has the size and sign of the summed daytime-spacing changes, which suggests the remaining spacing error rather than a model difference; a finer daytime grid was not scored.

## Second-order scattering against a direct quadrature (solar elevation −6° to −18°)

Because MYSTIC noise grows rapidly in deep twilight, we compared the engine's second-order scattering term against an independent vector direct quadrature over both scattering points using the same Rayleigh depolarisation factor (`δ = 0.03`). The codes share only constituent profiles exported at 0.005 km spacing (column optical depths agree to 2.1e-6 relative), with no shared source grid, spherical-harmonic expansion, interpolation or path quadrature; the reference evaluates Henyey–Greenstein phase functions in closed form.

We ran installed release 1.9.2 (engine unchanged in 1.9.3) on the default grid in default band mode at 553.875 nm for three states derived from `clear_33` (black surface, `usstd76`/`usstd76`/`usstd`): state R (molecules and gas absorption only), state T (adding tropospheric aerosol: `aod550` 0.045, `g` 0.738, single-scattering albedo 0.978) and state S (adding stratospheric sulfate `τ550` 0.0052). We evaluated seven directions—2°, 10°, 30° and 89° sunward, 10° and 30° antisolar, and 10° at 90° relative azimuth—refining the reference in levels (Table 10; Figure 4).

| state | solar elevation | engine / reference − 1 (%) | reference step (%) | first order, largest (%) |
|---|---:|---|---:|---:|
| R | −6° | −0.109 to −0.003 | 0.002 | 0.014 |
| R | −9° | −0.173 to −0.050 | 0.003 | 0.020 |
| R | −12° | −0.347 to −0.162 | 0.007 | 0.022 |
| R | −15° | −0.679 to −0.269 | 0.020 | 0.016 |
| R | −18° | −2.415 to −0.390 | 0.011 | no direction in the direct beam |
| T | −6° | −0.224 to +0.192 | 0.007 | 0.014 |
| T | −9° | −0.340 to +0.142 | 0.005 | 0.022 |
| T | −12° | −0.567 to +0.066 | 0.026 | 0.021 |
| T | −15° | −0.918 to −0.291 | 0.136 | 0.017 |
| T | −18° | −2.830 to −0.401 | 0.010 | no direction in the direct beam |
| S | −6° | −0.774 to −0.129 | 0.007 | 0.015 |
| S | −9° | −1.213 to −0.255 | 0.002 | 0.022 |
| S | −12° | −1.725 to −0.340 | 0.020 | 0.023 |
| S | −15° | −1.948 to −0.438 | 0.058 | 0.017 |
| S | −18° | −2.814 to −0.621 | 0.013 | no direction in the direct beam |

Table 10. Engine second-order radiance at 553.875 nm against direct quadrature over the seven directions. "Reference step" is the largest relative change between the last two reference levels; the last column is the largest first-order difference among directions reached by direct sunlight.

![Engine second-order radiance against the direct quadrature for seven directions in three states, SZA 96° to 108°](validation/second_order.png)

Figure 4. Engine second-order radiance relative to direct quadrature (`engine / reference − 1`) across the seven directions in states R, T and S (553.875 nm, default grid). Grey band: largest last refinement step of the reference per SZA. Data: `docs/validation/second_order_direct.csv` (grid `default`). Script: `docs/validation/plot_deep_twilight.py`.

Down to −12°, second-order radiance agrees within 0.35 % (state R), 0.57 % (state T) and 1.73 % (state S), with the reference's last step below 0.14 % everywhere. At −18°, the worst differences in R (−2.4 %) and T (−2.8 %) occur at the darkest view (antisolar 10°); in S, the most negative difference is sunward from −6° to −15°. Differences are mostly negative and grow in magnitude as solar elevation drops. First-order radiance agrees within 0.023 % wherever direct sunlight reaches the line of sight. Because second-order scattering supplies 62–82 % of zenith radiance from −9° to −15° (`docs/MODEL.md`, *Scattering orders in twilight*), this test checks the dominant deep-twilight term there, though not third and higher orders.

Varying discretisation settings on state R (Table 11; Figure 5) shows that the negative bias responds to height and SZA resolution rather than angular quadrature: combining 87 height nodes with a 0.25° SZA step moves the −18° mean from −0.94 % to −0.31 % and the worst direction from −2.4 % to −1.05 %.

| setting changed | −6° | −9° | −12° | −15° | −18° |
|---|---:|---:|---:|---:|---:|
| height grid, 44 nodes to 39 (coarser) | −0.028 | −0.044 | −0.075 | −0.153 | −0.429 |
| height grid, 44 nodes to 87 (finer) | +0.045 | +0.063 | +0.091 | +0.147 | +0.317 |
| grid in solar zenith angle, 0.5° to 0.25° | −0.023 | +0.003 | +0.050 | +0.134 | +0.312 |
| 87 heights and the 0.25° grid together | +0.022 | +0.066 | +0.141 | +0.281 | +0.629 |
| both, and 24 source nodes per piece | +0.043 | +0.096 | +0.180 | +0.315 | +0.644 |
| source nodes per piece, 12 to 24 | +0.022 | +0.030 | +0.039 | +0.034 | +0.015 |
| nodes per polar interval, 12 to 24 | −0.000 | +0.000 | −0.000 | +0.000 | +0.001 |
| azimuth intervals, 16 to 32 | +0.000 | −0.000 | −0.000 | +0.000 | +0.000 |

Table 11. Shift in the seven-direction mean second-order difference of state R relative to the default grid (percentage points). Default means are −0.062 %, −0.132 %, −0.244 %, −0.422 % and −0.940 % at −6°, −9°, −12°, −15° and −18°.

![Second-order difference of state R for the default grid and finer or coarser grids](validation/second_order_grids.png)

Figure 5. State R second-order difference at 553.875 nm against direct quadrature across the Table 11 grid and quadrature settings (polar and azimuth curves coincide with default): (a) seven-direction mean, (b) most negative direction. Data: `docs/validation/second_order_direct.csv`. Script: `docs/validation/plot_deep_twilight.py`.

Before release 1.9.3, this section reported installed 1.2.3 runs with `exp8`/`triangle`/`keep` at 553.875 and 448.125 nm: down to −12°, they agreed within 0.25 % for molecules alone (553.875 nm), 0.62 % with tropospheric aerosol or in the blue band, and 1.12 % with the stratospheric layer (at −15° and −18°, the reference's last step was 0.34–0.38 %; in state T at −12°, ranges were −0.446 % to +0.085 % at `L = 16`, −0.329 % to −0.063 % at 24 and −0.335 % to −0.044 % at 32). These 1.9.2 checks omit third and higher scattering orders, iteration error, surface reflection and altitudes above 80 km, and cover one band only; we did not measure whether the error of the full solution has the same size.

## Molecular atmosphere against SASKTRAN2 (solar elevation −9° to −18°)

For all-order deep-twilight radiance, we compared the engine against SASKTRAN2 (version 2026.10.1; Bourassa et al. 2008; Zawada et al. 2015) across the seven directions above in a pure Rayleigh atmosphere (no aerosol, ozone, NO₂ or O₄; black surface; `exp8`/`triangle`/`keep`; 80 km top). Three setup differences remain uncorrected: SASKTRAN2 ran scalar at 550 nm whereas the engine includes Rayleigh polarisation; the engine's 550 nm band was scaled by its 550 nm-to-band Rayleigh cross-section ratio (1.029) rather than re-solved at 550 nm; and the engine's 550 nm Rayleigh coefficient is 2 % smaller than SASKTRAN2's.

We refined SASKTRAN2's horizontal source columns × incoming directions across 41 × 350, 81 × 434 and (at −18° only) 81 × 590 (Table 12).

| solar elevation | finest reference | engine / reference | last step of the reference (%) |
|---:|---|---|---|
| −9° | 81 × 434 | 0.88 to 1.10 | 0 to +5 |
| −12° | 81 × 434 | 0.93 to 1.10 | +0.5 to +11 |
| −15° | 81 × 434 | 0.99 to 1.15 | +5 to +23 |
| −18° | 81 × 590 | 0.94 to 1.18 | +13 to +37 |

Table 12. Engine against SASKTRAN2 for a pure Rayleigh atmosphere across the seven directions (last step: 41 × 350 to 81 × 434 at −9° to −15°, and 81 × 434 to 81 × 590 at −18°).

At −15° and −18°, SASKTRAN2 did not converge at runnable settings: the engine–reference difference stays below the reference's last step in 6 of 7 directions at −15° and all 7 at −18°, so the check cannot tighten error bounds beyond that step. At −18°, stepping from 81 × 434 (ratio 1.24–1.49) to 81 × 590 moved SASKTRAN2 towards the engine in all seven directions and past it near zenith (the prior 41 × 350 to 81 × 434 step shifted SASKTRAN2 by −8 % to +16 % with both signs); 161 × 590 failed and 81 × 770 was not run, leaving −18° undecided. At −9° and −12°, engine differences exceed the reference step (at most 5 % and 11 %) in six and two directions, reaching 12 % and 10 %, without separating solver error from the three uncorrected setup differences.

## Measured twilight brightness (Koomen et al. 1952; Patat et al. 2006)

We compared release 1.2.3 band-mode luminance on the production grid against two observational sets: all-sky twilight brightness in Maryland (observer 0.03 km) and at Sacramento Peak (2.8 km) (Koomen et al. 1952), and the zenith V-band fit at European Southern Observatory (ESO)-Paranal (2.635 km, valid from −5° to −15°; Patat et al. 2006). This comparison tests the model atmosphere and states rather than the solver.

Model luminance `L` (cd m⁻²) weights band radiance by the CIE photopic function; Patat's V-band surface brightness `S_V` (mag arcsec⁻²) is converted via `S_V ≈ 12.58 − 2.5 log₁₀ L` rather than by integrating over the Johnson V passband. All three sites sit above a sea-level spherical ground (retaining air and surface beneath the two mountain sites), `clear_89` was not fitted to site conditions, and Table 13 omits a night-sky floor (important below about −12°).

| site | solar elevation | `clear_89`, exp8 configuration (`exp8`/`triangle`/`keep`, the default through 1.4.0) | `clear_89`, `usstd76`/`triangle`/`keep` | `clear_89`, `usstd76`/`usstd76`/`usstd` |
|---|---|---|---|---|
| Maryland, all sky | −6° / −9° / −12° | 1.78 / 2.09 / 2.06 | 0.96 / 1.04 / 0.86 | 1.00 / 1.05 / 0.87 |
| Sacramento Peak, all sky | −6° / −9° / −12° | 3.17 / 2.87 / 2.88 | 1.63 / 1.44 / 1.19 | 1.67 / 1.45 / 1.23 |
| Paranal, zenith | −6° / −9° / −12° | 1.68 / 1.49 / 1.42 | 0.86 / 0.75 / 0.58 | 0.88 / 0.75 / 0.59 |

Table 13. Model-to-measured luminance ratios for `clear_89` (`aod550` 0.020, stratospheric `τ550` 0.0032; median over measured directions for all-sky sets). The fourth column changes only `density_profile`; the fifth sets `density_profile: usstd76`, `ozone_profile: usstd76` and `rayleigh_column: usstd`.

With `exp8`/`triangle`/`keep`, engine luminance is 1.4–2.1 times the Maryland and Paranal measurements and 2.9–3.2 times Sacramento Peak from −6° to −12°. Switching `density_profile` to `usstd76` lowers ratios to 0.86–1.04 (Maryland) and 0.58–0.86 (Paranal); at −12°, `usstd76`/`triangle`/`keep` gives 0.41× the `exp8` luminance, matching SASKTRAN2's 0.39–0.41× for a similar Rayleigh profile change in which the two profiles do not have exactly the same column. The sensitivity therefore does not come from the solver, and the comparison supports the extra air of `exp8` above 20 km as the main cause; we did not test other causes (`docs/MODEL.md`, *Molecules*). Sacramento Peak remains at 1.2–1.6× (1.56 already at −3°); sea-level ground beneath a mountain site is an untested candidate (Paranal sits below 1 over sea-level ground too, but at a different site and comparing zenith rather than an all-sky median). Adding `ozone_profile: usstd76` and `rayleigh_column: usstd` shifts `clear_89` and `clear_92` at Paranal by +0.4 % to +3.3 % over −5° to −15°, smaller than inter-site spread.

At Paranal, Patat et al.'s (2006) zenith fit, `S_V = 11.84 + 1.518 (z − 95) − 0.057 (z − 95)² mag arcsec⁻²` (`z = 90° − solar elevation`), covers −5° to −15° (0.18 mag RMS deviation from data; none below −15° / SZA `> 105°`) and includes the night sky. Adding Patat's (2003) zenith-corrected dark-time average of `V = 21.61 mag arcsec⁻²` (0.20 mag RMS, taken as floor uncertainty without assessing moonlight, zodiacal light, twilight airglow variation or the V-to-luminance colour-term error) as a uniform 2.443e-4 cd m⁻² floor raises the −12° `clear_89` (`usstd76`/`triangle`/`keep`) ratio to 0.747.

Table 14 and Figure 6 report Paranal ratios from −5° to −15° under `usstd76`/`usstd76`/`usstd` for two unfitted bundled states: `clear_89` (`aod550` 0.020, albedo 0.61) and `clear_92` (`aod550` 0.100, albedo 0.09); because they also differ in aerosol scale height, single-scattering albedo, `g`, Ångström exponent, ozone column and stratospheric `τ550`, their difference cannot be attributed to aerosol optical depth alone. With the floor, ratios over −5° to −12° span 0.72–0.89 (`clear_89`) and 0.65–0.83 (`clear_92`), and a ±0.20 mag floor shift moves ratios by `< 5 %`; from −13° to −15°, the floor accounts for 31–77 % of the fit and ±0.20 mag shifts ratios by 7–17 %. Against the fit's 0.18 mag RMS band (factors 0.85–1.18), floored `clear_89` lies below 0.85 at seven of eight elevations (−5° to −12°) and `clear_92` at all eight.

| elevation | `clear_89` no floor | `clear_89` floor | `clear_92` no floor | `clear_92` floor | floor share of fit | ratio change for floor ±0.20 mag (`clear_89`) |
|---:|---:|---:|---:|---:|---:|---|
| −5° | 0.821 | 0.821 | 0.774 | 0.774 | 0.0 % | 0 |
| −6° | 0.885 | 0.885 | 0.828 | 0.829 | 0.0 % | 0 |
| −7° | 0.809 | 0.810 | 0.743 | 0.745 | 0.2 % | 0 |
| −8° | 0.718 | 0.723 | 0.647 | 0.652 | 0.5 % | 0 |
| −9° | 0.755 | 0.769 | 0.683 | 0.697 | 1.4 % | 0 |
| −10° | 0.772 | 0.809 | 0.705 | 0.741 | 3.6 % | −1 % / +1 % |
| −11° | 0.712 | 0.794 | 0.655 | 0.737 | 8.2 % | −2 % / +2 % |
| −12° | 0.587 | 0.755 | 0.542 | 0.710 | 16.8 % | −4 % / +4 % |
| −13° | 0.428 | 0.737 | 0.395 | 0.704 | 30.9 % | −7 % / +8 % |
| −14° | 0.271 | 0.784 | 0.250 | 0.762 | 51.3 % | −11 % / +13 % |
| −15° | 0.147 | 0.912 | 0.135 | 0.900 | 76.6 % | −14 % / +17 % |

Table 14. Paranal zenith luminance divided by the Patat et al. (2006) fit for `clear_89` and `clear_92` (`usstd76`/`usstd76`/`usstd`), without and with the uniform `V = 21.61 mag arcsec⁻²` (2.443e-4 cd m⁻²) night-sky floor, the floor's share of the fit, and `clear_89` floored ratio change for a fainter (first) or brighter (second) floor by 0.20 mag.

![Paranal zenith twilight luminance and its ratio to the Patat et al. 2006 fit at solar elevations from −5° to −15°](validation/paranal_twilight.png)

Figure 6. ESO-Paranal zenith twilight from engine 1.2.3 (band mode, observer 2.635 km above sea-level ground, `usstd76`/`usstd76`/`usstd`) against the Patat et al. (2006) V-band fit for `clear_89` (`aod550` 0.020, albedo 0.61) and `clear_92` (`aod550` 0.100, albedo 0.09). (a) Zenith luminance: fit (black line, grey 0.18 mag RMS band), uniform `V = 21.61 mag arcsec⁻²` floor (dotted line, light 0.20 mag band), engine with floor (filled) and without (open). (b) Engine-to-fit ratio with floor (filled, solid) and without (open, dashed), with ±0.20 mag floor bands and 0.18 mag fit RMS grey band. (c) Floor share of the fit (16.8 % at −12°, 76.6 % at −15°, ±0.20 mag band). `S_V` converted as in Table 13.

In both states, `log₁₀ L` falls by 0.54–0.59 per degree from −5° to −8° and by 0.39–0.45 per degree from −8° to −15° (regardless of `ozone_profile`/`rayleigh_column`). Because Patat's quadratic fit changes slope linearly by construction (0.58 to 0.17 per degree), includes the night sky and has 0.18 mag RMS scatter, it can neither confirm nor exclude a slope step at −8°.

For release 1.10.5, we solved `clear_89` with release 1.9.0 at Paranal with `top_km` 80 and `top_km` 200 (`upper_air` `us76_neff`) on matched grids (`h_refine` `b2a6`, giving 59 and 71 height nodes; 109 solar-zenith-angle grid coordinate `χ` nodes; `L = 24`; Anderson tolerance 2e-4), exporting first-order scattering separately (`docs/validation/paranal_top_km.csv`). Both runs show the step (`log₁₀ L` slopes of 0.560 and 0.548 per degree from −5° to −8° vs 0.405 and 0.399 from −8° to −15°). Removing first-order scattering collapses the two-interval slope difference to `≤ 0.015` per degree and cuts the 1° slope change across −8° (`log₁₀[L(−7°)/L(−8°)] − log₁₀[L(−8°)/L(−9°)]`) from 0.119 (80 km) and 0.087 (200 km) to 0.006 in both runs (93–95 % reduction), tracing almost the entire step to the handover from single to multiple scattering. First-order scattering supplies 13 % (−8°) and 2 % (−9°) of zenith luminance at 200 km versus 7 % (−8°) and `< 0.01 %` (−9°) at 80 km, and swapping first-order luminance between runs accounts for 96.5–98.3 % of the 0.119 → 0.087 reduction (depending on swap order). Extending the top to 200 km raises zenith luminance by 0.5 % (−5°), 9.3 % (−8°, 83 % from first order), 5.7 % (−12°) and 18 % (−15°); from −10° to −13°, multiple scattering supplies 89 % to `> 99 %` of the rise, and at −15° the Paranal zenith lies in solid-Earth geometric shadow up to ~225 km, making first-order scattering zero in both runs.

## Timing of the purple light (Lee and Hernández-Andrés 2003)

Lee and Hernández-Andrés (2003) report begin, peak and end solar elevations of the purple light across 35 selected twilights. Tracking sunward chromaticity at 20° view elevation from 0° to −10° solar elevation (0.1° steps, `point` mode, 30 wavelengths, observer 0.1 km), we took the post-sunset local maximum of `u′` and its enclosing local minima as event proxies (Table 15). Earlier work fitted state A to these observations under the three US Standard Atmosphere options, so that row is not independent.

| | begin | peak | end |
|---|---:|---:|---:|
| Lee and Hernández-Andrés (2003), mean (standard deviation) | −1.41° (0.93°) | −3.89° (0.71°) | −7.37° (0.56°) |
| state A, three US Standard Atmosphere options, τ550 0.0037 | −1.4° | −4.0° | −7.4° |
| state A, `density_profile: exp8` with the other two options, τ550 0.0037 | −1.5° | −3.9° | −8.5° |
| state A, `density_profile: exp8` with the other two options, τ550 0.006 | −1.3° | −4.0° | −7.5° |

Table 15. Solar elevation of the three purple-light events at 20° sunward elevation. The bottom two rows change only `density_profile` (and raise `τ550` to 0.006 in the last), retaining `ozone_profile: usstd76` and `rayleigh_column: usstd` (differing from legacy `exp8`/`triangle`/`keep`).

Switching `density_profile` to `exp8` delays the end by 1.1° (~12 SE of the measured mean); raising `τ550` by 1.6× to 0.006 restores the end to −7.5°, so timing alone does not separate density profiles. In band mode at site altitudes (−6°, −9°, −12°), however, the `exp8` (`τ550` 0.006) state gives 1.85, 2.14 and 2.12× Maryland luminance and 1.82, 1.61 and 1.56× Paranal, whereas the three US Standard Atmosphere options give 0.97, 1.04 and 0.86× Maryland and 0.94, 0.79 and 0.65× Paranal (1.79, 1.52 and 1.37× Sacramento Peak). Under the US Standard Atmosphere options, release 1.2.3 matches 1.1.1 within 2e-8 in `u′` and `v′`.

In an unmatched chromaticity consistency check (20° sunward elevation), we compared five bundled clear states (`clear_02`, `clear_25`, `clear_80`, `clear_37`, `clear_34`; releases 1.6.0–1.9.2) against six chromaticities read from figures of Lee and Hernández-Andrés (2003) at −1.3° to −4.5° (reading error ~0.001). The engine is systematically bluer and greener (median engine minus measurement: −0.014 in `u′`, −0.014 in `v′`; median distance 0.026) and lies further above the Planckian locus—larger signed CIE 1960 uniform chromaticity scale (UCS) distance from the Planckian locus (`Duv`)—in 25 of 30 pairs. The nearest state lies 0.003–0.026 from each measurement, but two early measurements (−2.2° and −2.9°) are redder than all five states (`u′` 0.218 vs `≤ 0.196`, and 0.204 vs `≤ 0.194`). Three of the five states reach a purple-light `u′` maximum at −3.8° to −4.1° (`u′` 0.185–0.197, `v′` 0.436–0.465), overlapping the 31 maxima read from Fig. 11 (`u′` 0.183–0.222, mean 0.199; `v′` 0.431–0.476, mean 0.456).

Figure 7 illustrates the stratospheric reddening mechanism in the engine (band mode, 200 km top settings of `docs/MODEL.md`, *Finer and taller grids together*, release 1.9.2, comparing states S and T): adding the 21 km layer raises sunward `u′` by up to 0.047 at 2° elevation (SZA 97°), 0.035 at 10° (95°) and 0.023 at 30° (94°), peaking where sunlight reaching the layer along the line of sight grazes 0–10 km altitude.

![Difference in u' with and without the stratospheric layer in the sunward direction against solar zenith angle](validation/strato_layer_colour.png)

Figure 7. Sunward `u′` with the stratospheric layer (state S) minus without it (state T) at three view elevations (engine 1.9.2, 200 km top, band mode; colour approximated from band values weighted by colour-matching functions at band centres). Shaded: SZAs where sunlight reaching the 21 km layer along the line of sight grazes 0–10 km altitude. Data: `docs/validation/strato_layer_colour.csv`. Script: `docs/validation/plot_deep_twilight.py`.

## Grids in solar zenith angle and in height

With release 1.3.2 we solved `clear_86` and `clear_80` under the `point` set-up of [Bundled states against MYSTIC (1.9.0)](#bundled-states-against-mystic-190) (30 wavelengths, 233 K ozone, 12 source nodes, `L = 16`, `usstd76`/`usstd76`/`usstd`, stratospheric layer, NO₂ and O₄ on, same two switches); CIE 1931 tristimulus values `X`, `Y` and `Z` match 1.2.3 within 5.4e-7 relative.

Changing one setting at a time, we refined the SZA grid over 85°–110° from 0.5° to 0.25° (`chi_step_deg: 0.25`, `nchi: 125`) and coarsened the height grid from 44 nodes to 39 (`nr: 39`, base 20 plus interval midpoints) and 20 (`nr: 20`, base nodes in `docs/MODEL.md`); default 44 nodes add midpoints below 13 km and interior thirds above 13 km (so 39 and 44 differ only above 13 km). Release 1.3.2 accepted nothing finer than 0.25° and 44 nodes, whereas 1.4.0 accepts finer grids (`docs/MODEL.md`, *Production grid*). Table 16 gives SZA 93° (−3°) luminance shifts at the six MYSTIC pixels.

| setting, state | 1.35° / 0.5° | 1.35° / 89.5° | 10.35° / 179.5° | 20.25° / 0.5° | 30.15° / 90.5° | 60.75° / 179.5° |
|---|---:|---:|---:|---:|---:|---:|
| 0.25° grid, `clear_86` | +0.370 | +0.178 | +0.291 | +0.214 | +0.100 | +0.097 |
| 0.25° grid, `clear_80` | +0.067 | −0.018 | +0.017 | +0.016 | −0.025 | −0.010 |
| 39 nodes, `clear_86` | +0.002 | +0.003 | −0.006 | −0.022 | −0.011 | −0.009 |
| 39 nodes, `clear_80` | −0.009 | −0.013 | −0.016 | −0.023 | −0.022 | −0.014 |
| 20 nodes, `clear_86` | −0.337 | −0.226 | −0.093 | −0.300 | −0.108 | −0.007 |
| 20 nodes, `clear_80` | −0.009 | +0.003 | −0.096 | −0.081 | −0.128 | −0.096 |

Table 16. Percentage change in luminance `Y` relative to default tables at solar elevation −3° for the six MYSTIC pixels (view elevation / relative azimuth).

The 0.25° shift changes sign with solar elevation: in `clear_86` (averaged below 21° view elevation), it is 0.00 % (+6°), +0.18 % (0°), +0.25 % (−3°), −0.10 % (−5°), −0.06 % (−9°) and +0.18 % (−15°), peaking at −3°. Under Table 6 metrics across all elevations, the 0.25° grid shifts `clear_86` and `clear_80` by `Y` RMS 0.108 % and 0.065 % and 95th-percentile `Δu′v′` 6.5e-5 and 8.6e-5 (within 0.122 % and 2.9e-4). Coarsening from 44 to 39 height nodes shifts `clear_86` and `clear_80` by `Y` RMS 0.251 % and 0.219 % (95th `Δu′v′` 1.8e-4 and 1.5e-4; worst rows 0.54 % at −16° and 0.53 % at −18°), and 20 nodes gives 0.438 % and 0.846 %. Thus 39 vs 44 nodes alters SZA 93° by `≤ 0.03 %` at the six pixels but moves deep twilight by ~0.5 % ([Backward Monte Carlo reference (1.10.4)](#backward-monte-carlo-reference-1104)).

Solving the remaining six states on the 0.25° grid and dividing each MYSTIC ratio and t interval by the engine change (without rerunning MYSTIC) gives Table 17. At 1.35° / 0.5°, the largest shift is +0.370 % in `clear_86` (previously +0.775 %) versus +0.064–+0.067 % in `clear_37`, `clear_68` and `clear_80`. The 0.5° SZA step explains ~45 % of the mean offset at 1.35° / 0.5° and ~70 % at 10.35° / 179.5°, leaving +0.13–+0.20 % at the two sunward pixels (MYSTIC eight-state mean SE 0.04 %). Grids finer than 0.25° and thinner MYSTIC layers were not tested for these eight states; on the same layers, the backward MC matches the MYSTIC eight-state mean within 0.05 % at both sunward pixels.

| pixel (elevation / azimuth) | default grid: mean (%) | 0.25° grid: mean [min, max] (%) | intervals excluding 0: default, 0.25° |
|---|---:|---|---|
| 1.35° / 0.5° | +0.352 | +0.195 [+0.054, +0.403] | 6, 2 of 8 |
| 1.35° / 89.5° | +0.175 | +0.113 [−0.021, +0.356] | 1, 0 of 8 |
| 10.35° / 179.5° | +0.209 | +0.060 [−0.146, +0.307] | 4, 0 of 8 |
| 20.25° / 0.5° | +0.203 | +0.132 [−0.051, +0.312] | 4, 1 of 8 |
| 30.15° / 90.5° | −0.067 | −0.090 [−0.315, +0.111] | 0, 0 of 8 |
| 60.75° / 179.5° | −0.081 | −0.119 [−0.249, +0.002] | 0, 0 of 8 |

Table 17. `Y_MYSTIC / Y_engine − 1` at SZA 93° over the eight states for default and 0.25° SZA grids (derived from the 1.2.3 record of Table 7).

### Finer grids with the 1.4.0 grid rules

Using a research build with the 1.4.0 grid rules in default band mode, we compared five bundled states (`clear_86`, `clear_37`, `clear_80`, `clear_43`, `clear_87`; `usstd76`/`usstd76`/`usstd`, `h_refine` `b2a6`, `chi_refine_deg` `[88, 100]`, `L = 24`) against a finer grid (`chi_step_deg` 0.125 with 225 `χ` nodes, `h_refine` `b4a12` with 117 height nodes, `L = 24`). Cosine-weighted `Y` RMS (over pixels `≥ 0.01` of row mean) spans 0.061–0.130 % (0.130, 0.087, 0.061, 0.117 and 0.093 % in that order), 95th-percentile `Δu′v′` spans 6.10e-5 to 1.37e-4, and worst rows reach 0.14–0.25 % at −16° or −17°. This self-comparison does not bound physical error; re-solved with release 1.4.0, `clear_86` matches the research build within 1.9e-7 of each row and channel maximum.

## Error of the band approximation

Default band mode solves at each band centre using O₃, NO₂ and O₄ cross sections and solar irradiance averaged over the band on the 0.1 nm grid (`docs/MODEL.md`), whereas `point` mode reads point values. With release 1.3.2 on `clear_80` (`usstd76`/`usstd76`/`usstd`, stratosphere, NO₂ and O₄ on, same two switches), we compared default 45-band tables (at fixed 233 K ozone and default profile-averaged ozone) against 233 K `point` tables at 118, 235, 470 and 940 equally spaced wavelengths over 360–830 nm (~4, 2, 1 and 0.5 nm; the 940-wavelength table combined two interleaved 470-wavelength runs with their rows of the 940-wavelength weights, without a single-run check; Table 18, Table 6 metrics).

| reference : test | Y RMS | 95th percentile of Δu′v′ |
|---|---:|---:|
| 2 nm point : 4 nm point | 0.082 % | 2.26e-3 |
| 1 nm point : 2 nm point | 0.023 % | 6.2e-4 |
| 0.5 nm point : 1 nm point | 0.019 % | 8.8e-5 |
| 0.5 nm point : 4 nm point | 0.043 % | 1.72e-3 |
| 0.5 nm point : band, 233 K | 0.021 % | 3.35e-4 |
| 1 nm point : band, 233 K | 0.025 % | 4.2e-4 |
| 2 nm point : band, 233 K | 0.044 % | 3.0e-4 |
| 0.5 nm point : band, default ozone treatment | 0.088 % | 2.4e-4 |

Table 18. `point` tables of decreasing spacing compared with each other and with 45-band tables in `clear_80`.

As point spacing halves, successive 95th-percentile `Δu′v′` steps fall from 2.26e-3 to 6.2e-4 and 8.8e-5. Against 0.5 nm `point` at 233 K, the 45-band table gives 0.021 % `Y` RMS (one-sixth of the 0.122 % tolerance) and 3.35e-4 in 95th-percentile `Δu′v′` (1.16× 2.9e-4; spanning 3.0e-4 to 4.2e-4 across the 2, 1 and 0.5 nm references)—closer than 4 nm (1.72e-3) or 2 nm (5.4e-4) `point` tables. The last row also reflects the ozone-temperature input difference.

Setting `no2_du: 0` shrinks the 4 nm `point` vs 233 K band difference from 0.054 % and 2.07e-3 to 0.020 % `Y` RMS and 1.4e-4 `Δu′v′`, because narrow NO₂ features are aliased by coarse point sampling but preserved by band means (MYSTIC comparisons are unaffected because both codes share point values). This test covers only `clear_80` (smallest tropospheric AOD of the eight states, 0.035 at 550 nm); `clear_43` gave similar 4 nm vs 233 K band shifts (0.064 % and 1.93e-3), but finer references were not solved for it, and the remaining error of 0.5 nm sampling on the 0.1 nm grid is unbounded (the 8.8e-5 step is not an upper bound).

## Backward Monte Carlo reference (1.10.4)

For release 1.10.4 we compared the engine against an independent backward MC code ([spherical-backward-mc v0.1.0](https://github.com/cheek-walnut/spherical-backward-mc/tree/v0.1.0), not part of this package) that shares no code with `sosfuse2`, uses no engine output for Figures 1 and 3, and reads the exact MYSTIC per-layer input files (Figure 1, Figure 3 (d), Tables 19–22).

Each path starts at the observer and traces backward through homogeneous spherical shells around a 6371 km Earth, transporting linear Stokes components `I`, `Q` and `U` through Rayleigh scattering (`δ = 0.03`) and depolarising aerosol scattering (`P₁₁` table). Along every straight segment, next-event sunlight is integrated over stratified points along the segment plus Lambert ground reflection at its end. Subsequent events and directions are sampled from a mixture of physical laws and an approximate radiance guide (dividing path weight by the actual sampling probability and terminating via Russian roulette), reducing variance without biasing the expectation. Guides are built from the code's single scattering and refined over five passes (Figure 1) or ten passes (Figure 3), because one-pass guides under-sample deep-twilight high-order short-wavelength paths; multi-pass guides are verified against unguided physical-law runs (Table 19).

In Figure 1, cell SE pools the code's path-score SE across 1–5 independent runs (at SZA 105° and 108°, inter-run scatter matches these estimates with chi-squared per degree of freedom, `χ²` per d.o.f., of 1.10 and 1.19). In Figure 3 (d) and the SZA 93° check of Table 19, each case combines eight independent runs (lengths set from a pilot), with SE equal to inter-run scatter divided by `√8`.

| check | case | result |
|---|---|---|
| unguided MC against SMART-G | IPRT case E1, 342 grid directions below 90° viewing zenith angle at SZA 93° and 96° | MC / SMART-G − 1 = −0.002 ± 0.008 % and +0.025 ± 0.029 %, χ² per direction 0.99 and 0.96 |
| MC with the five-pass guide against SMART-G | IPRT case E1, 15 directions at each SZA | MC / SMART-G − 1 = +0.033 ± 0.029 % and +0.023 ± 0.081 % |
| unguided against five-pass guide | state A, Figure 1 pixel, 30 wavelengths, SZA 93° and 96° | difference −0.001 ± 0.012 % and +0.004 ± 0.045 % |
| unguided against guided | state A, Figure 1 pixel, 555.8 nm, SZA 105° and 108° | unguided / guided − 1 = +1.5 ± 1.2 % and −1.7 ± 1.1 %; orders three and higher +5.7 ± 3.7 % and −3.9 ± 2.4 % |
| atmospheric second order, without ground reflection, against a direct quadrature | state A, Figure 1 pixel, 555.8 nm, SZA 108° | within 0.2 %, close to the 0.27 % change of the quadrature's last refinement step |
| five-pass against ten-pass guide | eight states, six pixels, SZA 99° to 108° | five-pass / ten-pass − 1 = −0.10 ± 0.08 % to +0.10 ± 0.10 % per SZA (Table 20) |
| MC against MYSTIC, luminance | eight states, two sunward pixels, SZA 93° | MC / MYSTIC − 1 = −0.034 ± 0.044 % (1.35° / 0.5°) and −0.045 ± 0.038 % (20.25° / 0.5°), all 16 cases within 1.3 standard errors |
| MC against MYSTIC, radiance | state A, Figure 1 pixel, 30 wavelengths, SZA 93° to 105° | inverse-variance mean MYSTIC / MC − 1 = −0.04 ± 0.03 %, −0.02 ± 0.15 %, −0.14 ± 0.16 %, −0.17 ± 0.40 % and −0.22 ± 0.51 % |

Table 19. Checks of the backward MC (±1 SE; note opposite ratio directions in the last two rows: MC / MYSTIC vs MYSTIC / MC). The direct quadrature shares the MC's geometry and optics routines and tests sampling only. Guided runs at SZA 105° and 108° pool several guides (including one built from engine moments); a guide changes only the variance of a run.

Against our 56-seed MYSTIC case-E1 runs ([IPRT spherical test case E1](#iprt-spherical-test-case-e1)), unguided MC differs by +0.005 ± 0.009 % (93°) and +0.008 ± 0.036 % (96°), and guided MC by +0.05 ± 0.03 % and +0.23 ± 0.10 % (on those 15 directions at 96°, MYSTIC lies 0.21 ± 0.13 % below SMART-G). At SZA 93° and 96°, every Table 19 mean lies within 1.5 SE (SE 0.008 %–0.15 %). Over SZA 99°–105°, MYSTIC checks the MC only at state A's Figure 1 pixel (SE 0.16 %–0.51 %); at SZA 108°, only unguided runs at 555.8 nm for that pixel check the guide independently (SE ~2.5 % for orders `≥ 3`, ~1.1 % total, where orders `≥ 3` carry 44 %). In Figure 3 (d), orders `≥ 3` carry 7–99 % (99°) and 33–100 % (108°) of luminance, checked only by five-pass vs ten-pass agreement; conclusions finer than ~1 % at 108° or in Figure 3 (d) therefore rest on MC statistics and guide agreement.

At the Figure 1 pixel, equal-weight 30-wavelength mean `MC / engine − 1` is −0.076 ± 0.008 %, −0.015 ± 0.017 %, +0.392 ± 0.032 %, +0.685 ± 0.056 %, +0.713 ± 0.065 % and +0.852 ± 0.052 % from SZA 93° to 108° (single wavelengths span −0.26 % to +0.31 % at 96°, and MC stays below the engine at one or two wavelengths at 99°, 102° and 105°; MYSTIC agrees at all angles it reaches). Because the 0.5 km bottom layer spreads aerosol evenly over 0–0.5 km, it places more aerosol above the 0.1 km observer than the engine's continuous profile; giving the observer its own 0.1 km layer shifts MC at 93° by +0.10 % mean (+0.33 % at 368 nm, ~0 above 650 nm), bringing `MC / engine − 1` to +0.024 ± 0.008 %. Using 0.1 km layers throughout at 555.8 nm shifts MC by +0.110 ± 0.028 % (93°), +0.06 ± 0.17 % (105°) and −0.14 ± 0.19 % (108°).

At SZA 93°, the MC reproduces MYSTIC's eight-state luminance offset (Table 7): `MC / engine − 1` is +0.318 ± 0.013 % (1.35° / 0.5°) and +0.158 ± 0.011 % (20.25° / 0.5°) versus MYSTIC's +0.352 ± 0.042 % and +0.203 ± 0.036 %; against the 0.25° SZA grid (Table 17), these become +0.161 ± 0.013 % and +0.088 ± 0.011 % (an unguided `clear_86` run at 1.35° / 0.5° matches the guided value to −0.02 ± 0.22 %).

Panel (d) of Figure 3 and Table 20 compare the MC against the engine's 1.9.0 default-grid `point` tables for the eight bundled states at six pixels over SZA 99°–108° (reading the 0.1 km / 0.5 km MYSTIC input files exported from 1.9.0). The engine lies below the MC in 37 of 48 cases at 99° and 41–46 of 48 at 102°–108°, averaging +0.25 % (99°) and +0.65–+0.98 % (102°–108°). Reduced `χ²` of 3.4–5.0 indicates state- and pixel-dependent spread exceeding MC noise (`clear_68` and `clear_80` stay `≤ +0.50 %`; 20.25° sunward reaches +1.60 % at 105°; 60.75° / 179.5° lies lowest at 99°–105°).

| SZA | MC / engine − 1, mean of 48 cases | χ² per degree of freedom | range of the 8 state means | range of the 6 pixel means | five-pass / ten-pass − 1 | case standard error, median and largest |
|---:|---|---:|---|---|---|---|
| 99° | +0.245 ± 0.039 % | 4.69 | +0.00 to +0.42 % | −0.32 to +0.67 % | −0.025 ± 0.054 % | 0.24 %, 0.47 % |
| 102° | +0.651 ± 0.057 % | 3.75 | +0.32 to +0.94 % | +0.07 to +1.17 % | −0.098 ± 0.078 % | 0.34 %, 0.85 % |
| 105° | +0.981 ± 0.071 % | 4.98 | +0.47 to +1.38 % | +0.37 to +1.60 % | +0.102 ± 0.104 % | 0.44 %, 1.14 % |
| 108° | +0.971 ± 0.099 % | 3.44 | +0.31 to +1.71 % | +0.46 to +1.63 % | +0.075 ± 0.137 % | 0.54 %, 1.48 % |

Table 20. Backward MC vs 1.9.0 default-grid `point` luminance `Y` across eight states and six pixels (equal-weight means; SEs combine `ratio_se` only). Data: `docs/validation/backward_mc_states.csv`.

Single-wavelength grid-refinement solves of state A at 555.8 nm (release 1.9.0, Anderson tolerance 1e-5—which alone shifts the engine by `≤ 0.017 %`; Table 21) trace this deep-twilight deficit primarily to vertical resolution: 117 height nodes (`h_refine` `b4a12`) raise the engine by 0.28–0.73 % from 99° to 108°, whereas a 0.25° or 0.125° `χ` step moves it by `≤ 0.13 %`. Their effects add to within 0.0005 percentage points, cutting `MC / engine − 1` from +0.35 %, +0.61 %, +0.81 % and +1.00 % to +0.09 %, +0.10 %, +0.02 % and +0.19 % (each within ~1 MC SE; at 93° and 96°, all refinements shift `≤ 0.07 %`).

| SZA | MC standard error | default grid | 117 height nodes | χ step 0.25° | χ step 0.125° | 117 height nodes and χ step 0.25° |
|---:|---:|---:|---:|---:|---:|---:|
| 93° | 0.046 | −0.037 | −0.044 | −0.063 | −0.072 | −0.070 |
| 96° | 0.087 | +0.105 | +0.044 | +0.128 | +0.134 | +0.066 |
| 99° | 0.139 | +0.353 | +0.076 | +0.364 | +0.368 | +0.088 |
| 102° | 0.173 | +0.613 | +0.127 | +0.585 | +0.580 | +0.102 |
| 105° | 0.180 | +0.810 | +0.121 | +0.702 | +0.677 | +0.021 |
| 108° | 0.189 | +1.005 | +0.274 | +0.900 | +0.870 | +0.188 |

Table 21. `MC / engine − 1` (%) for state A at 555.8 nm and the Figure 1 pixel on the default grid (44 heights, `χ` step 0.5°) and refined grids (same MC value per row). Data: `docs/validation/engine_grid_mc_556nm.csv`.

For release 1.10.5 we re-solved the eight Table 20 states with release 1.9.0 on this combined grid (117 heights, `χ` step 0.25°, tolerance 1e-5) at 493.2, 555.8 and 618.5 nm, interpolated the refined-to-default radiance ratios linearly across the 30 wavelengths (holding endpoint ratios constant; linear extrapolation shifts every mean by `< 0.0025` percentage points) and recomputed `Y` (Table 22). Mean `MC / engine − 1` drops to −0.003 % (99°) and +0.003 % (108°), leaving +0.208 % (102°, 3.7 SE) and +0.217 % (105°, 3.1 SE); reduced `χ²` drops from 3.44–4.98 to 1.67–2.16 (102°–108°) and 3.95 (99°), and the engine lies below MC in 27–33 of 48 cases (down from 37–46).

| SZA | MC / engine − 1, default grid | χ² per d.o.f., default grid | MC / engine − 1, combined grid | χ² per d.o.f., combined grid | range of the 8 state means | range of the 6 pixel means | MC / engine − 1, five-pass guide, combined grid |
|---:|---|---:|---|---:|---|---|---:|
| 99° | +0.245 ± 0.039 % | 4.69 | −0.003 ± 0.039 % | 3.95 | −0.23 to +0.17 % | −0.49 to +0.25 % | −0.03 % |
| 102° | +0.651 ± 0.057 % | 3.75 | +0.208 ± 0.056 % | 1.87 | +0.02 to +0.36 % | −0.21 to +0.41 % | +0.11 % |
| 105° | +0.981 ± 0.071 % | 4.98 | +0.217 ± 0.071 % | 2.16 | −0.03 to +0.53 % | −0.17 to +0.48 % | +0.32 % |
| 108° | +0.971 ± 0.099 % | 3.44 | +0.003 ± 0.099 % | 1.67 | −0.28 to +0.25 % | −0.27 to +0.39 % | +0.07 % |

Table 22. Mean `MC / engine − 1` for luminance `Y` over 48 cases (8 states × 6 pixels) on the default grid (Table 20) and combined grid (Table 21, three-wavelength ratio scaling). SEs combine case errors only; ranges refer to the combined grid; the last column uses the five-pass MC guide. Data: `docs/validation/backward_mc_states_grid.csv`.

## Log-blended against linear source interpolation (1.14.1)

The engine interpolates its source field with a log blend (`docs/MODEL.md`, *Multiple scattering*), which makes the discrete transport operator nonlinear. To measure how much this choice moves the full solution and whether its effect vanishes under grid refinement, we solved state A at 555.8 nm for the Figure 1 pixel with a development build of release 1.13.1 that adds a linear-interpolation option and accepts `chi_refine_deg` ranges outside 85°–110°. The interpolation, transport and observer-query code that this build runs by default is unchanged in 1.14.0. Both rules ran on three grids that halve every interval, 44 → 87 → 173 heights (`h_refine` `b2a3`, `b4a6` and `b8a12`) and 75 → 149 → 297 `χ` nodes over 0°–180°, with Anderson tolerance 1e-5. The 44 × 75 log-blended solve reproduces the release 1.9.0 tolerance-1e-5 solve behind Table 21 within 1.2e-7 relative at the Figure 1 pixel and the seven monitoring directions, and the MC values are those of Table 21. For state A with two synthetic sources of different shape, the largest superposition residual of the linear option was 2.8e-7 of the component maximum in transport and 6.1e-8 in observer queries (at most 8.2e-5 relative at elements above 1e-3 of the maximum), against 0.42 and 0.38 for the log blend.

| SZA | MC standard error | log-blended: 44 × 75 / 87 × 149 / 173 × 297 | linear: 44 × 75 / 87 × 149 / 173 × 297 | log-blended / linear − 1: 44 × 75 / 87 × 149 / 173 × 297 | observed order of the difference |
|---:|---:|---|---|---|---|
| 93° | 0.046 | −0.036 / −0.062 / −0.075 | −0.412 / −0.161 / −0.101 | −0.38 / −0.10 / −0.03 | 1.92, 1.92 |
| 96° | 0.086 | +0.106 / +0.091 / +0.082 | −0.808 / −0.156 / +0.018 | −0.91 / −0.25 / −0.06 | 1.89, 1.93 |
| 99° | 0.139 | +0.352 / +0.173 / +0.108 | −1.605 / −0.348 / −0.027 | −1.95 / −0.52 / −0.13 | 1.91, 1.95 |
| 102° | 0.172 | +0.610 / +0.241 / +0.114 | −2.430 / −0.569 / −0.095 | −3.02 / −0.81 / −0.21 | 1.90, 1.96 |
| 105° | 0.178 | +0.803 / +0.205 / +0.007 | −3.088 / −0.820 / −0.255 | −3.86 / −1.02 / −0.26 | 1.92, 1.97 |
| 108° | 0.187 | +0.988 / +0.379 / +0.174 | −4.199 / −1.001 / −0.185 | −5.14 / −1.37 / −0.36 | 1.90, 1.94 |

Table 23. `MC / engine − 1` (%) for state A at 555.8 nm and the Figure 1 pixel with log-blended and linear source interpolation on three uniformly refined grids (heights × `χ` nodes), the difference between the two rules (%), and the observed order of that difference, `log₂(g₄₄ / g₈₇)` and `log₂(g₈₇ / g₁₇₃)` for difference `g` on each grid. The MC standard error is relative to the MC value (%). The 44 × 75 log-blended column uses tolerance 1e-5 and therefore differs from the default-grid column of Table 21 (tolerance 1e-3) by up to 0.017 percentage points. Data: `docs/validation/interp_rule_grid_556nm.csv`.

On every grid the two rules differ, and the difference shrinks by a factor of about four per refinement: at SZA 99°–108°, from −2.0 % to −5.1 % on the default 44 × 75 grid to −0.13 % to −0.36 % on 173 × 297 (observed order 1.90–1.97). The same holds at SZA 93° and 96° and in all 42 cases of the seven monitoring directions of `docs/MODEL.md` (*Iteration*) at the nearest table nodes (observed order 1.77–2.06; the largest default-grid difference is −7.4 %, at 10° antisolar elevation and SZA 108°). Each rule also converges on its own. At 99°–108°, the 44 × 75 solution lies 0.24–0.81 % below the 173 × 297 solution with the log blend (observed order 1.46–1.58) and 1.6–4.2 % above it with linear interpolation (1.99–2.05), so on the default grid the log blend lies 3.7–6.6 times closer to the finest grid. At 93° and 96°, log-blended radiance changes by at most 0.04 % across the three grids, too little for a reliable extrapolation. Richardson extrapolation of each rule gives values within 0.02 % of each other at 99°–108°; three grids cannot establish a common limit, so we read this as consistent with one rather than as proof of one.

On 173 × 297, both rules lie within two MC standard errors at SZA 96°–108°; at 93°, the linear rule lies 0.10 % above MC (2.2 standard errors). Uniform refinement of heights and `χ` together brings the log-blended engine to +0.01 % to +0.17 % at 99°–108°, against +0.02 % to +0.19 % for 117 heights with a 0.25° `χ` step (Table 21). The standalone second-order test in `docs/MODEL.md` (state S, 553.875 nm) isolates the superposition excess of the log blend; Table 23 measures the total effect of the interpolation rule on all orders. Both cover one state and one wavelength. We solved no other state, wavelength or pixel with both rules and did not separate scattering orders.

## Versions behind the comparisons

| Engine version used | What was compared | Evidence carried forward to 1.13.0 |
|---|---|---|
| 1.1.0 development build | NO₂ and O₄ effects against MYSTIC in two states | Absorber tests remain tied to this build. Later engine values match it for state A with both absorbers at one pixel and SZA 93°, 96° and 99° (max relative difference 5.6e-7). |
| 1.2.3 | Eight bundled states against MYSTIC, IPRT E1 and twilight brightness comparisons | Eight-state MYSTIC runs were reused on identical inputs; across the 96 cases (12 source nodes, `L = 16`), 1.9.0 matches 1.2.3 within 2.0e-6 relative. Default-solver E1 and Tables 13–14 remain tied to 1.2.3. |
| 1.7.0 | State A against new MYSTIC runs on matching input for Figure 1 | Optical export matches 1.9.0 byte for byte; 1.9.0 engine values match 1.7.0 within 5.6e-7 relative. |
| 1.9.0 and identical engine in 1.9.2 | Engine side of Figures 1 and 3, backward MC comparisons, grid and atmosphere-top comparisons | Later releases added references or cases against these engine versions; the 1.10.6 Paranal scattering-order split uses the two 1.9.0 solves. |
| 1.10.6 | Release regression checks on fixed fixtures, reference table and `clear_34` reproduction | `clear_34` matches 1.9.3 within 7.3e-6 relative; independent transport comparisons retain their recorded versions. [Release checks](TESTED.md#release-1106) |
| 1.10.7 | Full-grid CUDA regression against the fixed reference table | Max relative radiance difference 7.944e-6 (8, 7 and 7 source evaluations across the three chunks). [Release checks](TESTED.md#release-1107) |
| 1.11.0 | Full-grid CUDA regression against the fixed reference table; IPRT case E1 opt-in homogeneous-shell solver | Full-grid max relative radiance difference 7.944e-6 (8, 7 and 7 evaluations). E1 values come from registered runs; the released observer integral matches within 1e-13 relative. [Release checks](TESTED.md#release-1110) |
| 1.11.1 | Full-grid CUDA regression and `clear_34` reproduction | Full-grid max relative difference 7.944e-6 (8, 7 and 7 evaluations); `clear_34` equals 1.10.6 elementwise. [Release checks](TESTED.md#release-1111) |
| 1.12.0 | Full-grid CUDA regression and `clear_34` reproduction | Solver and table code unchanged from 1.11.1; full-grid max relative difference 7.944e-6 (8, 7 and 7 evaluations); `clear_34` equals 1.11.1 elementwise. [Release checks](TESTED.md#release-1120) |
| 1.13.0 | Full-grid CUDA regression; IPRT case E1 default solver with homogeneous shells | Full-grid max relative difference 7.944e-6 (8, 7 and 7 evaluations); Table 9a from pre-registered runs whose output files the release code reproduces byte for byte. [Release checks](TESTED.md#release-1130) |

From 1.9.0 onwards, releases updated and extended the validation record as summarised in Table 24: 1.9.1 re-solved the engine side of Figures 1 and 3 with 1.9.0 (reusing MYSTIC runs on identical 1.9.0 optical exports) and compared `clear_34` (`docs/PERFORMANCE.md`) with 1.6.1; 1.9.3 added SZA 102° MYSTIC runs to Figure 1 and re-solved the second-order comparison with 1.9.2; 1.10.3 added SZA 105° MYSTIC runs; 1.10.4 added SZA 93°, 99°, 102° and 105° MYSTIC runs and the backward MC; and 1.10.5 added the combined-grid three-wavelength solves (Table 22) and the 80 km vs 200 km Paranal `clear_89` solves ([Measured twilight brightness (Koomen et al. 1952; Patat et al. 2006)](#measured-twilight-brightness-koomen-et-al-1952-patat-et-al-2006)), all with 1.9.0.

| section | engine of the record | rerun or added from 1.9.0 on | relation to the previous record |
|---|---|---|---|
| [Same-input comparison with MYSTIC (1.9.0)](#same-input-comparison-with-mystic-190), Figure 1 | 1.9.0 | engine | MYSTIC runs from 1.7.0 (126 input files byte-identical from 1.9.0 export); 1.9.0 matches 1.7.0 within 5.6e-7 relative (same evaluation counts 7 and 5, all converged). SZA 102° added in 1.9.3, 105° in 1.10.3, additional 93°/99°/102°/105° MYSTIC and backward MC in 1.10.4 against the same 1.9.0 table. |
| `clear_34` command of `docs/PERFORMANCE.md` | 1.6.1 | engine | Clean work root, same GPU and NumPy/CuPy versions: 1.9.0 matches 1.6.1 within relative tolerance 1e-3 (max difference 6.3e-6; identical axes, `KSPLIT` factor and evaluation counts 8, 6 and 6, all converged); only recorded `KSPLIT` memory figures differ. |
| *NO₂ and O₄ in 1.1.0: engine against MYSTIC on the same input* | 1.1.0 development build | no | 1.7.0 MYSTIC input differs in at most four absorption optical depths per file (`≤ 4.4e-16` relative); 1.9.0 state A two-absorber export equals 1.7.0 and the engine values match 1.1.0 within 5.6e-7 relative at the sunward pixel at SZA 93°, 96° and 99° (no other variant, state or pixel checked). |
| [Bundled states against MYSTIC (1.9.0)](#bundled-states-against-mystic-190), Figure 3 | 1.9.0 | engine, three settings | MYSTIC runs from 1.2.3 (1,976 input SHA-256 hashes match 1.9.0 export); across 96 cases, 1.9.0 matches 1.2.3 within 2.0e-6 relative (12 nodes, `L = 16`) and 1.8e-6 (24 nodes or `L = 24`). |
| *Second-order scattering against a direct quadrature*, Figures 4 and 5 | 1.9.2 | engine and reference | Replaces 1.2.3 `exp8` runs with `usstd76`/`usstd76`/`usstd` (different input and version). |
| *Timing of the purple light (Lee and Hernández-Andrés 2003)*, Figure 7 | 1.9.2 | engine | Figure 7 is new; timing table and chromaticity check use 1.2.3 and 1.6.0–1.9.2 tables. |
| [Backward Monte Carlo reference (1.10.4)](#backward-monte-carlo-reference-1104), Figure 3 (d), Tables 19 to 22 | 1.9.0 | new in 1.10.4, Table 22 in 1.10.5 | Eight-state values use the 1.9.0 Figure 3 tables; Tables 21 and 22 use single-wavelength 1.9.0 solves. |
| [Measured twilight brightness (Koomen et al. 1952; Patat et al. 2006)](#measured-twilight-brightness-koomen-et-al-1952-patat-et-al-2006), 80 km and 200 km tops at Paranal | 1.9.0 | new in 1.10.5 | Two `clear_89` solves differing in top height (80 vs 200 km); Tables 13–14 and Figure 6 keep 1.2.3 tables. |
| [MYSTIC build check](#mystic-build-check), [Stratospheric aerosol input and zenith polarisation (Ugolnikov et al.)](#stratospheric-aerosol-input-and-zenith-polarisation-ugolnikov-et-al) | none, MYSTIC only | no | |
| [IPRT spherical test case E1](#iprt-spherical-test-case-e1), homogeneous-shell solver (opt-in) | 1.11.0 | new in 1.11.0 | Separate solver; default-solver Table 9 keeps 1.2.3. |
| [IPRT spherical test case E1](#iprt-spherical-test-case-e1), default solver with homogeneous shells, Table 9a | 1.13.0 | new in 1.13.0 | Pre-registered run of the default solver on the case-E1 shells; Table 9 keeps the 1.2.3 profile-table run. |
| [IPRT spherical test case E1](#iprt-spherical-test-case-e1), cases E1 and E2 at SZA 30–96°, Tables 9b and 9c | 1.16.0 | new in 1.16.0 | Default solver with I, Q and U; E2 SZA 80° undecided. |
| [Log-blended against linear source interpolation (1.14.1)](#log-blended-against-linear-source-interpolation-1141), Table 23 | 1.13.1 development build with a linear-interpolation option | new in 1.14.1 | The 44 × 75 log-blended solve matches the 1.9.0 solve behind Table 21 within 1.2e-7 relative; the interpolation, transport and observer-query code run by default is unchanged in 1.14.0. |
| all other sections | earlier versions | no | |

Table 24. Engine version behind each comparison and updates from release 1.9.0 onwards.

Earlier, release 1.7.0 repeated Figure 1 in `point` mode with new MYSTIC runs (NO₂ and O₄ in both) and matched 1.6.1 `clear_34` with zero difference. Release 1.8.0 reused the 1.7.0 record (its CUDA checks `G-P`, `G-T`, `G-A`, `G-H` and full-grid `G-F` matched 1.7.0, and the `clear_34` command matched its full-form equivalent; its only numeric change affected the NumPy backend with nonzero albedo and column methods other than `gl24`, and NumPy comparisons were not rerun).

## MLX transport against the NumPy reference (1.9.0, experimental)

The 1.9.0 MLX comparison used a black surface, a Henyey–Greenstein troposphere, no stratospheric layer and the standard 80 km boundary, checking implementation parity against saved NumPy references (fixed applies and full-grid pass) and a 1.9.0 NumPy `run_state` solve ([1.10.0 comparisons](TESTED.md) add a stratospheric state).

| check | grid and input | result |
|---|---|---|
| fixed applies, check fixture `FX-N` | reduced grid, 45 wavelengths, four source applies from zero | radiance max relative difference 9.3e-5 against NumPy golden; source relative Euclidean (`L2`) norm `≤ 5.1e-7` |
| fixed applies, product directions | `FX-N` cells, 12 × 16 directions, 12 path nodes, first 15 wavelengths, three aerosol settings | radiance max relative difference 1.5e-5 to 2.5e-5 |
| one transport pass on the full grid | 3,300 cells, 2.4e8 path samples, first 15 wavelengths, source field from solver's first iterations | moments of 48 evenly spread cells + longest cell, and 48 random cells + longest remaining cell: relative `L2` `≤ 7.6e-7` (first scattering) and `1.3e-6` (warm), normalised by largest cell moment `L2` norm at the same SZA and wavelength |
| full solve through `run_state` | reduced grid, `FX-N` without stratosphere, AOD 0.02, 45 wavelengths | identical Anderson evaluation counts (10, 6, 5); max table difference 3.2e-6 of each solar elevation's maximum (−3° to −12°), 2.6e-5 relative overall |

Every check uses the release relative tolerance (`rtol`) of 1e-3. MLX transport runs in single-precision floating point (FP32), so differences of a few 1e-6 reflect rounding and accumulation order.

## Open checks

- **Engine colours against measured twilight colours (Lee and Hernández-Andrés 2003; Lee 2026).** Beyond purple-light timing, we compared only six sunward chromaticities against unmatched bundled states (*Timing of the purple light (Lee and Hernández-Andrés 2003)*): the engine is bluer and greener and does not reach the two early measurements. In paired runs differing only in the stratospheric sulfate layer (`τ550` 0.0052, black surface), the layer shifts sunward colour at −4° by +0.023 in `u′` and +0.037 in `v′`, whereas tropospheric aerosol moves it by at most 0.006 at any solar elevation. We interpret (without measuring) that the remaining colour difference depends mainly on the stratospheric layer's state and optics (ozone and ground albedo were not separated, and the layer does not explain the early measurements: at −2° it shifts `u′` by −0.001 and `v′` by +0.007). Because real NO₂ columns vary by a factor of several while 0.207 DU shifts `v′` by +0.0035 to +0.0092 (Table 3), colour comparisons must measure or treat NO₂ as unknown.
- **Remaining low-elevation offset from MYSTIC at SZA 93°.** Refining the SZA grid from 0.5° to 0.25° reduces the eight-state 1.35° / 0.5° mean luminance offset from +0.352 % to +0.195 %, leaving +0.13 % to +0.20 % at the two sunward pixels (matched within 0.05 % by the backward MC, which differs from MYSTIC by −0.034 % and −0.045 % and exceeds the 0.25° engine by +0.16 % and +0.09 %; [Backward Monte Carlo reference (1.10.4)](#backward-monte-carlo-reference-1104)). On the default grid, extra source nodes or higher `L` change any pixel mean by `≤ 0.04` percentage points, and for state A at 555.8 nm a 0.125° grid, 117 height nodes or 117 nodes with 0.25° each shift the engine by `< 0.04 %` at 93° (Table 21). Grids finer than 0.25° and thinner MC layers were not run for the eight states.
- **Height-grid convergence in deep twilight.** In `clear_86` and `clear_80`, 39 vs 44 height nodes (version capped at 44) differ by 0.22–0.25 % `Y` RMS (0.54 % and 0.53 % at −16° and −18°); under [Finer grids with the 1.4.0 grid rules](#finer-grids-with-the-140-grid-rules), 59 heights × 99 `χ` nodes differ from 117 × 225 by 0.14–0.25 % in worst rows (−16° or −17°). Against the backward MC, default 44-node eight-state tables average +0.25 % (−9°) to +0.65–+0.98 % (−12° to −18°) below MC with spread exceeding MC noise (Table 20). At the Figure 1 pixel, 117 heights with 0.25° SZA bring the engine within ~1 MC SE (Table 21), and three-wavelength combined-grid scaling moves eight-state means to −0.003 % to +0.217 % (Table 22); the residual +0.208 % (102°) and +0.217 % (105°) remain unexplained, and full 30-wavelength or finer-grid solves were not run.
- **All-order radiance below −9° solar elevation.** The backward MC covers all orders down to −18° for state A (Figure 1) and eight states (six pixels), but its independent check covers only state A at the Figure 1 pixel (SE 0.5 % at −15°, ~1 % at −18°; [Backward Monte Carlo reference (1.10.4)](#backward-monte-carlo-reference-1104)). Direct quadrature checks second order only. Against SASKTRAN2, differences reach 12 % (−9°) and 10 % (−12°) with three setup differences uncorrected, and SASKTRAN2 still shifts by 5–37 % at −15° and −18°. The backward MC was not run on the SASKTRAN2 or second-order states.
- **IPRT case E1 fixed beforehand.** With homogeneous shells (1.13.0), the default solver passes all four pre-registered limits at SZA 93° against SMART-G and at SZA 96° against the new unguided MC run ([Default solver with homogeneous shells (1.13.0)](#default-solver-with-homogeneous-shells-1130)). On the 0.125 km profile table of release 1.2.3 (Table 9), SZA 96° is undecided, and the setting that meets the first three limits at SZA 93° (the fourth unevaluated) was chosen post hoc, so it does not pass the pre-specified test. The opt-in homogeneous-shell solver passes all four pre-registered limits at SZA 93° against SMART-G and misses two of four limits against SMART-G at SZA 96° ([Homogeneous-shell solver (opt-in)](#homogeneous-shell-solver-opt-in)).
- **IPRT cases E1 and E2 from SZA 30° to 96°.** The default solver passes all four limits for I, Q and U at the seven E1 angles and at E2 SZA 30°, 60°, 87° and 90° (I, Q, U) and 93° and 96° (I); E2 SZA 80° is undecided because its daytime spacing did not converge under the fixed rule ([Default solver, cases E1 and E2 at SZA 30–96° (1.16.0)](#default-solver-cases-e1-and-e2-at-sza-3096-1160)).
- **Remaining difference from measured twilight brightness (`usstd76`/`usstd76`/`usstd`).** Unfloored `clear_89` ratios at −6°, −9° and −12° are 0.87–1.05 (Maryland), 1.23–1.67 (Sacramento Peak) and 0.59–0.88 (Paranal) versus 0.86–1.04, 1.19–1.63 and 0.58–0.86 with `usstd76`/`triangle`/`keep`. At Paranal with a uniform `V = 21.61 ± 0.20 mag arcsec⁻²` floor, ratios over −5° to −12° are 0.72–0.89 (`clear_89`) and 0.65–0.83 (`clear_92`, floor sensitivity `< 5 %`), while from −13° to −15° the floor is 31–77 % of the fit (sensitivity 7–17 %). States were not fitted, mountain sites sit above sea-level ground, `clear_89` and `clear_92` differ in multiple parameters beyond AOD, and all ratios above use the 80 km top (a 200 km top raises Paranal `clear_89` zenith luminance by 0.5 % at −5°, 9.3 % at −8° and 18 % at −15°, mostly via multiple scattering from −10° onwards).
- **Slope step at −8° in Paranal zenith luminance.** In `clear_89` this reflects the handover from first-order to multiple scattering (present at both 80 km and 200 km tops, larger at 80 km; removing first-order scattering reduces it by 93–95 %; [Measured twilight brightness (Koomen et al. 1952; Patat et al. 2006)](#measured-twilight-brightness-koomen-et-al-1952-patat-et-al-2006)). Patat et al.'s (2006) quadratic fit has linear slope by construction and includes the night sky, so it cannot test this step; refraction is omitted, and first-order separation was run for `clear_89` only.
- **Quantitative polarisation validation.** Absolute DoLP, dip depth, stratospheric optical-depth inversion and a full Mie phase-matrix MYSTIC run (replacing `P₁₁` alone) remain open; because MYSTIC computes Stokes vectors from engine inputs, these test inputs rather than engine transport.
- **Same-input MYSTIC in band mode and band error across states.** All three same-input MYSTIC comparisons ran single-wavelength `point` mode (installed 1.9.0 for Figure 1 and eight states at 93°–96°; 1.1.0 dev build for two states up to 99°). In `clear_80`, 45-band tables at 233 K differ from 0.5 nm `point` by 0.021 % `Y` RMS and 3.35e-4 in 95th-percentile `Δu′v′` (1.16× 2.9e-4; [Error of the band approximation](#error-of-the-band-approximation)); neither MYSTIC band-mean checks, finer references for other states nor error bounds on 0.5 nm sampling were run.
- **Wavelength-dependent Rayleigh depolarisation under multiple scattering.** Only the single-scattering estimate exists.
- **Temperature dependence of O₄ (omitted) and of NO₂ above 666.6 nm** (where the 294 K dataset used in the sensitivity run ends). Neither was measured.
- **Atmospheric refraction.** The `sosfuse2` and MYSTIC runs here used straight rays (and this MYSTIC build could not combine refraction with a reflecting surface), so its effect was not measured within the MYSTIC comparisons. The opt-in `solar_refraction` bends direct sunlight and `observer_refraction` also bends the observer line of sight; paths between scattering points remain straight. Separate single-scattering and all-order refracting backward-MC estimates are summarised in [Limitations](../README.md#limitations).

## Reproducing the figures and the records

All plotting scripts import `docs/validation/figure_style.py` and write Portable Network Graphics (PNG) files omitting timestamps and software versions, so repeated runs with one matplotlib version produce identical bytes. Each comma-separated values (CSV) file in `docs/validation/` defines its columns and names the runs it records in its header; some also give SHA-256 digests of the source records.

- **Figure 1** (`mystic_vs_engine.png`, reading `backward_mc_spectra.csv`, `mystic_compare.csv`, `mystic_compare_102.csv`, `mystic_compare_105.csv`):
  ```sh
  uv run --no-project --with matplotlib --with numpy python docs/validation/plot_validation.py
  ```
- **Figures 3 and 6** (`mystic_states.png` from `mystic_states.csv` and `backward_mc_states.csv`; `paranal_twilight.png` from `paranal_twilight.csv`):
  ```sh
  uv run --no-project --with matplotlib --with numpy python docs/validation/plot_mystic_states.py
  uv run --no-project --with matplotlib --with numpy python docs/validation/plot_paranal_twilight.py
  ```
- **Figures 2, 4, 5 and 7, and Figures 1–3 of `docs/MODEL.md`** (reading `mystic_noise.csv`, `second_order_direct.csv`, `strato_layer_colour.csv`, `scattering_orders.csv`, `light_height.csv`):
  ```sh
  uv run --no-project --with matplotlib --with numpy python docs/validation/plot_deep_twilight.py
  ```

**Regenerating CSV records:**
- `mystic_states.csv` (1.9.0 engine tables at six pixels) can be reproduced with the workflow in `docs/validation/mystic/` (see its `README.md` for commands, requirements and a small test configuration), which exports shared optical inputs, builds libRadtran 2.0.6, writes and verifies MYSTIC inputs, runs MYSTIC (46,080 recorded runs took 359,883 CPU-seconds, or 100.0 CPU-hours, of `uvspec`), solves the eight engine tables on CUDA and writes the CSV and all twelve rows of Table 7 at printed precision. With release 1.5.0 (`SOSFUSE2_DETERMINISTIC=1`, using that release's name for the device profile now called `cuda`; see `docs/validation/mystic/README.md`), `clear_43` and `clear_80` matched 1.2.3 value for value and the small configuration ran end-to-end on one Linux machine; fresh MYSTIC runs are compared against the record using both SEs rather than recorded 95 % intervals. Because recorded MYSTIC runs reference the 1.2.3 optical export SHA-256 while the 1.9.0 export records the new Anderson tolerance and spectral/NO₂/O₄ asset hashes, `extract_engine.py` stops on 1.9.0 tables with `E_ARM_SETTINGS`; regenerating the 1.9.0 record from stored run records requires keeping the 1.2.3 export in the working directory and passing the 1.9.0 export to `extract()` (a fresh run using one 1.9.0 export throughout should not need this step, though we did not rerun MYSTIC from the 1.9.0 export).
- `mystic_compare.csv` (260 initial 1.0.0-count runs: 19,466 CPU-seconds of `uvspec`), `mystic_compare_102.csv` (6,390 runs), `mystic_compare_105.csv` (12,492 runs) and the Korkin check cannot be regenerated from this repository alone; they require libRadtran 2.0.6 with MYSTIC, the CUDA-solved 1.9.0 state A table (not needed for Korkin, which needs the paper's benchmark tables) and unpackaged research scripts (layer/aerosol writers, job runner, comparison script).
- `b2_tier1_effects.csv` (35.2 CPU-hours of `uvspec`; temperature test 9.6 CPU-hours including pilot; engine-direction antisolar rerun 0.44 CPU-hours) likewise requires libRadtran 2.0.6, CUDA `point` tables and unpackaged paired-seed scripts. The absolute `00` table, phase-function estimate and production-grid table summarise upstream results without separate repository CSVs.
- `paranal_twilight.csv` (installed 1.2.3 band-mode tables), `paranal_top_km.csv` (installed 1.9.0 band-mode `clear_89` 80 km vs 200 km solves), `mystic_noise.csv`, `second_order_direct.csv`, `strato_layer_colour.csv`, `scattering_orders.csv` and `light_height.csv` cannot be regenerated from this repository alone; they require CUDA engine solves (1.2.3, 1.9.0 or 1.9.2), libRadtran 2.0.6 (for `mystic_noise.csv`) and unpackaged research scripts (including the direct-quadrature code).
- `backward_mc_spectra.csv`, `backward_mc_states.csv`, `backward_mc_states_grid.csv`, `backward_mc_93_luminance.csv` and `engine_grid_mc_556nm.csv` record backward MC runs and paired engine values and cannot be regenerated from this repository because the backward MC code is not part of it.
- Apart from Figures 3–7 data, sections from [Bundled states against MYSTIC (1.9.0)](#bundled-states-against-mystic-190) through [Error of the band approximation](#error-of-the-band-approximation) summarise upstream results without separate repository CSVs and require libRadtran 2.0.6, a CUDA machine, the direct-quadrature code, SASKTRAN2, stored SMART-G case-E1 results, published measurements and unpackaged research scripts.
