# Physical model

`sosfuse2` computes clear-sky spectral radiance for a near-ground observer from daytime through deep twilight. The
atmosphere is a horizontally uniform spherical shell illuminated by a point Sun at infinity, and multiple scattering is
iterated to convergence with polarised Rayleigh scattering and, by default, depolarising aerosol scattering. Primary outputs hold
total spectral radiance; `REFERENCES.md` lists cited literature and `THIRD_PARTY.md` documents source data.

## The radiance table

Each solve writes `table.npz` containing a 32-bit floating-point (`float32`) array `radiance` in W m⁻² sr⁻¹ nm⁻¹ with
axes `(solar_elevation, view_elevation, relative_azimuth, wavelength)`:

| axis | values |
|---|---|
| solar elevation | +6° to −18° in 1° steps; −3° and −6° are required rows |
| view elevation | 100 rows of 0.9°, centres 89.55° to 0.45°; the horizon is the lower edge of the last row |
| relative azimuth | 180 columns of 1°, centres 0.5° to 179.5°; 0° is sunward and 180° is antisolar |
| wavelength | 45 bands between 360 and 830 nm, centres stored as `wavelength_nm` |

Reflection symmetry across the solar plane allows storing only one half of the hemisphere. Entries are point evaluations
at bin centres (not pixel averages) for an observer 0.1 km above the ground. See
[angle notation](ARCHITECTURE.md#angle-notation) for reference directions.

The optional `stokes` command reads a stored source archive and evaluates selected sightlines. A source solved on CUDA
without refraction is queried on the GPU when CUDA is available on the querying host (`--observer-backend auto`);
other sources, other hosts, or `--observer-backend numpy` use the NumPy observer. For such a source, a host whose CUDA
check is unclear stops `auto` with `E_BACKEND_AUTO`, as `run_state --backend auto` does
([environment](ENVIRONMENT.md)); the message names `--observer-backend cupy` or `numpy`, or, when `nvidia-smi` names a
device and CuPy is missing, the `gpu` extra or `numpy`. On the GPU the default query uses
the tabulated angular approximation of the radiance table where the radiance table would use it, and `--exact`
evaluates each direction directly. The archive holds linear Stokes spectra `I` (total radiance), `Q`
and `U` (linear polarisation components, in W m⁻² sr⁻¹ nm⁻¹) on axes solar elevation, view and wavelength
(`meta['axes']`: `solar_elevation_deg`, `view`, `wavelength_nm`; each view is one requested pair of view elevation and
relative azimuth, stored in the archive arrays `view_elevation_deg` and `relative_azimuth_deg` in the order of the view
axis, with the two names listed in `meta['view_coordinates']`); `load_stokes` returns them
with the degree of linear polarisation `DoLP` and angle of linear polarisation `AoLP_deg`. Storage options:

| Option | Stored values |
|---|---|
| default (`--storage lossless --dtype f4`) | float32 `I`, `Q`, `U`, uncompressed |
| `--dtype f8` | float64 `I`, `Q`, `U` |
| `--compress zlib` or `zstd` | the same values compressed (`zstd` needs the `zstd` program, Python 3.14 `compression.zstd` or the `zstandard` package) |
| `--storage quantized` | `stokes_q/1`: `ln(I)` in 16 bits per solar elevation (relative rounding error ≤ 2e-4), `Q/I` and `U/I` in 16 bits (absolute rounding error ≤ 0.5/32767 ≈ 1.53e-5 in the ratio after clipping to [−1, 1]; for float32 decoding see [Tested configurations](TESTED.md#release-1140)), zlib by default |

`--storage quantized` does not take `--dtype f8` (`E_STOKES_DTYPE`). A solar elevation whose `ln(I)` values span more
than 26.2 stops with `E_STOKES_Q_RANGE` when the archive is written, after the query has run; use the lossless format
there. `load_stokes` also reads the five-array archives of 1.13.1 and earlier. The JavaScript Object Notation (JSON)
`meta` member records the model, reference frame, requested observer direction mode (`observer_directions`; `exact`
whenever the NumPy observer is used) and storage format; repeat the source run's kernel
settings when querying.

## Geometry

The Earth is an opaque sphere of radius `R = 6371 km` with a Lambertian surface, and the default atmosphere extends to
80 km. Rays are straight by default. The opt-in `solar_refraction` bends direct sunlight to scattering points and the
ground; `observer_refraction` also bends the line of sight. Paths between scattering points and from the ground to a
scattering point remain straight. The Sun is a point at infinity (no solar disc or penumbra); without refraction, a
point is directly lit if and only if the straight ray to the Sun clears the Earth, producing a sharp cylindrical shadow.

Horizontal uniformity makes the radiation field axisymmetric about the Earth–Sun line. The solver stores the field on
altitude `h` and angular distance `χ` from the sub-solar point. An observer at solar elevation `h_s` lies at
`χ = 90° − h_s`, so evaluating different solar elevations moves the observer along `χ` without re-solving the field. The
`χ` grid extends to 180° (`h_s = −90°`). Default convergence monitoring samples +2°, −3°, −6°, −9° and −12°
(*Iteration*), and default tables stop at −18°.

### Calculation boundary

The top-level `top_km` key in `--settings-json` extends the full grid above 80 km up to 200 km, provided `top_km` is a
multiple of the vertical profile spacing (`density.profile_step_km`). Extended-top runs require a `density`
block with `density_profile` set to `usstd76`, either in the `--states` entry (for example,
`{"density":{"density_profile":"usstd76","ozone_profile":"usstd76","rayleigh_column":"usstd"}}`) or from the
options `--density-profile usstd76 --ozone-profile usstd76 --rayleigh-column usstd` (or inherited from a saved source
file in `outputs/radiance_table`), and do not support a tabulated
external profile (`atmosphere.density.with_profile`). A state with homogeneous shells
(`atmosphere.density.with_layers`) is not held to the `usstd76` rule: its last shell boundary is the calculation
boundary and must equal `top_km`. When `top_km` is a multiple of 10 km, default upper height nodes sit every 10 km
from 90 km to `top_km`; otherwise `upper_heights_km` must give a strictly increasing list above 80 km ending at
`top_km`.

For example, with `density.profile_step_km` set to `0.125`, pass `{"top_km":80.125,"upper_heights_km":[80.125]}` in
`settings.json`, and precompile with
`python -m sosfuse2 precompile --cache cache --settings-json settings.json --profile-step-km 0.125` (the precompiler
defaults to 0.5 km spacing).

Above 80 km, the default `upper_air: us76_neff` extends molecular Rayleigh scattering with a tabulated effective air
density matched at 80 km, whereas `upper_air: vacuum` leaves the extension empty; all other constituents end at or below
80 km. A state with homogeneous shells takes its air from the shells up to the last boundary and uses no upper-air
table; `upper_air: vacuum` is refused for it (`E_LAYERS_TOP`).

Because the stratospheric scattering source is stored per height node to conserve the layer column over grid cells, the
80 km node changes when a cell is added above it. An empty extension reproduces the 80 km result only when the layer has
no mass in the top cell below 80 km. The bundled layer (centre 21 km, standard deviation σ = 3 km) satisfies this, so
its node values match with and without the extension, whereas a layer centred near 77 km (permitted on an 80 km grid
only for σ = 1 km, since `center + 3σ ≤ h_top` with `σ ≥ 1 km`) is not equivalent.

An extended grid adds `top_km` to the incident-direction quadrature, adds −15° to the stopping and acceleration monitor
samples, and records −18° in the convergence history.

## Constituents

Six constituents extinguish or scatter light: air molecules, tropospheric aerosol, ozone (O₃), nitrogen dioxide (NO₂),
oxygen collision pairs (O₄) and an optional stratospheric sulfate layer. Each extinction coefficient factors into a
vertical profile and a wavelength law (squared profile for O₄). NO₂, O₄ and the Bodhaine Rayleigh law were introduced in
1.1.0. `src/sosfuse2/assets/states_v2.json` contains 64 states sampled over the parameter ranges tabulated below.

### Molecules

Molecular scattering follows

$$
\beta_R(h,\lambda) = \beta_{450}\,\rho_R(h)\,\frac{\sigma_B(\lambda_{\mathrm{vac}})}{\sigma_B(\lambda_{\mathrm{vac}}(450\ \mathrm{nm}_{\mathrm{air}}))}
$$

where `β_R` is the molecular scattering coefficient, `ρ_R(h)` is the dimensionless vertical density profile, `σ_B` is the
Rayleigh cross section of Bodhaine et al. (1999) (their equations 18, 19, 5, 6, 23 and 22 with 360 parts per million
(ppm) CO₂) evaluated at the vacuum wavelength `λ_vac` corresponding to standard-air wavelength `λ` (Ciddor 1996).
Including refractive-index dispersion and the King factor departs from a pure power law
(`src/sosfuse2/atmosphere/rayleigh.py`). `β₄₅₀` = 0.030255 km⁻¹ is the 1.0.0 coefficient at 450 nm; relative to the
1.0.0 law `β₅₅₀ (550 nm / λ)⁴`, the Bodhaine scaling is 1.037× at 360 nm, 1.000× at 450 nm, 0.973× at 600 nm and
0.958× at 830 nm. The phase-function depolarisation factor stays at 0.03 (*Rayleigh scattering and polarisation*). The
vertical profile `ρ_R` follows the density configuration. It is scaled so that its 0–80 km column equals that of
`exp(−h / 8 km)` (7.9996 km), so `ρ_R(0)` is 1 for `exp8` and 0.946 for `usstd76`. With `rayleigh_column` set to
`keep`, `β₄₅₀` is used as written; with `usstd` it is multiplied by 0.9152, the ratio of the two 450 nm columns in the
table (0.2215 / 0.2420). The three options are independent; for example `usstd76`/`triangle`/`keep` is a valid
combination.

| option | profile | Rayleigh optical depth, 0 to 80 km, at 450 nm / 550 nm |
|---|---|---|
| `exp8`/`triangle`/`keep` (default through 1.4.0) | exp(−h / 8 km) | 0.2420 / 0.1063 (β₄₅₀ = 0.030255 km⁻¹) |
| `usstd76`/`usstd76`/`usstd` (default) | hydrostatic number density of the US Standard Atmosphere 1976 (NOAA et al. 1976) | 0.2215 / 0.0972 |

The reference fixtures and `states_v1_usstd.json` use the second row. Its 450 nm optical depth equals the sum below
80 km of the International Polarized Radiative Transfer (IPRT) phase E Rayleigh optical depths (general IPRT project
citation: Emde et al. 2015; phase E tables from the libRadtran IPRT wiki, `THIRD_PARTY.md` §9), anchoring the Bodhaine
spectrum at 450 nm. With the same 450 nm anchors, the 1.0.0 λ⁻⁴ law gave 0.1085 and 0.0993 at 550 nm.

States in `states_v1.json` and `states_v2.json` omit a `density` block and take the `usstd76` default. Below −6° solar
elevation, `exp8` is 1.4–2.1× brighter than Maryland and Paranal measurements because at equal column it holds 1.2× more
air at 20 km and 1.7× more at 30 km than the US Standard Atmosphere 1976. Site-dependent residuals for the default configuration appear in `README.md` (*Limitations*) and `docs/VALIDATION.md`
Table 13. Combined state and command-line interface (CLI) density settings must specify all three options.

### Ozone

Ozone is a pure absorber with extinction coefficient

$$
\beta_{\mathrm{O_3}}(h,\lambda) = \bar\sigma(\lambda)\,\frac{N}{15\ \mathrm{km}}\,q(h),\qquad \int_0^{80\,\mathrm{km}} q\,\mathrm{d}h = 15\ \mathrm{km}
$$

where the vertical column is `N = ozone_du × 2.687 × 10²⁰ m⁻²` per Dobson unit (DU) and `ozone_du` spans 220 to 420 DU
in `states_v2.json`. The dimensionless profile `q(h)` has two options: `triangle`, given by
`max(0, 1 − |h − 25 km| / 15 km)` (non-zero on 10–40 km, peaking at 25 km), and the default `usstd76`, derived from the
320 nm layer absorption of the IPRT phase E atmosphere (normalised to the state column rather than a measured profile).

The effective cross section `σ̄(λ)` comes from Serdyuchenko et al. (2014) and Gorshelev et al. (2014). In the full grid's
default band mode, laboratory cross sections are band-averaged and then vertically averaged with weight `q(h)` along the
US Standard Atmosphere temperature profile via linear interpolation across the 193–293 K laboratory columns, yielding one
height-independent value per band. A fixed 213 K, 233 K or 253 K column can be selected instead via
`ozone_temperature_K`. The reduced smoke grid at 550 nm uses the older 48-wavelength table in `assets/spectra.json`
(Bruneton's demo data, `THIRD_PARTY.md` §3).

### NO₂

NO₂ is a pure absorber with extinction coefficient

$$
\beta_{\mathrm{NO_2}}(h,\lambda) = \bar\sigma_{\mathrm{NO_2}}(\lambda)\,\frac{N_{\mathrm{NO_2}}}{H_f}\,f(h),\qquad H_f = \int_0^{80\,\mathrm{km}} f\,\mathrm{d}h
$$

where `N_NO2 = no2_du × 2.687 × 10²⁰ m⁻²`. `parameters.no2_du` defaults to 0.207 DU (0 disables NO₂), matching the
0–120 km Air Force Geophysics Laboratory (AFGL) reference column (the truncated 0–80 km profile holds 0.2062 DU, a 0.6 %
difference, so normalising by `H_f` places the full 0.207 DU below 80 km). The fixed shape `f(h)` is the AFGL US
Standard Atmosphere NO₂ profile (`afglus.dat`, Anderson et al. 1986, AFGL-TR-86-0110, via libRadtran 2.0.6),
log-linearly interpolated onto 0.5 km steps and normalised to a peak of 1 (`assets/no2_afglus_profile.json`), applied
regardless of the active air or ozone density option.

Cross sections `σ̄_NO2(λ)` come from Vandaele et al. (1998) at 220 K, resampled from Royal Belgian Institute for Space
Aeronomy (BIRA-IASB) data to 0.1 nm cells (`assets/no2_vandaele1998_fine.json`; `THIRD_PARTY.md` §11), evaluated as a
band mean or point value without temperature dependence.

### O₄

Collision-induced absorption (CIA) by O₂–O₂ pairs (O₄) scales quadratically with O₂ number density:

$$
\beta_{\mathrm{O_4}}(h,\lambda) = \bar\sigma_{\mathrm{O_4}}(\lambda)\,\bigl(0.20946\,n_{\mathrm{air}}(h)\bigr)^2,\qquad n_{\mathrm{air}}(h) = n_0\,\frac{\rho_R(h)}{\rho_R(0)}
$$

where `n_air(h)` is the air number density and `n₀` is its surface value—taken from the density asset for `usstd76` and
equal to 2.5469 × 10²⁵ m⁻³ for `exp(−h / 8 km)` (giving an O₄ scale height of 4 km). External profiles declare surface
density via `air_surface_number_density_m3`. The boolean parameter `parameters.o4` (default `true`) enables or disables
O₄.

Cross sections `σ̄_O4(λ)` use High-Resolution Transmission Molecular Absorption Database (HITRAN) 2024 CIA data (Gordon
et al. 2026; Terragni et al. 2025): data set 54 at 293 K up to 499.861 nm, then data set 32 at 293 K up to 600 nm and at
287 K up to 653.842 nm, resampled to 0.1 nm cells and zero outside that range (excluding O₂ A- and B-band sets), applied
as band or point values without temperature dependence. O₄ data are unbundled; run
`python -m sosfuse2.asset_tools.prepare_minor_absorbers --download` (or `--cia FILE`) once to prepare them in the work
root (`README.md`, *Quick start*; `THIRD_PARTY.md` §12).

### Tropospheric aerosol

Five state parameters specify the default tropospheric aerosol:

| parameter | meaning | axis in `states_v2.json` |
|---|---|---|
| `aod550` | optical depth at 550 nm, 0 to 80 km | 0.02 to 0.6, logarithmic |
| `angstrom` | Ångström exponent α of `(550 nm / λ)^α` | 0.8 to 2.0 |
| `ssa` | single-scattering albedo (wavelength-independent) | 0.85 to 0.98 |
| `scale_height_km` | scale height `H` of `exp(−h / H)` | 1 to 3 |
| `g` | Henyey–Greenstein asymmetry parameter (wavelength-independent) | 0.65 to 0.8 |

Extinction is `aod550 · exp(−h/H) / ∫₀⁸⁰ exp(−h/H) dh · (550 nm / λ)^α` and scattering is `ssa` times extinction. The
default phase function is Henyey–Greenstein (Henyey and Greenstein 1941),
`p(cos Θ) = (1 − g²) / [4π (1 + g² − 2g cos Θ)^(3/2)]`, where `Θ` is the scattering angle.

Two optional state blocks (absent from shipped state files) override parts of this parameterisation: `troposphere_phase`
replaces Henyey–Greenstein with a tabulated scalar Mie phase function for the Shettle and Fenn (1979) bimodal lognormal
rural aerosol at 70 % relative humidity (mode parameters verified against LOWTRAN 7, Kneizys et al. 1988; computed via
Bohren–Huffman Mie recursion, Bohren and Huffman 1983, at 18 wavelengths from 360 to 830 nm and linearly interpolated);
`troposphere_profile` replaces the single exponential with a boundary layer and free troposphere joined by a smooth step
centred at 2 km by default.

### Stratospheric sulfate layer

Enabled by default in all 64 `states_v2.json` states (`unsupported` in `states_v1.json`, `disabled` in
`states_v1_usstd.json`, though `--stratosphere on` enables either; some test fixtures also enable it). Its vertical
profile is a Gaussian centred at 21 km by default with σ = 3 km, normalised over 0–80 km, with 550 nm optical depth
`stratosphere_tau550` (0.002 to 0.006 in `states_v2.json`).

Particles are a non-absorbing lognormal sulfate population with median radius 0.08 µm, geometric standard deviation 1.6
and refractive index `1.43 + 0i`. The bundled 18-wavelength Mie table (360–830 nm) scales extinction relative to 550 nm
and provides the scalar phase function, whose asymmetry parameter decreases from 0.713 at 360 nm to 0.510 at 830 nm.

### Ground

The lower boundary at `h = 0` is a Lambertian surface with wavelength-independent `albedo` (0.05 to 0.8 in
`states_v2.json`). It reflects both direct sunlight and diffuse downwelling radiance isotropically back into the
atmosphere without topography or directional reflectance.

## Scattering

### Rayleigh scattering and polarisation

Molecular scattering uses the intensity phase function

$$
p(\Theta) = \Delta\,\frac{3}{16\pi}\left(1 + \cos^2\Theta\right) + \frac{1-\Delta}{4\pi},\qquad \Delta = \frac{1-\delta}{1+\delta/2}
$$

with constant depolarisation factor `δ = 0.03`, giving `Δ = 0.9557`. The solver transports the radiation field as a
symmetric 3×3 electric-field coherency tensor whose trace is the total radiance `I`. Reflection symmetry across the
solar plane reduces this to four independent components per cell in a local orthogonal frame. Dipole scattering with
depolarisation `δ` acts on the full tensor at every scattering order, so polarisation modifies intensity throughout.
Aerosols depolarise light by default; `--polarization-model preserving` is described under *Aerosol scattering*.

For Stokes output, let **d** point from observer to sky (opposite photon propagation), **x** point toward increasing
view elevation in the viewing meridian (at the zenith, the supplied azimuth selects the limiting meridian), and
**z** = **x** × **d** point toward increasing azimuth, so (**x**, **d**, **z**) is right-handed and
(**x**, **z**, −**d**) is right-handed along photon propagation. Positive relative azimuth is counterclockwise from the
Sun as seen from above, so a sightline at relative azimuth `φ` has the compass bearing of the Sun minus `φ`. The
observer projects direct and multiple-scattering
terms into this basis before summing: `I = Jxx + Jzz`, `Q = Jxx − Jzz` (positive along the meridian), and `U = 2 Jxz`
(positive for a linear analyser at +45° from **x** toward **z**). `DoLP = hypot(Q, U) / I`, and
`AoLP = 0.5 * atan2(U, Q)` in degrees, in `[−90°, +90°]` (periodic modulo 180°). Both are `NaN` (not a number) when
`I = 0`, and `AoLP` is `NaN` when `hypot(Q, U) = 0`. Circular polarisation is omitted. Lambertian ground reflection is
unpolarised, and so is aerosol scattering unless `--polarization-model preserving` is set.

### Aerosol scattering

By default, tropospheric and stratospheric aerosols scatter with scalar phase functions (first Mie matrix element only)
and depolarise completely: scattered intensity follows the scalar phase function as unpolarised light regardless of
incident polarisation.

`--polarization-model preserving` is an optional approximation for linear polarisation by Mie aerosols. The packaged
rural and sulfate aerosols then scatter with the matrix elements P11, P12, P22 and P33. Single scattering of direct
sunlight uses the tabulated P12. All other scattering, including that of ground-reflected light, exchanges intensity
and linear polarisation through spherical-harmonic degrees 2 to 4. Circular polarisation and P34 are left out. The
source then holds 21 more coefficients per aerosol layer (12 E and 9 B modes, symmetric about the solar plane), and
Rayleigh scattering receives the polarised aerosol light in its tensor. Both the radiance table and the `stokes`
command use the model the source was solved with.

| Supported | Refused, with the error code |
|---|---|
| Packaged Mie troposphere, with or without the stratosphere; one or two aerosol layers; tops up to 200 km | Henyey–Greenstein troposphere that scatters (`E_POL_PHASE`), other optics tables (`E_POL_ASSET`) |
| NumPy and the general CUDA kernel; a queue without `--persistent` | `--persistent`, MLX, `SOSFUSE2_KSPLIT` 1–3, its verification, kernel flags, ground convolution and moment export (`E_POL_BACKEND`); homogeneous shells (`E_POL_LAYERS`) |
| `L` 16, 24 or 32 with `nmu ≥ 6` and `2 nphi > L + 4` | Coarser direction sets (`E_POL_QUADRATURE`), including the reduced grid's default |
| Straight solar and viewing paths | Refraction (`E_POL_REFRACTION`) |
| `stokes` from a stored source | New tables from a stored source (`E_POL_SOURCE_REUSE`) |

The option runs on the general CUDA kernel. For one state on the full grid (15 wavelengths, `L = 16`, aerosol optical
depth 0.6), the source solve took 2.5 and 2.9 times as long as the default one in two runs on one GPU; `L = 24` was not
timed. A NumPy run on the reduced grid needs a settings file such as `{"nmu": 6, "nphi": 16}`. In Monte Carlo
comparisons at an aerosol optical depth of 0.6 (550 nm) over a surface of albedo 0.3, cutting the series at degree 4
changed the luminance by at most 0.08 % of its value for solar elevations from +3° to −6°, and Q/I at 555.8 nm by at
most about 0.01 for +3° to −4°. In the same cases, treating the aerosol as depolarising changed Q/I by up to about 0.3.
Brighter surfaces were not compared. Convergence is still tested on the intensity alone.

### Truncation of phase functions

Direct-beam single scattering uses full phase functions (exact Henyey–Greenstein or tabulated Mie for tropospheric
aerosol; degree-32 Legendre series of the Mie phase function for stratospheric sulfate). Multiple scattering expands
each aerosol phase function as `p(cos Θ) = (1 / 4π) Σ χ_l P_l(cos Θ)`, where `P_l` is the degree-`l` Legendre
polynomial, `χ_l = (2l + 1) g^l` for Henyey–Greenstein (or tabulated Mie moments), truncated at degree `L` (production
default 16; configurable to 24 or 32) with no delta-M or forward-peak renormalisation. Rayleigh scattering needs no
truncation because the four-component tensor represents its quadratic angular dependence exactly.

Truncated Henyey–Greenstein develops a negative lobe near backward scattering (167°–173°) once `g` exceeds about 0.762
(`L = 16`), 0.810 (`L = 24`) or 0.841 (`L = 32`). Because bundled states span `g ∈ [0.65, 0.80]`, states with
`g > 0.762` require `L ≥ 24` for a strictly positive multiple-scattering phase function. Even when positive, truncation
shifts high-`g` radiances.

## Solving the transport

### Single scattering

Singly scattered sunlight is integrated along each line of sight. Solar slant optical depth to each scattering point is
interpolated from a precomputed slant-column table over height and solar angle, while line-of-sight optical depth is
integrated with Simpson's rule between quadrature nodes. Lines of sight are cut where they cross the 10, 25 and 40 km
spheres (and the 80 km sphere on extended grids), the Earth's limb, the shadow boundary and the ground, with 12
Gauss–Legendre nodes per piece (or 24 for
output-table lines of sight). Direct sunlight reflected once by the ground belongs to first order and scatters with
untruncated phase functions.

Setting `"export_first_order": true` in `--settings-json` writes `first_order.npz` (including direct ground reflection)
with the same axes as the total radiance table. A custom `radiance_table --out sky.npz` writes
`sky.npz.first_order.npz` and `sky.npz.meta.json`; the default `table.npz` writes `first_order.npz` and `meta.json`.

### Multiple scattering

Higher orders are represented by a source field on the `(h, χ)` grid. Each cell stores ten Rayleigh slots (four
symmetric coherency-tensor components used in the polarised transport and six scalar spherical-harmonic diagnostic slots
omitted from the polarised calculation), followed by the spherical-harmonic expansion coefficients of the tropospheric
aerosol source and, when enabled, a second set for the stratosphere. One transport application integrates the source
field along every incident direction at each cell—with attenuation by all constituents and Lambertian ground reflection
for rays hitting the surface—and projects arriving radiance onto the source basis to form the next source field.

Source interpolation is linear in `h` and `χ`, then rescaled by `(G / A)^W`, where `G` and `A` are the weighted
geometric and arithmetic means of corner traces ≥ `FLT_MIN` (smallest normal positive 32-bit float) and `W` is their
total weight. With all corners valid, the trace equals the geometric mean; as `W → 0`, the blend returns smoothly to
linear interpolation. Incident polar intervals are bounded by the limb, local horizon, shadow boundary and directions to
where the Earth's night-side shadow cylinder meets the shells at 0, 1.2, 8, 25, 40 and 80 km on the default grid (plus
`top_km` on extended grids). Fixed extra cuts sit at ±0.0061 and ±0.05234 in cosine around the limb and, for azimuths
within 30° of the Sun, at ±0.012 around the polar angle closest to the Sun. Within each polar interval, 12
Gauss–Legendre nodes are mapped through an `arcsinh` stretch (`a = 4.0`) clustered around the Earth's limb cosine
`mg = −√(1 − (R / r)²)`, where `r = R + h`.

### Iteration

The converged source field is the fixed point of this transport operator. Because log-blended interpolation makes the
discrete operator nonlinear, applying it to a sum of sources differs from summing separate applications. This is one of
two reasons why successive iterates do not strictly isolate scattering orders; the other, Anderson mixing (below), would
mix orders even with linear interpolation.

The nonlinearity is a discretisation error of second order in the cell width. For a positive scalar source `J` with all
corners valid, take one dimension and a cell of width `h`; at the cell midpoint:

1. The blend is positively homogeneous: scaling every corner value by `c > 0` scales the result by `c` as long as all
   corners stay valid, so radiance scales with solar irradiance and with units up to rounding.
2. Its leading interpolation error is `(h²/8) J (ln J)″`, against `(h²/8) J″` for linear interpolation.
3. For two sources `A` and `B`, interpolating the sum exceeds the sum of the interpolated parts by
   `(h²/8) A B / (A + B) · ((ln A)′ − (ln B)′)²` to leading order. The excess is never negative and vanishes when
   `A` and `B` are proportional.

These forms do not cover corners below `FLT_MIN` (where `W < 1`) or the cross terms of interpolation in two dimensions.
For the full solution at one sunward pixel (20.25° elevation), uniform refinement of the height and `χ` grids for state
A (defined in `docs/VALIDATION.md`) at 555.8 nm shows the same behaviour: the difference between log-blended and linear
interpolation fell by a factor of about four per halving of the cell width, and on the default grid log-blended radiance
at solar zenith angle (SZA) 99°–108° lay 0.24–0.81 % below the finest grid tested, against 1.6–4.2 % above it for linear
interpolation (`docs/VALIDATION.md`, *Log-blended against linear source interpolation (1.14.1)*).

The production runner accelerates fixed-point iteration per wavelength using Anderson mixing (Anderson 1965) of depth 4.
From evaluation 2 onward, a wavelength converges when both its relative source change
`max|g − x| / max(max|g|, 1e-30)` (global max-norm over cells and components for evaluated source `g` and iterate `x`)
and its relative observer change `max(|I_new − I_old| / max(|I_new|, 1e-30))` over the monitoring boxes are at most
`anderson_tol` (default `1e-3`, allowed `1e-6` to `1e-2` inclusive). Default monitoring evaluates 35 radiances of the
current source field alone (no single scattering)—seven viewing directions (sunward at 2°, 10° and 30° view elevation;
antisolar at 10° and 30°; side at 10° elevation and 90° relative azimuth; zenith at 89°) at five solar elevations (+2°,
−3°, −6°, −9° and −12°), each averaged over a 2° × 2° box. Failing to converge within the evaluation limit (default 64)
stops with `E_NOT_CONVERGED`. A NaN or infinite value in a stopping box stops the solve with `E_NONFINITE_OBSERVER`
(recorded boxes of the extended top are not checked). Because Anderson mixing combines prior iterates, the count in
`meta.json` records evaluations rather than scattering orders.

Once converged, every table row is obtained by integrating the single-scattering term and the shared converged source
field along its lines of sight.

### Scattering orders in twilight

Observer radiance equals single scattering plus the line-of-sight integral of the converged source. Applying the
transport operator once to a zero source yields first-scattering sources whose line-of-sight integral estimates second
order; subtracting first and second orders from the converged solution gives third and higher orders. The three shares
add up by construction, but the third-and-higher share carries the grid error of both the converged solution and the
second-order estimate, so its relative error grows as the share shrinks. Further applications would split third from
fourth order only approximately, because the line-of-sight integral of a log-blended sum differs from the sum of the
separate integrals (property 3 above). Figures 1–3 decompose 1.9.2 solutions for three black-surface states derived from
`clear_33` with `usstd76`/`usstd76`/`usstd`: R (molecules only), T (plus tropospheric aerosol) and S (plus stratospheric
sulfate), solved in band mode with the 200 km settings under *Finer and taller grids together*. These are internal
engine diagnostics rather than independent checks; `docs/VALIDATION.md` checks second order against direct quadrature.

![Shares of first, second and higher scattering orders against solar zenith angle for three states and three directions](validation/scattering_orders.png)

Figure 1. Share of 553.875 nm radiance from first, second, and third-and-higher orders versus solar zenith angle (SZA)
in states R, T and S at the zenith and at 10° sunward and antisolar elevation. Data:
`docs/validation/scattering_orders.csv`. Script: `docs/validation/plot_deep_twilight.py`.

At SZA 90°, single scattering supplies 71–86 % of 553.875 nm radiance in these directions. As the Earth's shadow rises,
the single-scattering share falls below 1 % antisolar at SZA 95° (zero from 96°), below 3 % at the zenith at 99°, and to
3–5 % at 10° sunward elevation at 105°, where it stays at 3–7 % up to 108° (in state S, its mean last-scattering
altitude there is 136–176 km, `docs/validation/light_height.csv`). Second-order scattering supplies 62–82 % of zenith
radiance from 99° to 105°. By SZA 108°, third and higher orders contribute 29 % (R) to 49 % (S) at the zenith and
56–74 % at 10° antisolar elevation; aerosols, especially stratospheric sulfate, increase the higher-order share.

![Share of third and higher scattering orders over wavelength and solar zenith angle for three states and three directions](validation/scattering_orders_map.png)

Figure 2. Share of third and higher orders versus wavelength and SZA in states R, T and S for the zenith and 10° sunward
and antisolar views, with contours at 0.10, 0.25, 0.50 and 0.75. Data: `docs/validation/scattering_orders.csv`. Script:
`docs/validation/plot_deep_twilight.py`.

Higher orders peak at short wavelengths where Rayleigh scattering is strongest: at the zenith at SZA 105° they supply
54 % of state R radiance at 366 nm versus 10 % at 824 nm, whereas the less wavelength-dependent stratospheric layer keeps
the red-wavelength share at 35–40 %.

Figure 3 shows where light in state S is last scattered. Along the zenith, the mean last-scattering altitude rises with
the Earth's shadow from 13 km at SZA 90° to 33 km at 96°, then drops to 15 km at 99° once single scattering ends and
lower-atmosphere multiple scattering dominates. At 10° sunward elevation it peaks at 43 km at SZA 99°; antisolar it
remains at 6–10 km from SZA 95° onward.

![Altitude of the last scattering along three lines of sight for solar zenith angles 90° to 108°](validation/light_height.png)

Figure 3. Last-scattering altitude in state S at 553.875 nm at the zenith and 10° sunward and antisolar views. (a)–(c)
Cumulative radiance share last scattered below each altitude for seven SZAs. (d) Mean last-scattering altitude for all
orders (solid), single scattering (dotted) and higher orders (dashed), alongside Earth's shadow height. Summed over
2 km bins, contributions match the engine table within `7e-6` relative. Data: `docs/validation/light_height.csv`.
Script: `docs/validation/plot_deep_twilight.py`.

### Reference implementation and solver modules

The NumPy reference implements the same transport using double-single ray geometry and 64-bit floating-point (FP64)
projection sums. The Compute Unified Device Architecture (CUDA) backend uses 32-bit floating-point (FP32) ray geometry,
spherical harmonics and compensated projection sums, with ray and segment constants prepared in FP64 on the host.
[Numeric checks](CHECKS.md) document inter-backend tolerances. On Apple silicon, experimental
[MLX](ENVIRONMENT.md#experimental-mlx-transport-apple-silicon) executes the same transport and observation queries.

Relative to `src/sosfuse2/`, start in `solve/configuration.py` for grid and wavelength settings, `solve/build.py` for
solver assembly, `rays/` for quadrature, and `atmosphere/rayleigh.py` and `atmosphere/minor_absorbers.py` for molecular
and minor-gas coefficients.

## Production grid

| quantity | value |
|---|---|
| heights | 44 nodes from 0 to 80 km: 20 base nodes (0, 0.05, 0.1, 0.2, 0.35, 0.55, 0.8, 1.1, 1.5, 2, 3, 4.5, 6.5, 9, 13, 18, 26, 40, 60, 80 km), interval midpoints at or below 13 km, and two interior thirds per interval above 13 km |
| `χ` | 75 nodes: 10° steps to 80°, 1° to 85°, 0.5° from 85° to 110°, 2° to 118°, then 10° steps from 120° to 180° |
| incident directions per cell | 12 Gauss–Legendre nodes per polar interval (`arcsinh` stretch `a = 4.0` around limb `mg`), 16 azimuth intervals over 0°–180° |
| line-of-sight nodes | 12 per piece for source transport, 24 per piece for output tables |
| Legendre degree `L` | 16 |
| solar-column table | resolution scale 4: `80 × 4 + 1 = 321` height nodes (spaced quadratically in `√h`) by `400 × 4 + 1 = 1601` cosine nodes |
| Anderson relative tolerance (`anderson_tol`), depth | `1e-3` by default, 4 |

Optional `--settings-json` keys:

| key | effect |
|---|---|
| `solar_refraction` | Boolean, default `false`; bend direct sunlight. Requires US Standard Atmosphere air without an external profile. |
| `observer_refraction` | Boolean, default `false`; bend observer paths. Requires `solar_refraction: true`. When `radiance_table` reads a stored refracted source, `--observer-refraction` or `--no-observer-refraction` selects the view path; `solar_refraction` must match the source. |
| `query_n` | Integer from 1 to 128; nodes per observer segment of output tables and Stokes queries. When absent, the engine uses 24 on the full grid and 6 on the reduced grid. The convergence monitors of the source iteration keep 24 or 6 whatever `query_n` is. With homogeneous shells, the final outputs and the monitors both launch cells of observer sightlines, so a lower `query_n` shortens only the cells of the final outputs: an `E_LAUNCH_BUDGET` for a monitor cell does not depend on it. |

Settings `h_refine`, `nr`, `chi_step_deg`, `chi_refine_deg` and `nchi` modify the height and `χ` axes; extended grids
append upper height nodes to the refined 0–80 km grid. `h_refine` accepts `b<m>a<k>` (splitting intervals ≤ 13 km into
`m` parts and intervals > 13 km into `k` parts) or `b<m>a<k1>.<k2>.<k3>.<k4>.<k5>` (separate counts for the five
intervals above 13 km), with `m, k ∈ [1, 12]`. Aliases `none`, `mid` and `below13mid_above13thirds` map to `b1a1`,
`b2a2` and `b2a3` (20, 39 and 44 nodes); `b2a6` yields 59 nodes.

`chi_step_deg` takes 0.5 (default), 0.25 or 0.125. Optional `chi_refine_deg` takes one `[lo, hi]` pair or a nonempty list
of pairs and sequentially inserts midpoints between adjacent nodes in each range; endpoints must be distinct existing
nodes with `85 ≤ lo < hi ≤ 110` (e.g., `[88, 100]` on the 0.5° grid gives 99 `χ` nodes). Omitted `nr` and `nchi` are
derived automatically and validated when supplied. The reduced grid is fixed.
On the full grid, optional `chi_day_step_deg` (5, 2.5, 1.25, 0.625 or 0.3125) adds nodes at that spacing in [0°, 85°),
keeping existing nodes; the reduced grid refuses it (`E_SETTINGS_GRID`). Omission or `null` gives the original grid.
An unknown key in `--settings-json` stops
with `E_SETTINGS_KEYS`.

The spectral treatment (*Spectral treatment and colour*) is selected by `spectral_mode` (`band`, `point` or `legacy`),
`bin_edges_nm`, `wavelengths` or `wavelengths_nm`, `ozone_temperature` (`profile_mean` or `233K`) and
`ozone_temperature_K` (213, 233 or 253). On the full grid, a settings file that changes the wavelengths or bins must name
`spectral_mode` (`E_SPECTRAL_MODE`); on the reduced grid, other wavelengths without it keep the `legacy` mode. On the full grid, naming `ozone_temperature_K` alone keeps the default 45-band grid and uses that fixed ozone
column; the reduced grid's default `legacy` mode accepts only its own 233 K (`E_SPECTRAL_MODE` otherwise).

Direct Python calls to `Solver.solve()` default to `max_eval=16` and `tolerance=0.005`, whereas `run_state` passes
`--max-eval` (default 64) and resolved `anderson_tol` (default 0.001). To match the runner in Python, call
`solver.solve(max_eval=64, tolerance=settings['anderson_tol'])`.

The `--reduced` grid (4 heights, 10 angles, one 550 nm wavelength) is a software check, too coarse for physical use.

### Finer and taller grids together

The `settings.json` below raises all resolution controls together: 200 km top, 59 height nodes up to 80 km, two `χ`
refinement windows, Legendre degree 24 and Anderson tolerance `2e-4`:

```json
{"top_km": 200, "h_refine": "b2a6", "chi_refine_deg": [[88, 104.5], [104, 104.25]], "L": 24, "anderson_tol": 0.0002}
```

This resolves to 71 height nodes (59 up to 80 km plus 12 every 10 km from 90 to 200 km) and 109 `χ` nodes (halving the
step to 0.25° on 88°–104.5° and inserting 104.125°), with `upper_air` defaulting to `us76_neff`. `meta.json` records the
resolved grid; as under *Calculation boundary*, the extended top adds −15° to stopping/acceleration monitors and records
−18°.

`states_v2.json` has no `density` block. The script below writes a standalone copy of its 64 states with `density`
added (dropping `parent`, which referenced `states_v1.json`) and solves `clear_80`; passing `--density-profile usstd76
--ozone-profile usstd76 --rayleigh-column usstd` to `run_state` with the bundled states supplies the same block
without the copy:

```sh
python - <<'EOF'
import json, pathlib, sosfuse2
doc = json.loads((pathlib.Path(sosfuse2.__file__).parent / 'assets' / 'states_v2.json').read_text())
doc.pop('parent')
for state in doc['states']:
    state['density'] = {'density_profile': 'usstd76', 'ozone_profile': 'usstd76', 'rayleigh_column': 'usstd'}
pathlib.Path('states.json').write_text(json.dumps(doc, indent=1))
EOF
SOSFUSE2_ANDERSON_HISTORY=host SOSFUSE2_GROUND_SH_L=24 python -B -m sosfuse2.jobs.run_state --id clear_80 \
  --states states.json --settings-json settings.json --backend cupy --work-root ./work
```

Both environment variables are separate from `settings.json` (`docs/ENVIRONMENT.md`). `SOSFUSE2_ANDERSON_HISTORY=host`
stores Anderson history on the host unless, outside `SOSFUSE2_DETERMINISTIC=1`, the first evaluation of a CUDA solve
finds sufficient free device memory beyond the warm transport reserve, in which case rings remain on the device
(`timings[i].anderson_ring` records `device-sources` or `device`). Admission estimates are unchanged; eligible CUDA
solves copy one wavelength's history at a time to the device for inner products and mixing. `SOSFUSE2_GROUND_SH_L=24`
sets the ground-convolution spherical-harmonic order (off by default; affects only states with nonzero albedo).

Invalid combinations stop with these errors:

| case | error |
|---|---|
| `top_km` above 80 for a state that is not made of homogeneous shells and has no `density` block (from the states file, the three density options, or a saved source file via `outputs/radiance_table`), or has a `density_profile` other than `usstd76` or a tabulated external profile | `E_SETTINGS_TOP` |
| homogeneous shells whose last boundary is not `top_km`, or, with a valid extended top (`top_km` above 80), `upper_air` set to `vacuum` | `E_LAYERS_TOP` |
| `top_km` above 80 with the reduced grid (`--reduced`) | `E_SETTINGS_TOP` |
| `nr` or `nchi` given with a value other than the counts above | `E_SETTINGS_GRID` |
| `SOSFUSE2_KSPLIT=2` or `3` with `L` above 16 | `E_KSPLIT_FLAGS` |
| `SOSFUSE2_GROUND_SH_L` set to a nonzero order for a state with an enabled `troposphere_phase` block or without an enabled stratospheric layer of nonzero optical depth | `E_GROUND_SH_PHASE` |
| a wavelength that has not converged within the evaluation limit | `E_NOT_CONVERGED` |
| a NaN or infinite value in a stopping box of the convergence monitor, before or after an evaluation (recorded boxes of the extended top, at −18°, are not checked) | `E_NONFINITE_OBSERVER` |

With `L > 16` and `SOSFUSE2_KSPLIT` unset, the solver uses the unsplit kernel (`ksplit_effective` = 0 in `meta.json`).
The grid settings in `settings.json` can also be used alone (`top_km > 80` still requires the `density` block or the
three density options, or shells that end at `top_km`). The queue runner
`python -B -m sosfuse2.jobs.pipeline` accepts `--settings-json`, and its workers inherit both environment variables.

Verify that a run applied the requested configuration by checking `meta.json`:

| requested | entry in `meta.json` |
|---|---|
| `top_km`, upper air, height and `χ` grids | `settings.nr`, `settings.nchi`, `grid`, and for `top_km > 80` `settings.top_km` and `settings.upper_air` |
| `L` | `settings.L` and `solve_grid.L` |
| `anderson_tol` | `settings.anderson_tol` and `anderson_tol` |
| `SOSFUSE2_ANDERSON_HISTORY=host` | `timings[i].anderson_history` and `timings[i].anderson_ring` per chunk |
| `SOSFUSE2_GROUND_SH_L` | `settings.kernel.ground_sh.order` and `timings[i].ground_sh_order` per chunk (0 when unused or on NumPy, which convolves the ground exactly) |
| density block | `density` |

Any mismatch means the requested configuration was not executed. Because non-convergence stops with `E_NOT_CONVERGED`,
every written table converged at the recorded tolerance. Two kernel-path adaptations leave the fields above unchanged
and are logged separately: unsplit execution (`ksplit.reason` set to `sh_order_gt_16` for `L > 16` or
`state_minimum_exceeds_solo_budget` when split records exceed device memory) and multi-launch splitting under device
time limits (`kernel.launch`). See `docs/ENVIRONMENT.md` for all `ksplit` reasons and device profiles.

## Spectral treatment and colour

The default spectral grid has 45 bands over 360–830 nm: 40 uniform 11.75 nm bands with five bands halved (489.25–501,
512.75–524.5, 524.5–536.25, 559.75–571.5 and 642–653.75 nm). The solver runs at each band centre using band-averaged
solar irradiance and band-averaged O₃, NO₂ and O₄ cross sections from the 0.1 nm fine grid, while Rayleigh coefficients,
aerosol Ångström scaling and Mie tables are evaluated directly at band centres.

Solar spectral irradiance comes from Total and Spectral Solar Irradiance Sensor 1 (TSIS-1) Hybrid Solar Reference
Spectrum (HSRS) version 2 (Coddington et al. 2021, 2023), scaled by 0.999061 across all wavelengths to TSIS-1 total
solar irradiance (recorded in `spectra_fine.json`), converted from vacuum to standard-air wavelengths via Ciddor (1996)
with the spectral-density Jacobian `dλ_vac / dλ_air`, and averaged into 0.1 nm air-wavelength cells. Ozone cross
sections undergo the same vacuum-to-air wavelength conversion without the `dλ_vac / dλ_air` Jacobian (cross sections are
per molecule, not per unit wavelength) and are interpolated onto the 0.1 nm air grid. No Earth–Sun distance correction
is applied. The legacy 15-band grid interpolates solar irradiance and ozone cross sections from the 48-wavelength table
in `assets/spectra.json`.

To convert spectral tables to colour, `sosfuse2.atmosphere.spectral.table_weights` returns weights for International
Commission on Illumination (CIE) 1931 2° tristimulus channels (`X`, `Y`, `Z`; CIE 2019a) and CIE 1951 scotopic luminous
efficiency `V′` (`S′`; CIE 2019b). Assuming radiance-to-irradiance ratio is constant across each band `i` with radiance
`L_i`,

$$
X_c = \sum_i w_{ic}\,L_i,\qquad w_{ic} = \frac{K}{E_i}\int_{\mathrm{band}\ i}\bar c(\lambda)\,E_\odot(\lambda)\,\mathrm{d}\lambda
$$

where `X_c` is the channel value (`c ∈ {X, Y, Z, S′}`), `c̄(λ)` is the observer weighting function, `E_⊙(λ)` is the fine
solar spectrum, `E_i` is the solver's solar irradiance for band `i` (band mean, or point value in `point` mode), and
`K` is 683 lm W⁻¹ for `X`, `Y`, `Z` and 1700 lm W⁻¹ for `S′`. Outside the legacy grid, the integral is exact for
piecewise-linear observer functions and solar spectra; legacy 15-band tables retain trapezoidal integration over band
edges and integer wavelengths with `E_i` interpolated at band centres.

Preview Portable Network Graphics (PNG) files (`preview_m03.png`, `preview_m06.png`) use a separate 15-band red–green–blue
(RGB) weight set interpolated to band centres and scaled by each band width (`bin_edges_nm`) relative to the 31.33 nm
reference band width. Single-wavelength tables produce monochrome previews.

## Processes not modelled

- Absorbers beyond O₃, NO₂ and O₄: no water vapour, no monomer O₂ lines and no O₂–O₂ A- or B-band CIA.
- Temperature dependence of NO₂ and O₄ cross sections, NO₂ photochemistry and twilight variation; the NO₂ vertical shape
  is fixed with only its column configurable.
- Circular polarisation, and linear polarisation by aerosols beyond the approximation of `--polarization-model preserving`.
- Refraction along paths between scattering points and from the ground to a scattering point, and finite solar disc size.
- Wavelength dependence of the Rayleigh phase depolarisation factor (included in the cross section via the King factor
  only).
- Wavelength dependence of aerosol single-scattering albedo, Henyey–Greenstein asymmetry parameter (unless a Mie table is
  enabled) and surface albedo.
- Clouds, moonlight, airglow, artificial light and inelastic scattering. Airglow, zodiacal light and faint starlight can
  be added afterwards via `sosfuse2.nightsky` (`docs/NIGHT_SKY.md`); radiance tables omit them.
- Horizontal atmospheric inhomogeneity, terrain elevation and Earth–Sun distance variation.
