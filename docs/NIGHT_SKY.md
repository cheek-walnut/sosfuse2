# Night-sky components

Radiance tables store scattered sunlight only. Below roughly −12° solar elevation, natural night-sky emission becomes
comparable to scattered twilight. `sosfuse2.nightsky` computes three post-processing components—airglow, zodiacal light
and faint starlight—in table units (W m⁻² sr⁻¹ nm⁻¹) for one Coordinated Universal Time (UTC) instant, geographic site
and viewing direction. Neither the solver nor the table writer calls it, and radiance tables remain unchanged.

```python
from datetime import datetime, timezone
from sosfuse2.nightsky import Site, night_sky, band_average, luminance

site = Site(latitude_deg=-24.627, longitude_deg=-70.404, height_km=2.635)
sky = night_sky(datetime(2005, 3, 10, 4, 30, tzinfo=timezone.utc), site, altitude_deg=90.0, azimuth_deg=0.0)
sky.airglow, sky.zodiacal, sky.starlight, sky.total     # on sky.wavelength_nm
luminance(sky.wavelength_nm, sky.total)                 # cd m⁻²
bin_edges = [548.0, 559.75, 571.5]                      # nm, the edges of two bands
band_average(sky.wavelength_nm, sky.total, bin_edges)   # mean radiance in each band
```

These components do not share table symmetry axes: zodiacal light is asymmetric across the solar meridian, starlight is
fixed in galactic coordinates, and airglow depends on season, local time and solar activity.

## Wavelength grid and emission lines

All components are evaluated on standard-air wavelengths from 360 to 830 nm at 0.02 nm spacing. Because airglow is
dominated by narrow lines—the 557.7 nm atomic oxygen line supplies about one-fifth of Cerro Paranal V-band brightness
(Patat 2008)—each line enters its nearest grid cell as integrated radiance divided by 0.02 nm, conserving line energy
under grid integrals (`band_average`, `luminance`, `magnitude`). Point-sampling cannot represent a band: for the airglow
spectrum of the example above (zenith, 2005-03-10 04:30 UTC), sampling the centres of the 45 default spectral bands
(`docs/MODEL.md`, *Spectral treatment and colour*; 5.875 to 11.75 nm wide) loses 26 % of luminance, and the band
containing 557.7 nm (548.0–559.75 nm) has a mean 5.4× its centre value. With 45 equal-width bands (10.44 nm) the
figures are 43 % and 6.0×. Other nights change them; zenith spectra on four more nights through the year give 18–24 % and
3.8–5.3× for the default bands. Table colour weights assume solar spectral shape within bands and
do not apply; integrate night-sky colour and photometry directly on the 0.02 nm grid.

## Airglow

Emission uses Paranal Airglow Line And Continuum Emission (PALACE) v1.0 (Noll et al. 2025), a spectrograph-based
climatology for Cerro Paranal covering 11 641 lines and three continua over 360–830 nm in 23 variability classes. Each
class tabulates relative intensity across 12 months and 12 local mean solar time bins plus a linear dependence on 10.7 cm
solar radio flux `F10.7` in solar flux units (`1 sfu = 10⁻²² W m⁻² Hz⁻¹`):

    intensity = reference × relative intensity(month, hour) × [1 + effect(month, hour) × (F10.7 − 100 sfu) / 100 sfu]

`climatology='hour'` selects the month–hour bin, `'night'` the night-weighted monthly mean and `'year'` the annual mean.
Where the linear solar-cycle fit turns negative, the class is clamped to zero. In the night bins of the model this
happens only below 76 sfu or above 187 sfu, and only four classes reach zero between 50 and 300 sfu.
Emitting layers sit at altitude `H` (81–97 km in the mesopause; 250–300 km in the thermosphere, e.g., 630 nm atomic
oxygen; hydrogen lines have no layer factor). For zenith distance `z` and site altitude `h`, the thin-layer path factor
is

    [1 − ((R_E + h) / (R_E + H))² sin² z]^(−1/2),    R_E = 6371 km.

Below the emitting layers, molecular absorption raises the Cerro Paranal zenith reference transmission (at 2.5 mm
precipitable water) to the relative optical air mass `X` (Rozenberg 1966), scaling its water-vapour optical depth by the
requested water column (removing nearly all O₂ A-band emission near 762 nm). Net scattering extinction and in-scattering
follow the empirical fit of Noll et al. (2012):

    transmission = exp[−X (f_R τ_R + f_M τ_M)],
    X = [cos z + 0.025 exp(−11 cos z)]⁻¹,
    f_R = 1.669 log₁₀ X_layer − 0.146,   f_M = 1.732 log₁₀ X_layer − 0.318,   X_layer = (1 − 0.972 sin² z)^(−1/2),

fitted for `z ≤ 60°` and `λ > 400 nm` (reproducing their scattering model within ~1 %). Near the zenith, negative `f_R`
and `f_M` represent net in-scattering from the brighter lower sky. Vertical Rayleigh optical depth follows Noll et al.
(2012, eq. 3)—a different law from the main solver (`docs/MODEL.md`):

    τ_R(λ) = (P / 1013.25 hPa) (0.00864 + 6.5 × 10⁻⁶ h) λ_µm^−(3.916 + 0.074 λ_µm + 0.050 / λ_µm),

where `P` is site pressure in hPa (`Site.pressure_hpa`), `h` is site altitude in km (`Site.height_km`) and `λ_µm` is
wavelength in µm. When `pressure_hpa` is omitted, `Site.pressure()` evaluates the tropospheric barometric formula
`1013.25 (1 − 2.25577 × 10⁻² h)^5.25588 hPa` (valid below 11 km; unphysical above ~44 km). Aerosol optical depth `τ_M`
is a power law above 400 nm and clamped constant below 400 nm, defaulting to Cerro Paranal values of 0.014 mag at 1 µm
and exponent −1.38 (Patat et al. 2011), configurable via `aerosol_mag_1um` and `aerosol_exponent`.

Atmosphere inputs are checked where they are used. `night_sky`, and `airglow` unless `atmosphere=False`, refuse a
non-finite or negative `water_mm` or `aerosol_mag_1um` and a non-finite `aerosol_exponent` with
`E_NIGHTSKY_ATMOSPHERE`; `airglow(..., atmosphere=False)` does not read them. `Site` refuses a non-finite or
non-positive `pressure_hpa` when it is created, with the same code. Zero water vapour, zero aerosol and a zero exponent
are valid, and without aerosol the exponent has no effect. With aerosol, a steep negative exponent (for example −50) can
give non-finite spectra; such values are not refused.

For the annual zenith night mean, this module reproduces the PALACE example spectrum within ~0.3 % across five intervals
between 360 and 750 nm and its luminance (1.3883 × 10⁻⁴ cd m⁻², the example integrated over 360–830 nm) within 0.1 %.

Limits:

- The scattering fit is applied over 360–400 nm, below its fitted wavelength range.
- Lines and continua were selected over 360–830 nm in vacuum, leaving the top 0.23 nm of the air grid without lines and
  holding the last continuum sample constant.
- The climatology describes Cerro Paranal (24.6° S); season, hour and 630 nm intensity vary with latitude.
- Individual nights vary by tens of per cent: Paranal observations span 40–750 R at 557.7 nm and 10–950 R at 630.0 nm
  (Patat 2008), where `1 R = 10¹⁰ / (4π) photons s⁻¹ m⁻² sr⁻¹` (rayleigh).
- Twilight enhancement (solar-resonant sodium scattering and photochemical 630 nm emission, up to ~10× night levels) is
  omitted; near-twilight hours extrapolate the night climatology.
- Reference molecular absorption corresponds to Cerro Paranal's elevation; `Site.pressure()`'s default barometric
  formula applies only below 11 km; the scattering fit exceeds its fitted range for `z > 60°`, and `z ≥ 90°` is
  rejected.

## Zodiacal light

Extra-atmospheric 500 nm brightness is bilinearly interpolated from Table 17 of Leinert et al. (1998) over solar
ecliptic longitude difference `|Δλ|` and ecliptic latitude `|β|`, with stated uncertainties of 10–15 S10 units where faint
and 5–10 % where bright (`1 S10` equals one tenth-magnitude solar-colour star per square degree, `6.61 × 10⁻¹²` of solar
spectral irradiance per steradian, or `1.28 × 10⁻¹¹ W m⁻² sr⁻¹ nm⁻¹` at 500 nm). Eight cells nearest the Sun (`|Δλ| ≤ 10°`
and `|β| ≤ 10°`, excluding `(10°, 10°)`) have no tabulated value; bilinear interpolation therefore raises
`E_NIGHTSKY_ZODIACAL_RANGE` whenever `|Δλ| < 10°` with `|β| < 15°`, or `10° ≤ |Δλ| < 15°` with `|β| < 10°` (directions
at `|Δλ| = 15°` use finite table entries and do not raise). The spectrum scales the package solar spectrum to the 500 nm
table value (mean over 495–505 nm) and multiplies by the reddening factor of Leinert et al. (1998, eq. 22),

    1 + s log₁₀(λ / 500 nm),

with `s = 1.2` (`< 500 nm`) and `0.8` (`> 500 nm`) at solar elongation `≤ 30°`, `0.9` and `0.6` at `≥ 90°`, and linear
interpolation between. Solar ecliptic latitude is set to zero, and seasonal variation (~10 % at high ecliptic latitude)
is omitted.

Atmospheric attenuation uses the same reference molecular absorption and the brightness-dependent scattering fractions of
Noll et al. (2012, eqs. 19–20), fitted for Sun below −18° and `z ≤ 70°` (extrapolated outside that range during twilight
or near bright horizon zodiacal light).

## Faint starlight

Excluding resolved stars leaves unresolved Galactic stars and diffuse Galactic light, modelled by the La Palma
empirical term (Benn & Ellison 1998; Skillen 2002, eq. 3):

    100 exp(−|b| / 10°)  S10(V) units,

where `b` is galactic latitude, using the solar spectrum and the zodiacal atmospheric transmission model (fainter
directions below the zodiacal table minimum reuse the minimum's scattering fractions). This broadband approximation
ignores starlight reddening and does not replace catalogue-integrated starlight for wide-field imaging.

## Coordinates

Time and sky transformations use low-precision formulas: solar ecliptic longitude accurate to a few hundredths of a
degree, with frames fixed at Julian epoch 2000.0 (J2000) without precession (~0.4° by 2030). Azimuth runs from north
through east, longitude is positive east, and the input direction is topocentric horizontal altitude and azimuth at the
site, without atmospheric refraction. `NightSky.geometry` records solar elevation, local mean solar time, ecliptic and
galactic coordinates, and the interpolated table values. Tables made with `observer_refraction` index the apparent
view elevation, which near the horizon lies about half a degree above the geometric altitude used here.

## Use with measured sky brightness

Empirical dark-sky means such as `V = 21.61 mag arcsec⁻²` at Cerro Paranal (Patat 2003) already include airglow,
zodiacal light and faint starlight; add either an empirical floor or these components to a radiance table, never both.
Moonlight, artificial light and resolved stars are excluded.

## References

- Benn, C. R., & Ellison, S. L. (1998). La Palma night-sky brightness. ING Technical Note 115.
- Leinert, C., et al. (1998). The 1997 reference of diffuse night sky brightness. Astron. Astrophys. Suppl. Ser., 127,
  1–99. https://doi.org/10.1051/aas:1998105
- Noll, S., et al. (2012). An atmospheric radiation model for Cerro Paranal. I. The optical spectral range. Astron.
  Astrophys., 543, A92. https://doi.org/10.1051/0004-6361/201219040
- Noll, S., et al. (2025). PALACE v1.0: Paranal Airglow Line And Continuum Emission model. Geosci. Model Dev., 18,
  4353–4398. https://doi.org/10.5194/gmd-18-4353-2025
- Patat, F. (2003). UBVRI night sky brightness during sunspot maximum at ESO-Paranal. Astron. Astrophys., 400,
  1183–1198. https://doi.org/10.1051/0004-6361:20030030
- Patat, F. (2008). The dancing sky: 6 years of night-sky observations at Cerro Paranal. Astron. Astrophys., 481,
  575–591. https://doi.org/10.1051/0004-6361:20079279
- Patat, F., et al. (2011). Optical atmospheric extinction over Cerro Paranal. Astron. Astrophys., 527, A91.
  https://doi.org/10.1051/0004-6361/201015537
- Rozenberg, G. V. (1966). Twilight: a study in atmospheric optics. Plenum Press.
- Skillen, I. (2002). The definition of dark, grey and bright time at ING. ING Technical Note 127.
