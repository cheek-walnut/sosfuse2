# Night-sky components

The radiance tables hold sunlight scattered in the atmosphere. A measured sky also contains light from other sources,
and below a solar elevation of about −12° that light is no longer small beside the table values. `sosfuse2.nightsky`
computes three such components for one time, place and line of sight, in the unit of the tables (W m⁻² sr⁻¹ nm⁻¹), so
that they can be added to a table value. It is a post-processing step. The solver and the table code do not use it,
and the tables themselves are unchanged.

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

The components do not share the axes of a table. Zodiacal light differs between the two sides of the Sun, starlight is
fixed in galactic coordinates and turns with the sky, and airglow follows the season, the hour and solar activity.
They are therefore a function of time, place and direction and not a column of the table.

## Wavelength grid and emission lines

All components are returned on air wavelengths from 360 to 830 nm in steps of 0.02 nm. Airglow consists largely of
narrow lines: the oxygen line at 557.7 nm alone carries about a fifth of the V-band night-sky brightness at Cerro
Paranal (Patat 2008). A line enters the grid as its integrated radiance divided by the grid step, in the cell nearest
to its wavelength. Integrals over the grid, such as `band_average`, `luminance` and `magnitude`, therefore keep the
line energy. A single sample does not represent a band: in an airglow spectrum at a resolving power of 1000, sampling
the centres of 45 bands of equal width loses 26 % of the luminance, and the band that contains the 557.7 nm line has a
mean 5.2 times its centre value. The colour weights of the tables assume the solar spectral shape inside a band and do not apply to a
line spectrum; colour and photometric quantities of the night-sky components should be integrated from the fine grid.

## Airglow

Emission comes from PALACE v1.0 (Noll et al. 2025), a climatology of airglow lines and continua for Cerro Paranal built
from spectrograph data. The bundled data cover 11 641 lines and three continuum components between 360 and 830 nm, in 23
variability classes. For each class the model tabulates the intensity relative to the reference in 12 months and 12
hours of local mean solar time, and its change with the solar radio flux at 10.7 cm:

    intensity = reference × relative intensity(month, hour) × [1 + effect(month, hour) × (F10.7 − 100 sfu) / 100 sfu]

`climatology='hour'` uses the bin of the month and hour, `'night'` the night-weighted mean of the month and `'year'` the
annual mean. The linear solar-cycle term is a fit over the observed range of the flux; where it would turn a class
negative, below about 70 sfu or above about 250 sfu, that class is set to zero. The lines and continuum components
have an emission height (81 to 97 km for the mesopause emissions, 250 to 300 km for the thermospheric ones such as
atomic oxygen at 630 nm); the few hydrogen lines have none and get no layer factor. The path through a thin layer at height `H` seen at
zenith distance `z` from an observer at height `h` is longer than the vertical path by

    [1 − ((R + h) / (R + H))² sin² z]^(−1/2),    R = 6371 km.

Below the layers the light is absorbed and scattered. Absorption uses the reference transmission of the model, given
for each line and continuum sample at the zenith of Cerro Paranal and 2.5 mm of precipitable water, raised to the power
of the air mass (Rozenberg 1966) and, for the water-vapour part of the optical depth, scaled by the water column. It
removes nearly all of the O₂ A-band emission near 762 nm. Scattering removes light from the line of sight and brings
light in from the rest of the layer. Noll et al. (2012) fitted the net effect as fractions of the Rayleigh and aerosol
optical depths that depend on the layer geometry,

    transmission = exp[−X (f_R τ_R + f_M τ_M)],
    f_R = 1.669 log₁₀ X_layer − 0.146,   f_M = 1.732 log₁₀ X_layer − 0.318,   X_layer = (1 − 0.972 sin² z)^(−1/2),

for zenith distances up to 60° and wavelengths above 400 nm, where it reproduced their scattering calculation to about
1 %. At the zenith the fractions are negative, so that scattering adds light: more enters from the brighter low sky
than leaves. `τ_R` follows the pressure of the site and `τ_M` is a power law in wavelength with the Paranal values as
defaults (0.014 mag at 1 µm, exponent −1.38); both can be set.

For the annual night mean at the zenith, the module reproduces the example spectrum distributed with PALACE to about
0.3 % in five intervals between 360 and 750 nm, and its luminance, 1.39 × 10⁻⁴ cd m⁻², to 0.1 %.

Limits:

- The scattering fit is applied over the whole grid, including 360 to 400 nm, below the wavelengths for which it was
  made.
- The line list and the continuum were selected between 360 and 830 nm in vacuum. On the air-wavelength grid the last
  0.23 nm below 830 nm therefore has no lines and repeats the last continuum value.
- The climatology describes Cerro Paranal (24.6° S). Season, hour and the strength of the 630 nm emission differ with
  latitude; at another site the result is an estimate.
- Single nights differ from the climatology by tens of per cent. Observed ranges at Cerro Paranal are 40 to 750 R for
  the 557.7 nm line and 10 to 950 R for the 630.0 nm line (Patat 2008).
- Twilight enhancement is not included. Resonant scattering of sunlight by sodium and the photochemical sources of the
  630 nm line can exceed the night values by a factor of ten while the Sun still lights the layers. The hours next to
  twilight are an extrapolation of the night climatology.
- The reference transmission belongs to the height of Cerro Paranal. The scattering fit is outside its fitted range
  beyond a zenith distance of 60°, and the function refuses 90° and more.

## Zodiacal light

The brightness at 500 nm outside the atmosphere comes from Table 17 of Leinert et al. (1998), tabulated against the
difference in ecliptic longitude from the Sun and the ecliptic latitude, and is interpolated bilinearly. The stated
uncertainty of that table is 10 to 15 S10 units where the light is faint and 5 to 10 % where it is bright. The table has
no values in the eight cells nearest the Sun (longitude difference up to 10° with latitude up to 10°, except the cell at
10° and 10°). Interpolation needs the neighbouring cells, so a direction with a longitude difference below 10° and a
latitude below 15°, or a longitude difference from 10° to 15° and a latitude below 10°, raises
`E_NIGHTSKY_ZODIACAL_RANGE`. The
spectrum is the solar spectrum of this package scaled to the table value at 500 nm (mean from 495 to 505 nm) and
multiplied by the colour factor of Leinert et al. (eq. 22),

    1 + s log₁₀(λ / 500 nm),

with `s` = 1.2 below and 0.8 above 500 nm at an elongation of 30° or less, 0.9 and 0.6 at 90° or more, and a linear
change between. The ecliptic latitude of the Sun is taken as zero and the seasonal change of the table values (about
10 % at high ecliptic latitude) is not applied.

In the atmosphere the light is treated like the airglow: molecular absorption from the same reference transmission,
and effective fractions of the scattering optical depths that Noll et al. (2012, eqs. 19–20) fitted against the
brightness of the viewed direction, with a Sun below −18° and zenith distances up to 70°. In twilight and toward the
bright zodiacal light near the horizon the fit is used outside that range.

## Faint starlight

Photometric measurements of the sky background exclude the resolved stars. What remains of the Galaxy is the light of
faint unresolved stars and starlight scattered by interstellar dust. The module uses the empirical term of the La Palma
sky-brightness formula (Benn & Ellison 1998; Skillen 2002, eq. 3),

    100 exp(−|b| / 10°)  S10(V) units,

with the galactic latitude `b`, the solar spectrum, and the same treatment in the atmosphere as zodiacal light. The
scattering fit was made for zodiacal light and has no data below the faintest value of that table; fainter light, which
is most of this term, uses the fractions of that value. One
S10 unit is a tenth-magnitude star of solar colour per square degree, 6.61 × 10⁻¹² of the solar spectral irradiance
per steradian (1.28 × 10⁻¹¹ W m⁻² sr⁻¹ nm⁻¹ at 500 nm). This term is small away from the Milky Way and is a broadband
estimate, without the redder colour of starlight. It is not the integrated light of all stars, which a wide field of
view or a rendered sky would need from a star catalogue.

## Coordinates

Time and coordinate conversions use low-precision formulas: the Sun's longitude to a few hundredths of a degree and
frames fixed at J2000 without precession (about 0.4° by 2030). Azimuth is measured from north through east, longitude
is positive to the east, and the direction is the apparent one. `NightSky.geometry` reports the solar elevation, the
local mean solar time, the ecliptic and galactic coordinates of the line of sight and the table values that were used.

## Use with measured sky brightness

A measured dark-sky mean such as V = 21.61 mag arcsec⁻² at Cerro Paranal (Patat 2003) already contains all of these
components. A comparison should add either that mean or the components computed here to a table value, not both.
Moonlight, artificial light and the light of resolved stars are not part of this module.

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
