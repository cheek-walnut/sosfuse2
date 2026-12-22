"""Airglow, zodiacal light and faint starlight for one line of sight, at the ground.

Sources and fitted ranges are in `docs/NIGHT_SKY.md`. Wavelengths are air wavelengths in nm on a grid of 0.02 nm from
360 to 830 nm. Emission lines enter that grid as their integrated radiance divided by the grid step, so integrals over
the grid keep the line energy, while a single sample of the grid does not represent a band.
"""
import json
from datetime import timezone
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from ..atmosphere.air_wavelength import vacuum_to_air
from ..foundation import paths
from . import geometry as geo

GRID_START_NM, GRID_STEP_NM, GRID_SIZE = 360.0, 0.02, 23501
PLANCK_LIGHT = 6.62607015e-34 * 2.99792458e8      # J m
RAYLEIGH = 1e10 / (4.0 * np.pi)                    # photons s⁻¹ m⁻² sr⁻¹ per rayleigh
ARCSEC2_SR = (np.pi / 648000.0)**2
# One S10 unit: a star of V = 10 with the solar spectrum per square degree. With V☉ = −26.74 it is this fraction of the
# solar spectral irradiance per steradian (Leinert et al. 1998, section 2: 1.28e-8 W m⁻² sr⁻¹ µm⁻¹ at 500 nm).
S10_SOLAR = 10.0**(-0.4 * (10.0 + 26.74)) / (np.pi / 180.0)**2

# Zodiacal light at 500 nm outside the atmosphere, in 1e-8 W m⁻² sr⁻¹ µm⁻¹ (Leinert et al. 1998, Table 17). Rows are the
# difference in ecliptic longitude from the Sun, columns the ecliptic latitude. The eight cells nearest the Sun, for
# which the table gives no value, are NaN. The value at the ecliptic pole, 77, is 60 S10 units.
ZODIACAL_LONGITUDE_DEG = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180.])
ZODIACAL_LATITUDE_DEG = np.array([0, 5, 10, 15, 20, 25, 30, 45, 60, 75, 90.])
_N = np.nan
ZODIACAL_500NM = np.array([
    [_N, _N, _N, 3140, 1610, 985, 640, 275, 150, 100, 77],
    [_N, _N, _N, 2940, 1540, 945, 625, 271, 150, 100, 77],
    [_N, _N, 4740, 2470, 1370, 865, 590, 264, 148, 100, 77],
    [11500, 6780, 3440, 1860, 1110, 755, 525, 251, 146, 100, 77],
    [6400, 4480, 2410, 1410, 910, 635, 454, 237, 141, 99, 77],
    [3840, 2830, 1730, 1100, 749, 545, 410, 223, 136, 97, 77],
    [2480, 1870, 1220, 845, 615, 467, 365, 207, 131, 95, 77],
    [1650, 1270, 910, 680, 510, 397, 320, 193, 125, 93, 77],
    [1180, 940, 700, 530, 416, 338, 282, 179, 120, 92, 77],
    [910, 730, 555, 442, 356, 292, 250, 166, 116, 90, 77],
    [505, 442, 352, 292, 243, 209, 183, 134, 104, 86, 77],
    [338, 317, 269, 227, 196, 172, 151, 116, 93, 82, 77],
    [259, 251, 225, 193, 166, 147, 132, 104, 86, 79, 77],
    [212, 210, 197, 170, 150, 133, 119, 96, 82, 77, 77],
    [188, 186, 177, 154, 138, 125, 113, 90, 77, 74, 77],
    [179, 178, 166, 147, 134, 122, 110, 90, 77, 73, 77],
    [179, 178, 165, 148, 137, 127, 116, 96, 79, 72, 77],
    [196, 192, 179, 165, 151, 141, 131, 104, 82, 72, 77],
    [230, 212, 195, 178, 163, 148, 134, 105, 83, 72, 77],
])
# Colour of zodiacal light relative to the Sun, 1 + slope·log10(λ / 500 nm) (Leinert et al. 1998, eq. 22):
# (elongation, slope below 500 nm, slope above 500 nm), interpolated linearly in elongation between the two rows.
ZODIACAL_COLOUR = ((30.0, 1.2, 0.8), (90.0, 0.9, 0.6))


@dataclass(frozen=True)
class Site:
    """Observer position. Without a pressure, the standard-atmosphere pressure at the height is used."""
    latitude_deg: float
    longitude_deg: float
    height_km: float = 0.0
    pressure_hpa: float | None = None

    def __post_init__(self):
        if not (abs(self.latitude_deg) <= 90.0 and np.isfinite(self.longitude_deg) and np.isfinite(self.height_km)):
            raise ValueError(f'E_NIGHTSKY_SITE: latitude {self.latitude_deg}°, longitude {self.longitude_deg}°, height {self.height_km} km')
        if self.pressure_hpa is not None and not (np.isfinite(self.pressure_hpa) and self.pressure_hpa > 0.0):
            raise ValueError(f'E_NIGHTSKY_ATMOSPHERE: pressure {self.pressure_hpa} hPa')

    def pressure(self):
        if self.pressure_hpa is not None:
            return self.pressure_hpa
        return 1013.25 * (1.0 - 2.25577e-2 * self.height_km)**5.25588


@dataclass(frozen=True)
class NightSky:
    """Spectral radiance of each component at the ground, W m⁻² sr⁻¹ nm⁻¹, and the geometry it was computed for."""
    wavelength_nm: np.ndarray
    airglow: np.ndarray
    zodiacal: np.ndarray
    starlight: np.ndarray
    geometry: dict = field(default_factory=dict)

    @property
    def total(self):
        return self.airglow + self.zodiacal + self.starlight


def grid():
    return GRID_START_NM + GRID_STEP_NM * np.arange(GRID_SIZE)


@lru_cache(maxsize=1)
def _airglow_asset():
    with np.load(paths.ASSETS / 'airglow_palace_v1.npz', allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


@lru_cache(maxsize=1)
def _solar():
    """Solar spectral irradiance on the grid (W m⁻² nm⁻¹) and its mean from 495 to 505 nm."""
    j = json.loads((paths.ASSETS / 'spectra_fine.json').read_text())
    w, e = np.asarray(j['wavelength_nm'], float), np.asarray(j['solar'], float)
    return np.interp(grid(), w, e), float(e[(w >= 495.0) & (w <= 505.0)].mean())


@lru_cache(maxsize=1)
def _photopic():
    j = json.loads((paths.ASSETS / 'lef_cie.json').read_text())
    return np.asarray(j['wavelength_nm'], float), np.asarray(j['V_photopic'], float), float(j['K_m'])


def class_factors(month=None, local_time_h=None, solar_flux_sfu=100.0):
    """Intensity factor of each variability class of the airglow model.

    `month` (1–12) and `local_time_h` (mean solar time, −6 to 6 around midnight) select one bin of the climatology;
    `None` averages over that axis with the night-time weights of the model.
    """
    a = _airglow_asset()
    if not np.isfinite(solar_flux_sfu):
        raise ValueError(f'E_NIGHTSKY_SOLAR_FLUX: {solar_flux_sfu}')
    # The linear solar-cycle term is a fit near the observed range of the flux; far outside it the factor is held at zero.
    cycle = 1.0 + a['solar_cycle_per_MJy'] * 0.01 * (solar_flux_sfu - float(a['reference_solar_flux_sfu']))
    factor = a['relative_intensity'] * np.maximum(cycle, 0.0)
    use = np.ones(a['month'].size, bool)
    if month is not None:
        if month not in range(1, 13):
            raise ValueError(f'E_NIGHTSKY_MONTH: {month}')
        use &= a['month'] == month
    if local_time_h is not None:
        if not np.isfinite(local_time_h):
            raise ValueError(f'E_NIGHTSKY_TIME: local time {local_time_h}')
        centres = np.unique(a['local_time_h'])
        use &= a['local_time_h'] == centres[np.argmin(np.abs(centres - local_time_h))]
    weight = a['night_weight'][use].astype(float)
    if weight.sum() == 0.0:      # a bin outside the night of the model: the tabulated values are an extrapolation
        weight = np.ones_like(weight)
    return (factor[:, use] * weight).sum(axis=1) / weight.sum()


def rayleigh_depth(wavelength_nm, pressure_hpa, height_km):
    """Vertical Rayleigh optical depth above the observer (Liou 2002, as used by Noll et al. 2012, eq. 3)."""
    um = np.asarray(wavelength_nm, float) / 1000.0
    return pressure_hpa / 1013.25 * (0.00864 + 6.5e-6 * height_km) * um**(-(3.916 + 0.074 * um + 0.050 / um))


def aerosol_depth(wavelength_nm, mag_at_1um=0.014, exponent=-1.38):
    """Vertical aerosol optical depth: a power law above 400 nm and constant below (Patat et al. 2011)."""
    um = np.maximum(np.asarray(wavelength_nm, float) / 1000.0, 0.4)
    if np.ndim(mag_at_1um) == 0 and mag_at_1um == 0:
        # No aerosol, whatever the exponent (um**exponent may overflow); a zero exponent keeps the broadcast shape.
        exponent = np.zeros_like(exponent, dtype=float)
    return 0.4 * np.log(10.0) * mag_at_1um * um**exponent


def _check_atmosphere(water_mm, aerosol_mag_1um, aerosol_exponent):
    """Refuse non-finite values and negative amounts with a reason. Only calls that use them check them (not airglow
    with atmosphere=False). Zero water, zero aerosol (with any finite exponent) and a zero exponent are allowed."""
    if not (np.isfinite(water_mm) and water_mm >= 0.0 and np.isfinite(aerosol_mag_1um) and aerosol_mag_1um >= 0.0
            and np.isfinite(aerosol_exponent)):
        raise ValueError(f'E_NIGHTSKY_ATMOSPHERE: water {water_mm} mm, aerosol {aerosol_mag_1um} mag at 1 µm, '
                         f'exponent {aerosol_exponent}')


def _absorption(transmission, water_fraction, zenith_deg, water_mm):
    a = _airglow_asset()
    reference = float(a['reference_water_mm'])
    return np.asarray(transmission, float)**((1.0 + (water_mm - reference) / reference * water_fraction) * geo.airmass(zenith_deg))


def airglow(zenith_deg, site, *, month=None, local_time_h=None, solar_flux_sfu=100.0, water_mm=2.5,
            aerosol_mag_1um=0.014, aerosol_exponent=-1.38, atmosphere=True):
    """Airglow radiance on the grid for a zenith distance below 90°.

    Emission follows the PALACE v1.0 climatology for Cerro Paranal. With `atmosphere=False` the result is the emission
    seen through the layer geometry only, without absorption and scattering below the layers.
    """
    if not 0.0 <= zenith_deg < 90.0:
        raise ValueError(f'E_NIGHTSKY_ZENITH: {zenith_deg}')
    if atmosphere:
        _check_atmosphere(water_mm, aerosol_mag_1um, aerosol_exponent)
    a = _airglow_asset()
    wl = grid()
    factors = class_factors(month, local_time_h, solar_flux_sfu)

    def scattering(lam_nm):
        # Net effect of scattering out of and into the line of sight for an extended emitting layer near 90 km
        # (Noll et al. 2012, eqs. 23–25).
        x_layer = np.log10(1.0 / np.sqrt(1.0 - 0.972 * np.sin(np.deg2rad(zenith_deg))**2))
        depth = ((1.669 * x_layer - 0.146) * rayleigh_depth(lam_nm, site.pressure(), site.height_km)
                 + (1.732 * x_layer - 0.318) * aerosol_depth(lam_nm, aerosol_mag_1um, aerosol_exponent))
        return np.exp(-depth * geo.airmass(zenith_deg))

    # Continuum components, tabulated on a regular vacuum-wavelength grid.
    vac = float(a['continuum_start_vacuum_nm']) + float(a['continuum_step_nm']) * np.arange(a['continuum_R_per_nm'].shape[1])
    air = vacuum_to_air(vac)
    scale = factors[a['continuum_class']] * geo.layer_factor(zenith_deg, a['continuum_layer_km'], site.height_km)
    continuum = (a['continuum_R_per_nm'] * scale[:, None]).sum(axis=0) * RAYLEIGH * PLANCK_LIGHT / (vac * 1e-9)
    if atmosphere:
        continuum = continuum * _absorption(a['continuum_transmission'], a['continuum_water_fraction'], zenith_deg, water_mm)
    out = np.interp(wl, air, continuum)
    if atmosphere:
        out = out * scattering(wl)

    # Lines: integrated radiance placed in the nearest grid cell.
    lvac = a['line_wavelength_vacuum_nm']
    lair = vacuum_to_air(lvac)
    area = (a['line_intensity_R'] * factors[a['line_class']] * geo.layer_factor(zenith_deg, a['line_layer_km'], site.height_km)
            * RAYLEIGH * PLANCK_LIGHT / (lvac * 1e-9))
    if atmosphere:
        area = area * _absorption(a['line_transmission'], a['line_water_fraction'], zenith_deg, water_mm) * scattering(lair)
    cell = np.rint((lair - GRID_START_NM) / GRID_STEP_NM).astype(int)
    inside = (cell >= 0) & (cell < GRID_SIZE)
    np.add.at(out, cell[inside], area[inside] / GRID_STEP_NM)
    return out


def zodiacal_500nm(longitude_from_sun_deg, latitude_deg):
    """Zodiacal light at 500 nm outside the atmosphere, in 1e-8 W m⁻² sr⁻¹ µm⁻¹, by bilinear interpolation."""
    x = abs((longitude_from_sun_deg + 180.0) % 360.0 - 180.0)
    y = abs(latitude_deg)
    if not (np.isfinite(x) and y <= 90.0):
        raise ValueError(f'E_NIGHTSKY_ZODIACAL_RANGE: longitude difference {x}°, latitude {y}°')
    i = min(np.searchsorted(ZODIACAL_LONGITUDE_DEG, x, side='right') - 1, ZODIACAL_LONGITUDE_DEG.size - 2)
    j = min(np.searchsorted(ZODIACAL_LATITUDE_DEG, y, side='right') - 1, ZODIACAL_LATITUDE_DEG.size - 2)
    u = (x - ZODIACAL_LONGITUDE_DEG[i]) / (ZODIACAL_LONGITUDE_DEG[i+1] - ZODIACAL_LONGITUDE_DEG[i])
    v = (y - ZODIACAL_LATITUDE_DEG[j]) / (ZODIACAL_LATITUDE_DEG[j+1] - ZODIACAL_LATITUDE_DEG[j])
    corners = ZODIACAL_500NM[i:i+2, j:j+2]
    weights = np.array([[(1 - u) * (1 - v), (1 - u) * v], [u * (1 - v), u * v]])
    used = weights > 0.0
    if np.isnan(corners[used]).any():
        raise ValueError(f'E_NIGHTSKY_ZODIACAL_RANGE: no tabulated value at longitude difference {x:.2f}°, latitude {y:.2f}°')
    return float((corners[used] * weights[used]).sum())


def _diffuse_extinction(intensity_500nm, zenith_deg, site, water_mm, aerosol_mag_1um, aerosol_exponent):
    """Transmission of light from outside the atmosphere with a smooth distribution over the sky.

    Scattering into the line of sight offsets part of the scattering out of it. The effective fractions of the Rayleigh
    and aerosol optical depths depend on the brightness of the viewed direction (Noll et al. 2012, eqs. 19–20, fitted
    for zodiacal light, zenith distances up to 70° and the Sun below −18°). Below the faintest value of the zodiacal
    table the fractions of that value are used; the fit has no data there and its extrapolation grows without bound.
    Molecular absorption uses the reference transmission of the airglow model.
    """
    a = _airglow_asset()
    wl = grid()
    x = np.log10(max(intensity_500nm, float(np.nanmin(ZODIACAL_500NM))))
    rayleigh = 1.407 * x - 2.692 if x <= 2.244 else 0.527 * x - 0.715
    aerosol = 1.309 * x - 2.598 if x <= 2.255 else 0.468 * x - 0.702
    depth = rayleigh * rayleigh_depth(wl, site.pressure(), site.height_km) + aerosol * aerosol_depth(wl, aerosol_mag_1um, aerosol_exponent)
    vac = float(a['continuum_start_vacuum_nm']) + float(a['continuum_step_nm']) * np.arange(a['continuum_transmission'].size)
    absorbed = np.interp(wl, vacuum_to_air(vac), _absorption(a['continuum_transmission'], a['continuum_water_fraction'], zenith_deg, water_mm))
    return np.exp(-depth * geo.airmass(zenith_deg)) * absorbed


def zodiacal(longitude_from_sun_deg, latitude_deg):
    """Zodiacal light on the grid outside the atmosphere, W m⁻² sr⁻¹ nm⁻¹, and its 500 nm table value."""
    table = zodiacal_500nm(longitude_from_sun_deg, latitude_deg)
    solar, solar_500 = _solar()
    elongation = np.rad2deg(np.arccos(np.clip(np.cos(np.deg2rad(latitude_deg)) * np.cos(np.deg2rad(longitude_from_sun_deg)), -1, 1)))
    (e0, blue0, red0), (e1, blue1, red1) = ZODIACAL_COLOUR
    t = np.clip((elongation - e0) / (e1 - e0), 0.0, 1.0)
    wl = grid()
    slope = np.where(wl < 500.0, blue0 + t * (blue1 - blue0), red0 + t * (red1 - red0))
    return table * 1e-11 * solar / solar_500 * (1.0 + slope * np.log10(wl / 500.0)), table


def starlight_s10(galactic_latitude_deg):
    """Unresolved starlight and starlight scattered by interstellar dust between the resolved stars, in S10(V) units.

    Empirical term of Benn & Ellison (1998) as used by Skillen (2002, eq. 3). It describes the background that a
    photometric sky measurement keeps after the stars are excluded, not the integrated light of all stars.
    """
    return 100.0 * np.exp(-abs(galactic_latitude_deg) / 10.0)


def night_sky(utc, site, altitude_deg, azimuth_deg, *, solar_flux_sfu=100.0, water_mm=2.5, climatology='hour',
              aerosol_mag_1um=0.014, aerosol_exponent=-1.38):
    """Night-sky components for one time, place and geometric (unrefracted) direction.

    `climatology` selects the airglow bin: 'hour' uses the month and the local mean solar time, 'night' the mean of the
    month and 'year' the annual mean. The airglow climatology describes Cerro Paranal at night; at other sites and
    during twilight it is an estimate (`docs/NIGHT_SKY.md`).
    """
    if climatology not in ('hour', 'night', 'year'):
        raise ValueError(f'E_NIGHTSKY_CLIMATOLOGY: {climatology}')
    if not (np.isfinite(altitude_deg) and np.isfinite(azimuth_deg)):
        raise ValueError(f'E_NIGHTSKY_DIRECTION: altitude {altitude_deg}°, azimuth {azimuth_deg}°')
    zenith = 90.0 - altitude_deg
    jd = geo.julian_date(utc)
    sidereal = geo.sidereal_time(jd, site.longitude_deg)
    ra, dec = geo.horizontal_to_equatorial(altitude_deg, azimuth_deg, site.latitude_deg, sidereal)
    lam, beta = geo.equatorial_to_ecliptic(ra, dec)
    sun = geo.sun_ecliptic_longitude(jd)
    _, galactic_latitude = geo.equatorial_to_galactic(ra, dec)
    sun_altitude, _ = geo.equatorial_to_horizontal(*geo.ecliptic_to_equatorial(sun, 0.0), site.latitude_deg, sidereal)
    local_time = geo.mean_solar_time(utc, site.longitude_deg)

    kw: dict[str, Any] = dict(aerosol_mag_1um=aerosol_mag_1um, aerosol_exponent=aerosol_exponent)
    month = None if climatology == 'year' else utc.astimezone(timezone.utc).month
    glow = airglow(zenith, site, month=month, local_time_h=local_time if climatology == 'hour' else None,
                   solar_flux_sfu=solar_flux_sfu, water_mm=water_mm, **kw)

    zodi, zodi_500 = zodiacal(lam - sun, beta)
    zodi = zodi * _diffuse_extinction(zodi_500, zenith, site, water_mm, **kw)

    stars_s10 = starlight_s10(galactic_latitude)
    solar, _ = _solar()
    stars = stars_s10 * S10_SOLAR * solar * _diffuse_extinction(stars_s10 * 1.28, zenith, site, water_mm, **kw)

    info = dict(solar_elevation_deg=sun_altitude, local_mean_solar_time_h=local_time, zenith_deg=zenith,
                ecliptic_latitude_deg=beta, ecliptic_longitude_from_sun_deg=(lam - sun + 180.0) % 360.0 - 180.0,
                galactic_latitude_deg=galactic_latitude, zodiacal_500nm=zodi_500, starlight_s10=stars_s10)
    return NightSky(grid(), glow, zodi, stars, info)


def _cumulative(wavelength_nm, y):
    w, y = np.asarray(wavelength_nm, float), np.asarray(y, float)
    return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(w))])


def band_average(wavelength_nm, radiance, edges_nm):
    """Mean radiance in each band between consecutive edges, keeping the integral over the fine grid."""
    w, y = np.asarray(wavelength_nm, float), np.asarray(radiance, float)
    edges = np.asarray(edges_nm, float)
    cum = _cumulative(w, y)
    clamped = np.clip(edges, w[0], w[-1])
    idx = np.clip(np.searchsorted(w, clamped, side='right') - 1, 0, len(w) - 2)
    y_at = np.interp(clamped, w, y)
    at_edges = np.where(edges >= w[-1], cum[-1], cum[idx] + 0.5 * (y[idx] + y_at) * (clamped - w[idx]))
    return np.diff(at_edges) / np.diff(edges)


def luminance(wavelength_nm, radiance):
    """Photopic luminance in cd m⁻²."""
    w, v, k_m = _photopic()
    return k_m * _cumulative(wavelength_nm, radiance * np.interp(wavelength_nm, w, v, left=0.0, right=0.0))[-1]


def magnitude(wavelength_nm, radiance, response_wavelength_nm, response, zero_flux, photon_counting=True):
    """Surface brightness in mag arcsec⁻² for a passband.

    `zero_flux` is the band-averaged spectral irradiance of magnitude zero in W m⁻² nm⁻¹, averaged with the same weight
    as used here: the response times the wavelength for a photon-counting response, the response alone otherwise.
    """
    s = np.interp(wavelength_nm, response_wavelength_nm, response, left=0.0, right=0.0)
    if photon_counting:
        s = s * np.asarray(wavelength_nm, float)
    mean = _cumulative(wavelength_nm, radiance * s)[-1] / _cumulative(wavelength_nm, s)[-1]
    return -2.5 * np.log10(mean * ARCSEC2_SR / zero_flux)
