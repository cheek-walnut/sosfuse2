"""Time and sky coordinates for the night-sky components.

Low-precision formulas, good to a few hundredths of a degree for the Sun and to the precession since J2000 (about
0.4° in 2030) for the frames. The night-sky components vary over degrees, so nothing more accurate is needed here.
Angles are in degrees. Azimuth is measured from north through east; longitude is positive to the east.
"""
from datetime import timezone

import numpy as np

OBLIQUITY_DEG = 23.4392911
# IAU 1958 galactic frame in J2000 coordinates: north galactic pole and the galactic longitude of the celestial pole.
NGP_RA_DEG, NGP_DEC_DEG, NCP_LONGITUDE_DEG = 192.85948, 27.12825, 122.93192
EARTH_RADIUS_KM = 6371.0


def _as_utc(utc):
    """The datetime in UTC. A tzinfo whose utcoffset() is None leaves the datetime naive, which astimezone() would
    read as the host's local time, so both cases stop."""
    if utc.utcoffset() is None:
        raise ValueError('E_NIGHTSKY_TIME: the datetime needs a time zone with a UTC offset')
    return utc.astimezone(timezone.utc)


def julian_date(utc):
    """Julian date of a timezone-aware datetime."""
    return _as_utc(utc).timestamp() / 86400.0 + 2440587.5


def sun_ecliptic_longitude(jd):
    """Apparent ecliptic longitude of the Sun (its ecliptic latitude is taken as zero)."""
    n = jd - 2451545.0
    g = np.deg2rad(357.528 + 0.9856003 * n)
    return (280.460 + 0.9856474 * n + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g)) % 360.0


def sidereal_time(jd, longitude_deg):
    """Local mean sidereal time."""
    return (280.46061837 + 360.98564736629 * (jd - 2451545.0) + longitude_deg) % 360.0


def mean_solar_time(utc, longitude_deg):
    """Local mean solar time in hours, from −12 to 12 with 0 at local midnight."""
    u = _as_utc(utc)
    hours = u.hour + u.minute / 60.0 + u.second / 3600.0 + longitude_deg / 15.0
    return (hours + 12.0) % 24.0 - 12.0


def horizontal_to_equatorial(altitude_deg, azimuth_deg, latitude_deg, sidereal_deg):
    alt, az, lat = np.deg2rad([altitude_deg, azimuth_deg, latitude_deg])
    dec = np.arcsin(np.clip(np.sin(alt) * np.sin(lat) + np.cos(alt) * np.cos(lat) * np.cos(az), -1.0, 1.0))
    hour_angle = np.arctan2(-np.sin(az) * np.cos(alt), np.sin(alt) * np.cos(lat) - np.cos(alt) * np.sin(lat) * np.cos(az))
    return (sidereal_deg - np.rad2deg(hour_angle)) % 360.0, float(np.rad2deg(dec))


def equatorial_to_horizontal(ra_deg, dec_deg, latitude_deg, sidereal_deg):
    hour_angle, dec, lat = np.deg2rad([sidereal_deg - ra_deg, dec_deg, latitude_deg])
    alt = np.arcsin(np.clip(np.sin(dec) * np.sin(lat) + np.cos(dec) * np.cos(lat) * np.cos(hour_angle), -1.0, 1.0))
    az = np.arctan2(-np.cos(dec) * np.sin(hour_angle), np.sin(dec) * np.cos(lat) - np.cos(dec) * np.sin(lat) * np.cos(hour_angle))
    return float(np.rad2deg(alt)), float(np.rad2deg(az)) % 360.0


def equatorial_to_ecliptic(ra_deg, dec_deg):
    ra, dec, eps = np.deg2rad([ra_deg, dec_deg, OBLIQUITY_DEG])
    beta = np.arcsin(np.clip(np.sin(dec) * np.cos(eps) - np.cos(dec) * np.sin(eps) * np.sin(ra), -1.0, 1.0))
    lam = np.arctan2(np.sin(ra) * np.cos(eps) + np.tan(dec) * np.sin(eps), np.cos(ra))
    return float(np.rad2deg(lam)) % 360.0, float(np.rad2deg(beta))


def ecliptic_to_equatorial(longitude_deg, latitude_deg):
    lam, beta, eps = np.deg2rad([longitude_deg, latitude_deg, OBLIQUITY_DEG])
    dec = np.arcsin(np.clip(np.sin(beta) * np.cos(eps) + np.cos(beta) * np.sin(eps) * np.sin(lam), -1.0, 1.0))
    ra = np.arctan2(np.sin(lam) * np.cos(eps) - np.tan(beta) * np.sin(eps), np.cos(lam))
    return float(np.rad2deg(ra)) % 360.0, float(np.rad2deg(dec))


def equatorial_to_galactic(ra_deg, dec_deg):
    d_ra, dec, dec0 = np.deg2rad([ra_deg - NGP_RA_DEG, dec_deg, NGP_DEC_DEG])
    b = np.arcsin(np.clip(np.sin(dec) * np.sin(dec0) + np.cos(dec) * np.cos(dec0) * np.cos(d_ra), -1.0, 1.0))
    angle = np.arctan2(np.cos(dec) * np.sin(d_ra), np.sin(dec) * np.cos(dec0) - np.cos(dec) * np.sin(dec0) * np.cos(d_ra))
    return (NCP_LONGITUDE_DEG - float(np.rad2deg(angle))) % 360.0, float(np.rad2deg(b))


def airmass(zenith_deg):
    """Relative optical air mass of the lower atmosphere (Rozenberg 1966), finite at the horizon."""
    c = np.cos(np.deg2rad(zenith_deg))
    return 1.0 / (c + 0.025 * np.exp(-11.0 * c))


def layer_factor(zenith_deg, layer_km, observer_km=0.0):
    """Path length through a thin emitting shell relative to the vertical (van Rhijn factor)."""
    layer_km = np.asarray(layer_km, float)
    ratio = (EARTH_RADIUS_KM + observer_km) / (EARTH_RADIUS_KM + np.maximum(layer_km, observer_km))
    factor = 1.0 / np.sqrt(1.0 - (ratio * np.sin(np.deg2rad(zenith_deg)))**2)
    return np.where(layer_km < 0.0, 1.0, factor)
