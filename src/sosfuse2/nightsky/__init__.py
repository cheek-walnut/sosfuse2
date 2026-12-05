"""Diffuse night-sky radiance that is not scattered sunlight: airglow, zodiacal light and faint starlight.

The radiance tables of this package hold sunlight scattered in the atmosphere. Below a solar elevation of about −12°
a measured sky also contains light that does not come from that process. This subpackage computes three such
components for one line of sight, in the unit of the tables (W m⁻² sr⁻¹ nm⁻¹), so that they can be added to a
table value. It is an optional post-processing step: no solver or table code imports it. `docs/NIGHT_SKY.md`
describes the sources, the approximations and the range in which each formula was fitted.

    from datetime import datetime, timezone
    from sosfuse2.nightsky import Site, night_sky, luminance

    paranal = Site(latitude_deg=-24.627, longitude_deg=-70.404, height_km=2.635)
    sky = night_sky(datetime(2005, 3, 10, 0, 30, tzinfo=timezone.utc), paranal, altitude_deg=90.0, azimuth_deg=0.0)
    print(luminance(sky.wavelength_nm, sky.total))        # cd m⁻²
"""
from .floor import NightSky, Site, band_average, luminance, magnitude, night_sky

__all__ = ['NightSky', 'Site', 'band_average', 'luminance', 'magnitude', 'night_sky']
