"""Night-sky components: airglow against the published example of its source model, tables, coordinates and units.

    python -m pytest -q src/sosfuse2/tests/test_nightsky.py
"""
from datetime import datetime, timezone, tzinfo

import numpy as np
import pytest

from sosfuse2.nightsky import Site, band_average, floor, luminance, magnitude, night_sky
from sosfuse2.nightsky import geometry as geo

PARANAL = Site(latitude_deg=-24.627, longitude_deg=-70.404, height_km=2.64, pressure_hpa=744.0)
WL = floor.grid()


class _NoOffset(tzinfo):
    """A tzinfo whose utcoffset() is None, so a datetime carrying it is still naive."""

    def utcoffset(self, dt):
        return None

    def dst(self, dt):
        return None


def rayleighs(radiance, lo, hi):
    """Photon radiance integrated from lo to hi nm, in rayleigh."""
    keep = (WL >= lo) & (WL <= hi)
    photons = radiance[keep] * WL[keep] * 1e-9 / floor.PLANCK_LIGHT / floor.RAYLEIGH
    return float(np.sum(0.5 * (photons[1:] + photons[:-1]) * np.diff(WL[keep])))


@pytest.fixture(scope='module')
def zenith_glow():
    return floor.airglow(0.0, PARANAL)


def test_asset_content():
    a = floor._airglow_asset()
    assert a['line_wavelength_vacuum_nm'].size == 11641
    assert a['continuum_R_per_nm'].shape == (3, floor.GRID_SIZE)
    assert len(a['classes']) == 23 and a['month'].size == 144
    assert float(a['reference_solar_flux_sfu']) == 100.0 and float(a['reference_water_mm']) == 2.5
    assert a['line_wavelength_vacuum_nm'].min() >= 360.0 and a['line_wavelength_vacuum_nm'].max() <= 830.0


@pytest.mark.parametrize('lo, hi, reference', [(360, 450, 229.8), (450, 550, 242.7), (550, 560, 204.2),
                                               (560, 650, 811.4), (650, 750, 1039.2)])
def test_airglow_matches_the_example_spectrum_of_the_source_model(zenith_glow, lo, hi, reference):
    # Reference: the example output distributed with PALACE v1.0 (zenith, annual night mean, 100 sfu, 2.5 mm of
    # water, absorption and scattering on), integrated over the same intervals. Above 750 nm that spectrum, which is
    # convolved to a resolving power of 1000, also holds light of lines beyond 830 nm, so the last interval is left out.
    assert rayleighs(zenith_glow, lo, hi) == pytest.approx(reference, rel=0.01)


def test_airglow_luminance(zenith_glow):
    assert luminance(WL, zenith_glow) == pytest.approx(1.388e-4, rel=0.01)


def test_band_average_keeps_line_energy_and_a_centre_sample_does_not(zenith_glow):
    edges = np.linspace(360.0, 830.0, 46)
    means = band_average(WL, zenith_glow, edges)
    total = float(np.sum(0.5 * (zenith_glow[1:] + zenith_glow[:-1]) * np.diff(WL)))
    assert float(np.sum(means * np.diff(edges))) == pytest.approx(total, rel=1e-9)
    band = np.searchsorted(edges, 557.7) - 1
    centre = np.interp(0.5 * (edges[band] + edges[band+1]), WL, zenith_glow)
    assert means[band] > 3.0 * centre


def test_band_average_outside_grid_conserves_integral():
    means = band_average([400., 401., 402., 403.], [2., 2., 2., 2.], [397., 399., 401., 402., 404., 406.])
    assert means == pytest.approx([0., 1., 2., 1., 0.], rel=1e-3)


def test_layer_factor():
    assert float(geo.layer_factor(60.0, 90.0)) == pytest.approx(1.92, abs=0.01)
    assert float(geo.layer_factor(60.0, 270.0)) == pytest.approx(1.80, abs=0.01)
    assert float(geo.layer_factor(0.0, 90.0)) == 1.0
    assert float(geo.layer_factor(60.0, -1.0)) == 1.0          # components without a layer height
    assert float(geo.layer_factor(60.0, 90.0, observer_km=2.64)) > float(geo.layer_factor(60.0, 90.0))


def test_atmosphere_removes_the_oxygen_a_band_emission(zenith_glow):
    emitted = floor.airglow(0.0, PARANAL, atmosphere=False)
    assert rayleighs(emitted, 759.0, 770.0) > 30.0 * rayleighs(zenith_glow, 759.0, 770.0)
    assert rayleighs(emitted, 556.0, 559.0) == pytest.approx(rayleighs(zenith_glow, 556.0, 559.0), rel=0.05)


def test_solar_activity_and_climatology():
    low, high = floor.class_factors(solar_flux_sfu=100.0), floor.class_factors(solar_flux_sfu=200.0)
    classes = list(floor._airglow_asset()['classes'])
    green, hydroxyl = classes.index('Og'), classes.index('OH3a')
    assert high[green] / low[green] > 1.5 and abs(high[hydroxyl] / low[hydroxyl] - 1.0) < 0.3
    assert low[green] == pytest.approx(1.0, abs=0.1)           # annual night mean at the reference flux
    one_bin = floor.class_factors(month=6, local_time_h=-0.4)
    a = floor._airglow_asset()
    row = (a['month'] == 6) & (a['local_time_h'] == -0.5)
    assert one_bin[green] == pytest.approx(float(a['relative_intensity'][green, row][0]), rel=1e-6)
    with pytest.raises(ValueError, match='E_NIGHTSKY_MONTH'):
        floor.class_factors(month=13)


@pytest.mark.parametrize('month', [1, 12])
def test_night_climatology_is_monthly_weighted_mean(month):
    a = floor._airglow_asset()
    rows = a['month'] == month
    spectra = [floor.airglow(0.0, PARANAL, month=month, local_time_h=hour) for hour in a['local_time_h'][rows]]
    expected = np.average(spectra, axis=0, weights=a['night_weight'][rows])
    sky = night_sky(datetime(2005, month, 10, 4, 30, tzinfo=timezone.utc), PARANAL, 90.0, 0.0, climatology='night')
    np.testing.assert_allclose(sky.airglow, expected, rtol=1e-3)


@pytest.mark.parametrize('month, utc_hour, centre', [(1, 18, -5.5), (1, 5, 5.5), (12, 23, -0.5), (12, 0, 0.5)])
def test_airglow_hour_bins_at_edges_and_midnight(month, utc_hour, centre):
    utc = datetime(2005, month, 10, utc_hour, 30, tzinfo=timezone.utc)
    local_hour = geo.mean_solar_time(utc, 0.0)
    assert local_hour == pytest.approx(centre, rel=1e-3)
    a = floor._airglow_asset()
    row = (a['month'] == month) & (a['local_time_h'] == centre)
    np.testing.assert_allclose(floor.class_factors(month, local_hour), a['relative_intensity'][:, row].ravel(), rtol=1e-3)


@pytest.mark.parametrize('flux', [80., 150.])
def test_airglow_solar_flux_scaling(flux):
    a = floor._airglow_asset()
    row = (a['month'] == 6) & (a['local_time_h'] == -0.5)
    reference = a['relative_intensity'][:, row].ravel()
    slope = a['solar_cycle_per_MJy'][:, row].ravel()
    expected = reference * (1.0 + slope * (flux - 100.0) / 100.0)
    np.testing.assert_allclose(floor.class_factors(6, -0.5, flux), expected, rtol=1e-3)


def test_airglow_month_zero_is_rejected():
    with pytest.raises(ValueError, match='E_NIGHTSKY_MONTH'):
        floor.class_factors(month=0)


def test_coordinates():
    l, b = geo.equatorial_to_galactic(266.405, -28.936)        # Sgr A*
    assert min(l, 360.0 - l) < 0.01 and abs(b) < 0.06
    assert geo.equatorial_to_galactic(geo.NGP_RA_DEG, geo.NGP_DEC_DEG)[1] == pytest.approx(90.0, abs=1e-5)
    assert geo.equatorial_to_ecliptic(270.0, 90.0 - geo.OBLIQUITY_DEG)[1] == pytest.approx(90.0, abs=1e-5)
    equinox = geo.julian_date(datetime(2026, 3, 20, 14, 46, tzinfo=timezone.utc))
    assert min(geo.sun_ecliptic_longitude(equinox), 360.0 - geo.sun_ecliptic_longitude(equinox)) < 0.02
    ra, dec = geo.horizontal_to_equatorial(35.0, 250.0, -24.6, 123.0)
    alt, az = geo.equatorial_to_horizontal(ra, dec, -24.6, 123.0)
    assert (alt, az) == pytest.approx((35.0, 250.0), abs=1e-9)
    lam, beta = geo.equatorial_to_ecliptic(ra, dec)
    assert geo.ecliptic_to_equatorial(lam, beta) == pytest.approx((ra, dec), abs=1e-9)
    assert geo.mean_solar_time(datetime(2026, 1, 1, 4, 41, 37, tzinfo=timezone.utc), -70.404) == pytest.approx(0.0, abs=1e-3)
    with pytest.raises(ValueError, match='E_NIGHTSKY_TIME'):
        geo.julian_date(datetime(2026, 1, 1))


def test_zodiacal_table():
    assert floor.ZODIACAL_500NM.shape == (floor.ZODIACAL_LONGITUDE_DEG.size, floor.ZODIACAL_LATITUDE_DEG.size)
    assert floor.zodiacal_500nm(180.0, 0.0) == 230.0 and floor.zodiacal_500nm(90.0, 0.0) == 259.0
    assert floor.zodiacal_500nm(-90.0, -15.0) == floor.zodiacal_500nm(90.0, 15.0) == 193.0
    assert floor.zodiacal_500nm(270.0, 0.0) == 259.0
    assert floor.zodiacal_500nm(97.5, 22.5) == pytest.approx(0.25 * (166 + 147 + 150 + 133))
    assert floor.zodiacal_500nm(33.0, 90.0) == 77.0 == round(60 * 1.28)
    missing = np.argwhere(np.isnan(floor.ZODIACAL_500NM)).tolist()
    assert missing == [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2], [2, 0], [2, 1]]
    assert floor.zodiacal_500nm(10.0, 10.0) == 4740.0 and floor.zodiacal_500nm(0.0, 15.0) == 3140.0
    # The table changes smoothly: neighbouring cells differ by less than a factor of 2.5 outside the solar vicinity.
    body = floor.ZODIACAL_500NM[3:]
    assert (body[:-1] / body[1:]).max() < 2.5 and (body[:, :-1] / body[:, 1:]).max() < 2.5
    with pytest.raises(ValueError, match='E_NIGHTSKY_ZODIACAL_RANGE'):
        floor.zodiacal_500nm(3.0, 2.0)
    with pytest.raises(ValueError, match='E_NIGHTSKY_ZODIACAL_RANGE'):
        floor.zodiacal_500nm(2.0, 12.0)


def test_zodiacal_units_and_colour():
    solar, solar_500 = floor._solar()
    # One S10 unit of solar colour at 500 nm is 1.28e-8 W m⁻² sr⁻¹ µm⁻¹ (Leinert et al. 1998).
    assert floor.S10_SOLAR * solar_500 == pytest.approx(1.28e-11, rel=0.02)
    near, _ = floor.zodiacal(20.0, 0.0)
    far, _ = floor.zodiacal(120.0, 0.0)
    for spectrum, table, blue, red in ((near, 6400, 1.2, 0.8), (far, 188, 0.9, 0.6)):
        ratio = spectrum / (table * 1e-11 * solar / solar_500)
        assert ratio[0] == pytest.approx(1.0 + blue * np.log10(360.0 / 500.0), rel=1e-9)
        assert ratio[-1] == pytest.approx(1.0 + red * np.log10(830.0 / 500.0), rel=1e-9)


def test_zodiacal_colour_at_60_degrees_and_500nm():
    spectrum, table = floor.zodiacal(60.0, 0.0)
    assert table == pytest.approx(505.0, rel=1e-3)
    i = np.searchsorted(WL, 500.0)
    solar, solar_500 = floor._solar()
    colour = spectrum / (505.0e-11 * solar / solar_500)
    assert colour[i] == pytest.approx(1.0, rel=1e-3)
    for j, slope in ((i - 1, 1.05), (i + 1, 0.7)):
        assert (colour[j] - 1.0) / np.log10(WL[j] / 500.0) == pytest.approx(slope, rel=1e-3)


def test_starlight_term_and_optical_depths():
    assert floor.starlight_s10(0.0) == 100.0 and floor.starlight_s10(-30.0) == pytest.approx(100.0 * np.exp(-3.0))
    assert float(floor.rayleigh_depth(550.0, 1013.25, 0.0)) == pytest.approx(0.0973, rel=0.02)
    assert float(floor.aerosol_depth(1000.0)) == pytest.approx(0.4 * np.log(10.0) * 0.014)
    assert float(floor.aerosol_depth(300.0)) == float(floor.aerosol_depth(400.0))
    assert Site(0.0, 0.0, 2.64).pressure() == pytest.approx(734.0, abs=3.0)


def test_night_sky_at_the_zenith():
    sky = night_sky(datetime(2005, 3, 10, 4, 30, tzinfo=timezone.utc), PARANAL, 90.0, 0.0)
    assert sky.geometry['solar_elevation_deg'] < -18.0
    assert abs(sky.geometry['local_mean_solar_time_h']) < 0.5
    parts = [luminance(WL, x) for x in (sky.airglow, sky.zodiacal, sky.starlight)]
    assert all(p > 0.0 for p in parts) and parts[0] > parts[1] > parts[2]
    # The measured dark-sky mean at this site, V = 21.61 mag arcsec⁻², corresponds to about 2.4e-4 cd m⁻².
    assert 1.5e-4 < luminance(WL, sky.total) < 4.0e-4
    assert np.array_equal(sky.total, sky.airglow + sky.zodiacal + sky.starlight)
    year = night_sky(datetime(2005, 3, 10, 4, 30, tzinfo=timezone.utc), PARANAL, 90.0, 0.0, climatology='year')
    assert not np.array_equal(year.airglow, sky.airglow) and np.array_equal(year.zodiacal, sky.zodiacal)


def test_low_view_is_brighter_in_airglow():
    ratio = luminance(WL, floor.airglow(70.0, PARANAL)) / luminance(WL, floor.airglow(0.0, PARANAL))
    assert 1.5 < ratio < float(geo.layer_factor(70.0, 90.0))


def test_night_sky_rejects_direction_near_sun():
    # The zenith at the equator near local noon on the March equinox is within the missing table cells.
    noon = datetime(2026, 3, 20, 12, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match='E_NIGHTSKY_ZODIACAL_RANGE'):
        night_sky(noon, Site(0.0, 0.0), 90.0, 0.0)


def test_input_errors():
    t = datetime(2005, 3, 10, 4, 30, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match='E_NIGHTSKY_ZENITH'):
        night_sky(t, PARANAL, 0.0, 0.0)
    with pytest.raises(ValueError, match='E_NIGHTSKY_CLIMATOLOGY'):
        night_sky(t, PARANAL, 90.0, 0.0, climatology='week')
    with pytest.raises(ValueError, match='E_NIGHTSKY_DIRECTION'):
        night_sky(t, PARANAL, 45.0, float('nan'))
    with pytest.raises(ValueError, match='E_NIGHTSKY_TIME'):
        night_sky(datetime(2005, 3, 10, 4, 30), PARANAL, 90.0, 0.0)
    with pytest.raises(ValueError, match='E_NIGHTSKY_TIME'):
        geo.mean_solar_time(datetime(2005, 3, 10, 4, 30), 0.0)
    no_offset = datetime(2005, 3, 10, 4, 30, tzinfo=_NoOffset())
    with pytest.raises(ValueError, match='E_NIGHTSKY_TIME'):
        geo.mean_solar_time(no_offset, 0.0)
    with pytest.raises(ValueError, match='E_NIGHTSKY_TIME'):
        geo.julian_date(no_offset)
    with pytest.raises(ValueError, match='E_NIGHTSKY_TIME'):
        night_sky(no_offset, PARANAL, 90.0, 0.0)
    with pytest.raises(ValueError, match='E_NIGHTSKY_MONTH'):
        floor.class_factors(month=3.5)
    with pytest.raises(ValueError, match='E_NIGHTSKY_SITE'):
        Site(latitude_deg=120.0, longitude_deg=0.0)
    for cell in ((12.0, 8.0), (9.0, 14.0), (float('nan'), 0.0)):   # interpolation needs every neighbouring cell
        with pytest.raises(ValueError, match='E_NIGHTSKY_ZODIACAL_RANGE'):
            floor.zodiacal_500nm(*cell)


def test_faint_light_and_low_solar_flux_stay_bounded():
    """Below the faintest zodiacal table value the scattering fit is held, and the solar-cycle factor is not negative."""
    kw = dict(zenith_deg=60.0, site=PARANAL, water_mm=2.5, aerosol_mag_1um=0.014, aerosol_exponent=-1.38)
    faint, edge = floor._diffuse_extinction(0.02, **kw), floor._diffuse_extinction(72.0, **kw)
    np.testing.assert_allclose(faint, edge, rtol=1e-12)
    assert faint.max() < 1.2
    sky = night_sky(datetime(2005, 3, 10, 4, 30, tzinfo=timezone.utc), PARANAL, 5.0, 180.0)
    assert luminance(sky.wavelength_nm, sky.starlight) < 0.02 * luminance(sky.wavelength_nm, sky.total)
    for flux in (60.0, 300.0):
        assert (floor.class_factors(month=3, local_time_h=0.0, solar_flux_sfu=flux) >= 0.0).all()


def test_magnitude_of_a_flat_spectrum():
    w = np.linspace(500.0, 600.0, 11)
    zero = 3.631e-11
    flat = np.full(w.size, zero / floor.ARCSEC2_SR)
    assert magnitude(w, flat, w, np.ones(w.size), zero) == pytest.approx(0.0, abs=1e-12)
    assert magnitude(w, flat / 100.0, w, np.ones(w.size), zero, photon_counting=False) == pytest.approx(5.0, abs=1e-12)
