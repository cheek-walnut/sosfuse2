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
    # docs/NIGHT_SKY.md states agreement within about 0.3 % in each interval and 0.1 % in luminance.
    assert rayleighs(zenith_glow, lo, hi) == pytest.approx(reference, rel=3.5e-3)


def test_airglow_luminance(zenith_glow):
    assert luminance(WL, zenith_glow) == pytest.approx(1.3883e-4, rel=1e-3)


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


def test_band_average_integrates_piecewise_linear_subintervals(zenith_glow):
    """Sub-grid band edges integrate the piecewise-linear interpolant exactly and preserve the total integral."""
    half = band_average([400., 401.], [0., 2.], [400., 400.5, 401.])
    np.testing.assert_allclose(half, [0.5, 1.5], rtol=1e-12)
    ramp = band_average([400., 402., 404.], [0., 4., 2.], [400., 401., 403., 404.])
    np.testing.assert_allclose(ramp, [1.0, 3.25, 2.5], rtol=1e-12)
    edges = np.linspace(360.0, 830.0, 46)
    means = band_average(WL, zenith_glow, edges)
    total = float(np.sum(0.5 * (zenith_glow[1:] + zenith_glow[:-1]) * np.diff(WL)))
    assert float(np.sum(means * np.diff(edges))) == pytest.approx(total, rel=1e-9)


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


def test_azimuth_runs_from_north_through_east():
    """The absolute convention, which round trips cannot see: a point on the celestial equator at hour angle −90°
    (rising) is due east, azimuth 90°, at any latitude, and one at +90° (setting) is due west."""
    for latitude in (0.0, -24.6, 52.0):
        assert geo.equatorial_to_horizontal(190.0, 0.0, latitude, 100.0) == pytest.approx((0.0, 90.0), abs=1e-9)
        assert geo.equatorial_to_horizontal(10.0, 0.0, latitude, 100.0) == pytest.approx((0.0, 270.0), abs=1e-9)
        assert geo.horizontal_to_equatorial(0.0, 90.0, latitude, 100.0) == pytest.approx((190.0, 0.0), abs=1e-9)


def test_atmosphere_inputs_are_checked_where_they_are_used():
    """airglow with atmosphere=False reads neither water nor aerosol, so it accepts any value as before; the calls that
    use them refuse non-finite values and negative amounts. Zero water, zero aerosol and a zero exponent are valid
    inputs, and without aerosol the exponent has no effect, also one whose power law overflows."""
    bad = dict(water_mm=float('nan'), aerosol_mag_1um=-1.0, aerosol_exponent=float('inf'))
    emission = floor.airglow(30.0, PARANAL, month=3, local_time_h=2.0, atmosphere=False)
    np.testing.assert_array_equal(floor.airglow(30.0, PARANAL, month=3, local_time_h=2.0, atmosphere=False, **bad),
                                  emission)
    for key, value in bad.items():
        with pytest.raises(ValueError, match='E_NIGHTSKY_ATMOSPHERE'):
            floor.airglow(30.0, PARANAL, month=3, local_time_h=2.0, **{key: value})
    utc = datetime(2005, 3, 10, 4, 30, tzinfo=timezone.utc)
    for valid in (dict(water_mm=0.0), dict(aerosol_mag_1um=0.0), dict(aerosol_exponent=0.0)):
        sky = night_sky(utc, PARANAL, 90.0, 0.0, **valid)
        assert all(np.isfinite(part).all() for part in (sky.airglow, sky.zodiacal, sky.starlight)), valid
    assert not np.any(floor.aerosol_depth(floor.grid(), 0.0, -1000.0))
    clear = night_sky(utc, PARANAL, 90.0, 0.0, aerosol_mag_1um=0.0)
    for exponent in (-1000.0, 1000.0):
        other = night_sky(utc, PARANAL, 90.0, 0.0, aerosol_mag_1um=0.0, aerosol_exponent=exponent)
        for name in ('airglow', 'zodiacal', 'starlight'):
            np.testing.assert_array_equal(getattr(other, name), getattr(clear, name))
    # A site pressure is checked when the site is made (test_input_errors); a small positive one is valid.
    thin = Site(latitude_deg=0.0, longitude_deg=0.0, pressure_hpa=1e-6)
    assert np.isfinite(floor.airglow(30.0, thin, month=3, local_time_h=2.0)).all()


def test_zodiacal_table():
    assert floor.ZODIACAL_500NM.shape == (floor.ZODIACAL_LONGITUDE_DEG.size, floor.ZODIACAL_LATITUDE_DEG.size)
    assert floor.zodiacal_500nm(180.0, 0.0) == 230.0 and floor.zodiacal_500nm(90.0, 0.0) == 259.0
    assert floor.zodiacal_500nm(-90.0, -15.0) == floor.zodiacal_500nm(90.0, 15.0) == 193.0
    assert floor.zodiacal_500nm(270.0, 0.0) == 259.0
    assert floor.zodiacal_500nm(97.5, 22.5) == pytest.approx(0.25 * (166 + 147 + 150 + 133))
    assert floor.zodiacal_500nm(33.0, 90.0) == 77.0 == round(60 * 1.28)
    assert floor.zodiacal_500nm(10.0, 10.0) == 4740.0 and floor.zodiacal_500nm(0.0, 15.0) == 3140.0
    with pytest.raises(ValueError, match='E_NIGHTSKY_ZODIACAL_RANGE'):
        floor.zodiacal_500nm(3.0, 2.0)
    with pytest.raises(ValueError, match='E_NIGHTSKY_ZODIACAL_RANGE'):
        floor.zodiacal_500nm(2.0, 12.0)


# Table 17 of Leinert et al. (1998), kept as a second copy beside the module table: zodiacal light at 500 nm in
# 1e-8 W m⁻² sr⁻¹ µm⁻¹, rows by ecliptic longitude from the Sun (0–180°), columns by ecliptic latitude (0–75°).
# The table leaves the eight cells nearest the Sun empty.
_N = np.nan
TABLE_17 = np.array([
    [_N, _N, _N, 3140, 1610, 985, 640, 275, 150, 100],
    [_N, _N, _N, 2940, 1540, 945, 625, 271, 150, 100],
    [_N, _N, 4740, 2470, 1370, 865, 590, 264, 148, 100],
    [11500, 6780, 3440, 1860, 1110, 755, 525, 251, 146, 100],
    [6400, 4480, 2410, 1410, 910, 635, 454, 237, 141, 99],
    [3840, 2830, 1730, 1100, 749, 545, 410, 223, 136, 97],
    [2480, 1870, 1220, 845, 615, 467, 365, 207, 131, 95],
    [1650, 1270, 910, 680, 510, 397, 320, 193, 125, 93],
    [1180, 940, 700, 530, 416, 338, 282, 179, 120, 92],
    [910, 730, 555, 442, 356, 292, 250, 166, 116, 90],
    [505, 442, 352, 292, 243, 209, 183, 134, 104, 86],
    [338, 317, 269, 227, 196, 172, 151, 116, 93, 82],
    [259, 251, 225, 193, 166, 147, 132, 104, 86, 79],
    [212, 210, 197, 170, 150, 133, 119, 96, 82, 77],
    [188, 186, 177, 154, 138, 125, 113, 90, 77, 74],
    [179, 178, 166, 147, 134, 122, 110, 90, 77, 73],
    [179, 178, 165, 148, 137, 127, 116, 96, 79, 72],
    [196, 192, 179, 165, 151, 141, 131, 104, 82, 72],
    [230, 212, 195, 178, 163, 148, 134, 105, 83, 72],
])


def test_zodiacal_table_holds_every_value_of_table_17():
    assert floor.ZODIACAL_LONGITUDE_DEG.tolist() == [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 60, 75, 90, 105, 120, 135,
                                                     150, 165, 180]
    assert floor.ZODIACAL_LATITUDE_DEG.tolist() == [0, 5, 10, 15, 20, 25, 30, 45, 60, 75, 90]
    assert np.isfinite(TABLE_17).sum() == 182
    np.testing.assert_array_equal(floor.ZODIACAL_500NM[:, :-1], TABLE_17)     # empty cells must stay NaN
    assert (floor.ZODIACAL_500NM[:, -1] == 77.0).all()                         # the value given for the ecliptic pole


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
    for pressure in (float('nan'), 0.0, -5.0):
        with pytest.raises(ValueError, match='E_NIGHTSKY_ATMOSPHERE'):
            Site(latitude_deg=0.0, longitude_deg=0.0, pressure_hpa=pressure)
    for bad in (dict(water_mm=float('nan')), dict(water_mm=-3.0), dict(aerosol_mag_1um=float('inf')),
                dict(aerosol_mag_1um=-0.01), dict(aerosol_exponent=float('nan'))):
        with pytest.raises(ValueError, match='E_NIGHTSKY_ATMOSPHERE'):
            night_sky(datetime(2005, 3, 10, 4, 30, tzinfo=timezone.utc), PARANAL, 90.0, 0.0, **bad)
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
