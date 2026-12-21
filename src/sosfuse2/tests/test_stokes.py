"""Observer-frame signs, storage codecs and Stokes spectra from a saved packed source."""

import json
import os
import stat
import sys
import zipfile
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from sosfuse2.atmosphere import components, stratosphere
from sosfuse2.backends import flags_env, numpy_reference
from sosfuse2.jobs import run_storage, walkthrough
from sosfuse2.outputs import radiance_table, source_records, stokes
from sosfuse2.precompute import host_cache
from sosfuse2.solve import build
from sosfuse2.solve.build import create_configured
from sosfuse2.solve.configuration import resolve_settings, settings_for


def _has_cuda():
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _has_zstd():
    try:
        stokes._zstd_backend()
        return True
    except RuntimeError:
        return False


def _assert_stokes_close(actual_iqu, ref_iqu, rtol=1e-3):
    """Compare (sun, view, wl, 3) arrays against ref using per-sun peak |I| normalization."""
    assert actual_iqu.shape == ref_iqu.shape
    for j in range(ref_iqu.shape[0]):
        scale = float(np.max(np.abs(ref_iqu[j, :, :, 0])))
        assert scale > 0
        assert float(np.max(np.abs(actual_iqu[j] - ref_iqu[j]))) <= rtol * scale


def save_source(folder, s, field, cfg, state, *, backend='numpy'):
    run_storage.write_source(folder, [field], s.geo.h, s.geo.chi, np.array(cfg['wavelengths_nm']),
                             physical=components.physics(), optics=components.optics_state(state),
                             record=dict(state=components.canonical_state(state), settings=cfg, backend=backend,
                                           anderson_tol=cfg['anderson_tol'], polarization_model='depolarizing'))
    return folder / 'source.npz'


def test_rayleigh_spectra_and_saved_source(tmp_path, monkeypatch):
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    for pool in ('GROUND', 'COLUMN', 'SUN', 'GEOMETRY'):
        monkeypatch.setenv(f'SOSFUSE2_{pool}_WORKERS', '1')
    state = walkthrough.example_state()
    state['parameters'].update(aod550=0., albedo=0., ozone_du=0., no2_du=0., stratosphere_tau550=0.)
    cfg = resolve_settings(settings_for(SimpleNamespace(reduced=True, settings_json=None)), state)
    wl = np.array(cfg['wavelengths_nm'])
    create = partial(create_configured, sun_scale=1)
    monkeypatch.setattr(stokes, 'create_configured', create)
    prepare = tmp_path / 'prepare'
    s, _ = create(prepare / 'prepare_0', cfg, wl, 'numpy', state, geometry_cache=host_cache.default_root())
    field = np.zeros((s.geo.ns, 10 + s.kernel.K, s.W), 'f4')
    views = np.array([[90., 0.], [90., 45.], [35., 50.], [35., -50.]])
    first = stokes.query_stokes(s, field, [0], views)[0, :, 0]

    # Unpolarised sunlight on the horizon. Its transverse components in the observer frame
    # are sx and sz. The Rayleigh dipole coherency matrix is proportional to Id - s s^T.
    el, az = np.deg2rad(views).T
    sx, sz, mu = -np.sin(el) * np.cos(az), -np.sin(az), np.cos(el) * np.cos(az)
    mix = (1 - 0.03) / (1 + 0.03 / 2)
    denom = 1 + mu**2 + 4 * (1 - mix) / (3 * mix)
    np.testing.assert_allclose(first[:, 1] / first[:, 0], (sz**2 - sx**2) / denom, atol=1e-6)
    np.testing.assert_allclose(first[:, 2] / first[:, 0], -2 * sx * sz / denom, atol=1e-6)

    # A diffuse tensor with an xz moment exercises the stored multiple-scattering field.
    field[:, :4, 0] = [1.2e-6, 0.6e-6, 1.4e-6, 0.3e-6]
    total_all = stokes.query_stokes(s, field, [-3.], views)
    total = total_all[0, :, 0]
    interleaved = np.zeros((s.geo.ns, field.shape[1], 2 * s.W), 'f4')
    interleaved[..., ::2] = field
    scalar = sum(s.query(-3., *views.T, field=interleaved, first=f) for f in (True, False))[:, 0, 0]
    np.testing.assert_allclose(total[:, 0], scalar, rtol=1e-6)
    np.testing.assert_allclose(total[2], total[3] * [1, 1, -1], rtol=1e-6)
    np.testing.assert_allclose(total[1], [total[0, 0], -total[0, 2], total[0, 1]], atol=1e-6 * scalar[0])

    # Default CLI output: lossless f4 I, Q, U without DoLP/AoLP_deg and uncompressed.
    source = save_source(tmp_path, s, field, cfg, state)
    out = tmp_path / 'stokes.npz'
    argv = ['stokes', '--source', str(source), '--prepare', str(prepare), '--out', str(out), '--sun', '-3']
    for elevation, azimuth in views:
        argv.extend(['--view', str(elevation), str(azimuth)])
    monkeypatch.setattr(sys, 'argv', argv)
    previous = os.umask(0o027)
    try:
        stokes.main()
    finally:
        os.umask(previous)
    assert stat.S_IMODE(out.stat().st_mode) == 0o640
    with np.load(out, allow_pickle=False) as saved:
        assert saved['units'].item() == radiance_table.UNITS
        assert 'DoLP' not in saved.files and 'AoLP_deg' not in saved.files
        assert {saved[k].dtype for k in 'IQU'} == {np.dtype('f4')}
        meta = json.loads(str(saved['meta']))
        assert meta['observer_backend'] == 'numpy'
        assert meta['observer_directions'] == 'exact'
        assert meta['storage_format'] == 'lossless'
        assert meta['compression'] == 'none'
        assert meta['dtype'] == 'float32'
        assert meta['shape'] == [1, len(views), len(wl)]
        np.testing.assert_array_equal(saved['relative_azimuth_deg'], views[:, 1])
    with zipfile.ZipFile(out) as archive:
        assert {item.compress_type for item in archive.infolist()} == {zipfile.ZIP_STORED}

    loaded = stokes.load_stokes(out)
    assert loaded['units'] == radiance_table.UNITS
    assert set(('I', 'Q', 'U', 'DoLP', 'AoLP_deg')) <= set(loaded)
    assert {loaded[k].dtype for k in ('I', 'Q', 'U', 'DoLP', 'AoLP_deg')} == {np.dtype('f4')}
    np.testing.assert_array_equal(np.stack([loaded[k] for k in 'IQU'], axis=-1), total_all.astype('f4'), strict=True)
    ref_dolp, ref_aolp = stokes.linear_polarisation(*np.moveaxis(total_all, -1, 0))
    np.testing.assert_allclose(loaded['DoLP'], ref_dolp, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(loaded['AoLP_deg'], ref_aolp, rtol=1e-3, atol=1e-2)
    no_polar = stokes.load_stokes(out, include_polar=False)
    assert 'DoLP' not in no_polar and 'AoLP_deg' not in no_polar

    # --view-file + --view, f8 lossless with zlib compression.
    f8_out = tmp_path / 'f8_zlib.npz'
    listed = tmp_path / 'views.txt'
    np.savetxt(listed, views[:-1])
    monkeypatch.setattr(sys, 'argv', argv[:6] + [str(f8_out)] + argv[7:9] + [
        '--view-file', str(listed), '--view', *map(str, views[-1]), '--dtype', 'f8', '--compress', 'zlib'])
    stokes.main()
    with zipfile.ZipFile(f8_out) as archive:
        assert {item.compress_type for item in archive.infolist()} == {zipfile.ZIP_DEFLATED}
    loaded_f8 = stokes.load_stokes(f8_out)
    assert loaded_f8['meta']['dtype'] == 'float64'
    assert loaded_f8['meta']['compression'] == 'zlib'
    assert loaded_f8['meta']['storage_format'] == 'lossless'
    np.testing.assert_array_equal(loaded_f8['view_elevation_deg'], views[:, 0])
    np.testing.assert_array_equal(loaded_f8['relative_azimuth_deg'], views[:, 1])
    np.testing.assert_array_equal(np.stack([loaded_f8[k] for k in 'IQU'], axis=-1), total_all)

    with pytest.raises(FileExistsError, match='E_STOKES_OUTPUT_EXISTS'):
        stokes.export_stokes(source, prepare, source, [-3.], views)
    dangling = tmp_path / 'dangling.npz'
    dangling.symlink_to(tmp_path / 'nowhere')
    with pytest.raises(FileExistsError, match='E_STOKES_OUTPUT_EXISTS'):  # also a broken symlink, before any query
        stokes.export_stokes(source, prepare, dangling, [-3.], views)
    with pytest.raises(ValueError, match='E_STOKES_DTYPE'):
        stokes.export_stokes(source, prepare, tmp_path / 'bad_dt.npz', [-3.], views, dtype='f2')
    with pytest.raises(ValueError, match='E_STOKES_DTYPE'):
        stokes.export_stokes(source, prepare, tmp_path / 'bad_qdt.npz', [-3.], views, storage='quantized', dtype='f8')
    with pytest.raises(ValueError, match='E_STOKES_STORAGE'):
        stokes.export_stokes(source, prepare, tmp_path / 'bad_st.npz', [-3.], views, storage='unknown')
    with pytest.raises(ValueError, match='E_STOKES_COMPRESS'):
        stokes.export_stokes(source, prepare, tmp_path / 'bad_cmp.npz', [-3.], views, compress='lz4')


def test_storage_formats_and_legacy_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    for pool in ('GROUND', 'COLUMN', 'SUN', 'GEOMETRY'):
        monkeypatch.setenv(f'SOSFUSE2_{pool}_WORKERS', '1')
    state = walkthrough.example_state()
    state['parameters'].update(aod550=0., albedo=0.2, ozone_du=0., no2_du=0., stratosphere_tau550=0.)
    cfg = resolve_settings(settings_for(SimpleNamespace(reduced=True, settings_json=None)), state)
    wl = np.array(cfg['wavelengths_nm'])
    create = partial(create_configured, sun_scale=1)
    monkeypatch.setattr(stokes, 'create_configured', create)
    prepare = tmp_path / 'prepare'
    s, _ = create(prepare / 'prepare_0', cfg, wl, 'numpy', state, geometry_cache=tmp_path / 'cache')
    field = np.zeros((s.geo.ns, 10 + s.kernel.K, s.W), 'f4')
    field[:, :4, 0] = [1.2e-6, 0.6e-6, 1.4e-6, 0.3e-6]
    source = save_source(tmp_path, s, field, cfg, state)
    suns = np.array([0., -3., -6.])
    views = np.array([[90., 0.], [90., 45.], [35., 50.], [35., -50.], [15., 120.]])
    ref = stokes.query_stokes(s, field, suns, views)
    ref_dolp, _ = stokes.linear_polarisation(*np.moveaxis(ref, -1, 0))

    cases = [
        ('lossless_f4_none', dict(storage='lossless', dtype='f4', compress=None), 'lossless', 'none', 'float32',
         zipfile.ZIP_STORED),
        ('lossless_f4_zlib', dict(storage='lossless', dtype='f4', compress='zlib'), 'lossless', 'zlib', 'float32',
         zipfile.ZIP_DEFLATED),
        ('quantized_default', dict(storage='quantized', dtype='f4', compress=None), stokes.STOKES_Q_FORMAT, 'zlib',
         'uint16/int16', zipfile.ZIP_DEFLATED),
        ('quantized_none', dict(storage='quantized', dtype='f4', compress='none'), stokes.STOKES_Q_FORMAT, 'none',
         'uint16/int16', zipfile.ZIP_STORED),
    ]
    if _has_zstd():
        cases.extend([
            ('lossless_f4_zstd', dict(storage='lossless', dtype='f4', compress='zstd'), 'lossless', 'zstd', 'float32',
             zipfile.ZIP_STORED),
            ('lossless_f8_zstd', dict(storage='lossless', dtype='f8', compress='zstd'), 'lossless', 'zstd', 'float64',
             zipfile.ZIP_STORED),
            ('quantized_zstd', dict(storage='quantized', dtype='f4', compress='zstd'), stokes.STOKES_Q_FORMAT, 'zstd',
             'uint16/int16', zipfile.ZIP_STORED),
        ])

    expected_keys = {
        'I', 'Q', 'U', 'DoLP', 'AoLP_deg', 'wavelength_nm', 'solar_elevation_deg',
        'view_elevation_deg', 'relative_azimuth_deg', 'units', 'meta',
    }
    for name, kwargs, exp_fmt, exp_cmp, exp_dt, exp_zip in cases:
        out = tmp_path / f'{name}.npz'
        summary = stokes.export_stokes(source, prepare, out, suns, views, geometry_cache=tmp_path / 'cache', **kwargs)
        assert summary['storage_format'] == exp_fmt
        assert summary['compression'] == exp_cmp
        assert summary['dtype'] == exp_dt
        with zipfile.ZipFile(out) as archive:
            assert {item.compress_type for item in archive.infolist()} == {exp_zip}
        got = stokes.load_stokes(out)
        assert set(got) == expected_keys
        assert got['meta']['storage_format'] == exp_fmt
        assert got['meta']['compression'] == exp_cmp
        assert got['meta']['dtype'] == exp_dt
        assert got['meta']['observer_directions'] == 'exact'
        np.testing.assert_array_equal(got['wavelength_nm'], wl)
        np.testing.assert_array_equal(got['solar_elevation_deg'], suns)
        np.testing.assert_array_equal(got['view_elevation_deg'], views[:, 0])
        np.testing.assert_array_equal(got['relative_azimuth_deg'], views[:, 1])
        got_iqu = np.stack([got[k] for k in 'IQU'], axis=-1)
        if exp_fmt == 'lossless':
            np.testing.assert_array_equal(got_iqu, ref.astype(kwargs['dtype']), strict=True)
        else:
            _assert_stokes_close(got_iqu, ref, rtol=1e-3)
        pos = ref[..., 0] > 0
        np.testing.assert_allclose(got['DoLP'][pos], ref_dolp[pos], rtol=1e-3, atol=1e-3)
        got_f8 = stokes.load_stokes(out, dtype='f8')
        assert {got_f8[k].dtype for k in ('I', 'Q', 'U', 'DoLP', 'AoLP_deg')} == {np.dtype('f8')}

    # Legacy 5-array f8 archive without storage_format/compression/dtype metadata.
    legacy = tmp_path / 'legacy_5arr.npz'
    i_ref, q_ref, u_ref = np.moveaxis(ref, -1, 0)
    dolp_ref, aolp_ref = stokes.linear_polarisation(i_ref, q_ref, u_ref)
    legacy_meta = dict(
        axes=['solar_elevation_deg', 'view', 'wavelength_nm'],
        view_coordinates=['view_elevation_deg', 'relative_azimuth_deg'],
        units=radiance_table.UNITS,
        source_backend='numpy',
        observer_backend='numpy',
    )
    np.savez_compressed(
        legacy,
        I=i_ref,
        Q=q_ref,
        U=u_ref,
        DoLP=dolp_ref,
        AoLP_deg=aolp_ref,
        wavelength_nm=wl,
        solar_elevation_deg=suns,
        view_elevation_deg=views[:, 0],
        relative_azimuth_deg=views[:, 1],
        units=radiance_table.UNITS,
        meta=json.dumps(legacy_meta),
    )
    got_legacy = stokes.load_stokes(legacy)
    assert set(got_legacy) == expected_keys
    assert {got_legacy[k].dtype for k in ('I', 'Q', 'U', 'DoLP', 'AoLP_deg')} == {np.dtype('f8')}
    np.testing.assert_array_equal(got_legacy['I'], i_ref)
    np.testing.assert_array_equal(got_legacy['Q'], q_ref)
    np.testing.assert_array_equal(got_legacy['U'], u_ref)
    np.testing.assert_array_equal(got_legacy['DoLP'], dolp_ref)
    np.testing.assert_array_equal(got_legacy['AoLP_deg'], aolp_ref)


def test_stokes_q_codec_edge_cases(tmp_path):
    # Slice 0: mixed zeros and wide dynamic range; slice 1: all zeros; slice 2: constant positive.
    rng = np.random.default_rng(7)
    i_arr = np.zeros((3, 12, 4), dtype='f8')
    q_arr = np.zeros_like(i_arr)
    u_arr = np.zeros_like(i_arr)
    i_arr[0] = np.exp(rng.uniform(-10.0, 2.0, size=(12, 4)))
    i_arr[0, [0, 5], :] = 0.0
    ang = rng.uniform(-np.pi, np.pi, size=(12, 4))
    dolp = rng.uniform(0.0, 0.99, size=(12, 4))
    q_arr[0] = i_arr[0] * dolp * np.cos(ang)
    u_arr[0] = i_arr[0] * dolp * np.sin(ang)
    i_arr[2] = 0.42
    q_arr[2] = -0.21
    u_arr[2] = 0.14

    header, log_lo, log_hi, planes = stokes.encode_stokes_q(i_arr, q_arr, u_arr)
    assert header['format'] == stokes.STOKES_Q_FORMAT
    assert header['zero_count'] == int(np.count_nonzero(i_arr == 0))
    dec_i, dec_q, dec_u = stokes.decode_stokes_q(log_lo, log_hi, planes, i_arr.shape, dtype='f8')
    zero = i_arr == 0
    assert np.all(dec_i[zero] == 0.0) and np.all(dec_q[zero] == 0.0) and np.all(dec_u[zero] == 0.0)
    pos = ~zero
    assert float(np.max(np.abs(dec_i[pos] - i_arr[pos]) / i_arr[pos])) <= 2e-4
    assert float(np.max(np.abs(dec_q[pos] / dec_i[pos] - q_arr[pos] / i_arr[pos]))) <= 1.6e-5
    assert float(np.max(np.abs(dec_u[pos] / dec_i[pos] - u_arr[pos] / i_arr[pos]))) <= 1.6e-5

    # The 2e-4 bound on I holds for an ln(I) range of 26.199 (a range of 26.201 is refused below). stokes_q/1 rounds
    # ln(I) to 65534 equal steps over the range; the last two values sit 0.001 step beside a midpoint between steps.
    width = 26.199
    mid = (30000.5 + np.array([-1e-3, 1e-3])) * width / 65534
    wide = np.exp(np.concatenate([[0.0, width], rng.uniform(0.0, width, 4092), mid]) - width / 2)[None, :, None]
    h_w, lo_w, hi_w, pl_w = stokes.encode_stokes_q(wide, np.zeros_like(wide), np.zeros_like(wide))
    assert h_w['width'] == pytest.approx(width, abs=1e-9)
    dec_w = stokes.decode_stokes_q(lo_w, hi_w, pl_w, wide.shape, dtype='f8')[0]
    error = np.abs(dec_w - wide) / wide
    assert float(error.max()) <= 2e-4 and float(error[0, -2:, 0].min()) >= 1.99e-4

    # Single-element 1x1x1 edge case.
    h1, lo1, hi1, pl1 = stokes.encode_stokes_q(np.array([[[2.5]]]), np.array([[[1.0]]]), np.array([[[-0.5]]]))
    di1, dq1, du1 = stokes.decode_stokes_q(lo1, hi1, pl1, (1, 1, 1), dtype='f8')
    assert h1['width'] == 0.0
    np.testing.assert_allclose(di1, [[[2.5]]], rtol=1e-12)
    np.testing.assert_allclose(dq1 / di1, [[[0.4]]], atol=2e-5)
    np.testing.assert_allclose(du1 / di1, [[[-0.2]]], atol=2e-5)

    # Validation errors.
    with pytest.raises(ValueError, match='E_STOKES_Q_SHAPE'):
        stokes.encode_stokes_q(np.ones((2, 3)), np.zeros((2, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError, match='E_STOKES_Q_NONFINITE'):
        stokes.encode_stokes_q(np.array([[[np.nan]]]), np.zeros((1, 1, 1)), np.zeros((1, 1, 1)))
    with pytest.raises(ValueError, match='E_STOKES_Q_NEGATIVE'):
        stokes.encode_stokes_q(np.array([[[-1.0]]]), np.zeros((1, 1, 1)), np.zeros((1, 1, 1)))
    with pytest.raises(ValueError, match='E_STOKES_Q_POLAR'):
        stokes.encode_stokes_q(np.zeros((1, 1, 1)), np.ones((1, 1, 1)), np.zeros((1, 1, 1)))
    with pytest.raises(ValueError, match='E_STOKES_Q_POLAR'):
        stokes.encode_stokes_q(np.ones((1, 1, 1)), np.full((1, 1, 1), 1.5), np.zeros((1, 1, 1)))
    with pytest.raises(ValueError, match='E_STOKES_Q_RANGE'):
        stokes.encode_stokes_q(np.array([[[1.0], [np.exp(26.201)]]]), np.zeros((1, 2, 1)), np.zeros((1, 2, 1)))

    # Corrupted header in load_stokes.
    bad = tmp_path / 'bad_q.npz'
    tampered = dict(header, log_lo=[0.0, 0.0, 0.0])
    np.savez(
        bad,
        stokes_q=json.dumps(tampered),
        log_lo=log_lo,
        log_hi=log_hi,
        planes=planes,
        wavelength_nm=np.arange(4, dtype=float),
        solar_elevation_deg=np.arange(3, dtype=float),
        view_elevation_deg=np.arange(12, dtype=float),
        relative_azimuth_deg=np.arange(12, dtype=float),
        units=radiance_table.UNITS,
        meta=json.dumps(dict(storage_format=stokes.STOKES_Q_FORMAT)),
    )
    with pytest.raises(ValueError, match='E_STOKES_Q_HEADER'):
        stokes.load_stokes(bad)


def test_load_stokes_refuses_a_header_that_is_no_object_and_unpaired_sightlines(tmp_path):
    """A quantized header that parses as JSON but is no object, and coordinate arrays that are not one value per
    sightline, stop with their error codes instead of an AttributeError or a result with mismatched axes."""
    rng = np.random.default_rng(3)
    shape = (2, 3, 4)  # solar elevations, sightlines, wavelengths
    intensity = rng.uniform(1.0, 2.0, shape)
    header, log_lo, log_hi, planes = stokes.encode_stokes_q(intensity, 0.1 * intensity, -0.2 * intensity)
    arrays = dict(
        stokes_q=json.dumps(header),
        log_lo=log_lo,
        log_hi=log_hi,
        planes=planes,
        wavelength_nm=np.arange(4, dtype=float),
        solar_elevation_deg=np.arange(2, dtype=float),
        view_elevation_deg=np.arange(3, dtype=float),
        relative_azimuth_deg=np.arange(3, dtype=float),
        units=radiance_table.UNITS,
        meta=json.dumps(dict(storage_format=stokes.STOKES_Q_FORMAT)),
    )
    path = tmp_path / 'stokes.npz'
    np.savez(path, **arrays)
    assert stokes.load_stokes(path)['I'].shape == shape  # the unchanged archive is read
    for dtype, accepted in (('uint16/int16', True), ('float64', False), (None, False)):
        np.savez(path, **dict(arrays, meta=json.dumps(dict(storage_format=stokes.STOKES_Q_FORMAT, dtype=dtype))))
        if accepted:
            assert stokes.load_stokes(path)['I'].shape == shape
        else:
            with pytest.raises(ValueError, match='^E_STOKES_ARCHIVE: meta dtype'):
                stokes.load_stokes(path)

    np.savez(path, **dict(arrays, planes=planes.astype('u2')))
    with pytest.raises(ValueError, match='^E_STOKES_Q_HEADER: planes must be uint8'):
        stokes.load_stokes(path)
    dark = planes.copy()
    dark[0:2] = 0  # every intensity code 0, the polarisation codes kept
    np.savez(path, **dict(arrays, planes=dark))
    with pytest.raises(ValueError, match='^E_STOKES_Q_DECODE: polarisation code where I == 0'):
        stokes.load_stokes(path)

    for text in ('[]', '"stokes_q/1"', '7', 'null'):
        np.savez(path, **dict(arrays, stokes_q=text))
        with pytest.raises(ValueError, match='^E_STOKES_Q_HEADER: header must be a JSON object$'):
            stokes.load_stokes(path)
    for bad_shape in (None, 5, 'bad', [2, 3], [True, 3, 4], [2.0, 3, 4]):
        np.savez(path, **dict(arrays, stokes_q=json.dumps(dict(header, shape=bad_shape))))
        with pytest.raises(ValueError, match='^E_STOKES_Q_HEADER:'):
            stokes.load_stokes(path)
    for changed in (
        dict(relative_azimuth_deg=np.arange(1, dtype=float)),  # two more elevations than azimuths
        dict(relative_azimuth_deg=np.arange(4, dtype=float)),
        dict(view_elevation_deg=np.arange(3, dtype=float).reshape(3, 1)),
        dict(relative_azimuth_deg=np.float64(0.0)),  # zero-dimensional: len() would raise a bare TypeError
        dict(wavelength_nm=np.arange(4, dtype=float).reshape(2, 2)),
    ):
        np.savez(path, **dict(arrays, **changed))
        with pytest.raises(ValueError, match='^E_STOKES_ARCHIVE: .* of equal length$'):
            stokes.load_stokes(path)


@pytest.mark.parametrize('compress', ['none', 'zstd'])
def test_load_stokes_compares_the_record_with_lossless_arrays(tmp_path, compress):
    """A shape, dtype or compression in meta that the stored arrays do not have is refused; an absent field is not."""
    shape = (2, 3, 4)
    iqu = np.random.default_rng(4).uniform(1.0, 2.0, (3, *shape)).astype('<f4')
    record = dict(storage_format='lossless', shape=list(shape), dtype='float32', compression=compress)
    coordinates = dict(
        wavelength_nm=np.arange(4, dtype=float),
        solar_elevation_deg=np.arange(2, dtype=float),
        view_elevation_deg=np.arange(3, dtype=float),
        relative_azimuth_deg=np.arange(3, dtype=float),
        units=radiance_table.UNITS,
    )
    if compress == 'zstd':
        if not _has_zstd():
            pytest.skip('requires zstd')
        stored = dict(iqu_zstd=np.frombuffer(stokes._zstd_compress(stokes._shuffle_bytes(iqu)), dtype='u1'))
    else:
        stored = dict(zip('IQU', iqu))
    path = tmp_path / 'stokes.npz'

    def load(meta, arrays=stored):
        np.savez(path, **arrays, **coordinates, meta=json.dumps(meta))
        return stokes.load_stokes(path)

    np.testing.assert_array_equal(load(record)['I'], iqu[0])
    optional = ['shape', 'compression'] + (['dtype'] if compress == 'none' else [])  # zstd bytes need the dtype
    for key in optional:
        assert load({k: v for k, v in record.items() if k != key})['I'].shape == shape
    wrong = [
        ('shape', [2, 4, 3]), ('shape', [24]), ('shape', None), ('dtype', 'float64'),
        ('compression', 'none' if compress == 'zstd' else 'zstd'), ('compression', 'lzma'),
        ('dtype', None), ('dtype', ['float32']),
    ]
    for key, value in wrong:
        with pytest.raises(ValueError, match='^E_STOKES_ARCHIVE:'):
            load(dict(record, **{key: value}))
    if compress == 'none':
        assert load(dict(record, compression='zlib'))['I'].shape == shape
        with pytest.raises(ValueError, match='^E_STOKES_ARCHIVE: meta dtype'):
            load(record, dict(stored, U=iqu[2].astype('f8')))


def test_zstandard_package_reads_what_the_command_line_tool_wrote(monkeypatch):
    import shutil

    zstandard = pytest.importorskip('zstandard')
    binary = shutil.which('zstd')
    if binary is None:
        pytest.skip('requires the zstd command')
    data = np.arange(30000, dtype='<f4').tobytes()
    backends = (('cli', binary), ('zstandard', zstandard))
    for writer in backends:
        monkeypatch.setattr(stokes, '_zstd_backend', lambda: writer)
        packed = stokes._zstd_compress(data)
        for reader in backends:
            monkeypatch.setattr(stokes, '_zstd_backend', lambda: reader)
            assert stokes._zstd_decompress(packed) == data


def test_replay_with_attach_cache_off(tmp_path, monkeypatch):
    state = walkthrough.example_state()
    state['stratosphere'] = dict(status='enabled')
    state['parameters']['stratosphere_tau550'] = 0.004
    cfg = settings_for(SimpleNamespace(reduced=True, settings_json=None))
    prepare = tmp_path / 'prepare'
    create = partial(create_configured, sun_scale=1)
    monkeypatch.setattr(stokes, 'create_configured', create)
    monkeypatch.setattr(build, 'create_configured', create)
    for pool in ('GROUND', 'COLUMN', 'SUN', 'GEOMETRY'):
        monkeypatch.setenv(f'SOSFUSE2_{pool}_WORKERS', '1')
    monkeypatch.delenv('STRATO_ATTACH_CACHE', raising=False)
    s, _ = create(prepare / 'prepare_0', cfg, np.array(cfg['wavelengths_nm']), 'numpy', state)
    field = np.zeros((s.geo.ns, 10 + 2 * s.kernel.K, s.W), 'f4')
    source = save_source(tmp_path, s, field, cfg, state)

    cwd = tmp_path / 'cwd'
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(stratosphere, '_GEOM_MEMO', {})  # Exercise a cold attach during replay.
    _, suns, el, az = radiance_table.axes(True)
    out = tmp_path / 'stokes.npz'
    monkeypatch.setattr(sys, 'argv', ['stokes', '--source', str(source), '--prepare', str(prepare), '--out', str(out),
                                      '--sun', str(suns[0]), '--view', str(el[0]), str(az[0]), '--attach-cache', 'off'])
    stokes.main()
    assert list(cwd.iterdir()) == []

    states = tmp_path / 'states.json'
    states.write_text(json.dumps(dict(states=[state])))
    table = tmp_path / 'table.npz'
    monkeypatch.setattr(sys, 'argv', ['radiance_table', '--states', str(states), '--id', state['id'],
                                      '--source', str(source), '--prepare', str(prepare), '--out', str(table),
                                      '--backend', 'numpy', '--reduced'])
    radiance_table.main()
    with np.load(out) as spectra, np.load(table) as sky:
        np.testing.assert_allclose(spectra['I'][0, 0], sky['radiance'][0, 0, 0], rtol=1e-3)


def test_late_output_keeps_the_other_archive(tmp_path, monkeypatch):
    out = tmp_path / 'results.npz'
    write = stokes._write_npz

    def competing_writer(stream, entries, **kwargs):
        write(stream, entries, **kwargs)
        out.write_bytes(b'already published')

    monkeypatch.setattr(stokes, '_write_npz', competing_writer)
    with pytest.raises(FileExistsError, match='E_STOKES_OUTPUT_EXISTS'):
        stokes._publish_stokes(out, {'I': np.array([1.0])}, 'zlib')
    assert out.read_bytes() == b'already published'
    assert list(tmp_path.iterdir()) == [out]


def test_output_parent_checked_before_opening_source(tmp_path):
    with pytest.raises(NotADirectoryError, match='E_STOKES_OUTPUT_DIR'):
        stokes.export_stokes(tmp_path / 'absent.npz', tmp_path, tmp_path / 'absent' / 'out.npz', [0], [[90, 0]])


def test_zero_intensity_and_unpolarised_angle():
    degree, angle = stokes.linear_polarisation(np.array([0., 1., 1.]), np.zeros(3), np.array([0., 0., -1.]))
    np.testing.assert_equal(degree, [np.nan, 0., 1.])
    np.testing.assert_equal(angle, [np.nan, np.nan, -45.])


def _unclear_cuda():
    raise ValueError('E_BACKEND_AUTO: CuPy is installed but nvidia-smi is not on PATH; '
                     'pass --backend cupy or --backend numpy')


def test_resolve_observer_backend(monkeypatch):
    plain = {}
    refracted = dict(solar_refraction=True)
    assert stokes.resolve_observer_backend('cupy', plain, 'auto', cuda=lambda: True) == 'cupy'
    assert stokes.resolve_observer_backend('cupy', plain, 'auto', cuda=lambda: False) == 'numpy'
    assert stokes.resolve_observer_backend('cupy', plain, 'numpy', cuda=lambda: True) == 'numpy'
    assert stokes.resolve_observer_backend('cupy', plain, 'cupy', cuda=lambda: False) == 'cupy'
    assert stokes.resolve_observer_backend('numpy', plain, 'auto', cuda=lambda: True) == 'numpy'
    assert stokes.resolve_observer_backend('numpy', plain, 'cupy', cuda=lambda: False) == 'cupy'
    assert stokes.resolve_observer_backend('cupy', refracted, 'auto', cuda=lambda: True) == 'numpy'
    with pytest.raises(ValueError, match='E_STOKES_REFRACTION_BACKEND'):
        stokes.resolve_observer_backend('cupy', refracted, 'cupy', cuda=lambda: True)
    with pytest.raises(ValueError, match='E_STOKES_OBSERVER_BACKEND'):
        stokes.resolve_observer_backend('cupy', plain, 'other')

    # An unclear CUDA check stops auto for a CUDA source and names the stokes option; other sources skip the check.
    monkeypatch.setattr(flags_env, 'cuda_device_present', _unclear_cuda)
    with pytest.raises(ValueError, match=r'^E_BACKEND_AUTO: CuPy .*; pass --observer-backend cupy or '
                                         r'--observer-backend numpy$'):
        stokes.resolve_observer_backend('cupy', plain, 'auto')
    assert stokes.resolve_observer_backend('numpy', plain, 'auto') == 'numpy'
    assert stokes.resolve_observer_backend('cupy', refracted, 'auto') == 'numpy'
    assert stokes.resolve_observer_backend('cupy', plain, 'numpy') == 'numpy'


def test_export_stokes_observer_backend_meta_and_geometry_cache(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    for pool in ('GROUND', 'COLUMN', 'SUN', 'GEOMETRY'):
        monkeypatch.setenv(f'SOSFUSE2_{pool}_WORKERS', '1')
    state = walkthrough.example_state()
    state['parameters'].update(aod550=0., albedo=0.2, ozone_du=0., no2_du=0., stratosphere_tau550=0.)
    cfg = resolve_settings(settings_for(SimpleNamespace(reduced=True, settings_json=None)), state)
    wl = np.array(cfg['wavelengths_nm'])
    seen_cache = []

    def tracking_create(*args, **kwargs):
        seen_cache.append(kwargs.get('geometry_cache'))
        return create_configured(*args, sun_scale=1, **kwargs)

    monkeypatch.setattr(stokes, 'create_configured', tracking_create)
    prepare = tmp_path / 'prepare'
    s, _ = create_configured(prepare / 'prepare_0', cfg, wl, 'numpy', state, sun_scale=1,
                             geometry_cache=tmp_path / 'seed_cache')
    field = np.zeros((s.geo.ns, 10 + s.kernel.K, s.W), 'f4')
    field[:, :4, 0] = [1.2e-6, 0.6e-6, 1.4e-6, 0.3e-6]
    source = save_source(tmp_path, s, field, cfg, state, backend='cupy')
    views = np.array([[90., 0.], [35., 50.]])
    custom_cache = tmp_path / 'custom_geo_cache'

    # Auto mode falls back to numpy when CUDA is absent, while preserving source_backend='cupy'.
    monkeypatch.setattr(flags_env, 'cuda_device_present', lambda: False)
    out_auto = tmp_path / 'stokes_auto.npz'
    argv = ['stokes', '--source', str(source), '--prepare', str(prepare), '--out', str(out_auto),
            '--sun', '-3', '--geometry-cache', str(custom_cache)]
    for elevation, azimuth in views:
        argv.extend(['--view', str(elevation), str(azimuth)])
    monkeypatch.setattr(sys, 'argv', argv)
    stokes.main()
    assert seen_cache == [custom_cache]
    with np.load(out_auto, allow_pickle=False) as saved:
        meta = json.loads(str(saved['meta']))
        assert meta['source_backend'] == 'cupy'
        assert meta['observer_backend'] == 'numpy'
        assert meta['observer_directions'] == 'exact'
        assert meta['storage_format'] == 'lossless'
        assert meta['compression'] == 'none'
        assert meta['dtype'] == 'float32'

    # CLI --storage quantized --exact records metadata cleanly.
    out_q = tmp_path / 'stokes_q.npz'
    monkeypatch.setattr(sys, 'argv', argv[:6] + [str(out_q)] + argv[7:] + ['--storage', 'quantized', '--exact'])
    stokes.main()
    loaded_q = stokes.load_stokes(out_q)
    assert loaded_q['meta']['storage_format'] == stokes.STOKES_Q_FORMAT
    assert loaded_q['meta']['compression'] == 'zlib'
    assert loaded_q['meta']['dtype'] == 'uint16/int16'
    assert loaded_q['meta']['observer_directions'] == 'exact'

    # An unclear CUDA check stops the CLI with the reason before any output is written.
    monkeypatch.setattr(flags_env, 'cuda_device_present', _unclear_cuda)
    out_unclear = tmp_path / 'stokes_unclear.npz'
    monkeypatch.setattr(sys, 'argv', argv[:6] + [str(out_unclear)] + argv[7:])
    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        stokes.main()
    assert stop.value.code == 2
    assert 'E_BACKEND_AUTO: CuPy is installed but nvidia-smi is not on PATH' in capsys.readouterr().err
    assert not out_unclear.exists()

    # Explicit --observer-backend numpy overrides even when CUDA is reported present.
    monkeypatch.setattr(flags_env, 'cuda_device_present', lambda: True)
    out_np = tmp_path / 'stokes_np.npz'
    summary = stokes.export_stokes(source, prepare, out_np, [-3.], views,
                                   observer_backend='numpy', geometry_cache=custom_cache)
    assert summary['source_backend'] == 'cupy'
    assert summary['observer_backend'] == 'numpy'
    assert summary['create_seconds'] >= 0.0 and summary['query_seconds'] >= 0.0
    with np.load(out_np, allow_pickle=False) as saved:
        meta = json.loads(str(saved['meta']))
        assert meta['source_backend'] == 'cupy'
        assert meta['observer_backend'] == 'numpy'

    # Legacy path (restored_settings -> None) also separates source_backend and observer_backend.
    legacy_calls = []

    def fake_build(st, prep, red, backend_arg):
        legacy_calls.append(('build', backend_arg))
        return s, None, cfg

    def fake_load(snap, solver, wls, *, settings=None, backend=None, full_settings=False):
        legacy_calls.append(('load', backend))
        return field

    monkeypatch.setattr(source_records, 'restored_settings', lambda *a, **kw: None)
    monkeypatch.setattr(radiance_table, 'build_solver', fake_build)
    monkeypatch.setattr(source_records, 'load_source', fake_load)
    out_legacy = tmp_path / 'stokes_legacy.npz'
    stokes.export_stokes(source, prepare, out_legacy, [-3.], views, observer_backend='numpy')
    assert legacy_calls == [('build', 'numpy'), ('load', 'cupy')]
    with np.load(out_legacy, allow_pickle=False) as saved:
        meta = json.loads(str(saved['meta']))
        assert meta['source_backend'] == 'cupy'
        assert meta['observer_backend'] == 'numpy'


def test_cuda_bundle_path_defaults_exact_and_geometry_reuse(tmp_path, monkeypatch):
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    for pool in ('GROUND', 'COLUMN', 'SUN', 'GEOMETRY'):
        monkeypatch.setenv(f'SOSFUSE2_{pool}_WORKERS', '1')
    state = walkthrough.example_state()
    state['parameters'].update(aod550=0., albedo=0.2, ozone_du=0., no2_du=0., stratosphere_tau550=0.)
    cfg = resolve_settings(settings_for(SimpleNamespace(reduced=True, settings_json=None)), state)
    wl = np.array(cfg['wavelengths_nm'])
    s, _ = create_configured(tmp_path / 'prepare_0', cfg, wl, 'numpy', state, sun_scale=1,
                             geometry_cache=tmp_path / 'cache')
    field = np.zeros((s.geo.ns, 10 + s.kernel.K, s.W), 'f4')
    field[:, :4, 0] = [1.2e-6, 0.6e-6, 1.4e-6, 0.3e-6]
    base_views = np.array([[90., 0.], [90., 45.], [35., 50.], [35., -50.]])
    extra = np.column_stack([np.linspace(10., 80., 66), np.linspace(-150., 150., 66)])
    views = np.vstack([base_views, extra])
    suns = np.array([0., -3., -6.])
    expected = stokes.query_stokes(s, field, suns, views)

    sync_calls = []

    class FakeStream:
        @staticmethod
        def synchronize():
            sync_calls.append(True)

    class FakeCuda:
        @staticmethod
        def get_current_stream():
            return FakeStream

    class FakeXP:
        cuda = FakeCuda

        @staticmethod
        def asarray(value):
            return np.array(value, copy=True)

    bundle_calls = []
    launch_calls = []

    def fake_bundle(solver, rays):
        count = sum(len(g['d']) for g in rays)
        bundle_calls.append(count)
        return SimpleNamespace(packs=rays)

    def fake_launch(solver, device_field, first, bundle, table_query):
        launch_calls.append((first, bundle, table_query, device_field))
        parts = [
            numpy_reference.transport(g, solver.kernel.setup(solver, g['nq']), device_field, first=first)
            for g in bundle.packs
        ]
        return np.concatenate(parts)

    monkeypatch.setattr(s.kernel, 'xp', FakeXP)
    monkeypatch.setattr(stokes, 'cell_bundle', fake_bundle)
    monkeypatch.setattr(stokes, '_launch', fake_launch)

    # Default on CUDA selects table_query=True and reuses geometry across wavelength chunks.
    geometry = {}
    actual = stokes.query_stokes(s, field, suns, views, batch=2, geometry=geometry)
    _assert_stokes_close(actual, expected, rtol=1e-3)
    assert bundle_calls == [2 * len(views), len(views)]
    assert [call[0] for call in launch_calls] == [True, False, True, False]
    assert launch_calls[0][1] is launch_calls[1][1]
    assert launch_calls[2][1] is launch_calls[3][1]
    assert all(call[2] is True for call in launch_calls)
    assert all(call[3] is launch_calls[0][3] for call in launch_calls)
    assert len(sync_calls) == 2

    # Second chunk reuses the cached bundles without rebuilding them, and exact mode passes table_query=False.
    launch_calls.clear()
    exact_actual = stokes.query_stokes(s, field, suns, views, batch=2, table_query=False, geometry=geometry)
    _assert_stokes_close(exact_actual, expected, rtol=1e-3)
    assert bundle_calls == [2 * len(views), len(views)]
    assert launch_calls and all(call[2] is False for call in launch_calls)

    # export_stokes records tabulated by default on CUDA and exact when exact=True.
    monkeypatch.delenv('SOSFUSE2_COMPILE_CACHE', raising=False)
    source = save_source(tmp_path, s, field, cfg, state, backend='cupy')
    monkeypatch.setattr(flags_env, 'cuda_device_present', lambda: True)
    monkeypatch.setattr(
        radiance_table,
        'source_chunks',
        lambda *a, **kw: iter([(s, field, wl, 0.0, {})]),
    )
    out_tab = tmp_path / 'cuda_tab.npz'
    out_exact = tmp_path / 'cuda_exact.npz'
    launch_calls.clear()
    stokes.export_stokes(source, tmp_path / 'prep_t', out_tab, suns, base_views, observer_backend='auto')
    assert launch_calls and all(call[2] is True for call in launch_calls)
    assert stokes.load_stokes(out_tab)['meta']['observer_directions'] == 'tabulated'
    assert stokes.load_stokes(out_tab)['meta']['observer_backend'] == 'cupy'

    launch_calls.clear()
    stokes.export_stokes(source, tmp_path / 'prep_e', out_exact, suns, base_views, observer_backend='auto', exact=True)
    assert launch_calls and all(call[2] is False for call in launch_calls)
    assert stokes.load_stokes(out_exact)['meta']['observer_directions'] == 'exact'

    monkeypatch.setattr(s, 'solar_beams', [], raising=False)
    with pytest.raises(ValueError, match='E_STOKES_REFRACTION_BACKEND'):
        stokes.query_stokes(s, field, suns[:1], base_views)


def test_cuda_stokes_equivalence(tmp_path, monkeypatch):
    if not _has_cuda():
        pytest.skip('CUDA device required')
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    for pool in ('GROUND', 'COLUMN', 'SUN', 'GEOMETRY'):
        monkeypatch.setenv(f'SOSFUSE2_{pool}_WORKERS', '1')
    monkeypatch.delenv('STRATO_ATTACH_CACHE', raising=False)
    state = walkthrough.example_state()
    state['stratosphere'] = dict(status='enabled')
    state['parameters']['stratosphere_tau550'] = 0.004
    cfg = resolve_settings(settings_for(SimpleNamespace(reduced=True, settings_json=None)), state)
    wl = np.array(cfg['wavelengths_nm'])
    create = partial(create_configured, sun_scale=1)
    monkeypatch.setattr(stokes, 'create_configured', create)
    cache_dir = tmp_path / 'geo_cache'
    s_np, _ = create(tmp_path / 'prep_np' / 'prepare_0', cfg, wl, 'numpy', state, geometry_cache=cache_dir)
    s_gpu, _ = create(tmp_path / 'prep_gpu' / 'prepare_0', cfg, wl, 'cupy', state, geometry_cache=cache_dir)

    suns = np.array([0., -3., -6.])
    views = np.array([[90., 0.], [90., 45.], [35., 50.], [35., -50.]])
    field_zero = np.zeros((s_np.geo.ns, 10 + 2 * s_np.kernel.K, s_np.W), 'f4')

    # First order alone: direct sun + ground-reflected scattering + stratosphere.
    first_np = stokes.query_stokes(s_np, field_zero, suns, views)
    first_gpu = stokes.query_stokes(s_gpu, field_zero, suns, views)
    _assert_stokes_close(first_gpu, first_np, rtol=1e-3)

    # Nonzero xz diffuse tensor + tropospheric and stratospheric SH multiple scattering.
    field = field_zero.copy()
    field[:, :4, 0] = [1.2e-6, 0.6e-6, 1.4e-6, 0.3e-6]
    field[:, 10, 0] = 8.0e-7
    field[:, 10 + s_np.kernel.K, 0] = 5.0e-7
    total_np = stokes.query_stokes(s_np, field, suns, views)
    total_gpu = stokes.query_stokes(s_gpu, field, suns, views)
    total_gpu_exact = stokes.query_stokes(s_gpu, field, suns, views, table_query=False)
    _assert_stokes_close(total_gpu - first_gpu, total_np - first_np, rtol=1e-3)
    _assert_stokes_close(total_gpu, total_np, rtol=1e-3)
    _assert_stokes_close(total_gpu_exact, total_np, rtol=1e-3)

    # Frame rotation at zenith, mirror U sign flip, scalar table I match and DoLP agreement.
    interleaved = np.zeros((s_gpu.geo.ns, field.shape[1], 2 * s_gpu.W), 'f4')
    interleaved[..., ::2] = field
    for j, sun in enumerate(suns):
        scale = float(np.max(np.abs(total_np[j, :, 0, 0])))
        scalar = sum(s_gpu.query(float(sun), *views.T, field=interleaved, first=f) for f in (True, False))[:, 0, 0]
        assert float(np.max(np.abs(total_gpu[j, :, 0, 0] - scalar))) <= 1e-3 * scale
        assert float(np.max(np.abs(total_gpu[j, 2, 0] - total_gpu[j, 3, 0] * [1, 1, -1]))) <= 1e-3 * scale
        rot = np.array([total_gpu[j, 0, 0, 0], -total_gpu[j, 0, 0, 2], total_gpu[j, 0, 0, 1]])
        assert float(np.max(np.abs(total_gpu[j, 1, 0] - rot))) <= 1e-3 * scale

    dolp_np, _ = stokes.linear_polarisation(*np.moveaxis(total_np, -1, 0))
    dolp_gpu, _ = stokes.linear_polarisation(*np.moveaxis(total_gpu, -1, 0))
    positive = (total_np[..., 0] > 0) & (total_gpu[..., 0] > 0)
    assert positive.all()
    np.testing.assert_allclose(dolp_gpu[positive], dolp_np[positive], atol=1e-3, rtol=1e-3)

    # End-to-end export_stokes + load_stokes round-trip across default, exact and quantized modes.
    # The CUDA runs name cupy, so they do not depend on the host check behind auto; the auto choice has its own
    # tests (test_resolve_observer_backend and the export tests above).
    source = save_source(tmp_path, s_gpu, field, cfg, state, backend='cupy')
    out_np = tmp_path / 'out_np.npz'
    out_gpu = tmp_path / 'out_gpu.npz'
    out_exact = tmp_path / 'out_exact.npz'
    out_quant = tmp_path / 'out_quant.npz'
    stokes.export_stokes(source, tmp_path / 'run_np', out_np, suns, views,
                         observer_backend='numpy', geometry_cache=cache_dir)
    stokes.export_stokes(source, tmp_path / 'run_gpu', out_gpu, suns, views,
                         observer_backend='cupy', geometry_cache=cache_dir)
    stokes.export_stokes(source, tmp_path / 'run_exact', out_exact, suns, views,
                         observer_backend='cupy', exact=True, geometry_cache=cache_dir)
    stokes.export_stokes(source, tmp_path / 'run_quant', out_quant, suns, views,
                         observer_backend='cupy', storage='quantized', geometry_cache=cache_dir)
    ref_loaded = stokes.load_stokes(out_np)
    ref_iqu = np.stack([ref_loaded[k] for k in 'IQU'], axis=-1)
    assert ref_loaded['meta']['source_backend'] == 'cupy'
    assert ref_loaded['meta']['observer_backend'] == 'numpy'
    assert ref_loaded['meta']['observer_directions'] == 'exact'

    for path, exp_dir, exp_fmt, exp_cmp in (
        (out_gpu, 'tabulated', 'lossless', 'none'),
        (out_exact, 'exact', 'lossless', 'none'),
        (out_quant, 'tabulated', stokes.STOKES_Q_FORMAT, 'zlib'),
    ):
        got = stokes.load_stokes(path)
        assert got['meta']['source_backend'] == 'cupy'
        assert got['meta']['observer_backend'] == 'cupy'
        assert got['meta']['observer_directions'] == exp_dir
        assert got['meta']['storage_format'] == exp_fmt
        assert got['meta']['compression'] == exp_cmp
        _assert_stokes_close(np.stack([got[k] for k in 'IQU'], axis=-1), ref_iqu, rtol=1e-3)


def test_table_query_takes_density_from_source(tmp_path):
    density = {'density_profile': 'usstd76', 'ozone_profile': 'usstd76', 'rayleigh_column': 'usstd'}
    path = tmp_path / 'source.npz'
    np.savez(path, source_record=np.array(json.dumps({'state': {'id': 'clear_89', 'density': density}})))
    assert radiance_table.with_source_density(path, {'id': 'clear_89'})['density'] == density
    assert 'density' not in radiance_table.with_source_density(path, {'id': 'clear_02'})
    own = {'id': 'clear_89', 'density': {'density_profile': 'exp8'}}
    assert radiance_table.with_source_density(path, own) is own
    damaged = tmp_path / 'damaged.npz'
    damaged.write_bytes(path.read_bytes()[:40])
    plain = {'id': 'clear_89'}
    assert radiance_table.with_source_density(damaged, plain) is plain
    with pytest.raises(ValueError, match='E_SOURCE_RECORD'):
        radiance_table.load_source(damaged, None, [550.0])


def test_export_stokes_strips_external_optics_paths(tmp_path, monkeypatch):
    """Published Stokes metadata replaces external absolute optics_table paths with filenames only."""
    import shutil
    from sosfuse2.atmosphere import tropo_mie

    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    for pool in ('GROUND', 'COLUMN', 'SUN', 'GEOMETRY'):
        monkeypatch.setenv(f'SOSFUSE2_{pool}_WORKERS', '1')
    state = walkthrough.example_state()
    state['parameters'].update(aod550=0.02, albedo=0.2, ozone_du=0., no2_du=0., o4=False, stratosphere_tau550=0.004)
    strato_table = tmp_path / 'ext_strato' / 'custom_strato.json'
    tropo_table = tmp_path / 'ext_tropo' / 'custom_tropo.json'
    strato_table.parent.mkdir()
    tropo_table.parent.mkdir()
    shutil.copyfile(stratosphere.DEFAULT, strato_table)
    shutil.copyfile(tropo_mie.DEFAULT, tropo_table)
    state['stratosphere'] = dict(status='enabled', optics_table=str(strato_table))
    state['troposphere_phase'] = dict(status='enabled', model='mie', optics_table=str(tropo_table))
    cfg = resolve_settings(settings_for(SimpleNamespace(reduced=True, settings_json=None)), state)
    wl = np.array(cfg['wavelengths_nm'])
    create = partial(create_configured, sun_scale=1)
    monkeypatch.setattr(stokes, 'create_configured', create)
    prepare = tmp_path / 'prepare'
    s, _ = create(prepare / 'prepare_0', cfg, wl, 'numpy', state, geometry_cache=tmp_path / 'cache')
    field = np.zeros((s.geo.ns, 10 + 2 * s.kernel.K, s.W), 'f4')
    field[:, :4, 0] = [1.2e-6, 0.6e-6, 1.4e-6, 0.3e-6]
    source = tmp_path / 'source.npz'
    run_storage.write_source(
        tmp_path, [field], s.geo.h, s.geo.chi, wl,
        physical=components.physics(), optics=components.optics_state(state),
        record=dict(
            state=components.canonical_state(state),
            external_optics_sha256=components.optics_table_hashes(state, external_only=True, solver=s),
            settings=cfg, backend='numpy', anderson_tol=cfg['anderson_tol'], polarization_model='depolarizing',
        ),
    )
    out = tmp_path / 'stokes_ext.npz'
    stokes.export_stokes(source, prepare, out, [-3.], np.array([[90., 0.]]), geometry_cache=tmp_path / 'cache')
    loaded = stokes.load_stokes(out)
    pub_state = loaded['meta']['state']
    assert set(pub_state) == set(components.canonical_state(state))
    assert pub_state['stratosphere']['optics_table'] == 'custom_strato.json'
    assert pub_state['troposphere_phase']['optics_table'] == 'custom_tropo.json'
    raw_meta = json.dumps(loaded['meta'])
    assert str(tmp_path) not in raw_meta
