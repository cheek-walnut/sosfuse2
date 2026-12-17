"""Export and read linear Stokes spectra for selected sky directions from a stored source."""

import argparse
import copy
import json
import math
import os
import shutil
import subprocess
import time
import zipfile
from functools import partial
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import TemporaryDirectory

import numpy as np

from ..backends import flags_env, numpy_reference, vram_trace
from ..foundation import paths
from ..precompute import host_cache
from ..solve.build import create_configured
from . import radiance_table

STOKES_Q_FORMAT = 'stokes_q/1'
STOKES_Q_LEVELS = 65534  # 0 marks I == 0; 1..65535 quantize ln(I) over [log_lo, log_hi]
STOKES_Q_MAX_WIDTH = 26.2  # exp(26.2 / (2 * 65534)) - 1 = 1.9992e-4 < 2e-4
STOKES_Q_QU_SCALE = 32767  # Q/I, U/I in [-1, 1] -> int16, max error 1.53e-5
STORAGE_FORMATS = ('lossless', 'quantized')
COMPRESSIONS = ('none', 'zlib', 'zstd')
ZLIB_LEVEL = 1
ZSTD_LEVEL = 3


def meridian_pack(raw, elevation, azimuth):
    """Put the sightline on local y so the stored xx, zz and xz span the entire transverse tensor."""
    ex, ey, up = raw['target'].transpose(2, 0, 1)
    e, a = np.deg2rad(elevation)[:, None], np.deg2rad(azimuth)[:, None]
    horizontal = np.cos(a) * ex + np.sin(a) * ey
    x = np.cos(e) * up - np.sin(e) * horizontal
    d = raw['d']
    target = np.stack([x, d, np.cross(x, d)], axis=-1)
    dloc = np.broadcast_to([0., 1., 0.], d.shape)
    return dict(raw, target=target, dloc=dloc)


def capture_views(s, sun, views, block=4096):
    """Meridian-frame ray packs of one solar elevation, in blocks of `block` sightlines.

    The directions are those of Solver.query (solve/engine_core.py), which packs 64 sightlines at a time
    through a recording transport. Every array row depends on its own sightline only.
    """
    b = s.ctx.b
    e, z = np.deg2rad(views).T
    p, up, ex = b.sh.old.probe.frame(np.array(b.R + b.sh.OBS), np.deg2rad(90 - float(sun)))
    ey = np.cross(up, ex)
    d = np.sin(e)[:, None] * up + np.cos(e)[:, None] * (np.cos(z)[:, None] * ex + np.sin(z)[:, None] * ey)
    n = getattr(s.geo, 'query_n', 24)
    return [
        meridian_pack(s.geo.pack(np.broadcast_to(p, d[j:j + block].shape), d[j:j + block], n), *views[j:j + block].T)
        for j in range(0, len(d), block)
    ]


def _to_stokes(first, multiple, solar):
    total = np.add(first, multiple, dtype='f8')
    out = np.empty((*total.shape[:-1], 3), dtype='f8')
    np.add(total[..., 0], total[..., 2], out=out[..., 0])
    np.subtract(total[..., 0], total[..., 2], out=out[..., 1])
    np.multiply(total[..., 3], 2.0, out=out[..., 2])
    out *= solar[:, None]
    return out


def cell_bundle(s, rays):
    """CUDA bundle built from whole captured batches, without one Python object per sightline.

    Every sightline is its own cell and keeps its own meridian frame: the arrays equal those of
    bundle_queries._bundle(s, rays, 1).
    """
    from ..foundation.timers import stage
    from ..solve.ray_geometry import Bundle, _csr_vector

    with stage('table_bundle'):
        bundle = Bundle.__new__(Bundle)
        with stage('bundle_pack'):
            if rays[0].get('curved_view'):
                bundle.curved_view = True
            bundle.nq = rays[0]['nq']
            if any(g['nq'] != bundle.nq for g in rays):
                raise ValueError('E_QUADRATURE: mixed path orders')
            start = np.concatenate([g['p'] for g in rays])
            bundle.rays = len(start)
            bundle.cells = bundle.rays
            sizes = np.ones(bundle.rays, 'i8')
            frames = np.concatenate([g['target'] for g in rays])
            counts, values, lower = [], [], []
            i = 0
            while i < len(rays):  # consecutive batches with one edge width share one array call
                j = i + 1
                while j < len(rays) and rays[j]['edges'].shape[1] == rays[i]['edges'].shape[1]:
                    j += 1
                ec, ev, fl = _csr_vector(np.concatenate([g['edges'] for g in rays[i:j]]),
                                         np.concatenate([g['lower'] for g in rays[i:j]]))
                counts.append(ec)
                values.append(ev)
                lower.append(fl)
                i = j
            counts, lower = np.concatenate(counts), np.concatenate(lower)
        bundle._finish(rays, s.kernel.xp, start, frames, sizes, counts, values, lower,
                       int(np.sum(counts, dtype='i8')), hasattr(s, 'solar_beams'))
        bundle.sizes = [len(g['d']) for g in rays]
    return bundle


def _launch(s, field, first, bundle, table_query):
    from ..foundation.timers import stage

    with stage('table_launch', device=True):
        _, _, query = s.kernel.launch(bundle, s, field, first, 2, table_query=table_query)
    with stage('table_d2h', device=True):
        value = s.kernel.host(query)
    if value.shape != (bundle.rays, s.W, 4):
        raise RuntimeError('E_QUERY_SHAPE')
    return value


def _cuda_available():
    """flags_env.cuda_device_present with the advice of its E_BACKEND_AUTO messages given for --observer-backend."""
    try:
        return flags_env.cuda_device_present()
    except ValueError as exc:
        text = str(exc)
        if text.startswith('E_BACKEND_AUTO:'):
            raise ValueError(text.replace('--backend', '--observer-backend')) from None
        raise


def resolve_observer_backend(source_backend, settings, requested='auto', *, cuda=None):
    """Select the observer transport backend for one stored source.

    'auto' checks for a CUDA device only for an unrefracted source solved on CUDA. Where that check is unclear
    (E_BACKEND_AUTO, as for run_state --backend auto), it raises instead of choosing the slower NumPy observer."""
    if requested not in ('auto', 'cupy', 'numpy'):
        raise ValueError("E_STOKES_OBSERVER_BACKEND: expected 'auto', 'cupy' or 'numpy'")
    refracted = bool(settings.get('solar_refraction')) if isinstance(settings, dict) else False
    if requested == 'numpy':
        return 'numpy'
    if requested == 'cupy':
        if refracted:
            raise ValueError('E_STOKES_REFRACTION_BACKEND: refracted sources require the numpy observer backend')
        return 'cupy'
    if source_backend == 'cupy' and not refracted and (cuda or _cuda_available)():
        return 'cupy'
    return 'numpy'


def query_stokes(s, field, suns, views, *, batch=25, table_query=True, geometry=None):
    """Return I, Q, U in (solar elevation, paired view, wavelength, component) order.

    field has the packed source.npz layout. Angles are in degrees. Each view is
    (elevation, signed azimuth from the Sun). Each ray keeps its own meridian frame.
    On CUDA table_query=True (default) uses the tabulated angular approximation of the radiance
    table; table_query=False contracts each direction directly.
    geometry is a dictionary the caller keeps while it queries the wavelength chunks of one source:
    the CUDA ray bundles do not depend on wavelength and are built once and kept there.
    """
    suns, views = np.asarray(suns, dtype=float), np.asarray(views, dtype=float)
    if suns.ndim != 1 or not suns.size or not np.isfinite(suns).all() or np.any(abs(suns) > 90):
        raise ValueError('E_STOKES_SUN: expected solar elevations in [-90, 90]')
    if (views.ndim != 2 or not len(views) or views.shape[1] != 2 or not np.isfinite(views).all()
            or np.any((views[:, 0] < 0) | (views[:, 0] > 90))):
        raise ValueError('E_STOKES_VIEW: expected sky elevations in [0, 90] and finite azimuths')
    if batch < 1:
        raise ValueError('E_STOKES_BATCH: batch must be positive')
    field = np.ascontiguousarray(field, dtype='f4')
    expected = (s.geo.ns, 10 + s.kernel.K * (2 if getattr(s, 'strato', None) is not None else 1), s.W)
    if field.shape != expected:
        raise ValueError(f'E_SOURCE_SHAPE: {field.shape}')
    result = np.empty((len(suns), len(views), s.W, 3), dtype='f8')
    dummy = np.empty(0, 'f4')
    if s.kernel.xp is np:
        for i, sun in enumerate(suns):
            offset = 0
            for raw in radiance_table._capture(s, sun, *views.T, dummy):
                rows = slice(offset, offset + len(raw['d']))
                ray = meridian_pack(raw, *views[rows].T)
                constants = s.kernel.setup(s, raw['nq'])
                first = numpy_reference.transport(ray, constants, field, first=True)
                multiple = numpy_reference.transport(ray, constants, field, first=False)
                result[i, rows] = _to_stokes(first, multiple, s.solar)
                offset = rows.stop
    else:
        from ..foundation.timers import stage

        if hasattr(s, 'solar_beams'):
            raise ValueError('E_STOKES_REFRACTION_BACKEND: refracted sources require the numpy observer backend')
        xp = s.kernel.xp
        with vram_trace.item('query.source'):
            device_field = xp.asarray(field)
        if geometry is not None:
            key = (suns.tobytes(), views.tobytes(), batch, s.geo.ns,
                   np.asarray(s.geo.h).tobytes(), np.asarray(s.geo.chi).tobytes())
            if geometry.get('key') != key:
                geometry.clear()
                geometry['key'] = key
        for b0 in range(0, len(suns), batch):
            part = range(b0, min(b0 + batch, len(suns)))
            bundle = None if geometry is None else geometry.get(b0)
            if bundle is None:
                with stage('table_capture'):
                    flat = [g for i in part for g in capture_views(s, suns[i], views)]
                bundle = cell_bundle(s, flat)
                del flat
                if geometry is not None:
                    geometry[b0] = bundle
            try:
                first = _launch(s, device_field, True, bundle, table_query)
                multiple = _launch(s, device_field, False, bundle, table_query)
                s.kernel.sync()
            finally:
                del bundle
            with stage('stokes_host'):
                values = _to_stokes(first, multiple, s.solar)
                del first, multiple
                result[part.start:part.stop] = values.reshape(len(part), len(views), s.W, 3)
    if not np.isfinite(result).all() or np.any(result[..., 0] < 0):
        raise ValueError('E_STOKES_RADIANCE: nonfinite Stokes component or negative intensity')
    return result


def linear_polarisation(i, q, u):
    amplitude = np.hypot(q, u)
    degree = np.divide(amplitude, i, where=i > 0, out=np.full_like(amplitude, np.nan))
    angle = np.where((i > 0) & (amplitude > 0), 0.5 * np.rad2deg(np.arctan2(u, q)), np.nan)
    return degree, angle.astype(amplitude.dtype, copy=False)


def _pack_u16_planes(u16, axis):
    diff = np.diff(u16.astype('<u2', copy=False), axis=axis, prepend=np.uint16(0)).astype('<u2').ravel()
    return np.ascontiguousarray(diff.view('u1').reshape(-1, 2)[:, ::-1].T)


def _unpack_u16_planes(planes, shape, axis):
    arr = np.asarray(planes, dtype='u1')
    diff = ((arr[0].astype('<u2') << 8) | arr[1]).reshape(shape)
    return np.cumsum(diff, axis=axis, dtype='<u2')


def encode_stokes_q(i, q, u):
    """Quantize (I, Q, U) into stokes_q/1: ln(I) uint16 (0 = dark) + Q/I, U/I int16 byte planes."""
    i_arr = np.asarray(i, dtype='f8')
    q_arr = np.asarray(q, dtype='f8')
    u_arr = np.asarray(u, dtype='f8')
    if i_arr.ndim != 3 or i_arr.size == 0 or q_arr.shape != i_arr.shape or u_arr.shape != i_arr.shape:
        raise ValueError('E_STOKES_Q_SHAPE: expected matching non-empty 3D I, Q, U arrays')
    if not (np.isfinite(i_arr).all() and np.isfinite(q_arr).all() and np.isfinite(u_arr).all()):
        raise ValueError('E_STOKES_Q_NONFINITE: non-finite Stokes value')
    if np.any(i_arr < 0):
        raise ValueError('E_STOKES_Q_NEGATIVE: negative intensity')
    pos = i_arr > 0
    zero = ~pos
    if np.any(zero) and (np.any(q_arr[zero] != 0) or np.any(u_arr[zero] != 0)):
        raise ValueError('E_STOKES_Q_POLAR: nonzero Q or U where I == 0')
    n_sun = i_arr.shape[0]
    log_lo = np.zeros(n_sun, dtype='f8')
    log_hi = np.zeros(n_sun, dtype='f8')
    q_i = np.zeros(i_arr.shape, dtype='<u2')
    for j in range(n_sun):
        mask = pos[j]
        if not np.any(mask):
            continue
        ln = np.log(i_arr[j][mask])
        lo, hi = float(ln.min()), float(ln.max())
        width = hi - lo
        if width > STOKES_Q_MAX_WIDTH:
            raise ValueError(f'E_STOKES_Q_RANGE: W {width:.3f} > {STOKES_Q_MAX_WIDTH} at slice {j}')
        log_lo[j] = lo
        log_hi[j] = hi
        if width == 0.0:
            q_i[j][mask] = 1
        else:
            scaled = np.rint((ln - lo) / width * STOKES_Q_LEVELS)
            q_i[j][mask] = 1 + np.clip(scaled, 0, STOKES_Q_LEVELS).astype('<u2')
    q_ratio = np.divide(q_arr, i_arr, where=pos, out=np.zeros_like(q_arr))
    if np.any(np.abs(q_ratio) > 1.0 + 1e-3):
        raise ValueError('E_STOKES_Q_POLAR: |Q/I| exceeds 1')
    q_code = np.rint(np.clip(q_ratio, -1.0, 1.0) * STOKES_Q_QU_SCALE).astype('<i2')
    del q_ratio
    u_ratio = np.divide(u_arr, i_arr, where=pos, out=np.zeros_like(u_arr))
    if np.any(np.abs(u_ratio) > 1.0 + 1e-3):
        raise ValueError('E_STOKES_Q_POLAR: |U/I| exceeds 1')
    u_code = np.rint(np.clip(u_ratio, -1.0, 1.0) * STOKES_Q_QU_SCALE).astype('<i2')
    del u_ratio
    planes = np.concatenate(
        [
            _pack_u16_planes(q_i, 1),
            _pack_u16_planes(q_code.view('<u2'), 1),
            _pack_u16_planes(u_code.view('<u2'), 1),
        ],
        axis=0,
    )
    header = dict(
        format=STOKES_Q_FORMAT,
        shape=list(i_arr.shape),
        levels=STOKES_Q_LEVELS,
        qu_scale=STOKES_Q_QU_SCALE,
        delta_axis=1,
        log_lo=log_lo.tolist(),
        log_hi=log_hi.tolist(),
        width=float((log_hi - log_lo).max()),
        zero_count=int(np.count_nonzero(zero)),
    )
    return header, log_lo, log_hi, planes


def decode_stokes_q(log_lo, log_hi, planes, shape, *, dtype='f4'):
    """Reconstruct (I, Q, U) from stokes_q/1 log bounds and delta-encoded byte planes."""
    shape = tuple(int(n) for n in shape)
    if len(shape) != 3 or any(n <= 0 for n in shape):
        raise ValueError('E_STOKES_Q_HEADER: invalid shape')
    lo = np.asarray(log_lo, dtype='f8')
    hi = np.asarray(log_hi, dtype='f8')
    if (lo.shape != (shape[0],) or hi.shape != (shape[0],)
            or not (np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(lo <= hi))
            or float((hi - lo).max()) > STOKES_Q_MAX_WIDTH):
        raise ValueError('E_STOKES_Q_HEADER: invalid log range')
    planes_arr = np.asarray(planes, dtype='u1')
    if planes_arr.shape != (6, math.prod(shape)):
        raise ValueError('E_STOKES_Q_HEADER: invalid planes shape')
    q_i = _unpack_u16_planes(planes_arr[0:2], shape, 1)
    q_code = _unpack_u16_planes(planes_arr[2:4], shape, 1).view('<i2')
    u_code = _unpack_u16_planes(planes_arr[4:6], shape, 1).view('<i2')
    if np.any(q_code == -32768) or np.any(u_code == -32768):
        raise ValueError('E_STOKES_Q_DECODE: out-of-range polarisation code')
    pos = q_i > 0
    lo_b, hi_b = lo[:, None, None], hi[:, None, None]
    scaled = lo_b + np.where(pos, q_i.astype('f8') - 1.0, 0.0) / STOKES_Q_LEVELS * (hi_b - lo_b)
    i_val = np.where(pos, np.exp(scaled), 0.0)
    q_val = i_val * (q_code.astype('f8') / STOKES_Q_QU_SCALE)
    u_val = i_val * (u_code.astype('f8') / STOKES_Q_QU_SCALE)
    out_dtype = np.dtype(dtype)
    return i_val.astype(out_dtype, copy=False), q_val.astype(out_dtype, copy=False), u_val.astype(out_dtype, copy=False)


def _zstd_threads():
    raw = os.environ.get('OMP_NUM_THREADS', '').strip()
    if raw.isdigit() and int(raw) > 0:
        return raw
    return str(min(os.cpu_count() or 1, 4))


def _zstd_backend():
    binary = shutil.which('zstd')
    if binary:
        return ('cli', binary)
    try:
        from compression import zstd as stdlib_zstd

        return ('stdlib', stdlib_zstd)
    except ImportError:
        pass
    try:
        import zstandard

        return ('zstandard', zstandard)
    except ImportError:
        pass
    raise RuntimeError('E_ZSTD_MISSING: install zstd')


def _zstd_compress(data):
    kind, impl = _zstd_backend()
    if kind == 'cli':
        proc = subprocess.run(
            [impl, '-q', f'-{ZSTD_LEVEL}', f'-T{_zstd_threads()}', '-c'],
            input=data,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f'E_STOKES_ZSTD: compression failed ({proc.stderr.decode(errors="replace").strip()})')
        return proc.stdout
    if kind == 'stdlib':
        return impl.compress(data, level=ZSTD_LEVEL)
    return impl.ZstdCompressor(level=ZSTD_LEVEL).compress(data)


def _zstd_decompress(data):
    kind, impl = _zstd_backend()
    if kind == 'cli':
        proc = subprocess.run([impl, '-q', '-d', '-c'], input=data, capture_output=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f'E_STOKES_ZSTD: decompression failed ({proc.stderr.decode(errors="replace").strip()})')
        return proc.stdout
    if kind == 'stdlib':
        return impl.decompress(data)
    return impl.ZstdDecompressor().decompress(data)


def _shuffle_bytes(array):
    itemsize = array.dtype.itemsize
    return np.ascontiguousarray(array.view('u1').reshape(-1, itemsize).T).tobytes()


def _unshuffle_bytes(raw, dtype, shape):
    dt = np.dtype(dtype)
    expected_bytes = math.prod(shape) * dt.itemsize
    if len(raw) != expected_bytes:
        raise ValueError(f'E_STOKES_ARCHIVE: expected {expected_bytes} bytes, got {len(raw)}')
    unshuffled = np.ascontiguousarray(np.frombuffer(raw, dtype='u1').reshape(dt.itemsize, -1).T)
    return unshuffled.view(dt).reshape(shape)


def _write_npz(file, arrays, *, compress_level=None):
    compression = zipfile.ZIP_STORED if compress_level is None else zipfile.ZIP_DEFLATED
    kwargs = {} if compress_level is None else {'compresslevel': compress_level}
    with zipfile.ZipFile(file, mode='w', compression=compression, allowZip64=True, **kwargs) as archive:
        for key, value in arrays.items():
            with archive.open(f'{key}.npy', 'w', force_zip64=True) as member:
                np.lib.format.write_array(member, np.asanyarray(value), allow_pickle=False)


def _read_coordinates(saved):
    try:
        meta = json.loads(str(saved['meta']))
        wl = saved['wavelength_nm']
        suns = saved['solar_elevation_deg']
        el = saved['view_elevation_deg']
        az = saved['relative_azimuth_deg']
        units = saved['units'].item()
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('E_STOKES_ARCHIVE: missing or unreadable Stokes metadata or coordinates') from exc
    if not isinstance(meta, dict):
        raise ValueError('E_STOKES_ARCHIVE: meta must be a JSON object')
    # A sightline is one (elevation, azimuth) pair, so the two arrays have one entry per sightline.
    if any(axis.ndim != 1 for axis in (wl, suns, el, az)) or len(az) != len(el):
        raise ValueError(
            'E_STOKES_ARCHIVE: wavelength_nm, solar_elevation_deg, view_elevation_deg and relative_azimuth_deg '
            'must be one-dimensional, the last two of equal length'
        )
    return meta, (wl, suns, el, az), units, (len(suns), len(el), len(wl))


def _read_quantized(saved, storage_format, expected_shape, dtype):
    if storage_format not in (None, STOKES_Q_FORMAT) or 'stokes_q' not in saved.files:
        raise ValueError(f'E_STOKES_FORMAT: unexpected quantized format {storage_format!r}')
    try:
        header = json.loads(str(saved['stokes_q']))
        log_lo, log_hi = saved['log_lo'], saved['log_hi']
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('E_STOKES_Q_HEADER: missing quantized header or bounds') from exc
    if not isinstance(header, dict):
        raise ValueError('E_STOKES_Q_HEADER: header must be a JSON object')
    shape = header.get('shape')
    if not isinstance(shape, list) or len(shape) != 3 or any(type(n) is not int for n in shape):
        raise ValueError('E_STOKES_Q_HEADER: header disagrees with stored arrays')
    if (header.get('format') != STOKES_Q_FORMAT
            or tuple(shape) != expected_shape
            or header.get('levels') != STOKES_Q_LEVELS
            or header.get('qu_scale') != STOKES_Q_QU_SCALE
            or header.get('delta_axis') != 1
            or header.get('log_lo') != log_lo.tolist()
            or header.get('log_hi') != log_hi.tolist()):
        raise ValueError('E_STOKES_Q_HEADER: header disagrees with stored arrays')
    if 'planes_zstd' in saved.files:
        raw = _zstd_decompress(saved['planes_zstd'].tobytes())
        if len(raw) != 6 * math.prod(expected_shape):
            raise ValueError('E_STOKES_Q_HEADER: decompressed planes size mismatch')
        planes = np.frombuffer(raw, dtype='u1').reshape(6, -1)
    elif 'planes' in saved.files:
        planes = saved['planes']
    else:
        raise ValueError('E_STOKES_Q_HEADER: missing quantized planes')
    return decode_stokes_q(
        log_lo, log_hi, planes, expected_shape, dtype='f4' if dtype is None else dtype
    )


def _read_lossless(saved, meta, storage_format, expected_shape, dtype, include_polar):
    if 'iqu_zstd' in saved.files:
        if storage_format not in (None, 'lossless'):
            raise ValueError(f'E_STOKES_FORMAT: unexpected lossless format {storage_format!r}')
        dtype_map = {'float32': '<f4', 'f4': '<f4', 'float64': '<f8', 'f8': '<f8'}
        stored_dt = dtype_map.get(meta.get('dtype'))
        if stored_dt is None:
            raise ValueError(f"E_STOKES_ARCHIVE: unsupported dtype {meta.get('dtype')!r}")
        raw = _zstd_decompress(saved['iqu_zstd'].tobytes())
        iqu = _unshuffle_bytes(raw, stored_dt, (3, *expected_shape))
        i_val, q_val, u_val = iqu[0], iqu[1], iqu[2]
        if dtype is not None:
            out_dt = np.dtype(dtype)
            i_val = i_val.astype(out_dt, copy=False)
            q_val = q_val.astype(out_dt, copy=False)
            u_val = u_val.astype(out_dt, copy=False)
        return i_val, q_val, u_val, None
    if storage_format not in (None, 'lossless'):
        raise ValueError(f'E_STOKES_FORMAT: unexpected format {storage_format!r}')
    i_val, q_val, u_val = saved['I'], saved['Q'], saved['U']
    if i_val.shape != expected_shape or q_val.shape != expected_shape or u_val.shape != expected_shape:
        raise ValueError('E_STOKES_ARCHIVE: array shape disagrees with coordinates')
    if dtype is not None:
        out_dt = np.dtype(dtype)
        i_val = i_val.astype(out_dt, copy=False)
        q_val = q_val.astype(out_dt, copy=False)
        u_val = u_val.astype(out_dt, copy=False)
    if include_polar and 'DoLP' in saved.files and 'AoLP_deg' in saved.files:
        dolp_s, aolp_s = saved['DoLP'], saved['AoLP_deg']
        if dolp_s.shape != expected_shape or aolp_s.shape != expected_shape:
            raise ValueError('E_STOKES_ARCHIVE: polar array shape disagrees with coordinates')
        if dtype is not None:
            out_dt = np.dtype(dtype)
            dolp_s = dolp_s.astype(out_dt, copy=False)
            aolp_s = aolp_s.astype(out_dt, copy=False)
        stored_polar = (dolp_s, aolp_s)
    else:
        stored_polar = None
    return i_val, q_val, u_val, stored_polar


def load_stokes(path, *, include_polar=True, dtype=None):
    """Read any Stokes archive (lossless, quantized, zstd or legacy 5-array) in one uniform shape."""
    with np.load(path, allow_pickle=False) as saved:
        meta, (wl, suns, el, az), units, expected_shape = _read_coordinates(saved)
        storage_format = meta.get('storage_format')
        if storage_format == STOKES_Q_FORMAT or 'stokes_q' in saved.files:
            i_val, q_val, u_val = _read_quantized(saved, storage_format, expected_shape, dtype)
            stored_polar = None
        elif 'iqu_zstd' in saved.files or all(k in saved.files for k in ('I', 'Q', 'U')):
            i_val, q_val, u_val, stored_polar = _read_lossless(
                saved, meta, storage_format, expected_shape, dtype, include_polar
            )
        else:
            raise ValueError(f'E_STOKES_FORMAT: unrecognized archive format ({storage_format!r})')
    out = dict(
        I=i_val,
        Q=q_val,
        U=u_val,
        wavelength_nm=wl,
        solar_elevation_deg=suns,
        view_elevation_deg=el,
        relative_azimuth_deg=az,
        units=units,
        meta=meta,
    )
    if include_polar:
        if stored_polar is not None:
            out['DoLP'], out['AoLP_deg'] = stored_polar
        else:
            out['DoLP'], out['AoLP_deg'] = linear_polarisation(i_val, q_val, u_val)
    return out


def _published_state(state):
    """Copy a state record with external absolute optics-table paths reduced to filenames."""
    copied = copy.deepcopy(state)
    if not isinstance(copied, dict):
        return copied
    pkg = paths.PKG.resolve()
    for section in ('stratosphere', 'troposphere_phase'):
        block = copied.get(section)
        if not isinstance(block, dict):
            continue
        raw = block.get('optics_table')
        if not isinstance(raw, str):
            continue
        if Path(raw).is_absolute():
            resolved = Path(raw).resolve()
            block['optics_table'] = paths.rel(resolved) if resolved.is_relative_to(pkg) else Path(raw).name
        elif PurePosixPath(raw).is_absolute():
            block['optics_table'] = PurePosixPath(raw).name
        elif PureWindowsPath(raw).is_absolute():
            block['optics_table'] = PureWindowsPath(raw).name
    return copied


def export_stokes(
    source,
    prepare,
    out,
    suns,
    views,
    *,
    observer_backend='auto',
    geometry_cache=None,
    batch=25,
    exact=False,
    storage='lossless',
    dtype='f4',
    compress=None,
    log=None,
):
    """Query one source snapshot and publish one self-describing archive at a new path.

    On CUDA exact=False (default) uses the tabulated angular approximation of the radiance table
    (table_query=True); exact=True contracts each direction directly.
    storage='lossless' (default) stores I, Q, U (default dtype 'f4', uncompressed; DoLP and AoLP_deg
    are computed on read by load_stokes). storage='quantized' stores stokes_q/1 (default compress 'zlib').
    """
    source, prepare, out = Path(source), Path(prepare), Path(out)
    if os.path.lexists(out):  # also a broken symlink
        raise FileExistsError(f'E_STOKES_OUTPUT_EXISTS: {out}')
    if not out.parent.is_dir():
        raise NotADirectoryError(f'E_STOKES_OUTPUT_DIR: {out.parent}')
    if observer_backend not in ('auto', 'cupy', 'numpy'):
        raise ValueError("E_STOKES_OBSERVER_BACKEND: expected 'auto', 'cupy' or 'numpy'")
    if batch < 1:
        raise ValueError('E_STOKES_BATCH: batch must be positive')
    if storage not in STORAGE_FORMATS:
        raise ValueError("E_STOKES_STORAGE: expected 'lossless' or 'quantized'")
    if dtype not in ('f4', 'f8'):
        raise ValueError("E_STOKES_DTYPE: expected 'f4' or 'f8'")
    if storage == 'quantized' and dtype != 'f4':
        raise ValueError("E_STOKES_DTYPE: quantized storage does not support dtype 'f8'")
    if compress is None:
        compress = 'none' if storage == 'lossless' else 'zlib'
    if compress not in COMPRESSIONS:
        raise ValueError("E_STOKES_COMPRESS: expected 'none', 'zlib' or 'zstd'")
    if compress == 'zstd':
        _zstd_backend()
    create_seconds = 0.0
    query_seconds = 0.0
    with source.open('rb') as snapshot:
        with np.load(snapshot, allow_pickle=False) as saved:
            try:
                record = radiance_table.read_source_record(saved)
                state, backend, settings = record['state'], record['backend'], record['settings']
                reduced = settings['nr'] == 4
                physics = json.loads(str(saved['physics']))
                wl = saved['wavelength_nm']
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError('E_STOKES_SOURCE: invalid stored source metadata') from exc
        if backend not in ('cupy', 'numpy'):
            raise ValueError('E_STOKES_SOURCE_BACKEND: expected cupy or numpy')
        snapshot.seek(0)
        cfg = radiance_table.restored_settings(snapshot, state, reduced, backend)
        chosen_backend = resolve_observer_backend(backend, settings if cfg is None else cfg, observer_backend)
        if chosen_backend == 'cupy' and os.environ.get('SOSFUSE2_COMPILE_CACHE', '').strip():
            from ..backends import compile_cache

            block_size = ((cfg or {}).get('kernel') or {}).get('block_size', 128)
            compile_cache.configure(os.environ['SOSFUSE2_COMPILE_CACHE'].strip(), 'cupy', block_size, honor_env=False)
        snapshot.seek(0)
        if cfg is None:
            t = time.monotonic()
            s, _, legacy = radiance_table.build_solver(state, prepare, reduced, chosen_backend)
            create_seconds = time.monotonic() - t
            field = radiance_table.load_source(snapshot, s, wl, settings=legacy, backend=backend)
            t = time.monotonic()
            values = query_stokes(s, field, suns, views, batch=batch, table_query=not exact, geometry=None)
            query_seconds = time.monotonic() - t
        else:
            cache_root = host_cache.default_root() if geometry_cache is None else Path(geometry_cache)
            create = partial(create_configured, geometry_cache=cache_root)
            chunks = radiance_table.source_chunks(snapshot, state, cfg, prepare, backend, chosen_backend, create)
            parts = []
            geometry = {}
            try:
                for s, field, chunk, elapsed, _ in chunks:
                    create_seconds += elapsed
                    t = time.monotonic()
                    part = query_stokes(s, field, suns, views, batch=batch, table_query=not exact,
                                        geometry=geometry)[:, :, :len(chunk)]
                    query_seconds += time.monotonic() - t
                    if storage == 'lossless' and dtype == 'f4':
                        part = part.astype('f4', copy=False)
                    parts.append(part)
            finally:
                geometry.clear()
            values = np.concatenate(parts, axis=2)
            del parts
    started = time.monotonic()
    i, q, u = np.moveaxis(values, -1, 0)
    shape = list(i.shape)
    from ..solve.configuration import refraction_metadata

    stored_format = STOKES_Q_FORMAT if storage == 'quantized' else 'lossless'
    stored_dtype = 'uint16/int16' if storage == 'quantized' else np.dtype(dtype).name
    meta = dict(
        **refraction_metadata(settings),
        axes=['solar_elevation_deg', 'view', 'wavelength_nm'],
        view_coordinates=['view_elevation_deg', 'relative_azimuth_deg'],
        units=radiance_table.UNITS,
        state=_published_state(state),
        settings=settings,
        physics=physics,
        source_backend=backend,
        observer_backend=chosen_backend,
        observer_directions='exact' if exact or chosen_backend != 'cupy' else 'tabulated',
        storage_format=stored_format,
        compression=compress,
        dtype=stored_dtype,
        shape=shape,
        reference='x points toward increasing view elevation at the supplied azimuth, including at zenith. '
                  'z = x cross the observer-to-sky direction. Q = Jxx - Jzz, U = 2 Jxz. '
                  'Positive relative azimuth is counterclockwise from the Sun as seen from above.',
        angle='AoLP_deg = atan2(U,Q)/2 from x toward z, modulo 180 degrees. NaN at zero I or zero linear amplitude.',
        degree='DoLP = hypot(Q,U)/I, dimensionless and unclipped. NaN at zero I.',
        scattering='First plus multiple scattering. Rayleigh transports linear polarisation at every order '
                   'with a fixed depolarisation factor of 0.03. Tropospheric and stratospheric aerosols fully '
                   'depolarise. Lambertian reflection is unpolarised. Circular polarisation V is not modelled.',
    )
    if storage == 'quantized':
        q_header, log_lo, log_hi, planes = encode_stokes_q(i, q, u)
        del values, i, q, u
        payload = dict(
            stokes_q=json.dumps(q_header, allow_nan=False),
            log_lo=log_lo,
            log_hi=log_hi,
        )
        if compress == 'zstd':
            payload['planes_zstd'] = np.frombuffer(_zstd_compress(planes.tobytes()), dtype='u1')
            del planes
        else:
            payload['planes'] = planes
    else:
        dt = np.dtype('<' + dtype)
        if compress == 'zstd':
            packed = np.ascontiguousarray(np.stack([i, q, u], axis=0), dtype=dt)
            del values, i, q, u
            payload = dict(iqu_zstd=np.frombuffer(_zstd_compress(_shuffle_bytes(packed)), dtype='u1'))
            del packed
        else:
            payload = dict(
                I=np.ascontiguousarray(i, dtype),
                Q=np.ascontiguousarray(q, dtype),
                U=np.ascontiguousarray(u, dtype),
            )
            del values, i, q, u
    el, az = np.asarray(views, dtype=float).T
    entries = dict(
        **payload,
        wavelength_nm=wl,
        solar_elevation_deg=np.asarray(suns, dtype=float),
        view_elevation_deg=el,
        relative_azimuth_deg=az,
        units=radiance_table.UNITS,
        meta=json.dumps(meta, allow_nan=False),
    )
    with TemporaryDirectory(dir=out.parent) as staging:
        archive = Path(staging) / 'stokes.npz'
        with archive.open('xb') as tmp:
            _write_npz(tmp, entries, compress_level=ZLIB_LEVEL if compress == 'zlib' else None)
        try:
            os.link(archive, out)
        except FileExistsError:  # made while the query ran
            raise FileExistsError(f'E_STOKES_OUTPUT_EXISTS: {out}') from None
    save_seconds = time.monotonic() - started
    summary = dict(
        source_backend=backend,
        observer_backend=chosen_backend,
        observer_directions=meta['observer_directions'],
        storage_format=stored_format,
        compression=compress,
        dtype=stored_dtype,
        create_seconds=create_seconds,
        query_seconds=query_seconds,
        save_seconds=save_seconds,
        shape=shape,
    )
    if log is not None:
        log(
            f'STOKES_DONE source_backend={backend} observer_backend={chosen_backend} '
            f'directions={meta["observer_directions"]} storage={stored_format} '
            f'compression={compress} dtype={stored_dtype} '
            f'create_seconds={create_seconds:.2f} query_seconds={query_seconds:.2f} save_seconds={save_seconds:.2f} '
            f'shape={shape}'
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='source.npz from run_state')
    parser.add_argument('--prepare', type=Path, required=True, help='solver scratch directory')
    parser.add_argument('--out', type=Path, required=True, help='new output archive')
    parser.add_argument('--sun', nargs='+', type=float, required=True, help='solar elevations in degrees')
    parser.add_argument('--view', nargs=2, type=float, action='append', default=[], metavar=('EL', 'AZ'),
                        help='sky elevation and relative azimuth in degrees (repeat for more sightlines)')
    parser.add_argument('--view-file', type=Path, default=None,
                        help='text file with one "EL AZ" pair per line; its sightlines come before those of --view '
                             '(thousands of repeated --view options are slow to parse)')
    parser.add_argument('--observer-backend', choices=('auto', 'cupy', 'numpy'), default='auto',
                        help='observer transport backend (default: auto; uses cupy for unrefracted cupy sources '
                             'when CUDA is available and stops with E_BACKEND_AUTO when the CUDA check is unclear)')
    parser.add_argument('--geometry-cache', type=Path, default=None,
                        help='shared geometry and sun-table cache folder (default: host_cache.default_root())')
    parser.add_argument('--batch', type=int, default=25, help='solar elevations per CUDA query bundle')
    parser.add_argument('--exact', action='store_true',
                        help='CUDA observer: contract each direction directly instead of using tabulated directions')
    parser.add_argument('--storage', choices=STORAGE_FORMATS, default='lossless',
                        help='archive encoding: lossless I/Q/U (default) or quantized stokes_q/1')
    parser.add_argument('--dtype', choices=('f4', 'f8'), default='f4',
                        help='floating-point type for lossless storage (default: f4)')
    parser.add_argument('--compress', choices=COMPRESSIONS, default=None,
                        help='archive compression (default: none for lossless, zlib for quantized)')
    flags_env.add_run_options(parser)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error('E_STOKES_BATCH: batch must be positive')
    if args.storage == 'quantized' and args.dtype != 'f4':
        parser.error("E_STOKES_DTYPE: quantized storage does not support --dtype f8")
    views = list(args.view)
    if args.view_file is not None:
        listed = np.loadtxt(args.view_file, dtype=float, ndmin=2)
        if listed.shape[1:] != (2,):
            parser.error('E_STOKES_VIEW: --view-file needs two columns, elevation and azimuth')
        views = listed.tolist() + views
    if not views:
        parser.error('E_STOKES_VIEW: give --view or --view-file')
    with flags_env.run_options_environment(args, os.environ):
        if os.environ.get('STRATO_ATTACH_CACHE', '').strip().lower() == 'off':
            os.environ.pop('STRATO_ATTACH_CACHE')
        try:
            export_stokes(
                args.source,
                args.prepare,
                args.out,
                args.sun,
                views,
                observer_backend=args.observer_backend,
                geometry_cache=args.geometry_cache,
                batch=args.batch,
                exact=args.exact,
                storage=args.storage,
                dtype=args.dtype,
                compress=args.compress,
                log=lambda message: print(message, flush=True),
            )
        except ValueError as e:
            if str(e).startswith('E_BACKEND_AUTO:'):
                parser.error(str(e))
            raise


if __name__ == '__main__':
    main()
