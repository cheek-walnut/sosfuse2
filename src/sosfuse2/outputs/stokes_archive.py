"""The Stokes archive format: encode, compress and publish a new archive, and read any of them back."""

import json
import os
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import numpy as np

from .quantized_stokes import (
    STOKES_Q_DTYPE,
    STOKES_Q_FORMAT,
    decode_stokes_q,
    encode_stokes_q,
)

STORAGE_FORMATS = ('lossless', 'quantized')
COMPRESSIONS = ('none', 'zlib', 'zstd')
ZLIB_LEVEL = 1
ZSTD_LEVEL = 3


def linear_polarisation(i, q, u):
    amplitude = np.hypot(q, u)
    degree = np.divide(amplitude, i, where=i > 0, out=np.full_like(amplitude, np.nan))
    angle = np.where((i > 0) & (amplitude > 0), 0.5 * np.rad2deg(np.arctan2(u, q)), np.nan)
    return degree, angle.astype(amplitude.dtype, copy=False)


def _zstd_threads():
    raw = os.environ.get('OMP_NUM_THREADS', '').strip()
    if raw.isdigit() and int(raw) > 0:
        return raw
    return str(min(os.cpu_count() or 1, 4))


def _zstd_backend() -> tuple[Literal['cli', 'stdlib', 'zstandard'], Any]:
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


def _zstd_compress(data: bytes) -> bytes:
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


def _zstd_decompress(data: bytes) -> bytes:
    kind, impl = _zstd_backend()
    if kind == 'cli':
        proc = subprocess.run([impl, '-q', '-d', '-c'], input=data, capture_output=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f'E_STOKES_ZSTD: decompression failed ({proc.stderr.decode(errors="replace").strip()})')
        return proc.stdout
    if kind == 'stdlib':
        return impl.decompress(data)
    # The command-line tool writes frames without their content size, which decompress() alone refuses.
    return impl.ZstdDecompressor().decompressobj().decompress(data)


def _shuffle_bytes(array):
    itemsize = array.dtype.itemsize
    return np.ascontiguousarray(array.view('u1').reshape(-1, itemsize).T).tobytes()


def _unshuffle_bytes(raw, dtype, shape):
    dt = np.dtype(dtype)
    unshuffled = np.ascontiguousarray(np.frombuffer(raw, dtype='u1').reshape(dt.itemsize, -1).T)
    return unshuffled.view(dt).reshape(shape)


@dataclass(frozen=True)
class ArchiveFormat:
    """A checked encoding choice; archive_format() makes it."""

    storage: str
    dtype: str
    compression: str

    @property
    def quantized(self):
        return self.storage == 'quantized'

    @property
    def name(self):
        return STOKES_Q_FORMAT if self.quantized else 'lossless'

    @property
    def stored_dtype(self):
        return STOKES_Q_DTYPE if self.quantized else np.dtype(self.dtype).name

    def encode(self, values):
        """Separate encoding from compression so the query buffer can be released."""
        components = np.moveaxis(values, -1, 0)
        i, q, u = components
        if self.quantized:
            header, lo, hi, planes = encode_stokes_q(i, q, u)
            return dict(stokes_q=json.dumps(header, allow_nan=False), log_lo=lo, log_hi=hi, planes=planes)
        if self.compression == 'zstd':
            return dict(iqu=np.ascontiguousarray(components, dtype='<' + self.dtype))
        return dict(
            I=np.ascontiguousarray(i, self.dtype),
            Q=np.ascontiguousarray(q, self.dtype),
            U=np.ascontiguousarray(u, self.dtype),
        )

    def compress(self, payload):
        if self.compression == 'zstd':
            if self.quantized:
                raw = payload.pop('planes').tobytes()
                key = 'planes_zstd'
            else:
                raw = _shuffle_bytes(payload.pop('iqu'))
                key = 'iqu_zstd'
            payload[key] = np.frombuffer(_zstd_compress(raw), dtype='u1')


def archive_format(storage, dtype, compress):
    """Check an encoding request and fill in its default compression; zstd must be installed to ask for it."""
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
    return ArchiveFormat(storage, dtype, compress)


def _write_npz(file, arrays, *, compress_level=None):
    compression = zipfile.ZIP_STORED if compress_level is None else zipfile.ZIP_DEFLATED
    kwargs = {} if compress_level is None else {'compresslevel': compress_level}
    with zipfile.ZipFile(file, mode='w', compression=compression, allowZip64=True, **kwargs) as archive:
        for key, value in arrays.items():
            with archive.open(f'{key}.npy', 'w', force_zip64=True) as member:
                np.lib.format.write_array(member, np.asanyarray(value), allow_pickle=False)


def publish_stokes(out, entries, compression):
    """Link a completed archive without replacing any output that appeared during the query."""
    with TemporaryDirectory(dir=out.parent) as staging:
        archive = Path(staging) / 'stokes.npz'
        with archive.open('xb') as tmp:
            _write_npz(tmp, entries, compress_level=ZLIB_LEVEL if compression == 'zlib' else None)
        try:
            os.link(archive, out)
        except FileExistsError:  # made while the query ran
            raise FileExistsError(f'E_STOKES_OUTPUT_EXISTS: {out}') from None


def _read_coordinates(saved):
    meta = json.loads(str(saved['meta']))
    wl = saved['wavelength_nm']
    suns = saved['solar_elevation_deg']
    el = saved['view_elevation_deg']
    az = saved['relative_azimuth_deg']
    units = saved['units'].item()
    return meta, (wl, suns, el, az), units, (len(suns), len(el), len(wl))


def _read_quantized(saved, meta, storage_format, expected_shape, dtype):
    if storage_format not in (None, STOKES_Q_FORMAT) or 'stokes_q' not in saved.files:
        raise ValueError(f'E_STOKES_FORMAT: unexpected quantized format {storage_format!r}')
    header = json.loads(str(saved['stokes_q']))
    if header.get('format') != STOKES_Q_FORMAT:
        raise ValueError(f"E_STOKES_FORMAT: unexpected quantized format {header.get('format')!r}")
    log_lo, log_hi = saved['log_lo'], saved['log_hi']
    if 'planes_zstd' in saved.files:
        raw = _zstd_decompress(saved['planes_zstd'].tobytes())
        planes = np.frombuffer(raw, dtype='u1').reshape(6, -1)
    elif 'planes' in saved.files:
        planes = saved['planes']
    else:
        raise ValueError('E_STOKES_FORMAT: missing quantized planes')
    return decode_stokes_q(log_lo, log_hi, planes, expected_shape, dtype='f4' if dtype is None else dtype)


def _read_lossless(saved, meta, storage_format, expected_shape, dtype, include_polar):
    if storage_format not in (None, 'lossless'):
        raise ValueError(f'E_STOKES_FORMAT: unexpected lossless format {storage_format!r}')
    if 'iqu_zstd' in saved.files:
        dtype_map = {'float32': '<f4', 'f4': '<f4', 'float64': '<f8', 'f8': '<f8'}
        stored_dt = dtype_map.get(str(meta.get('dtype')))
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
    i_val, q_val, u_val = saved['I'], saved['Q'], saved['U']
    if dtype is not None:
        out_dt = np.dtype(dtype)
        i_val = i_val.astype(out_dt, copy=False)
        q_val = q_val.astype(out_dt, copy=False)
        u_val = u_val.astype(out_dt, copy=False)
    if include_polar and 'DoLP' in saved.files and 'AoLP_deg' in saved.files:
        dolp_s, aolp_s = saved['DoLP'], saved['AoLP_deg']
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
            i_val, q_val, u_val = _read_quantized(saved, meta, storage_format, expected_shape, dtype)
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
