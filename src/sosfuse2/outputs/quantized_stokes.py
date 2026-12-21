"""Quantize Stokes spectra in the stokes_q/1 format.

The intensity code reserves zero for a dark sample. The two signed ratios
use the same lossless byte-plane representation as a radiance table.
"""

import math

import numpy as np

from .quantized_table import pack_u16_planes, unpack_u16_planes

STOKES_Q_FORMAT = 'stokes_q/1'
STOKES_Q_LEVELS = 65534  # 0 marks I == 0; 1..65535 quantize ln(I) over [log_lo, log_hi]
STOKES_Q_MAX_WIDTH = 26.2  # exp(26.2 / (2 * 65534)) - 1 = 1.9992e-4 < 2e-4
STOKES_Q_QU_SCALE = 32767  # Q/I, U/I in [-1, 1] -> int16, max error 1.53e-5
STOKES_Q_DTYPE = 'uint16/int16'  # recorded in meta


def _polar_code(component, intensity, positive, name):
    ratio = np.divide(component, intensity, where=positive, out=np.zeros_like(component))
    if np.any(np.abs(ratio) > 1.0 + 1e-3):
        raise ValueError(f'E_STOKES_Q_POLAR: |{name}/I| exceeds 1')
    return np.rint(np.clip(ratio, -1.0, 1.0) * STOKES_Q_QU_SCALE).astype('<i2')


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
    q_code = _polar_code(q_arr, i_arr, pos, 'Q')
    u_code = _polar_code(u_arr, i_arr, pos, 'U')
    planes = np.concatenate(
        [
            pack_u16_planes(q_i, 1),
            pack_u16_planes(q_code.view('<u2'), 1),
            pack_u16_planes(u_code.view('<u2'), 1),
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
    if (
        lo.shape != (shape[0],)
        or hi.shape != (shape[0],)
        or not (np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(lo <= hi))
        or float((hi - lo).max()) > STOKES_Q_MAX_WIDTH
    ):
        raise ValueError('E_STOKES_Q_HEADER: invalid log range')
    planes_arr = np.asarray(planes, dtype='u1')
    if planes_arr.shape != (6, math.prod(shape)):
        raise ValueError('E_STOKES_Q_HEADER: invalid planes shape')
    q_i = unpack_u16_planes(planes_arr[0:2], shape, 1)
    q_code = unpack_u16_planes(planes_arr[2:4], shape, 1).view('<i2')
    u_code = unpack_u16_planes(planes_arr[4:6], shape, 1).view('<i2')
    if np.any(q_code == -32768) or np.any(u_code == -32768):
        raise ValueError('E_STOKES_Q_DECODE: out-of-range polarisation code')
    pos = q_i > 0
    if np.any(q_code[~pos]) or np.any(u_code[~pos]):
        raise ValueError('E_STOKES_Q_DECODE: polarisation code where I == 0')
    lo_b, hi_b = lo[:, None, None], hi[:, None, None]
    scaled = lo_b + np.where(pos, q_i.astype('f8') - 1.0, 0.0) / STOKES_Q_LEVELS * (hi_b - lo_b)
    i_val = np.where(pos, np.exp(scaled), 0.0)
    q_val = i_val * (q_code.astype('f8') / STOKES_Q_QU_SCALE)
    u_val = i_val * (u_code.astype('f8') / STOKES_Q_QU_SCALE)
    out_dtype = np.dtype(dtype)
    return i_val.astype(out_dtype, copy=False), q_val.astype(out_dtype, copy=False), u_val.astype(out_dtype, copy=False)
