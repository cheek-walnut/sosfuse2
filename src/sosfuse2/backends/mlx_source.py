"""Source packing and angular evaluation for tiled Metal transport."""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import mlx.core as mx
import numpy as np

from ..foundation.harmonics import mode_indices
from .mlx_runtime import device as _device
from .sh_layout import count


@lru_cache(maxsize=4)
def _pack_sh_index(L):
    order = [degree * (degree + 1) // 2 + m for m in range(L + 1) for degree in range(m, L + 1)]
    ml_idx = mx.array(order, dtype=mx.int32)
    m_scale = mx.array(
        [1.0 if m == 0 else np.sqrt(2.0) for m in range(L + 1) for _ in range(m, L + 1)], dtype=mx.float32
    )
    return ml_idx, m_scale


def _combine_sh_device(raw_source, c, dc=None):
    """Combine tropospheric and stratospheric SH planes on device in FP32."""
    K = count(c['L'])
    nh, nc = len(c['h']), len(c['chi'])
    ha = dc['ha_dev'] if (dc is not None and 'ha_dev' in dc) else _device(c['ha'])
    hs = dc['hs_dev'] if (dc is not None and 'hs_dev' in dc) else _device(c['strato_density'])
    if c.get('sh_combine_skip', False) and nh <= 128:
        hr = dc['hr_dev'] if (dc is not None and 'hr_dev' in dc) else _device(c['hr'])
        cutoff = mx.array(np.float32(1e-7), dtype=mx.float32) * hr
        zero = mx.array(0.0, dtype=mx.float32)
        ha = mx.where(ha > cutoff, ha, zero)
        hs = mx.where(hs > cutoff, hs, zero)
    ha_cell = mx.broadcast_to(ha[:, None], (nh, nc)).reshape(nh * nc, 1, 1)
    hs_cell = mx.broadcast_to(hs[:, None], (nh, nc)).reshape(nh * nc, 1, 1)
    a = raw_source[:, 10 : 10 + K, :] * ha_cell
    b = raw_source[:, 10 + K : 10 + 2 * K, :] * hs_cell
    return a + b


def _pack_sh_plane(sh_plane, L, W):
    K = count(L)
    ns = sh_plane.shape[0]
    if L <= 16 and W <= 16:
        ml_idx, m_scale = _pack_sh_index(L)
        sh = mx.take(sh_plane, ml_idx, axis=1) * m_scale[None, :, None]
        if W < 16:
            sh = mx.pad(sh, [(0, 0), (0, 0), (0, 16 - W)])
        return mx.flatten(sh).reshape(ns, K, 16)
    return mx.flatten(sh_plane).reshape(ns, K, W)


class PackedSource(NamedTuple):
    """Visitor kernels consume packed SH. Refinement reads the original planes."""

    rayleigh: mx.array
    packed: mx.array
    plane: mx.array
    upper_packed: mx.array | None = None
    upper_plane: mx.array | None = None

    def materialize(self):
        mx.eval(*(x for x in self if x is not None))


def pack_source(raw_source, L, W, c=None, dc=None):
    """Pack Rayleigh and harmonic planes for the visitor kernels."""
    K = count(L)
    ns = raw_source.shape[0]
    src_rayleigh = mx.flatten(raw_source[:, :4, :]).reshape(ns, 4, W)
    strat = c is not None and 'strato_ext' in c
    combine = bool(strat and c.get('sh_combine', False))
    raw = _combine_sh_device(raw_source, c, dc) if combine else raw_source[:, 10 : 10 + K, :]
    plane = mx.flatten(raw).reshape(ns, K, W)
    packed = _pack_sh_plane(plane, L, W)
    if strat and not combine:
        upper = mx.flatten(raw_source[:, 10 + K : 10 + 2 * K, :]).reshape(ns, K, W)
        return PackedSource(src_rayleigh, packed, plane, _pack_sh_plane(upper, L, W), upper)
    return PackedSource(src_rayleigh, packed, plane)


@lru_cache(maxsize=2)
def _angular_grid(L, intervals):
    from .arithmetic import basis

    theta = np.arange(intervals + 1) * (np.pi / intervals)
    y = basis(np.cos(theta), L)
    _, m = mode_indices(L)
    az = np.cos(theta[:, None] * m).astype('f4')
    return _device((y[:, None, :] * az[None, :, :]).reshape(-1, len(m)))


def angular_field(sh_plane, c, intervals):
    """Evaluate a harmonic plane on the angular grid."""
    n, _, w = sh_plane.shape
    sh = sh_plane.transpose(1, 0, 2).reshape(-1, n * w)
    return mx.matmul(_angular_grid(c['L'], intervals), sh)


HOST_BOUND_LIMIT = 2_000_000


def source_bounds_live(field, source, c):
    """Determine which heights need harmonic evaluation."""
    # By the addition theorem, ||Y||_2 <= (L+1)/sqrt(4*pi). A max-norm
    # bound avoids squaring subnormal or very large SH coefficients.
    K, nc = count(c['L']), len(c['chi'])
    nh = len(c['h'])
    factor = np.float32(1.001 * (c['L'] + 1) * np.sqrt(K / (4 * np.pi)))
    shape = (nh, nc, c['W'])
    strat = 'strato_ext' in c
    combine = bool(strat and c.get('sh_combine', False))
    skip_thin = bool(combine and c.get('sh_combine_skip', False))
    if field.size <= HOST_BOUND_LIMIT:
        f = np.asarray(field, 'f4')
        hr = np.asarray(c['hr'], 'f4')
        ha = np.asarray(c['ha'], 'f4')
        ray_scale = np.max(np.abs(f[:, :4, :]), axis=1).reshape(shape) * np.abs(hr).reshape(-1, 1, 1)
        if strat:
            hs = np.asarray(c['strato_density'], 'f4')
            if skip_thin and nh <= 128:
                cutoff = np.float32(1e-7) * hr
                ha = np.where(ha > cutoff, ha, np.float32(0.0))
                hs = np.where(hs > cutoff, hs, np.float32(0.0))
            c1 = np.max(np.abs(f[:, 10 : 10 + K, :]), axis=1)
            c2 = np.max(np.abs(f[:, 10 + K : 10 + 2 * K, :]), axis=1)
            bound = (c1 * factor).reshape(shape) * np.abs(ha).reshape(-1, 1, 1) + (c2 * factor).reshape(shape) * np.abs(
                hs
            ).reshape(-1, 1, 1)
        else:
            coeff = np.max(np.abs(f[:, 10 : 10 + K, :]), axis=1)
            bound = (coeff * factor).reshape(shape) * np.abs(ha).reshape(-1, 1, 1)
        return np.any(bound > np.float32(2.0**-23) * ray_scale, axis=(1, 2))
    ray_scale = mx.max(mx.abs(source.rayleigh), axis=1).reshape(shape) * mx.abs(_device(c['hr'])).reshape(-1, 1, 1)
    coeff = mx.max(mx.abs(source.plane), axis=1)
    if combine:
        bound = (coeff * factor).reshape(shape)
    elif strat:
        coeff2 = mx.max(mx.abs(source.upper_plane), axis=1)
        bound = (coeff * factor).reshape(shape) * mx.abs(_device(c['ha'])).reshape(-1, 1, 1) + (
            coeff2 * factor
        ).reshape(shape) * mx.abs(_device(c['strato_density'])).reshape(-1, 1, 1)
    else:
        bound = (coeff * factor).reshape(shape) * mx.abs(_device(c['ha'])).reshape(-1, 1, 1)
    return np.asarray(mx.any(bound > (2.0**-23) * ray_scale, axis=(1, 2)))
