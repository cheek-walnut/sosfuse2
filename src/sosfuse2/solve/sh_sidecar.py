"""SH coefficient sidecars and angular spline bases read by the CUDA transport kernels.

sh_aux, sh_aux_pair and sh_aux_waves copy the SH coefficients of a source field (rows 10 to 10 + count(L)) into the
contiguous layouts the kernels index, using the supplied array module xp (NumPy by default, or CuPy on the device).
sh_spline_basis and sh_quad_spline_basis return the interpolation coefficients of the angular direction tables on
NumPy. All five are stateless array functions; solve/source_solver.py re-exports them.
Run after editing: python -m pytest -q src/sosfuse2/tests/test_launch_helpers.py src/sosfuse2/tests/test_sh_l.py
"""

import numpy as np

from ..backends.sh_layout import count, padded


def sh_aux(src, xp=np, L=32):
    """Copy the count(L) SH coefficients to a contiguous [cell, wave, padded(L)] array.
    Entry [c, w, k] holds src[c, 10 + k, w] for k < count(L). The remaining entries are zero."""
    K = count(L)
    KPAD = padded(L)
    out = xp.zeros((src.shape[0], src.shape[2], KPAD), 'f4')
    out[:, :, :K] = xp.transpose(src[:, 10 : 10 + K, :], (0, 2, 1))
    if not out.flags.c_contiguous:
        raise RuntimeError('E_SH_AUX_LAYOUT')
    return out


def sh_aux_pair(src, xp=np, L=32):
    """Exact FP32 [cell,ceil(W/2),KPAD,2], adjacent wavelengths per float2.

    Only the optional SH sidecar changes. src, outputs, and bundle stay intact.
    The padded final wavelength is zero and is never accumulated.
    """
    cells, _, waves = src.shape
    K = count(L)
    KPAD = padded(L)
    out = xp.zeros((cells, (waves + 1) // 2, KPAD, 2), 'f4')
    out[:, :, :K, 0] = xp.transpose(src[:, 10 : 10 + K, 0::2], (0, 2, 1))
    if waves > 1:
        out[:, : waves // 2, :K, 1] = xp.transpose(src[:, 10 : 10 + K, 1::2], (0, 2, 1))
    if not out.flags.c_contiguous:
        raise RuntimeError('E_SH_AUX_PAIR_LAYOUT')
    return out


def sh_aux_waves(src, layout, xp=np):
    """FP32 [cell,mode,wave], padded to whole pairs for the transport variant."""
    cells, _, waves = src.shape
    K = count(layout.L)
    out = xp.zeros((cells, K, layout.stride), 'f4')
    out[:, :, :waves] = src[:, 10 : 10 + K, :]
    if not out.flags.c_contiguous:
        raise RuntimeError('E_SH_AUX_WAVE_LAYOUT')
    return out


def sh_spline_basis(layout):
    """Cubic cardinal spline coefficients on the two periodic angular axes.

    For the polar axis extend sin(theta)**m with its sign beyond pi.
    At integer knots the cubic B-spline has weights [1, 4, 1]/6, whose
    periodic convolution is inverted once per basis function in Fourier space.
    """
    from ..backends.arithmetic import basis

    order, bins = layout.L, layout.bins
    a = np.arange(2 * bins) * (np.pi / bins)
    m = np.array([m for l in range(order + 1) for m in range(l + 1)])
    polar = basis(np.cos(a), order).astype('f8')
    polar[bins + 1 :] *= np.where(m % 2, -1.0, 1.0)
    response = (2.0 + np.cos(a[: bins + 1])) / 3.0
    coeff = np.fft.irfft(np.fft.rfft(polar, axis=0) / response[:, None], axis=0)
    knots = np.arange(-1, bins + 2)
    orders = np.arange(order + 1)
    azimuth = np.cos(knots[:, None] * (np.pi / bins) * orders) / response[orders]
    return np.ascontiguousarray(coeff[knots], 'f4'), np.ascontiguousarray(azimuth, 'f4')


def sh_quad_spline_basis(layout):
    """Centered quadratic cardinal B-spline coefficients on the two periodic angular axes.

    At integer knots the centered quadratic B-spline has weights [1, 6, 1]/8, whose
    periodic convolution is inverted once per basis function in Fourier space.
    """
    from ..backends.arithmetic import basis

    order, bins = layout.L, layout.bins
    a = np.arange(2 * bins) * (np.pi / bins)
    m = np.array([m for l in range(order + 1) for m in range(l + 1)])
    polar = basis(np.cos(a), order).astype('f8')
    polar[bins + 1 :] *= np.where(m % 2, -1.0, 1.0)
    response = (3.0 + np.cos(a[: bins + 1])) / 4.0
    coeff = np.fft.irfft(np.fft.rfft(polar, axis=0) / response[:, None], axis=0)
    knots = np.arange(-1, bins + 2)
    orders = np.arange(order + 1)
    azimuth = np.cos(knots[:, None] * (np.pi / bins) * orders) / response[orders]
    return np.ascontiguousarray(coeff[knots], 'f4'), np.ascontiguousarray(azimuth, 'f4')
