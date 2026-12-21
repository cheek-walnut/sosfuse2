"""SH coefficient sidecars and angular spline bases read by the CUDA transport kernels.

sh_aux, sh_aux_pair and sh_aux_waves copy the SH coefficients of a source field (rows 10 to 10 + count(L)) into the
contiguous layouts the kernels index, using the supplied array module xp (NumPy by default, or CuPy on the device).
sh_spline_basis and sh_quad_spline_basis return the interpolation coefficients of the angular direction tables on
NumPy. All five are stateless array functions; solve/source_solver.py re-exports them.
Run after editing: python -m pytest -q src/sosfuse2/tests/test_launch_helpers.py src/sosfuse2/tests/test_sh_l.py
"""

import numpy as np

from ..backends.sh_layout import count, pack_planes, pack_waves
from ..foundation.harmonics import mode_indices


def sh_aux(src, xp=np, L=32):
    """Copy the count(L) SH coefficients to a contiguous [cell, wave, padded(L)] array.
    Entry [c, w, k] holds src[c, 10 + k, w] for k < count(L). The remaining entries are zero."""
    return pack_planes((src[:, 10 : 10 + count(L)],), L, xp)


def sh_aux_pair(src, xp=np, L=32):
    """FP32 [cell, ceil(W/2), padded(L), 2] with adjacent wavelengths per float2."""
    return pack_planes((src[:, 10 : 10 + count(L)],), L, xp, paired=True)


def sh_aux_waves(src, layout, xp=np):
    """FP32 [cell, mode, wave] padded to whole pairs for fast transport."""
    return pack_waves(src[:, 10 : 10 + count(layout.L)], layout, xp)


def sh_spline_basis(layout):
    """Cubic cardinal B-spline with knot weights [1, 4, 1] / 6."""
    return _spline_basis(layout, center=4.0)


def sh_quad_spline_basis(layout):
    """Centered quadratic cardinal B-spline with knot weights [1, 6, 1] / 8."""
    return _spline_basis(layout, center=6.0)


def _spline_basis(layout, center):
    """Invert periodic knot convolution on the polar and azimuthal axes.

    At frequency a the normalized [1, center, 1] stencil has response
    (center/2 + cos(a)) / (center/2 + 1). Continue sin(theta)**m with
    its sign beyond pi before applying the inverse filter.
    """
    from ..backends.arithmetic import basis

    order, bins = layout.L, layout.bins
    a = np.arange(2 * bins) * (np.pi / bins)
    _, m = mode_indices(order)
    polar = basis(np.cos(a), order).astype('f8')
    polar[bins + 1 :] *= np.where(m % 2, -1.0, 1.0)
    response = (center / 2 + np.cos(a[: bins + 1])) / (center / 2 + 1)
    coeff = np.fft.irfft(np.fft.rfft(polar, axis=0) / response[:, None], axis=0)
    knots = np.arange(-1, bins + 2)
    orders = np.arange(order + 1)
    azimuth = np.cos(knots[:, None] * (np.pi / bins) * orders) / response[orders]
    return np.ascontiguousarray(coeff[knots], 'f4'), np.ascontiguousarray(azimuth, 'f4')
