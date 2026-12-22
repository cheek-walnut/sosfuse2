"""Real spin-2 harmonics of degrees 2 to 4 about the solar axis, for linearly polarized light.

Q and U of a direction refer to its unit vectors theta (away from the axis) and phi: Q = J_tt - J_pp and
U = 2 J_tp for the coherency tensor J. With the azimuth measured from the solar plane, light that is symmetric
about that plane needs 21 modes per degree range:

    E mode (l, m = 0..l): Q = W cos(m phi), U = -X sin(m phi)
    B mode (l, m = 1..l): Q = -X cos(m phi), U = W sin(m phi)

The same weights synthesize Q and U from the modes and project Q and U on them.
backends/kernel/common/polarization.cuh holds the CUDA form of `polar_factors` and `mode_weights`.
"""

import math

import numpy as np

from .harmonics import POLARIZED_MODES

MAX_DEGREE = 4
E_MODES = tuple((degree, m) for degree in range(2, MAX_DEGREE + 1) for m in range(degree + 1))
B_MODES = tuple((degree, m) for degree, m in E_MODES if m)
E_COUNT, MODE_COUNT = len(E_MODES), POLARIZED_MODES
assert MODE_COUNT == E_COUNT + len(B_MODES)
# Degree minus 2 of every mode, the index into per-degree coefficients.
E_DEGREE = np.array([degree - 2 for degree, _ in E_MODES])
B_DEGREE = np.array([degree - 2 for degree, _ in B_MODES])
E_ORDER = np.array([m for _, m in E_MODES])
E_OF_B = np.array([E_MODES.index(mode) for mode in B_MODES])
# Rows of the scalar harmonics (l, m) of the E modes in the triangular order of foundation/harmonics.py.
SCALAR_ROWS = slice(3, 3 + E_COUNT)


def polar_factors(c, s):
    """W and X at [direction, E mode] from cos(theta) and sin(theta), in the precision of the inputs."""
    c, s = np.asarray(c), np.asarray(s)
    c2, s2 = c * c, s * s
    n = 1 / math.sqrt(math.pi)

    def root(value, scale):
        return c.dtype.type(n * math.sqrt(value) * scale)

    zero = np.zeros_like(c)
    W = (
        root(30, 1 / 8) * s2,
        root(10, 1 / 4) * (c * s),
        root(10, 1 / 8) * (c2 + 1),
        root(210, 1 / 8) * (c * s2),
        root(35, 1 / 8) * (s * (3 * c2 - 1)),
        root(14, 1 / 8) * (c * (3 * c2 - 1)),
        root(21, -1 / 8) * (s * (c2 + 1)),
        root(10, 3 / 16) * (s2 * (7 * c2 - 1)),
        root(1, 3 / 4) * (c * s * (7 * c2 - 4)),
        root(2, 3 / 8) * ((7 * c2 - 6) * c2 + 1),
        root(7, -3 / 4) * (c2 * c * s),
        root(14, 3 / 16) * (s2 * (c2 + 1)),
    )
    X = (
        zero,
        root(10, 1 / 4) * s,
        root(10, 1 / 4) * c,
        zero,
        root(35, 1 / 4) * (c * s),
        root(14, 1 / 4) * (2 * c2 - 1),
        root(21, -1 / 4) * (c * s),
        zero,
        root(1, 3 / 8) * (s * (7 * c2 - 1)),
        root(2, 3 / 8) * (c * (7 * c2 - 5)),
        root(7, -3 / 8) * (s * (3 * c2 - 1)),
        root(14, 3 / 8) * (c * s2),
    )
    return np.stack(W, -1), np.stack(X, -1)


def mode_weights(W, X, cos_phi, sin_phi):
    """Q and U of each unit mode, both [direction, mode], at the given azimuth."""
    cosines, sines = [np.ones_like(cos_phi)], [np.zeros_like(sin_phi)]
    for _ in range(MAX_DEGREE):
        c, s = cosines[-1], sines[-1]
        cosines.append(c * cos_phi - s * sin_phi)
        sines.append(s * cos_phi + c * sin_phi)
    C, S = np.stack(cosines, -1)[:, E_ORDER], np.stack(sines, -1)[:, E_ORDER]
    q = np.concatenate([W * C, -(X * C)[:, E_OF_B]], -1)
    u = np.concatenate([-(X * S), (W * S)[:, E_OF_B]], -1)
    return q, u
