"""Direct-beam table near the local horizontal against a fine integral along the ray.

The air is exponential (scale height 8 km, n - 1 = 2.78e-4 at the ground, top 80 km) on the height axis of
solar_refraction.build() with its 0.125 km step. The reference integrates Snell's invariant n r sin z along
the ray in u = sqrt(r - r_low), which is regular at a tangent.
"""

import numpy as np

from sosfuse2.rays import solar_refraction
from sosfuse2.rays.shell_segments import R

TOP, SCALE, INDEX = 80.0, 8.0, 2.78e-4
HEIGHT = np.unique(np.r_[0, 0.001, 0.005, 0.02, 0.05, np.arange(0, TOP + 0.0625, 0.125)])
RATIO = np.where(HEIGHT < TOP, np.exp(-HEIGHT / SCALE), 0.0)


def _air(z):
    return np.where(z <= TOP, np.exp(-z / SCALE), 0.0)


def _ray(H, z, index):
    """Bending angle chi of the incoming direction and air column of the ray leaving height H at
    apparent zenith angle z, upward or through its tangent below H."""
    ri, ni = R + H, 1 + index * _air(H)
    one_minus_sin = 2 * np.sin((z - np.pi / 2) / 2) ** 2
    b = ni * ri * np.sin(z)
    low = H
    residual = start = ni * ri * one_minus_sin  # g - b at the low end of the integral
    if z > np.pi / 2:  # tangent n(h)(R + h) = b by bisection on the exact difference
        lo = 0.0
        for _ in range(70):
            mid = 0.5 * (lo + low)
            gap = index * (_air(mid) - _air(H)) * (R + mid) + ni * (mid - H) + start
            if gap < 0:
                lo = mid
            else:
                low, residual = mid, gap
    nl = 1 + index * _air(low)
    umax = np.sqrt(TOP - low)
    u = np.unique(np.r_[np.geomspace(1e-9, 1e-2, 200) * umax, np.linspace(0, umax, 4001)[1:]])
    z_u = low + u * u
    r = R + z_u
    g = (1 + index * _air(z_u)) * r
    # g - b: the change of n from the low end without cancellation, plus g - b there
    g_b = index * _air(low) * np.expm1(-(u * u) / SCALE) * r * (z_u <= TOP) + nl * u * u + residual
    root = np.sqrt(g_b * (g + b))
    d_theta, d_col = 2 * u * b / (r * root), 2 * u * _air(z_u) * g / root
    steps = np.diff(u)
    theta = np.r_[0, np.cumsum(0.5 * (d_theta[1:] + d_theta[:-1]) * steps)]
    col = np.r_[0, np.cumsum(0.5 * (d_col[1:] + d_col[:-1]) * steps)]
    if z > np.pi / 2:  # down to the tangent and back up to H, then on to the top
        return theta[-1] + np.interp(ri, r, theta) + np.arcsin(b / (R + TOP)), col[-1] + np.interp(ri, r, col)
    return theta[-1] + np.arcsin(b / (R + TOP)), col[-1]


def test_direct_table_columns_near_the_horizontal_follow_the_ray():
    """At 1 km the table has samples 0.33 degrees either side of the local horizontal; between them its air
    column must stay within 0.1 column units (km at surface density) of the traced ray, refracted and
    straight. Linear interpolation between those samples was off by about one unit."""
    x = np.linspace(0, 1, 401)
    i = int(np.searchsorted(HEIGHT, 1.0))
    worst = {}
    for name, index in (('refracted', INDEX), ('straight', 0.0)):
        limit, table = solar_refraction._family(HEIGHT, 1 + index * RATIO, RATIO[:, None], x, [TOP])
        errors = []
        for offset in (-0.45, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.45):
            chi, col = _ray(HEIGHT[i], np.radians(90 + offset), index)
            position = np.sqrt((np.cos(chi) - limit[i]) / (1 - limit[i]))
            stored = solar_refraction._linear(table[i], np.atleast_1d(position), cosine_axis=True)[0, 2]
            errors.append(stored - col)
        worst[name] = np.abs(errors).max()
    print('largest column error near the horizontal', worst)
    assert max(worst.values()) < 0.1


def test_direct_table_columns_of_cut_components_are_not_negative():
    """Components that end at a shell, as build() cuts them at the lower end, must not make the cubic ring across
    that end: no column below zero, refracted or straight, and on straight rays that stay above the shell the cut
    components keep a column of exactly zero. Nothing else is bounded: a column larger than its neighbouring samples
    allow is not checked, and the cubic need not be monotone between samples."""
    lower, x = 2.0, np.linspace(0, 1, 401)
    cut = HEIGHT <= lower
    shapes = np.column_stack([RATIO, RATIO * cut, np.exp(-HEIGHT) * cut])
    for index in (INDEX, 0.0):
        limit, table = solar_refraction._family(HEIGHT, 1 + index * RATIO, shapes, x, [TOP, lower, lower])
        assert table[..., 2:].min() >= 0
    # The straight table is the last one: the lowest point of each direction decides whether it meets the cut.
    angle = np.arccos(limit[:, None] + (1 - limit[:, None]) * x * x)
    lowest = (R + HEIGHT[:, None]) * np.where(angle > np.pi / 2, np.sin(angle), 1.0)
    assert np.abs(table[..., 3:][lowest > R + lower + 1e-6]).max() == 0
