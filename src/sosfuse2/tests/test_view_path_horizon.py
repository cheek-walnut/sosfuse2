"""Curved view paths near the horizontal against a fine integral along the ray.

The air is exponential (scale height 8 km, n - 1 = 2.78e-4 at the ground, top 80 km) on the height axis of
solar_refraction.build() with its 0.125 km step. The reference integrates dh / mu with mu from Snell's
invariant n r sin z, in u = sqrt(h - h0).
"""

from types import SimpleNamespace

import numpy as np

from sosfuse2.rays.observer_refraction import ObserverPath
from sosfuse2.rays.shell_segments import R

TOP, SCALE, INDEX = 80.0, 8.0, 2.78e-4
HEIGHT = np.unique(np.r_[0, 0.001, 0.005, 0.02, 0.05, np.arange(0, TOP + 0.0625, 0.125)])
RATIO = np.where(HEIGHT < TOP, np.exp(-HEIGHT / SCALE), 0.0)


def _air(z):
    return np.where(z <= TOP, np.exp(-z / SCALE), 0.0)


VIEW_BEAM = SimpleNamespace(height=HEIGHT, index=1 + INDEX * RATIO)


def _view(h0, el, h_end, beam=VIEW_BEAM):
    """Air-weighted length of the curved view path from h0 to h_end: from the knots as the transport reads
    them (straight equal-height parameter t, linear in t) and from a fine integral of dh / mu."""
    r0, mu0 = R + h0, np.sin(np.radians(el))
    path = ObserverPath(np.array([0, 0, r0]), np.array([np.cos(np.radians(el)), 0, mu0]), None, beam)
    t_end = np.sqrt((R + h_end) ** 2 - r0 * r0 * (1 - mu0 * mu0)) - r0 * mu0
    t = np.unique(np.r_[np.geomspace(1e-9, 1, 500) * t_end, np.linspace(0, t_end, 200001), path.t[path.t < t_end]])
    z = h0 + t * (2 * r0 * mu0 + t) / (np.sqrt(r0 * r0 + t * (2 * r0 * mu0 + t)) + r0)
    knots = np.trapezoid(_air(z) * np.interp(t, path.t, path.stretch), t)
    top = np.sqrt(h_end - h0)
    u = np.unique(np.r_[np.geomspace(1e-9, 1e-2, 500) * top, np.linspace(0, top, 200001)[1:]])
    z = h0 + u * u
    n0, n = (np.interp(v, beam.height, beam.index) for v in (h0, z))
    g, b = (R + z) * n, n0 * r0 * np.cos(np.radians(el))
    g_b = u * u * n + r0 * (n - n0) + n0 * r0 * 2 * np.sin(np.radians(el) / 2) ** 2
    mu = np.sqrt(g_b * (g + b)) / g
    return knots, np.trapezoid(_air(z) * 2 * u / mu, u)


def test_view_path_near_the_horizontal_follows_the_fine_integral():
    """From 0.1 km at elevations up to 0.2 degrees, the stretch rises within metres to kilometres of the start;
    the knots must follow it to 1e-3 of the air-weighted length up to the third table row. With knots only on
    the table rows the path was up to 1.8 % short."""
    rows = HEIGHT[HEIGHT > 0.1 + 1e-9]
    errors = {el: np.divide(*_view(0.1, el, rows[2])) - 1 for el in (1e-6, 0.01, 0.05, 0.2)}
    print('relative error of the weighted path', errors)
    assert max(map(abs, errors.values())) < 1e-3


def test_view_path_has_no_step_at_the_horizontal():
    """A start 1e-9 degrees above the horizontal and the tangent limit at zero elevation give the same
    weighted path to 1e-4 (they differed by 1.8 %)."""
    rows = HEIGHT[HEIGHT > 0.1 + 1e-9]
    flat, above = (_view(0.1, el, rows[2])[0] for el in (0.0, 1e-9))
    print('tangent limit / just above - 1', flat / above - 1)
    assert abs(flat / above - 1) < 1e-4
