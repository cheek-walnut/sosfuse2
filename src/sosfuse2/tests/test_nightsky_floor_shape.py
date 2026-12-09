"""Night-sky aerosol optical depth: the shape of the result without aerosol.

    python -m pytest -q src/sosfuse2/tests/test_nightsky_floor_shape.py
"""
import numpy as np

from sosfuse2.nightsky import floor


def test_zero_aerosol_keeps_the_broadcast_shape():
    """Without aerosol the depth is zero for any exponent, also one whose power law overflows, and has the shape of the
    power law: wavelengths and exponents broadcast against each other as for a nonzero amount."""
    wavelengths, exponents = np.array([[300.0], [500.0], [900.0]]), np.array([-1000.0, -1.38, 0.0, 1000.0])
    depth = floor.aerosol_depth(wavelengths, 0.0, exponents)
    assert depth.shape == (3, 4) and not np.any(depth)
    assert floor.aerosol_depth(500.0, 0.0, np.array([-1.0, 0.0])).shape == (2,)
    assert floor.aerosol_depth(wavelengths, 0.014, exponents[1:3]).shape == (3, 2)
