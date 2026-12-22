"""Lambertian ground radiance and its contribution to the direct scattering source."""

import numpy as np


def reflected_sun(albedo, zenith, transmission, lit, hits_ground, weight):
    """Ground radiance per incident wavelength, including the incoming quadrature weight."""
    return (
        albedo
        / np.pi
        * np.maximum(0, np.cos(zenith))[:, None]
        * transmission
        * lit[:, None]
        * hits_ground[:, None]
        * weight[:, None]
    )


def unpolarized_tensor(directions):
    """xx, yy, zz and xz entries of (I - d dᵀ)/2 in the local meridian frame."""
    x, y, z = directions.T
    return np.stack([(1 - x**2) / 2, (1 - y**2) / 2, (1 - z**2) / 2, -x * z / 2], axis=-1)


def set_ground(s, rows, *, coefficient=3 / (8 * np.pi)):
    """Contract each cell in the original quadrature order, retaining positive rays for the phase sum."""
    directions = []
    radiances = []
    offsets: list[int | np.integer] = [0]
    moments = np.zeros((s.geo.ns, 4, s.W), 'f4')
    rayleigh = coefficient * s.ext[0]
    for cell, (local, values) in enumerate(rows):
        take = np.any(values > 0, axis=1)
        directions.append(local[take])
        radiances.append(values[take])
        offsets.append(offsets[-1] + take.sum())
        moments[cell] = (unpolarized_tensor(local).T @ values) * rayleigh[None, :]
    s.goff = np.array(offsets, 'i8')
    s.gdir = np.ascontiguousarray(np.concatenate(directions), 'f4')
    s.gval = np.ascontiguousarray(np.concatenate(radiances), 'f4')
    s.gm = moments
