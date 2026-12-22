"""Linear polarization by aerosols in the FP32 NumPy transport, the reference of backends/kernel/common/polarization.cuh.

A ray carries the same four tensor components as without this option. Each aerosol term adds a traceless tensor
built from its Q and U about the solar axis, so the next Rayleigh scattering receives it like any other light.
The projection recovers Q and U from the four components, because the tensor vanishes along the ray.
"""

import numpy as np

from ..foundation import spin2
from .arithmetic import F, polar_basis

# Below this |d_y| a ray counts as lying in the solar plane of its cell, where symmetry removes U.
PLANE_TOL = F(1e-4)


def ground_moments(offsets, directions, values, chi, heights):
    """Scalar moments of degrees 2 to 4 of the ground light at every source cell: [cell, E mode, wavelength].

    Ground directions are local to a cell (toward the solar axis, across it, up). Each stands for itself and its
    mirror image, so only cosines of the azimuth remain."""
    counts = np.diff(offsets)
    angle = np.repeat(np.tile(np.asarray(chi, 'f8'), heights), counts)
    x, y, z = np.asarray(directions, 'f8').T
    cz, sz = np.cos(angle), np.sin(angle)
    gx, gz = sz * z - cz * x, cz * z + sz * x
    st = np.hypot(gx, y)
    Y = polar_basis(np.clip(gz, -1, 1), st, 16, 'f8')[:, spin2.SCALAR_ROWS]
    Y *= np.cos(spin2.E_ORDER * np.arctan2(y, gx)[:, None])
    out = np.zeros((len(counts), spin2.E_COUNT, values.shape[1]))
    for cell in np.flatnonzero(counts):
        rows = slice(offsets[cell], offsets[cell + 1])
        out[cell] = Y[rows].T @ values[rows]
    return out.astype('f4')


def _symmetric(a, b):
    """xx, yy, zz and xz of the symmetric product of two vectors."""
    return np.stack(
        [a[:, 0] * b[:, 0], a[:, 1] * b[:, 1], a[:, 2] * b[:, 2], F(0.5) * (a[:, 0] * b[:, 2] + a[:, 2] * b[:, 0])], -1
    )


class RayPolarization:
    """Quantities fixed along a straight ray: spin-2 polar factors, azimuth, and the local tensors of unit Q and U."""

    def __init__(self, g):
        d, target = g['d'].astype('f4'), g['target'].astype('f4')
        self.d, self.dloc = d, g['dloc'].astype('f4')
        st = np.hypot(d[:, 0], d[:, 1])
        polar = st <= F(1e-12)  # the axis itself takes azimuth zero for the modes and the tensors alike
        safe = np.where(polar, F(1), st)
        self.ex, self.ey = np.where(polar, F(1), d[:, 0] / safe), np.where(polar, F(0), d[:, 1] / safe)
        self.W, self.X = spin2.polar_factors(d[:, 2], st)
        self.angle = np.arctan2(st, d[:, 2])  # scattering angle of direct sunlight
        theta = np.stack([d[:, 2] * self.ex, d[:, 2] * self.ey, -st], -1)
        phi = np.stack([-self.ey, self.ex, np.zeros_like(st)], -1)
        self.t, self.p = (np.einsum('nki,nk->ni', target, v) for v in (theta, phi))
        self.q_tensor = F(0.5) * (_symmetric(self.t, self.t) - _symmetric(self.p, self.p))
        self.u_tensor = _symmetric(self.t, self.p)

    def weights(self, q):
        """Mode weights at a node, whose solar azimuth is that of its position."""
        cx, sx = -q['Q'][:, 1, 1], q['Q'][:, 0, 1]
        return spin2.mode_weights(
            self.W, self.X, self.ex * cx + self.ey * sx, self.ey * cx - self.ex * sx
        )

    def add(self, value, q, u):
        value += q[..., None] * self.q_tensor[:, None] + u[..., None] * self.u_tensor[:, None]

    def recovery(self):
        """Coefficients [ray, component] that give Q and U from the stored xx, yy, zz and xz.

        J d = 0 yields the two missing components by a division by d_y. In the solar plane Q = I - 2 Jyy."""
        (tx, ty, tz), (px, py, pz), (x, y, z) = self.t.T, self.p.T, self.dloc.T
        flat = np.abs(y) < PLANE_TOL
        inv = F(1) / np.where(flat, F(1), y)

        def solve(xx, yy, zz, xz, xy, yz):
            a, b = xy * inv, yz * inv
            return np.stack([xx - a * x, yy, zz - b * z, xz - (a * z + b * x)], -1)

        q = solve(tx * tx - px * px, ty * ty - py * py, tz * tz - pz * pz, F(2) * (tx * tz - px * pz),
                  F(2) * (tx * ty - px * py), F(2) * (ty * tz - py * pz))
        u = solve(F(2) * tx * px, F(2) * ty * py, F(2) * tz * pz, F(2) * (tx * pz + tz * px),
                  F(2) * (tx * py + ty * px), F(2) * (ty * pz + tz * py))
        q[flat], u[flat] = np.array([1, -1, 1, 0], 'f4'), F(0)
        return q, u


def add_warm(value, q, densities, ray, field):
    """Q and U scattered from the interpolated E and B source rows, with the layer densities of each corner."""
    weight_q, weight_u = ray.weights(q)
    total_q, total_u = np.zeros(value.shape[:2], 'f4'), np.zeros(value.shape[:2], 'f4')
    for corner in range(4):
        cells = q['cells'][:, corner]
        rows = np.zeros((len(cells), spin2.MODE_COUNT, value.shape[1]), 'f4')
        for layer, density in enumerate(densities[corner]):
            start = layer * spin2.MODE_COUNT
            rows += density[:, None, None] * field[cells, start : start + spin2.MODE_COUNT]
        sw = q['sw'][:, corner, None]
        total_q += sw * np.einsum('nm,nmw->nw', weight_q, rows)
        total_u += sw * np.einsum('nm,nmw->nw', weight_u, rows)
    ray.add(value, total_q, total_u)


def direct_p12(theta, c):
    """P12 per steradian [layer, ray, wavelength] at the solar scattering angle in radians, linear between the angles."""
    table, angles = c['pol_p12'], c['pol_angles']
    i = np.clip(np.searchsorted(angles, theta, side='right') - 1, 0, len(angles) - 2)
    f = np.clip((theta - angles[i]) / (angles[i + 1] - angles[i]), F(0), F(1))[:, None]
    return table[:, i] + f * (table[:, i + 1] - table[:, i])


def add_first(value, q, c, ray, sun):
    """Direct sunlight with the full P12, whose scattering plane contains the solar axis, and ground light."""
    weight_q, weight_u = (w[:, : spin2.E_COUNT] for w in ray.weights(q))
    shape = len(value), spin2.MAX_DEGREE - 1, value.shape[1]
    ground_q, ground_u = np.zeros(shape, 'f4'), np.zeros(shape, 'f4')
    for corner in range(4):
        light = c['pol_ground'][q['cells'][:, corner]]
        sw = q['sw'][:, corner, None]
        for degree in range(shape[1]):
            modes = np.flatnonzero(spin2.E_DEGREE == degree)
            ground_q[:, degree] += sw * np.einsum('nm,nmw->nw', weight_q[:, modes], light[:, modes])
            ground_u[:, degree] += sw * np.einsum('nm,nmw->nw', weight_u[:, modes], light[:, modes])
    loads = [q['prof'][:, 1, None] * c['asca']]
    if 'strato_ext' in c:
        loads.append(q['st_prof'][:, None] * c['strato_sca'])
    direct = direct_p12(ray.angle, c)
    total_q, total_u = np.zeros(value.shape[:2], 'f4'), np.zeros(value.shape[:2], 'f4')
    for load, p12, beta in zip(loads, direct, c['pol_beta'], strict=True):
        total_q += load * (sun * p12 + np.sum(beta * ground_q, axis=1, dtype='f4'))
        total_u += load * np.sum(beta * ground_u, axis=1, dtype='f4')
    ray.add(value, total_q, total_u)


def project(ray, radiance, weight):
    """E and B moments [mode, wavelength] of one cell, summed in ray order like the scalar moments."""
    cq, cu = ray.recovery()
    q = np.einsum('nwk,nk->nw', radiance, cq) * weight[:, None]
    u = np.einsum('nwk,nk->nw', radiance, cu) * weight[:, None]
    weight_q, weight_u = spin2.mode_weights(ray.W, ray.X, ray.ex, ray.ey)
    return weight_q.T.astype('f8') @ q.astype('f8') + weight_u.T.astype('f8') @ u.astype('f8')
