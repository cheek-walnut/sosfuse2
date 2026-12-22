"""An outward observer ray parametrized by distance along its straight equal-height ray."""

import numpy as np

from .shell_segments import R

# Knot heights above the start of a path, km, a factor sqrt(2) apart. Near a horizontal start the
# stretch rises from 1 to its tangent value within a few r0 mu0^2 / 2 above the start, often far below
# the next table rows; these knots follow that rise at any elevation. The lowest one bounds the change
# between a start just above the horizontal and the tangent limit at mu0 = 0.
START_LADDER = 1e-9 * 2.0 ** (np.arange(57) / 2)


def knot_heights(h0, height):
    """Knot heights of a path from h0: the start, the table rows above it and the ladder heights below
    the top that are not within a tenth of their height above h0 of a row."""
    above = height[height > h0 + 1e-9]
    ladder = START_LADDER[START_LADDER < height[-1] - h0]
    if len(above) and len(ladder):
        nearest = np.abs(h0 + ladder[:, None] - above[None, :]).min(axis=1)
        ladder = ladder[nearest > 0.1 * ladder]
    return np.unique(np.r_[h0, h0 + ladder, above])


class ObserverPath:
    def __init__(self, p, d, target, beam):
        self.p, self.d, self.target = p, d, target
        self.r0 = np.linalg.norm(p)
        up = p / self.r0
        self.mu0 = np.clip(up @ d, -1, 1)
        if self.mu0 < -1e-10:
            raise ValueError('E_REFRACTION_VIEW: expected an outward sky direction')
        self.mu0 = max(self.mu0, 0.0)
        axis = np.cross(up, d)
        cosine_el = np.linalg.norm(axis)
        self.axis = axis / cosine_el if cosine_el > 1e-14 else np.zeros(3)
        h0 = np.clip(self.r0 - R, 0, beam.height[-1])
        self.h = knot_heights(h0, beam.height)
        n = np.interp(self.h, beam.height, beam.index)
        self.n = n
        r = R + self.h
        g = r * n
        self.b = g[0] * cosine_el
        # Form g-b without subtracting planetary radii at a horizontal start.
        gap = (self.h - h0) * n + r[0] * (n - n[0]) + g[0] * self.mu0**2 / (1 + cosine_el)
        mu = np.sqrt(np.maximum(0, gap * (g + self.b))) / g
        theta = np.arctan2(mu, self.b / g)
        gap0 = self.h - h0 + r[0] * self.mu0**2 / (1 + cosine_el)
        mu_straight = np.sqrt(gap0 * (r + r[0] * cosine_el)) / r
        theta0 = np.arctan2(mu_straight, r[0] * cosine_el / r)
        # The ray plane is fixed. d(arc) = (n/g') d(theta), so direction
        # turns by integral (n/g' - 1)d(theta) relative to its initial direction.
        beam_deriv = (
            beam.optical_radius_derivative()
            if hasattr(beam, 'optical_radius_derivative')
            else np.gradient((beam.height + R) * (beam.index - 1), beam.height, edge_order=2)
        )
        derivative = np.interp(self.h, beam.height, beam_deriv)
        jac = n / (1 + derivative)
        self.turn = np.r_[0.0, np.cumsum(np.diff(theta) * (0.5 * (jac[1:] + jac[:-1]) - 1))]
        self.arc_shift = self.turn + theta - theta0
        self.stretch = np.divide(mu_straight, mu, out=np.sqrt(jac), where=mu > 1e-12)
        # In this coordinate the tangent singularity is regular, including at t=0.
        self.t = r * mu_straight - r[0] * self.mu0
        self.t[0] = 0

    def rotate(self, vector, angle):
        # Rodrigues rotation in the conserved meridian plane.
        a = angle[..., None]
        cross = np.cross(self.axis, vector)
        return vector + np.sin(a) * cross + (2 * np.sin(a / 2) ** 2) * np.cross(self.axis, cross)

    def point(self, t):
        straight = self.p + t[..., None] * self.d
        return self.rotate(straight, np.interp(t, self.t, self.arc_shift))

    def frame(self, t):
        angle = np.interp(t, self.t, self.turn)
        d = self.rotate(self.d, angle)
        B = np.stack([self.rotate(column, angle) for column in self.target.T], axis=-1)
        return d.astype('f4'), B.astype('f4')

    def length_factor(self, t):
        return np.interp(t, self.t, self.stretch).astype('f4')

    def radiance_factor(self, t):
        return (self.n[0] / np.interp(t, self.t, self.n)) ** 2


def split_shadow(g, beams):
    """Split straddling panels on the straight transport ray at each spectral solar limb."""
    p, d, edges = g['p'], g['d'], g['edges']
    # The cylinder intersections and radial turning point are already endpoints.
    # Interior probes also cover an interval with two opposite-sense crossings.
    t = edges[:, :-1, None] + np.diff(edges, axis=1)[:, :, None] * np.arange(16) / 16
    t = np.column_stack((t.reshape(len(d), -1), edges[:, -1]))

    def gap(beam, t, p, d):
        q = g['observer_path'].point(t) if 'observer_path' in g else p + t[..., None] * d
        r = np.linalg.norm(q, axis=-1)
        return q[..., 2] / r - beam.limb(r - R)

    additions = [[] for _ in d]
    for beam in dict.fromkeys(beams):
        bright = gap(beam, t, p[:, None], d[:, None]) >= 0
        row, j = np.nonzero(bright[:, 1:] != bright[:, :-1])
        if not len(row):
            continue
        lo, hi = t[row, j], t[row, j + 1]
        for _ in range(35):
            mid = (lo + hi) / 2
            same = (gap(beam, mid, p[row], d[row]) >= 0) == bright[row, j]
            lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
        for i, root in zip(row, (lo + hi) / 2):
            if np.min(np.abs(edges[i] - root)) > 1e-7:
                additions[i].append(root)
    count = max(map(len, additions), default=0)
    if not count:
        return g
    more = np.broadcast_to(edges[:, -1:], (len(d), count)).copy()
    for i, roots in enumerate(additions):
        more[i, : len(roots)] = roots
    edges = np.sort(np.column_stack([edges, more]), axis=1)
    q = p[:, None] + edges[..., None] * d[:, None]
    return dict(g, edges=edges, lower=np.diff(np.sum(q * q, axis=-1), axis=1) >= 0)
