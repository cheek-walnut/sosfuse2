"""Direct point-Sun refraction on a spherical shell, coordinates in km and radians.

Supported air density is usstd76 without an external profile. Below the optical
lower boundary the dry number density follows the US76 hydrostatic layers.
Above it the index uses the engine's effective air density relative to the
surface. The final shell at the air boundary joins vacuum (n = 1).
"""

from dataclasses import dataclass, field
from itertools import count

import numpy as np

from ..atmosphere import air_wavelength, density, rayleigh, stratosphere, tropo_profile
from .shell_segments import R


def _family(h, n, shapes, x, ends):
    """Both branches of b=nr sin(zeta). Integrate in w=sqrt((nr)^2-b^2), regular at a tangent."""
    r = R + h
    g = n * r
    gp = np.diff(g) / np.diff(h)
    if np.any(gp <= 0):
        raise ValueError('E_REFRACTION_DUCT: nonmonotone optical radius')
    inverse_slope = 1 / np.gradient(g, h, edge_order=2)
    angular_jacobian = n * inverse_slope
    # One ray turns at every shell. Other rays reach the ground above its horizon.
    below = g[0] * np.sin(np.linspace(0, np.pi / 2, 400, endpoint=False))
    b = np.r_[below, g]
    offset = len(below)
    bend = np.empty((len(h), len(b)))
    col = np.empty((len(h), len(b), shapes.shape[-1]))
    for j in range(0, len(b), 48):
        s = slice(j, j + 48)
        impact = b[s]
        w = np.sqrt(np.maximum(0, (g[:, None] - impact) * (g[:, None] + impact)))
        mid = np.hypot(impact, (w[1:] + w[:-1]) / 2)
        frac = (1 + 4 * np.clip((mid - g[:-1, None]) / np.diff(g)[:, None], 0, 1)) / 6
        # dchi-dzeta = (n/g' - 1) d atan(w/b). Outside the atmosphere n=1.
        ds = np.diff(w, axis=0) * (inverse_slope[:-1, None] + frac * np.diff(inverse_slope)[:, None])
        angle = np.diff(np.arctan2(w, impact), axis=0) * (
            angular_jacobian[:-1, None] - 1 + frac * np.diff(angular_jacobian)[:, None]
        )
        bend[-1, s] = 0
        bend[:-1, s] = np.cumsum(angle[::-1], axis=0)[::-1]
        col[-1, s] = 0
        for k, shape in enumerate(shapes.T):
            section = ds * (shape[:-1, None] + np.diff(shape)[:, None] * frac)
            section[h[:-1] >= ends[k]] = 0
            col[:-1, s, k] = np.cumsum(section[::-1], axis=0)[::-1]
    limits = np.empty(len(h))
    table = np.empty((len(h), len(x), 2 + shapes.shape[-1]))
    rows = np.arange(len(h))
    turn = bend[rows, offset + rows]
    tangent_col = col[rows, offset + rows]
    for i in rows:
        stop = offset + i
        z = np.arcsin(np.minimum(1, b[: stop + 1] / g[i]))
        z = np.r_[z, np.pi - z[offset:-1][::-1]]
        deflection = np.r_[bend[i, : stop + 1], (2 * turn[:i] - bend[i, offset:stop])[::-1]]
        chi = z + deflection
        if np.any(np.diff(chi) <= 0):
            raise ValueError('E_REFRACTION_MULTIPATH: solar angle folds')
        limits[i] = np.cos(chi[-1])
        angles = np.arccos(np.clip(limits[i] + (1 - limits[i]) * x * x, -1, 1))
        jac = 1 - np.gradient(deflection, chi, edge_order=2)
        dilution = n[i] ** 2 * jac * np.divide(np.sin(z), np.sin(chi), out=jac.copy(), where=chi != 0)
        columns = np.vstack([col[i, : stop + 1], (2 * tangent_col[:i] - col[i, offset:stop])[::-1]])
        for k, field in enumerate((deflection, dilution, *columns.T)):
            table[i, :, k] = np.interp(angles, chi, field)
    return limits, table


def vacuum_limb(h):
    return -np.sqrt(h * (2 * R + h)) / (R + h)


def _bilinear(table, h_axis, h, x, *, cosine_axis=False):
    i = np.searchsorted(h_axis, h, side='right').clip(1, len(h_axis) - 1) - 1
    a = ((h - h_axis[i]) / (h_axis[i + 1] - h_axis[i]))[:, None]
    f = x * (table.shape[1] - 1)
    j = f.astype(int).clip(0, table.shape[1] - 2)
    b = ((f * f - j * j) / (2 * j + 1) if cosine_axis else f - j)[:, None]
    return (1 - a) * ((1 - b) * table[i, j] + b * table[i, j + 1]) + a * (
        (1 - b) * table[i + 1, j] + b * table[i + 1, j + 1]
    )


def _linear(row, x, *, cosine_axis=False):
    """One height row of _bilinear."""
    f = x * (len(row) - 1)
    j = f.astype(int).clip(0, len(row) - 2)
    b = ((f * f - j * j) / (2 * j + 1) if cosine_axis else f - j)[:, None]
    return (1 - b) * row[j] + b * row[j + 1]


@dataclass(eq=False)
class SolarBeam:
    height: np.ndarray
    index: np.ndarray
    limb_shift: np.ndarray
    fields: np.ndarray
    base_height: np.ndarray
    base_columns: np.ndarray
    # Distinguishes tables in device caches without keeping this object alive.
    serial: int = field(default_factory=count().__next__, init=False)

    def limb(self, h):
        h = np.clip(h, 0, self.height[-1])
        return vacuum_limb(h) + np.interp(np.sqrt(h), np.sqrt(self.height), self.limb_shift)

    def coordinates(self, h, mu):
        limit = self.limb(h)
        x = np.sqrt(np.clip((mu - limit) / (1 - limit), 0, 1))
        fields = _bilinear(self.fields, self.height, h, x, cosine_axis=True)
        return mu >= limit, x, fields

    def sample(self, h, mu, ext):
        """At geometric solar cosine mu return normal irradiance/E0, bending and incidence cosine."""
        h, mu = np.broadcast_arrays(np.asarray(h, float), mu)
        shape = h.shape
        h, mu = np.clip(h.ravel(), 0, self.height[-1]), mu.ravel()
        lit, x, fields = self.coordinates(h, mu)
        columns = np.maximum(0, _bilinear(self.base_columns, self.base_height, h, x) + fields[:, 2:])
        intensity = lit * fields[:, 1] * np.exp(-(columns @ ext))
        local = np.cos(np.arccos(np.clip(mu, -1, 1)) - fields[:, 0])
        return intensity.reshape(shape), fields[:, 0].reshape(shape), local.reshape(shape)

    def ground(self, mu, ext):
        """Irradiance on the horizontal ground: only directions above the refracted limb, on the
        ground row of the tables. The values are those of sample() at height zero."""
        mu = np.asarray(mu, float)
        if mu.ndim != 1 or self.height[0] != 0 or self.base_height[0] != 0:
            beam, _, local = self.sample(0.0, mu, ext)
            return beam * np.maximum(0, local)
        out = np.zeros(mu.shape)
        limit = self.limb(0.0)
        lit = np.flatnonzero(mu >= limit)
        mu = mu[lit]
        x = np.sqrt(np.clip((mu - limit) / (1 - limit), 0, 1))
        fields = _linear(self.fields[0], x, cosine_axis=True)
        columns = np.maximum(0, _linear(self.base_columns[0], x) + fields[:, 2:])
        local = np.cos(np.arccos(np.clip(mu, -1, 1)) - fields[:, 0])
        out[lit] = fields[:, 1] * np.exp(-(columns @ ext)) * np.maximum(0, local)
        return out


def number_ratio(h, optical_air, lower_end):
    """US76 geopotential layers. Above their optical boundary continue with the engine's effective air."""
    geopotential = 6356.766 * h / (6356.766 + h)
    ratio = optical_air / optical_air[0]
    temperature, pressure = 288.15, 1.0
    gravity = 1000 * 9.80665 * 0.0289644 / 8.31432
    for low, high, lapse in zip(
        (0, 11, 20, 32, 47, 51, 71), (11, 20, 32, 47, 51, 71, 84.852), (-6.5, 0, 1, 2.8, 0, -2.8, -2)
    ):
        mask = (geopotential >= low) & (geopotential < high) & (h <= lower_end)
        delta = np.r_[geopotential[mask] - low, high - low]
        temp = temperature + lapse * delta
        factor = np.exp(-gravity * delta / temperature) if lapse == 0 else (temperature / temp) ** (gravity / lapse)
        ratio[mask] = pressure * factor[:-1] * 288.15 / temp[:-1]
        temperature, pressure = temp[-1], pressure * factor[-1]
    return ratio


def build(s, strength=1.0):
    """One table per standard-air wavelength. Strength scales n-1 for vacuum-limit checks."""
    opt = s.density_optics
    domain = density.domain_of(opt)
    step = min(0.125, domain.step_km)
    h = np.unique(np.r_[0, 0.001, 0.005, 0.02, 0.05, np.arange(0, domain.top_km + step / 2, step)])
    air, ozone, no2, o4 = density.molecular_profiles(h, opt).T
    hooks = tropo_profile.engine_hooks(s.fuse_state)
    tropo = hooks.profile(h) if hooks is not None else np.exp(-h / s.fuse_state['parameters']['scale_height_km'])
    layer = getattr(s, 'strato', None)
    strato = stratosphere.density(h, layer['profile']) if layer else np.zeros_like(h)
    shapes = np.column_stack([air, tropo * (h <= domain.lower_end), ozone, no2, o4, strato])
    ratio = number_ratio(h, air, domain.lower_end)
    ratio[h >= domain.air_end] = 0  # final shell connects to vacuum
    sun = s.geo.sun
    x = np.linspace(0, 1, 401)
    base = np.dstack((sun.col, layer['sun_col'] if layer else np.zeros(sun.col.shape[:2])))
    ends = [domain.air_end] + [domain.lower_end] * 5
    _, vacuum = _family(h, np.ones_like(h), shapes, x, ends)
    beams = {}
    for wave in np.unique(s.wl):
        n = 1 + strength * ratio * (air_wavelength.standard_n(rayleigh.vacuum_nm(wave)) - 1)
        limb, fields = _family(h, n, shapes, x, ends)
        fields[:, :, 2:] -= vacuum[:, :, 2:]
        beams[wave] = SolarBeam(h, n, limb - vacuum_limb(h), fields, sun.h, base)
    return [beams[wave] for wave in s.wl]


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
