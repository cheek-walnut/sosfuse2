"""Direct point-Sun refraction on a spherical shell, coordinates in km and radians.

Supported air density is usstd76 without an external profile. Below the optical
lower boundary the dry number density follows the US76 hydrostatic layers.
Above it the index uses the engine's effective air density relative to the
surface. The final shell at the air boundary joins vacuum (n = 1).
"""

from dataclasses import dataclass, field
import hashlib
from itertools import count
import math

import numpy as np

from ..atmosphere import air_wavelength, density, rayleigh, stratosphere, tropo_profile
from .shell_segments import R


def _gradient_1d(y, x, dx=None):
    """Second-order 1D derivative matching numpy.gradient(y, x, edge_order=2) for len(x) >= 3."""
    if len(x) < 3:
        return np.gradient(y, x, edge_order=1)
    if dx is None:
        dx = x[1:] - x[:-1]
    slope = (y[1:] - y[:-1]) / dx
    out = np.empty_like(y, dtype='f8')
    dx0, dx1 = dx[:-1], dx[1:]
    out[1:-1] = (dx1 * slope[:-1] + dx0 * slope[1:]) / (dx0 + dx1)
    d0, d1 = dx[0], dx[1]
    out[0] = ((2.0 * d0 + d1) * slope[0] - d0 * slope[1]) / (d0 + d1)
    dm2, dm1 = dx[-2], dx[-1]
    out[-1] = ((dm2 + 2.0 * dm1) * slope[-1] - dm1 * slope[-2]) / (dm2 + dm1)
    return out


def _cubic_weights(nodes, at):
    """Lagrange weights [point, 4] of the cubic through four increasing nodes per point."""
    weights = np.ones_like(nodes)
    for j in range(4):
        for k in range(4):
            if k != j:
                weights[:, j] *= (at - nodes[:, k]) / (nodes[:, j] - nodes[:, k])
    return weights


@dataclass(slots=True, eq=False)
class _OutwardPaths:
    """Integrals from each shell to space, indexed by shell and impact parameter."""

    optical_radius: np.ndarray  # g = nr
    impact: np.ndarray  # b = g sin(zeta)
    bending: np.ndarray
    columns: np.ndarray


def _supported_intervals(h, shapes, ends):
    """Each active component contributes up to its own last shell interval."""
    for k in range(shapes.shape[1]):
        hi = int(np.searchsorted(h[:-1], ends[k], side='left'))
        if hi > 0:
            s0 = shapes[:hi, k]
            sd = shapes[1 : hi + 1, k] - s0
            if np.any(s0) or np.any(sd):
                yield k, hi, s0, sd


def _outward_paths(h, n, shapes, ends):
    """Integrate in w = sqrt(g² − b²), regular even at a tangent."""
    nh = len(h)
    ncomp = shapes.shape[-1]
    r = R + h
    g = n * r
    dg = g[1:] - g[:-1]
    dh = h[1:] - h[:-1]
    if np.any(dg / dh <= 0):
        raise ValueError('E_REFRACTION_DUCT: nonmonotone optical radius')
    inverse_slope = 1.0 / _gradient_1d(g, h, dh)
    angular_jacobian = n * inverse_slope
    inv_dg = 1.0 / dg
    inv_slope0 = inverse_slope[:-1]
    d_inv_slope = inverse_slope[1:] - inverse_slope[:-1]
    ang_jac0 = angular_jacobian[:-1] - 1.0
    d_ang_jac = angular_jacobian[1:] - angular_jacobian[:-1]
    profiles = tuple(_supported_intervals(h, shapes, ends))
    # One ray turns at every shell. Other rays reach the ground above its horizon.
    below = g[0] * np.sin(np.linspace(0, np.pi / 2, 400, endpoint=False))
    b = np.concatenate((below, g))
    offset = len(below)
    bend = np.zeros((nh, len(b)))
    col = np.zeros((nh, len(b), ncomp))
    batch = 48  # limit the temporary shell × impact arrays
    for j in range(0, len(b), batch):
        j_end = min(j + batch, len(b))
        # Columns j >= offset are only read at rows i >= j - offset; rows below the turning point are zero.
        start = max(0, j - offset)
        if start >= nh - 1:
            continue
        rays = slice(j, j_end)
        impact = b[rays]
        gm = g[start:, None]
        w = np.sqrt(np.maximum(0.0, (gm - impact) * (gm + impact)))
        w_mid = 0.5 * (w[1:] + w[:-1])
        mid = np.sqrt(impact * impact + w_mid * w_mid)
        frac = (1.0 + 4.0 * np.clip((mid - g[start:-1, None]) * inv_dg[start:, None], 0.0, 1.0)) * (1.0 / 6.0)
        # dchi-dzeta = (n/g' - 1) d atan(w/b). Outside the atmosphere n=1.
        ds = (w[1:] - w[:-1]) * (inv_slope0[start:, None] + frac * d_inv_slope[start:, None])
        theta = np.arctan2(w, impact)
        angle = (theta[1:] - theta[:-1]) * (ang_jac0[start:, None] + frac * d_ang_jac[start:, None])
        bend[start:-1, rays] = np.cumsum(angle[::-1], axis=0)[::-1]
        ds_frac = ds * frac
        for k, hi, s0, sd in profiles:
            if start >= hi:
                continue
            span = hi - start
            section = ds[:span] * s0[start:, None] + ds_frac[:span] * sd[start:, None]
            col[start:hi, rays, k] = np.cumsum(section[::-1], axis=0)[::-1]
    return _OutwardPaths(g, b, bend, col)


def _sample_zeniths(index, x2, chi, sin_z, defl, vals, out):
    """Resample one shell at the table's solar angles. Return the cosine at its limb."""
    dchi = chi[1:] - chi[:-1]
    # The US76 lapse rate changes at 11 km geopotential height, which kinks the bending near that tangent height.
    # With height steps of 0.025 km or less chi was seen to fold there (tangent near 11.5 km) and this check
    # stops; build() samples its regular grid at 0.125 km for every allowed PROFILE spacing (0.5, 0.25 or
    # 0.125 km), apart from a few fixed heights near the ground.
    if np.any(dchi <= 0):
        raise ValueError('E_REFRACTION_MULTIPATH: solar angle folds')
    lim = math.cos(float(chi[-1]))
    angles = np.arccos(np.clip(lim + (1.0 - lim) * x2, -1.0, 1.0))
    jac = 1.0 - _gradient_1d(defl, chi, dchi)
    dilution = (index * index) * jac * np.divide(sin_z, np.sin(chi), out=jac.copy(), where=chi != 0)
    vals[:, 0] = defl
    vals[:, 1] = dilution
    idx = np.clip(np.searchsorted(chi, angles, side='right') - 1, 0, len(chi) - 2)
    t = np.clip((angles - chi[idx]) / dchi[idx], 0.0, 1.0)[:, None]
    out[:] = vals[idx] + t * (vals[idx + 1] - vals[idx])
    # Near the local horizontal the samples lie about 0.3 degrees apart at the 0.125 km step while the
    # columns and the bending curve fast; a cubic through four samples follows them where a line was off
    # by about a column unit. It stays between the two samples it lies between, so a component that
    # starts or ends at a shell cannot ring below zero. The dilution, a derivative of the samples, stays linear.
    near = np.clip(idx - 1, 0, len(chi) - 4)[:, None] + np.arange(4)
    cubic = np.einsum('aj,ajc->ac', _cubic_weights(chi[near], angles), vals[near])
    cubic = np.clip(cubic, np.minimum(vals[idx], vals[idx + 1]), np.maximum(vals[idx], vals[idx + 1]))
    out[:, 0] = cubic[:, 0]
    out[:, 2:] = cubic[:, 2:]
    return lim


def _family(h, n, shapes, x, ends):
    """Join the two branches at each tangent, then tabulate bending, dilution and columns."""
    paths = _outward_paths(h, n, shapes, ends)
    nh, ncomp = len(h), shapes.shape[-1]
    offset = len(paths.impact) - nh  # impact index of the ray tangent to the surface
    limits = np.empty(nh)
    table = np.empty((nh, len(x), 2 + ncomp))
    rows = np.arange(nh)
    turn = paths.bending[rows, offset + rows]
    tangent_col = paths.columns[rows, offset + rows]
    x2 = x * x
    max_len = offset + 2 * nh - 1
    z_buf = np.empty(max_len)
    sin_z_buf = np.empty(max_len)
    defl_buf = np.empty(max_len)
    vals_buf = np.empty((max_len, 2 + ncomp))
    for i in range(nh):
        # Upward rays include the tangent at this height. The downward branch
        # retraces a tangent ray up to this shell, in reverse impact order.
        stop = offset + i
        m = stop + 1 + i
        ratio = np.minimum(1.0, paths.impact[: stop + 1] / paths.optical_radius[i])
        z0 = np.arcsin(ratio)
        z = z_buf[:m]
        z[: stop + 1] = z0
        sin_z = sin_z_buf[:m]
        sin_z[: stop + 1] = ratio
        defl = defl_buf[:m]
        defl[: stop + 1] = paths.bending[i, : stop + 1]
        vals = vals_buf[:m]
        vals[: stop + 1, 2:] = paths.columns[i, : stop + 1]
        if i:
            z[stop + 1 :] = np.pi - z0[offset:stop][::-1]
            sin_z[stop + 1 :] = ratio[offset:stop][::-1]
            defl[stop + 1 :] = (2.0 * turn[:i] - paths.bending[i, offset:stop])[::-1]
            vals[stop + 1 :, 2:] = (2.0 * tangent_col[:i] - paths.columns[i, offset:stop])[::-1]
        limits[i] = _sample_zeniths(n[i], x2, z + defl, sin_z, defl, vals, table[i])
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


def _linear(row, x, *, cosine_axis=False, diff=None):
    """One height row of _bilinear."""
    f = x * (len(row) - 1)
    j = f.astype(np.intp).clip(0, len(row) - 2)
    b = ((f * f - j * j) / (2 * j + 1) if cosine_axis else f - j)[:, None]
    if diff is None:
        diff = np.diff(row, axis=0)
    out = row[j]
    delta = b * diff[j]
    if out.dtype == delta.dtype:
        out += delta
        return out
    return out + delta


# Single-entry in-memory cache for the wavelength-independent n=1 column table.
_VACUUM_CACHE = {}


def _vacuum_key(h, shapes, x, ends, radius=R):
    """Hash every input of the n=1 column table so any change forces a fresh table."""
    digest = hashlib.sha256()
    for name, arr in (
        ('h', h),
        ('shapes', shapes),
        ('x', x),
        ('ends', np.asarray(ends, 'f8')),
        ('radius', np.asarray([float(radius)], 'f8')),
    ):
        data = np.ascontiguousarray(arr, 'f8')
        digest.update(name.encode())
        digest.update(str(data.shape).encode())
        digest.update(data.tobytes())
    return digest.hexdigest()


def _vacuum_columns(h, shapes, x, ends):
    """In-memory cache of the n=1 column table, shared across wavelength chunks."""
    key = _vacuum_key(h, shapes, x, ends, R)
    cached = _VACUUM_CACHE.get(key)
    if cached is not None:
        return cached
    _, vacuum = _family(h, np.ones_like(h), shapes, x, ends)
    columns = np.ascontiguousarray(vacuum[:, :, 2:])
    columns.flags.writeable = False
    _VACUUM_CACHE.clear()
    _VACUUM_CACHE[key] = columns
    return columns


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

    def _root_height(self):
        root = self.__dict__.get('_cached_root_height')
        if root is None:
            root = np.sqrt(self.height)
            self._cached_root_height = root
        return root

    def optical_radius_derivative(self):
        """d((h + R) * (n - 1)) / dh on self.height, cached once per wavelength table."""
        deriv = self.__dict__.get('_cached_opt_deriv')
        if deriv is None:
            deriv = _gradient_1d((self.height + R) * (self.index - 1.0), self.height)
            self._cached_opt_deriv = deriv
        return deriv

    def limb(self, h):
        h = np.clip(h, 0, self.height[-1])
        return vacuum_limb(h) + np.interp(np.sqrt(h), self._root_height(), self.limb_shift)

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
        limit = float(self.limb_shift[0])
        lit = np.flatnonzero(mu >= limit)
        if not len(lit):
            return out
        mu_lit = np.clip(mu[lit], -1.0, 1.0)
        x = np.sqrt(np.clip((mu[lit] - limit) / (1.0 - limit), 0.0, 1.0))
        fdiff = self.__dict__.get('_fields0_diff')
        if fdiff is None:
            fdiff = np.diff(self.fields[0], axis=0)
            self._fields0_diff = fdiff
        bdiff = self.__dict__.get('_base0_diff')
        if bdiff is None:
            bdiff = np.diff(self.base_columns[0], axis=0)
            self._base0_diff = bdiff
        fields = _linear(self.fields[0], x, cosine_axis=True, diff=fdiff)
        columns = np.maximum(0.0, _linear(self.base_columns[0], x, diff=bdiff) + fields[:, 2:])
        bend = fields[:, 0]
        local = mu_lit * np.cos(bend) + np.sqrt(np.maximum(0.0, 1.0 - mu_lit * mu_lit)) * np.sin(bend)
        out[lit] = fields[:, 1] * np.exp(-(columns @ ext)) * np.maximum(0.0, local)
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
    vacuum_columns = _vacuum_columns(h, shapes, x, ends)
    beams = {}
    for wave in np.unique(s.wl):
        n = 1 + strength * ratio * (air_wavelength.standard_n(rayleigh.vacuum_nm(wave)) - 1)
        limb, fields = _family(h, n, shapes, x, ends)
        fields[:, :, 2:] -= vacuum_columns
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
