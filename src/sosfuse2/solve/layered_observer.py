"""Observer transport for a spherical, conservative Rayleigh atmosphere with constant properties per shell."""

import numpy as np

from ..rays.shell_segments import R, frame, gl


def _segments(p, d, radii, radial_knots, b, r=None):
    """Split at radial knots, the view tangent, and backlit solar rays tangent to any shell.

    b = |p| cos(view zenith) is passed in exactly: p @ d rounds a horizontal view from the ground to a tiny negative
    value, which would count as entering the ground and empty the path. r = |p| can also be passed in exactly so
    ground-level downward rays terminate at the ground rather than missing it due to norm rounding.
    """
    r = float(np.linalg.norm(p) if r is None else r)
    if b < 0 and r <= radii[0]:
        return np.array([0.0])
    radial_disc = b * b + (radial_knots - r) * (radial_knots + r)
    chord = np.sqrt(np.maximum(radial_disc, 0))
    end = -b + chord[-1]
    ground_disc = b * b + (radii[0] - r) * (radii[0] + r)
    if b < 0 and ground_disc >= 0:
        end = max(0.0, -b - np.sqrt(ground_disc))
    crossings = [-b - chord[radial_disc >= 0], -b + chord[radial_disc >= 0], np.array([-b])]
    a = d[:2] @ d[:2]
    if a > 0:
        bxy = p[:2] @ d[:2]
        rho = np.linalg.norm(p[:2])
        disc = bxy * bxy + a * (radii - rho) * (radii + rho)
        root = np.sqrt(disc[disc >= 0])
        t = np.r_[(-bxy - root) / a, (-bxy + root) / a]
        crossings.append(t[p[2] + t * d[2] < 0])
    t = np.concatenate(crossings)
    return np.unique(np.r_[0.0, t[(t > 0) & (t < end)], end])


def _sun_transmission(q, radii, beta):
    """Length inside each successive ball in the +z direction, differenced into shell lengths."""
    rho = np.hypot(q[:, 0], q[:, 1])[:, None]
    z = q[:, 2, None]
    half = np.sqrt(np.maximum((radii - rho) * (radii + rho), 0))
    inside = np.clip(half - z, 0, 2 * half)
    lit = (q[:, 2] >= 0) | (rho[:, 0] >= radii[0])
    return lit * np.exp(-(np.diff(inside, axis=1) @ beta))


def _bracket(grid, x):
    i = np.clip(np.searchsorted(grid, x, side='right') - 1, 0, len(grid) - 2)
    return i, np.clip((x - grid[i]) / (grid[i + 1] - grid[i]), 0, 1)


def _source(field, heights, zeniths, q, d, mix, surface_radius):
    """Interpolate the unprojected Rayleigh tensor, then take its trace on the transverse plane."""
    radius = np.linalg.norm(q, axis=1)
    rho = np.hypot(q[:, 0], q[:, 1])
    chi = np.arctan2(rho, q[:, 2])
    ih, u = _bracket(heights, radius - surface_radius)
    ic, v = _bracket(zeniths, chi)
    weight = np.stack(((1-u)*(1-v), (1-u)*v, u*(1-v), u*v), axis=1)
    corners = np.stack((field[ih, ic], field[ih, ic+1], field[ih+1, ic], field[ih+1, ic+1]), axis=1)
    trace = corners[..., :3].sum(axis=-1)
    positive = (trace > 0).all(axis=1)
    safe_trace = np.where(trace > 0, trace, 1.0)
    magnitude = np.exp((weight * np.log(safe_trace)).sum(axis=1))
    tensor_weight = np.where(positive[:, None], weight * magnitude[:, None] / safe_trace, weight)
    xx, yy, zz, xz = np.einsum('ij,ijk->ik', tensor_weight, corners).T
    # Local ex points toward the Sun along the horizontal. ey = up cross ex.
    cx = np.divide(q[:, 0], rho, out=np.ones_like(rho), where=rho > 0)
    sx = np.divide(q[:, 1], rho, out=np.zeros_like(rho), where=rho > 0)
    horizontal = d[0] * cx + d[1] * sx
    vx = (-q[:, 2] * horizontal + rho * d[2]) / radius
    vy = d[0] * sx - d[1] * cx
    vz = (rho * horizontal + q[:, 2] * d[2]) / radius
    tr = xx + yy + zz
    parallel = xx*vx*vx + yy*vy*vy + zz*vz*vz + 2*xz*vx*vz
    return mix * (tr - parallel) + (1-mix) * (2/3) * tr


def query(edges_km, tau, heights_km, sza_grid_deg, field, solar_zenith_deg,
          view_zenith_deg, relative_azimuth_deg, *, path_order=12, depolarization=.03, observer_km=0., radius_km=R):
    """Return (single, multiple) radiance per unit incident irradiance, in inverse steradians.

    Inputs are increasing shell boundaries and their vertical optical depths, followed by the two spatial
    axes and the (height, solar zenith, xx/yy/zz/xz) diffuse field produced by layered_rayleigh.solve_layers.
    The observing angles broadcast. Azimuth zero looks toward the solar meridian. The surface is black.
    """
    edges = np.asarray(edges_km, dtype=float)
    tau = np.asarray(tau, dtype=float)
    heights = np.asarray(heights_km, dtype=float)
    zeniths = np.deg2rad(np.asarray(sza_grid_deg, dtype=float))
    field = np.asarray(field, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or edges[0] != 0 or tau.shape != (len(edges)-1,)
            or not np.all(np.diff(edges) > 0) or not np.all(np.isfinite(edges))
            or not np.all(np.isfinite(tau) & (tau >= 0))):
        raise ValueError('E_LAYERED_SHELLS')
    if (heights.ndim != 1 or zeniths.ndim != 1 or len(heights) < 2 or len(zeniths) < 2
            or not np.all(np.diff(heights) > 0) or not np.all(np.diff(zeniths) > 0)
            or heights[0] != 0 or heights[-1] != edges[-1] or zeniths[0] != 0 or zeniths[-1] != np.pi
            or field.shape != (len(heights), len(zeniths), 4) or not np.all(np.isfinite(field))):
        raise ValueError('E_LAYERED_FIELD')
    if not (0 <= observer_km <= edges[-1] and 0 <= depolarization <= 1 and np.isfinite(radius_km) and radius_km > 0):
        raise ValueError('E_LAYERED_OBSERVER')
    beta = tau / np.diff(edges)
    radii = edges + radius_km
    radial_knots = np.union1d(radii, heights + radius_km)
    u, w = gl(path_order)
    # sin² clusters at both ends and smooths a square-root cusp at a solar grazing crossing.
    node = np.sin(np.pi/2 * u) ** 2
    weight = w * (np.pi/2) * np.sin(np.pi * u)
    mix = (1-depolarization)/(1+depolarization/2)
    # float64 first: a float32 90 degrees in radians has a negative cosine and would look into the ground.
    sza, vza, az = np.broadcast_arrays(*(
        np.deg2rad(np.asarray(angle, float)) for angle in (solar_zenith_deg, view_zenith_deg, relative_azimuth_deg)))
    if (not np.all((sza >= 0) & (sza <= np.pi) & (vza >= 0) & (vza <= np.pi)) or not np.all(np.isfinite(az))):
        raise ValueError('E_LAYERED_ANGLES')
    result = np.zeros((sza.size, 2))
    for i, (chi, view, phi) in enumerate(zip(sza.flat, vza.flat, az.flat)):
        p, up, ex = frame(np.asarray(radius_km + observer_km), chi)
        d = np.cos(view)*up + np.sin(view)*(np.cos(phi)*ex + np.sin(phi)*np.cross(up, ex))
        cuts = _segments(p, d, radii, radial_knots, (radius_km + observer_km) * np.cos(view),
                         r=radius_km + observer_km)
        length = np.diff(cuts)
        if not len(length):
            continue
        mid = p + (cuts[:-1] + length/2)[:, None] * d
        layer = np.clip(np.searchsorted(radii, np.linalg.norm(mid, axis=1)) - 1, 0, len(beta)-1)
        # Subdivide at unit optical depth, as the source solver does, so the attenuation stays resolved along thick
        # (horizontal) chords. Each part keeps its homogeneous layer.
        parts = np.maximum(1, np.ceil(beta[layer] * length).astype(int))
        cuts = np.r_[np.repeat(cuts[:-1], parts)
                     + (np.arange(parts.sum()) - np.repeat(np.cumsum(parts) - parts, parts)) * np.repeat(length/parts, parts),
                     cuts[-1]]
        layer = np.repeat(layer, parts)
        length = np.diff(cuts)
        optical = beta[layer] * length
        prefix = np.r_[0., np.cumsum(optical[:-1])]
        dist = cuts[:-1, None] + length[:, None] * node
        q = p + dist.ravel()[:, None] * d
        measure = (optical[:, None] * weight * np.exp(-prefix[:, None] - optical[:, None] * node)).ravel()
        phase = mix * (3/(16*np.pi)) * (1 + d[2]**2) + (1-mix)/(4*np.pi)
        result[i, 0] = phase * (measure @ _sun_transmission(q, radii, beta))
        result[i, 1] = measure @ _source(field, heights, zeniths, q, d, mix, radius_km)
    return tuple(result[:, k].reshape(sza.shape) for k in range(2))
