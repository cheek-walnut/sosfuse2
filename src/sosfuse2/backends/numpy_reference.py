"""NumPy reference for CUDA transport.

Follow transport → _transport → sample, then _FirstLight or _warm_source.
Coordinates use pairs of FP32 words. Projection sums the FP32 products
in FP64, in ray order. See numpy_harmonics.py for the corner cache.
"""

import math
from typing import Any

import numpy as np

from ..atmosphere.components import NCOMP
from ..foundation import spin2
from ..foundation.harmonics import count, degree_slices
from ..foundation.top import Domain
from .arithmetic import (
    F,
    R,
    TRACE_MIN,
    add,
    basis,
    cosine,
    divide,
    flush_to_zero,
    ftz_value,
    kahan,
    mul,
    neg,
    projection_cosines,
    quotient,
    root,
    rounded,
    split,
    sub,
)
from . import numpy_polarization
from .numpy_harmonics import CornerHarmonics, reuse_corners as reuse_corners
from .sh_layout import without_thin
from .numpy_layers import layer_arrays as layer_arrays, layer_sun_column, shell_profile as _shell_profile, split_layers

PAIRS = ((0, 0), (1, 1), (2, 2), (0, 2))


def trace_accumulate(tr, weight, logs, wg, am):
    """Add one corner to the log-space blend moments; traces below TRACE_MIN (or NaN) are selected out before log and product."""
    good = tr >= TRACE_MIN
    t = np.where(good, tr, F(1))
    w = np.where(good, weight, F(0))
    logs += w * np.log(t)
    wg += w
    am += w * t


def trace_scale(val, logs, wg, am):
    ok = (wg > F(0)) & (am >= TRACE_MIN)
    mean = np.where(ok, am, F(1)) / np.where(ok, wg, F(1))
    scale = np.exp(np.where(ok, logs - wg * np.log(mean), F(0)))
    return val * scale[:, :, None]


def frame_terms(g):
    B = g['target'].astype('f4')
    d = g['dloc'].astype('f4')
    pu = np.stack(
        [F(1) - d[:, 0] * d[:, 0], F(1) - d[:, 1] * d[:, 1], F(1) - d[:, 2] * d[:, 2], -d[:, 0] * d[:, 2]], -1
    )
    u = B[:, 2]
    dot = (d[:, 0] * u[:, 0] + d[:, 1] * u[:, 1]) + d[:, 2] * u[:, 2]
    e = u - d * dot[:, None]
    direct = np.stack([(pu[:, k] - e[:, i] * e[:, j]) / F(2) for k, (i, j) in enumerate(PAIRS)], -1)
    return B, d, pu, direct


def path_point(pp, dd, t):
    """DS position q = p + t d, q*q and |q| at DS path coordinates t (pp, dd = split(p), split(d)); kernel.cu path_q."""
    q = add(pp, mul((t[0][:, None], t[1][:, None]), dd))
    q2 = mul(q, q)
    rr = root(add(add((q2[0][:, 0], q2[1][:, 0]), (q2[0][:, 1], q2[1][:, 1])), (q2[0][:, 2], q2[1][:, 2])))
    return q, q2, rr


def path_height(rr, domain=None):
    """FP32 height above the surface, clipped to the calculation boundary (kernel.cu path_h)."""
    return np.clip(rounded(sub(rr, (R, F(0)))), F(0), F((domain or Domain()).top_km))


def support_extended(domain):
    """Whether component ends lie inside the calculation domain; kernel.cu support_extended."""
    return domain.top_km > domain.lower_end


def support_end(domain, air):
    """Closed upper support boundary of air or a lower-atmosphere component."""
    return F(domain.air_end if air else domain.lower_end)


def support_value(h, value, domain, air=False):
    """Zero values strictly outside their support; preserve the default clipped profile."""
    if not support_extended(domain):
        return value
    return np.where(h > support_end(domain, air), F(0), value)


def support_height(h, inside_h, domain):
    """Choose a segment's one-sided boundary height within one FP32 ULP."""
    if not support_extended(domain):
        return h
    for air in (False, True):
        edge = support_end(domain, air)
        above = np.nextafter(edge, F(np.inf))
        near = (h >= np.nextafter(edge, F(-np.inf))) & (h <= above)
        h = np.where(near, np.where(inside_h > edge, above, edge), h)
    return h


def profile_at(h, c):
    """Five profiles at FP32 heights h: air, tropospheric aerosol, O3, NO2, O4; stratosphere is evaluated separately.
    The one profile evaluation of the transport (kernel.cu profile_at): sample() calls it at the quadrature nodes and the Simpson
    optical-depth prefix at segment ends and panel midpoints. Density table (PROFILE) and two-layer aerosol (AEROSOL_2L) options."""
    h = np.asarray(h, 'f4')
    from ..atmosphere.density import LEGACY, build, interpolate32, check_consumed, domain_of

    optics = c.get('density_optics')
    if optics is None:
        optics = build(dict(density=dict(LEGACY)))
    domain = c.get('domain', domain_of(optics))
    check_consumed(optics, where='numpy_reference.profile_at', domain=domain)
    tab = interpolate32(h, optics['table'], domain)
    prof = np.stack(
        [
            np.exp(-h / F(8)),
            np.exp(-h / c['height']),
            np.maximum(F(0), F(1) - abs(h - F(25)) / F(15)),
            tab[:, 2],
            np.zeros_like(h),
        ],
        -1,
    )
    if 'density_optics' in c:
        if optics['mask'] & 1:
            prof[:, 0] = tab[:, 0]
        if optics['mask'] & 2:
            prof[:, 2] = tab[:, 1]
    if 'aer2' in c:
        from ..atmosphere.tropo_profile import profile32  # kernel.cu -DAEROSOL_2L aerosol_two_layer, FP32

        prof[:, 1] = profile32(h, c['aer2'])
    q = prof[:, 0] / F(optics.get('air_surface', optics['table'][0, 0] if optics['mask'] & 1 else 1.0))
    prof[:, 4] = q * q
    prof[:, 0] = support_value(h, prof[:, 0], domain, air=True)
    prof[:, 1:] = support_value(h[:, None], prof[:, 1:], domain)
    return prof


def extinction_profile(prof, c, st_prof=None):
    """Extinction [n, W] from five components and a separate stratosphere; kernel.cu extinction_at."""
    out = np.zeros((len(prof), c['W']), 'f4')
    for k in range(NCOMP):
        out += prof[:, k, None] * c['ext'][k]
    if 'strato_ext' in c:
        out += st_prof[:, None] * c['strato_ext']
    return out


class SimpsonPrefix:
    """Advance from each segment start through Gauss nodes to its last endpoint.

    Each step integrates one Simpson panel in double-single coordinates.
    Sample nodes supply their own extinction. Recompute the midpoint and
    both segment endpoints so each side of a layer uses its own profile.
    Within a segment the optical depth is (tau - tc) + acc. Add acc to
    the compensated sum once per segment, as in the CUDA panel code.
    """

    def __init__(self, g, c):
        self.g, self.c = g, c
        self.pp, self.dd = split(g['p']), split(g['d'])
        self.tau = np.zeros((len(g['d']), c['W']), 'f4')
        self.tc = np.zeros_like(self.tau)

    def beta(self, t, inside=None):
        """Extinction [n, W] at DS path coordinates t."""
        domain = self.c.get('domain', Domain())
        h = path_height(path_point(self.pp, self.dd, t)[2], domain)
        if inside is not None and support_extended(domain):
            ih = path_height(path_point(self.pp, self.dd, inside)[2], domain)
            h = support_height(h, ih, domain)
        prof = profile_at(h, self.c)
        if 'layer' in self.g:
            _shell_profile(prof, self.c, self.g['layer'][:, self.seg])
        beta = extinction_profile(prof, self.c, strato_profile(h, self.c) if 'strato_ext' in self.c else None)

        if 'observer_path' in self.g:
            beta *= self.g['observer_path'].length_factor(t[0].astype(float) + t[1])[:, None]
        return beta

    def piece(self, t1, b1):
        """Simpson on [self.t, t1]; adds it to acc where the segment is valid and moves the panel start to (t1, b1)."""
        t0, b0 = self.t, self.b
        tm = add(t0, t1)
        tm = (tm[0] * F(0.5), tm[1] * F(0.5))  # exact DS halving
        w = rounded(sub(t1, t0)) / F(6)
        self.acc = self.acc + np.where(self.ok[:, None], w[:, None] * ((b0 + b1) + F(4) * self.beta(tm)), F(0))
        self.t, self.b = t1, b1

    def begin(self, seg):
        e = self.g['edges']
        self.seg = seg
        self.ok = e[:, seg + 1] - e[:, seg] > 1e-8
        self.end = split(e[:, seg + 1])
        self.t = split(e[:, seg])
        self.inside = split((e[:, seg] + e[:, seg + 1]) / 2)
        self.b = self.beta(self.t, self.inside)
        self.acc = np.zeros_like(self.tau)

    def node(self, q):
        """Optical depth [n, W] at the node of sample() result q."""
        beta = extinction_profile(q['prof'], self.c, q['st_prof'])
        if 'stretch' in q:
            beta *= q['stretch'][:, None]
        self.piece(q['t_DS'], beta)
        return (self.tau - self.tc) + self.acc

    def finish(self):
        """End piece to b, then the segment total into tau (Kahan), valid rays only (kernel.cu: skipped segment)."""
        if not self.ok.any():
            return
        self.piece(self.end, self.beta(self.end, self.inside))
        tau, tc = kahan(self.tau, self.tc, self.acc)
        self.tau = np.where(self.ok[:, None], tau, self.tau)
        self.tc = np.where(self.ok[:, None], tc, self.tc)


def _point_stencil(constants, h, angle):
    """Locate the four corners and reconstruct the angle used by the CUDA rotation."""
    heights = constants['h']
    chi = constants['chi']
    ir = np.clip(np.searchsorted(heights, h, side='right') - 1, 0, len(heights) - 2)
    j = np.clip(np.searchsorted(chi, angle, side='right') - 1, 0, len(chi) - 2)
    ah = np.clip((h - heights[ir]) / (heights[ir + 1] - heights[ir]), F(0), F(1))
    ac = np.clip((angle - chi[j]) / (chi[j + 1] - chi[j]), F(0), F(1))
    base = ir * len(chi) + j
    upper = base + len(chi)
    cells = np.stack((base, base + 1, upper, upper + 1), -1)
    weights = np.stack(((F(1) - ah) * (F(1) - ac), (F(1) - ah) * ac, ah * (F(1) - ac), ah * ac), -1)
    return ir, j, cells, weights, chi[j] + ac * (chi[j + 1] - chi[j])


def _point_frame(angle, cx, sx, d, B, dloc):
    """Return the solar frame, local propagation direction and tensor rotation.

    The four stored components are xx, yy, zz and xz. Both off-diagonal
    products multiply the same xz component of the symmetric tensor.
    """
    sn, cc = np.sin(angle), np.cos(angle)
    Q = np.stack([-cc * cx, sx, sn * cx, -cc * sx, -cx, sn * sx, sn, np.zeros_like(sn), cc], -1).reshape(-1, 3, 3)
    rotation = np.zeros((len(d), 3, 3), 'f4')
    local = np.zeros((len(d), 3), 'f4')
    for k in range(3):
        rotation += B[:, k, :, None] * Q[:, k, None, :]
        local += d[:, k, None] * Q[:, k]
    K = rotation - dloc[:, :, None] * local[:, None, :]
    tensor = np.empty((len(d), 4, 4), 'f4')
    for k, (i, j) in enumerate(PAIRS):
        tensor[:, k, :3] = K[:, i] * K[:, j]
        tensor[:, k, 3] = K[:, i, 0] * K[:, j, 2] + K[:, i, 2] * K[:, j, 0]
    return Q, local, tensor


def sample(g: dict, segment: int, step: int, constants: dict, st: np.ndarray | None = None) -> dict[str, Any]:
    """Generate a quadrature point from endpoints with double-single FP32."""
    a = split(g['edges'][:, segment])
    b = split(g['edges'][:, segment + 1])
    length = sub(b, a)
    u = split(constants['u'][step])
    wu = split(constants['wu'][step])
    lower = g['lower'][:, segment]
    v1 = sub((F(1), F(0)), u)
    v = (np.where(lower, u[0], v1[0]), np.where(lower, u[1], v1[1]))
    tl = add(a, mul(length, mul(u, u)))
    tr = sub(b, mul(length, mul(v, v)))
    tt = tuple(np.where(lower, x, y) for x, y in zip(tl, tr))
    ds = rounded(mul(mul(length, v), wu)) * F(2)
    valid = g['edges'][:, segment + 1] - g['edges'][:, segment] > 1e-8
    ds = np.where(valid, ds, F(0))
    pp, dd = split(g['p']), split(g['d'])
    q, q2, rr = path_point(pp, dd, tt)
    h = path_height(rr, constants.get('domain'))
    B = g['target'].astype('f4')
    d = g['d'].astype('f4')
    view_data = {}
    if 'observer_path' in g:
        path = g['observer_path']
        distance = tt[0].astype(float) + tt[1]
        q = split(path.point(distance))
        q2 = mul(q, q)
        d, B = path.frame(distance)
        stretch = path.length_factor(distance)
        ds *= stretch * path.radiance_factor(distance).astype('f4')
        view_data = dict(stretch=stretch, target=B)
        st = np.sqrt(np.maximum(0.0, 1 - d[:, 2] ** 2))
    xy = root(add((q2[0][:, 0], q2[1][:, 0]), (q2[0][:, 1], q2[1][:, 1])))
    rho = rounded(xy)
    cx = np.where(rho > F(1e-12), quotient((q[0][:, 0], q[1][:, 0]), (np.maximum(xy[0], F(1e-30)), xy[1])), F(1))
    sx = np.where(rho > F(1e-12), quotient((q[0][:, 1], q[1][:, 1]), (np.maximum(xy[0], F(1e-30)), xy[1])), F(0))
    cs = np.clip(quotient((q[0][:, 2], q[1][:, 2]), rr), F(-1), F(1))
    ss = np.clip(rho / rounded(rr), F(0), F(1))
    angle = np.arctan2(rho, rounded((q[0][:, 2], q[1][:, 2])))
    ir, j, cells, sw, view_angle = _point_stencil(constants, h, angle)
    Q, local, T = _point_frame(view_angle, cx, sx, d, B, g['dloc'].astype('f4'))
    if st is None:
        st = np.sqrt(np.maximum(0.0, 1 - g['d'][:, 2] ** 2)).astype('f4')
    cp = np.where(st > F(1e-12), (d[:, 0] * cx + d[:, 1] * sx) / np.maximum(st, F(1e-30)), F(1))
    cm = cosine(cp)
    prof = profile_at(h, constants)
    if 'layer' in g:
        # Homogeneous shells: the air of the interval's shell, not of the computed height (FP32 heights are
        # ambiguous on a boundary).
        _shell_profile(prof, constants, g['layer'][:, segment])
    st_prof = strato_profile(h, constants) if 'strato_ext' in constants else np.zeros_like(h)
    return dict(
        h=h,
        ds=ds,
        cells=cells,
        sw=sw,
        ir=ir,
        j=j,
        T=T,
        local_direction=local,
        cm=cm,
        prof=prof,
        st_prof=st_prof,
        cs=cs,
        ss=ss,
        Q=Q,
        d=d,
        valid=valid,
        r_DS=rr,
        qz_DS=(q[0][:, 2], q[1][:, 2]),
        t_DS=tt,
        **view_data,
    )


def hg(u, gg):
    den = np.maximum(F(1e-20), (F(1) + gg * gg) - (F(2) * gg) * u)
    return (F(1) - gg * gg) / (F(4 * math.pi) * (den * np.sqrt(den)))


def mie_phase(u, chi):
    """Scalar L32 table, per steradian; FP32 recurrence matches STRATO CUDA."""
    u = np.asarray(u, 'f4')
    p0 = np.ones_like(u)
    p1 = u.copy()
    val = p0[..., None] * chi[0]
    val += p1[..., None] * chi[1]
    for degree in range(2, 33):
        pn = ((F(2 * degree - 1) * u) * p1 - F(degree - 1) * p0) / F(degree)
        val += pn[..., None] * chi[degree]
        p0, p1 = p1, pn
    return val / F(4 * math.pi)


def tropo_phase(u, c):
    """kernel.cu tropo_phase (-DTROPO_MIE): per-wavelength table per sr, linear in u; FP32 like CUDA.
    u[...] -> [..., W]."""
    bins = int(c['tropo_bins'])
    W = int(c['W'])
    lut = np.asarray(c['tropo_lut'], 'f4').reshape(bins + 1, W)
    x = (np.clip(np.asarray(u, 'f4'), F(-1), F(1)) + F(1)) * F(bins / 2)
    i = np.minimum(x.astype('i4'), bins - 1)
    f = (x - i.astype('f4'))[..., None]
    a = lut[i]
    b = lut[i + 1]
    return a + f * (b - a)


def strato_profile(h, c):
    p = c['strato_profile']
    t = (h - F(p['center'])) / F(p['sigma'])
    result = np.exp(F(-0.5) * (t * t)) / F(p['norm'])
    domain = c.get('domain', Domain())
    return support_value(h, result, domain)


def sun_columns(q, c):
    hh = np.clip(q['h'], F(0), F(c.get('domain', Domain()).top_km))
    height = sub(q['r_DS'], (R, F(0)))
    height = tuple(np.where(ftz_value(height) > F(0), x, F(0)) for x in height)
    rad = add((R, F(0)), height)
    mg = neg(root(divide(mul(height, add((F(2) * R, F(0)), height)), mul(rad, rad))))
    delta = sub(divide(q['qz_DS'], q['r_DS']), mg)
    zero = ftz_value(delta) == F(0)
    delta = tuple(np.where(zero, F(0), x) for x in delta)
    lit = rounded(delta) >= F(0)
    delta = tuple(np.where(lit, x, F(0)) for x in delta)
    x = np.clip(rounded(root(divide(delta, sub((F(1), F(0)), mg)))), F(0), F(1))
    i = np.clip(np.searchsorted(c['sun_h'], hh, side='right') - 1, 0, len(c['sun_h']) - 2)
    a = (hh - c['sun_h'][i]) / (c['sun_h'][i + 1] - c['sun_h'][i])
    f = x * F(c['sun_col'].shape[1] - 1)
    j = np.clip(f.astype('i4'), 0, c['sun_col'].shape[1] - 2)
    b = f - j.astype('f4')
    col = ((F(1) - a) * (F(1) - b))[:, None] * c['sun_col'][i, j]
    col += (a * (F(1) - b))[:, None] * c['sun_col'][i + 1, j]
    col += ((F(1) - a) * b)[:, None] * c['sun_col'][i, j + 1]
    col += (a * b)[:, None] * c['sun_col'][i + 1, j + 1]
    st = np.zeros(len(col), 'f4')
    if 'strato_ext' in c:
        st = ((F(1) - a) * (F(1) - b)) * c['strato_sun_col'][i, j]
        st += (a * (F(1) - b)) * c['strato_sun_col'][i + 1, j]
        st += ((F(1) - a) * b) * c['strato_sun_col'][i, j + 1]
        st += (a * b) * c['strato_sun_col'][i + 1, j + 1]
    if c.get('layer_buffer') is not None:
        z = rounded(q['qz_DS'])
        col[:, 0] = layer_sun_column(q['h'], z, c)
        if c['layer_buffer'][0] < 0:
            n = -int(c['layer_buffer'][0])
            col[:, 2] = layer_sun_column(q['h'], z, c, c['layer_buffer'][-n:])
    return col, lit, st


def transport(g, c, field, first=False, boundary=None, statistics=None, return_basis=False, sh_source=None):
    """Compute ray radiances under the same FP32 flush-to-zero policy as the CUDA build."""
    with flush_to_zero():
        if g.get('curved_view'):
            if return_basis or boundary is not None:
                raise ValueError('E_REFRACTION_VIEW: curved paths are for observer queries only')
            return _curved_transport(g, c, field, first, statistics, sh_source)
        return _transport(g, c, field, first, boundary, statistics, return_basis, sh_source)


def _curved_transport(g, c, field, first, statistics, sh_source):
    """Integrate one path per distinct solar beam and keep only its spectral lanes."""
    from ..rays.observer_refraction import ObserverPath

    result = np.empty((len(g['d']), c['W'], 4), 'f4')
    lanes = {}
    for j, beam in enumerate(c['solar_beams']):
        lanes.setdefault(beam, []).append(j)
    for i in range(len(result)):
        ray = {k: v[i : i + 1] if isinstance(v, np.ndarray) else v for k, v in g.items()}
        for beam, indices in lanes.items():
            ray['observer_path'] = ObserverPath(g['p'][i], g['d'][i], g['target'][i], beam)
            ray['view_beam'] = beam
            value = _transport(ray, c, field, first, statistics=statistics, sh_source=sh_source)
            result[i, indices] = value[0, indices]
    return result


def refracted_source(q, c, B, dloc, pu):
    """Solar irradiance, projected polarization tensor and scalar phases at the scattering point."""
    n, W = len(dloc), c['W']
    sun = np.empty((n, W), 'f4')
    direct = np.empty((n, 4, W), 'f4')
    phase, sphase = np.empty_like(sun), np.empty_like(sun)
    # Integrate only the change of optical columns on the curved grid. Evaluate
    # the native straight table at the same fractional distance from its own limb,
    # preserving its height/angle precision and FP32 optical-depth summation.
    from ..rays.solar_refraction import vacuum_limb

    radius = q['r_DS'][0].astype(float) + q['r_DS'][1]
    height = np.maximum(0, radius - float(R))
    mu = (q['qz_DS'][0].astype(float) + q['qz_DS'][1]) / radius
    cx, sx = -q['Q'][:, 1, 1], q['Q'][:, 0, 1]
    for j, beam in enumerate(c['solar_beams']):
        lit, x, fields = beam.coordinates(height, mu)
        angle = fields[:, 0]
        shift = (vacuum_limb(height) - beam.limb(height)) * (1 - x * x)
        sc, _, st = sun_columns(dict(q, qz_DS=add(q['qz_DS'], split(shift * radius))), c)
        optical = np.zeros(n, 'f4')
        for k in range(NCOMP):
            optical += np.maximum(0, sc[:, k] + fields[:, 2 + k].astype('f4')) * c['ext'][k, j]
        if 'strato_ext' in c:
            optical += np.maximum(0, st + fields[:, -1].astype('f4')) * c['strato_ext'][j]
        sun[:, j] = lit * fields[:, 1] * np.exp(-optical)
        u = np.stack((cx * np.sin(angle), sx * np.sin(angle), np.cos(angle)), axis=1).astype('f4')
        cosine = np.clip(np.sum(q['d'] * u, axis=1), -1, 1)
        u_local = np.einsum('nki,nk->ni', B, u)
        e = u_local - dloc * cosine[:, None]
        for k, (a, b) in enumerate(PAIRS):
            direct[:, k, j] = (pu[:, k] - e[:, a] * e[:, b]) / 2
        if 'tropo_lut' in c:
            phase[:, j] = tropo_phase(cosine, c)[:, j]
        else:
            phase[:, j] = hg(cosine, c['g'])
        if 'strato_ext' in c:
            sphase[:, j] = mie_phase(cosine, c['strato_chi'][:, j : j + 1])[:, 0]
    return sun, direct, phase, sphase


def _straight_phases(directions, c):
    """Phase functions are constant along a straight ray with an unrefracted Sun."""
    mu = directions[:, 2]
    if 'tropo_lut' in c:
        phase = tropo_phase(mu.astype('f4'), c)
    else:
        phase = hg(mu.astype('f4'), c['g'])[:, None]
    strato = mie_phase(mu, c['strato_chi']) if 'strato_ext' in c else None
    return phase, strato


def _ground_light(q, c):
    """Sum each ground direction and its azimuthal reflection in the local frame."""
    n = len(q['d'])
    ground = np.zeros((n, c['W']), 'f4')
    strato = np.zeros_like(ground) if 'strato_ext' in c else None
    exd, eyd, mu = q['local_direction'].T
    for corner in range(4):
        cells = q['cells'][:, corner]
        gd = c['gd'][cells]
        m0 = mu[:, None] * gd[:, :, 2] + exd[:, None] * gd[:, :, 0]
        m1 = abs(eyd)[:, None] * gd[:, :, 1]
        up = np.clip(m0 + m1, F(-1), F(1))
        down = np.clip(m0 - m1, F(-1), F(1))
        weight = q['sw'][:, corner, None, None]
        if 'tropo_lut' in c:
            pair = (tropo_phase(up, c) + tropo_phase(down, c)) / F(2)
        else:
            pair = ((hg(up, c['g']) + hg(down, c['g'])) / F(2))[..., None]
        weighted = weight * pair
        if strato is not None:
            chi = c['strato_chi']
            st_weighted = weight * ((mie_phase(up, chi) + mie_phase(down, chi)) / F(2))
        # Keep the original direction order for the FP32 sum.
        for j in range(gd.shape[1]):
            radiance = c['gv'][cells, j]
            ground += weighted[:, j] * radiance
            if strato is not None:
                strato += st_weighted[:, j] * radiance
    return ground, strato


class _FirstLight:
    """Incident beam and ground phases at a node, before the ground tensor blend."""

    def __init__(self, g, c, frame):
        self.target, self.dloc, self.pu, direct = frame
        self.direct = direct[..., None]
        self.refracted = 'solar_beams' in c
        if not self.refracted:
            self.phase, self.strato_phase = _straight_phases(g['d'], c)

    def incident(self, q, c):
        if self.refracted:
            return refracted_source(q, c, q.get('target', self.target), self.dloc, self.pu)
        columns, lit, strato = sun_columns(q, c)
        sun = np.exp(-extinction_profile(columns, c, strato)) * lit[:, None]
        return sun, self.direct, self.phase, self.strato_phase

    def shade(self, value, q, c):
        """Fill the source tensor and return the solar irradiance at the nodes."""
        sun, direct, phase, st_phase = self.incident(q, c)
        ground, st_ground = _ground_light(q, c)
        aerosol = (q['prof'][:, 1, None] * c['asca']) * (sun * phase + ground)
        if st_ground is not None:
            strato = (q['st_prof'][:, None] * c['strato_sca']) * (sun * st_phase + st_ground)
        rayleigh = (sun * q['prof'][:, 0, None]) * c['ext'][0]
        mix = c['mix']
        for k in range(4):
            pu = self.pu[:, k, None]
            value[:, :, k] = rayleigh * (
                mix * F(3 / (8 * math.pi)) * direct[:, k] + (F(1) - mix) * F(1 / (8 * math.pi)) * pu
            ) + aerosol * pu / F(2)
            if st_ground is not None:
                value[:, :, k] += (strato * pu) / F(2)
        for corner in range(4):
            source = c['gm'][q['cells'][:, corner]].transpose(0, 2, 1)
            _add_corner(value, q, corner, self.pu, mix, source, q['prof'][:, 0])
        return sun


def _add_corner(value, q, corner, pu, mix, source, density, aerosol=None, strato=None):
    """Rotate one source tensor and add its weighted contribution in component order."""
    trace = (source[:, :, 0] + source[:, :, 1]) + source[:, :, 2]
    tensor = np.empty_like(value)
    for k in range(4):
        rotated = np.zeros(value.shape[:2], 'f4')
        for j in range(4):
            rotated += q['T'][:, k, j, None] * source[:, :, j]
        component = tensor[:, :, k]
        component[:] = density[:, None] * (mix * rotated + ((F(1) - mix) / F(3) * trace) * pu[:, k, None])
        if aerosol is not None:
            component += (aerosol * pu[:, k, None]) / F(2)
        if strato is not None:
            component += (strato * pu[:, k, None]) / F(2)
        value[:, :, k] += q['sw'][:, corner, None] * component
    if aerosol is None:
        return None
    return (tensor[:, :, 0] + tensor[:, :, 1]) + tensor[:, :, 2]


def _warm_source(value, q, c, pu, field, harmonics, Y, layered, statistics, polarization=None):
    """Contract four corners and apply the trace correction to their linear blend."""
    harmonics.prepare(q, statistics)
    domain = c.get('domain', Domain())
    logs = np.zeros(value.shape[:2], 'f4')
    weight = np.zeros_like(logs)
    weighted_trace = np.zeros_like(logs)
    for corner in range(4):
        cell = q['cells'][:, corner]
        ir = q['ir'] + corner // 2
        source = field[cell, :4].transpose(0, 2, 1)
        # In a homogeneous shell the emitting point supplies the air density.
        density = q['prof'][:, 0] if layered else c['hr'][ir]
        density = support_value(q['h'], density, domain, air=True)
        aerosol, strato = harmonics.evaluate(q, corner, Y, c, statistics)
        aerosol = support_value(q['h'][:, None], aerosol, domain)
        if strato is not None:
            strato = support_value(q['h'][:, None], strato, domain)
        trace = _add_corner(value, q, corner, pu, c['mix'], source, density, aerosol, strato)
        trace_accumulate(trace, q['sw'][:, corner, None], logs, weight, weighted_trace)
    if polarization is not None:
        layers = ('ha', 'strato_density') if 'strato_ext' in c else ('ha',)
        # The scalar plane of a wide launch leaves out thin layers. Q and U follow it.
        planes = [without_thin(c[name], c['hr']) if c.get('sh_combine_skip') else c[name] for name in layers]
        densities = [
            [support_value(q['h'], plane[q['ir'] + corner // 2], domain) for plane in planes] for corner in range(4)
        ]
        numpy_polarization.add_warm(value, q, densities, *polarization)
    return trace_scale(value, logs, weight, weighted_trace)


def _boundary_light(total, g, c, pu, boundary):
    """Apply interpolated ground radiance after the last scattering interval."""
    fraction = g['end_fraction'].astype('f4')[:, None]
    j = g['end_index']
    light = (F(1) - fraction) * boundary[j].astype('f4')
    light += fraction * boundary[j + 1].astype('f4')
    columns, strato = boundary_end_columns(g, c, 'strato_ext' in c)
    optical = extinction_profile(columns.astype('f4', copy=False), c, strato)
    light *= np.exp(-optical) * g['hits_ground'][:, None]
    for k in range(4):
        total[:, :, k] += (light * pu[:, k, None]) / F(2)


def _transport(g, c, field, first=False, boundary=None, statistics=None, return_basis=False, sh_source=None):
    """Integrate one bundle in path order. Each Simpson prefix belongs to the whole ray."""
    n = len(g['d'])
    frame = frame_terms(g)
    pu = frame[2]
    degree = c.get('L', 32)
    if first and not return_basis:
        count(degree)  # Validate SH_L even when this pass has no SH work.
        Y = None
    else:
        Y = basis(g['d'][:, 2], degree)
    ray = numpy_polarization.RayPolarization(g) if 'pol_beta' in c else None
    if first:
        beam = _FirstLight(g, c, frame)
        if beam.refracted:
            from ..rays.solar_refraction import split_shadow

            g = split_shadow(g, [g['view_beam']] if 'view_beam' in g else c['solar_beams'])
    else:
        scalar, polarization = field, None
        if ray is not None:
            rows = 10 + count(degree) * len(c['pol_beta'])
            scalar, polarization = field[:, :rows], (ray, field[:, rows:])
        harmonics = CornerHarmonics(n, c, scalar, sh_source)
    if c.get('layer_buffer') is not None:
        g = split_layers(g, c['density_optics']['layers']['edges'], solar=first)
    if statistics is None:
        statistics = {}
    for key in ('samples', 'angular_pairs', 'corner_aliases'):
        statistics.setdefault(key, 0)

    st = np.sqrt(np.maximum(0.0, 1 - g['d'][:, 2] ** 2)).astype('f4')
    total = np.zeros((n, c['W'], 4), 'f4')
    correction = np.zeros_like(total)
    prefix = SimpsonPrefix(g, c)
    for seg in range(g['edges'].shape[1] - 1):
        prefix.begin(seg)
        for step in range(len(c['u'])):
            q = sample(g, seg, step, c, st)
            if not q['valid'].any():
                continue
            statistics['samples'] += int(q['valid'].sum())
            attenuation = q['ds'][:, None] * np.exp(-prefix.node(q))
            value = np.zeros_like(total)
            if first:
                sun = beam.shade(value, q, c)
                if ray is not None:
                    numpy_polarization.add_first(value, q, c, ray, sun)
            else:
                if 'target' in q:
                    Y = basis(q['d'][:, 2], degree)
                value = _warm_source(
                    value, q, c, pu, field, harmonics, Y, 'layer' in g, statistics, polarization
                )
            total, correction = kahan(total, correction, value * attenuation[:, :, None])
        prefix.finish()
    if boundary is not None:
        _boundary_light(total, g, c, pu, boundary)
    return (total, Y) if return_basis else total


def boundary_end_columns(g, c, strat):
    """(component end columns, stratospheric end column or None) of the rays that end on the ground. The columns of the
    selected density profiles and of the stratospheric layer follow the column method, like
    the sidecars of the CUDA host preparation (source_solver.Kernel density_end_columns and strato_end_columns): the
    GL24 walk for gl24, the column table or the exact integral otherwise, over the cached ray ends of `g`. Without
    density optics the cached end columns are used as they are."""
    from ..atmosphere.components import MOLECULAR_COLUMNS
    from ..atmosphere import slant_columns

    walk = (strat or 'density_optics' in c) and c['columns'].main_method == 'gl24'
    starts = np.ascontiguousarray(np.broadcast_to(g['p'], np.shape(g['d'])))
    endcol = g['end_columns']
    if 'density_optics' in c:
        opt = c['density_optics']
        if walk:
            from ..atmosphere.density import correct_columns

            endcol = correct_columns(g['p'], g['d'], endcol, opt['old'], opt, 24, end=g['edges'][:, -1])
        else:
            endcol = np.array(endcol, 'f4')
            if 'absorption_wavelength_nm' in opt:
                # The column table holds no shell absorption; integrate the shells directly (slant_columns.fill).
                from ..atmosphere.density import exact_profile_columns

                endcol[:, list(MOLECULAR_COLUMNS)] = exact_profile_columns(starts, g['d'], g['edges'][:, -1], opt)
            else:
                corrected = slant_columns.integrate(starts, g['d'], opt['old'], optics=opt, edges=g['edges'])[1]
                for k, col in enumerate(MOLECULAR_COLUMNS):
                    if k >= 2 or opt['mask'] & (1 << k):
                        endcol[:, col] = corrected[:, k]
    stcol = None
    if strat:
        if walk:
            from ..atmosphere.stratosphere import columns

            stcol = columns(g['p'], g['d'], c['strato_old'], c['strato_profile'], 24).astype('f4')
        else:
            stcol = slant_columns.integrate(
                starts, g['d'], c['strato_old'], profile=c['strato_profile'], edges=g['edges']
            )[2].astype('f4')
    return endcol, stcol


def project(g, radiance, c, Y=None, ground_only=False):
    """Device mirror: _project in the FP32 flush-to-zero mode of the CUDA build (flush_to_zero)."""
    with flush_to_zero():
        return _project(g, radiance, c, Y, ground_only)


def _project(g, radiance, c, Y=None, ground_only=False):
    """FP32 weighted products, deterministic ray-order FP64 cell sums."""
    degree = c.get('L', 32)
    Y = basis(g['d'][:, 2], degree) if Y is None else Y
    cm = projection_cosines(g['d'])
    weight = g['weight'].astype('f4')
    trace = (radiance[:, :, 0] + radiance[:, :, 1]) + radiance[:, :, 2]
    weighted = trace * weight[:, None]
    scalar = 4 + count(degree)
    polarized = 'pol_beta' in c
    out = np.zeros((scalar + (spin2.MODE_COUNT if polarized else 0), c['W']), 'f8')
    if not ground_only:
        for k in range(4):
            out[k] = np.sum(radiance[:, :, k] * weight[:, None], axis=0, dtype='f8')
        for modes in degree_slices(degree):
            for m, k in enumerate(range(modes.start, modes.stop)):
                out[4 + k] = np.sum(weighted * (Y[:, k] * cm[:, m])[:, None], axis=0, dtype='f8')
        if polarized:
            out[scalar:] = numpy_polarization.project(numpy_polarization.RayPolarization(g), radiance, weight)
    ground = (
        np.sum((trace * (weight * np.maximum(F(0), g['dloc'][:, 2].astype('f4')))[:, None]).astype('f8'), axis=0)
        * c['albedo']
        / math.pi
    )
    return out, ground
