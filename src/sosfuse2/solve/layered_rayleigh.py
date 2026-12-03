"""Polarized successive orders of scattering for homogeneous spherical Rayleigh shells.

The boundary is black, the incident parallel beam has unit irradiance, and
the atmosphere is conservative. The opt-in solver returns the *diffuse*
incident tensor times 3/(8 pi), before the next Rayleigh phase operator.
Coordinates are those of engine_core.basis_at. Tensor entries are xx, yy,
zz and xz. Altitudes and the Earth radius are in km.
"""

from pathlib import Path
from time import perf_counter

import numpy as np

from ..rays.shell_segments import R, gl


def _axis(value, name, last=None):
    axis = np.asarray(value, dtype=np.float64)
    if (axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all()
            or axis[0] != 0 or not (np.diff(axis) > 0).all()
            or (last is not None and axis[-1] != last)):
        raise ValueError(f'E_LAYERED_AXIS: {name} must increase strictly from zero to the domain boundary')
    return axis


def _angular_nodes(r, edge, radius, nmu):
    """Split at the horizon and tangencies, then integrate in stretched mu."""
    mg = -np.sqrt(max(0., 1-(radius/r)**2))
    inner = radius + edge[radius+edge < r]
    tangents = -np.sqrt(np.maximum(0., (r-inner)*(r+inner)))/r
    bounds = np.unique(np.r_[-1., mg, tangents, 0., 1.])
    a = 3.
    stretch = np.sinh(a)
    scale = np.where(bounds < mg, 1+mg, 1-mg)
    t = np.arcsinh((bounds-mg)*stretch/scale)/a
    # Further splits prevent the broadest day-side interval monopolizing
    # a low-order rule. Two points per represented layer tangent are retained.
    t = np.unique(np.r_[t, np.linspace(-1., 1., 9)])
    mus, weights = [], []
    for left, right in zip(t[:-1], t[1:]):
        if right-left < 1e-10:
            continue
        u, w = gl(max(2, int(np.ceil(nmu*(right-left)/2))))
        v = left+(right-left)*u
        scale = np.where(v < 0, 1+mg, 1-mg)
        mus.append(mg+scale*np.sinh(a*v)/stretch)
        weights.append((right-left)*w*scale*a*np.cosh(a*v)/stretch)
    return np.concatenate(mus), np.concatenate(weights)


def _samples(h0, mu, edge, beta, heights, radius, u, w):
    r = radius+h0
    dot = r*mu
    disc = dot*dot + (edge-h0)*(2*radius+edge+h0)
    chord = np.sqrt(np.maximum(0., disc))
    end = -dot+chord[-1]
    if mu < 0 and disc[0] >= 0:
        end = max(0., -dot-chord[0])
    valid = disc >= 0
    inside = np.r_[-dot-chord[valid], -dot+chord[valid], -dot]
    breaks = np.unique(np.r_[0., inside[(inside > 0) & (inside < end)], end])
    if len(breaks) < 2:
        return np.empty((0, 4), dtype='f4')
    left, dt = breaks[:-1], np.diff(breaks)

    def altitude(dist):
        delta = dist*(2*dot+dist)
        return h0+delta/(np.sqrt(r*r+delta)+r)

    layers = np.clip(np.searchsorted(edge, altitude(left+.5*dt))-1, 0, len(beta)-1)
    dtau = dt*beta[layers]
    # Keep the exponential attenuation resolved even along thick tangent chords.
    parts = np.maximum(1, np.ceil(dtau).astype(int))
    boundaries = np.r_[0, np.cumsum(parts)]
    sub_dt = np.repeat(dt/parts, parts)
    sub_left = np.repeat(left, parts)+(np.arange(boundaries[-1])-np.repeat(boundaries[:-1], parts))*sub_dt
    sub_tau = np.repeat(dtau/parts, parts)
    prefix = np.r_[0., np.cumsum(sub_tau[:-1])]
    dist = sub_left[:, None]+u*sub_dt[:, None]
    h = altitude(dist)
    r_q = radius+h
    frac_idx = np.interp(h, heights, np.arange(len(heights))).astype('f4')
    # The last source grid point belongs to its last interpolation interval.
    frac_idx = np.minimum(frac_idx, np.nextafter(np.float32(len(heights)-1), np.float32(0)))
    weight = np.exp(-prefix[:, None]-u*sub_tau[:, None])*w*sub_tau[:, None]
    return np.stack((dist*np.sqrt(1-mu*mu)/r_q, (r+dist*mu)/r_q, frac_idx, weight), axis=-1).reshape(-1, 4)


def _geometry(edge, beta, heights, radius, nmu, nphi, order):
    u, w = gl(order)
    samples, angles, weights, first_ray = [], [], [], [0]
    for h in heights:
        mu, weight = _angular_nodes(radius+h, edge, radius, nmu)
        samples.extend(_samples(h, m, edge, beta, heights, radius, u, w) for m in mu)
        angles.extend(mu)
        weights.extend(weight*(2*np.pi/nphi))
        first_ray.append(len(angles))
    offs = np.cumsum([0]+[len(q) for q in samples], dtype='i8')
    if offs[-1] > np.iinfo('i4').max:
        raise ValueError('E_LAYERED_INDEX: layered ray samples exceed the supported index range')
    return (np.concatenate(samples).astype('f4'), offs.astype('i4'), np.asarray(angles, 'f4'),
            np.asarray(weights, 'f4'), np.array(first_ray))


def _pack(field):
    trace = field[..., :3].sum(axis=-1)
    positive = trace > 0
    packed = np.zeros(field.shape, dtype='f4')
    packed[..., :3] = np.divide(field[..., [0, 1, 3]], trace[..., None],
                                out=np.zeros_like(field[..., :3]), where=positive[..., None])
    packed[..., 3] = -1e30
    np.log(trace, out=packed[..., 3], where=positive)
    return packed


def solve_layers(edges_km, tau, heights_km, sza_deg, *, nmu=36, nphi=32, path_order=4,
          max_orders=40, tolerance=1e-5, depolarization=.03, radius_km=R):
    """Return (diffuse tensor field, diagnostics) using the CUDA transport.

    nmu is the target number of zenith ordinates before splitting at shell
    tangent directions; nphi counts azimuth midpoints over [0, pi]. path_order
    counts GL nodes per monotone homogeneous segment (subdivided at unit
    optical depth). The returned altitude/SZA axes are the supplied axes.
    The tensor includes each transported diffuse order up to the stop. The
    independently evaluated direct beam is excluded from this field.
    The stop compares the last order with the running total; it is not a bound
    on the orders left out, and a run that reaches max_orders first returns
    with diagnostics converged=False, which the caller must check.
    """
    edge = _axis(edges_km, 'layer edges')
    heights = _axis(heights_km, 'source heights', edge[-1])
    chi = np.deg2rad(_axis(sza_deg, 'source solar zenith', 180.))
    tau = np.asarray(tau, dtype=np.float64)
    if tau.shape != (len(edge)-1,) or not np.isfinite(tau).all() or np.any(tau < 0):
        raise ValueError('E_LAYERED_TAU: each shell needs a finite, nonnegative optical depth')
    if any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1
           for n in (nmu, nphi, path_order, max_orders)):
        raise ValueError('E_LAYERED_ARGS: quadrature and order counts must be positive integers')
    if (not np.isfinite(radius_km) or radius_km <= 0 or not 0 <= depolarization <= 1
            or not np.isfinite(tolerance) or tolerance <= 0):
        raise ValueError('E_LAYERED_ARGS: invalid radius, depolarization or convergence tolerance')
    beta = tau/np.diff(edge)
    # The kernel works in float32: an axis whose float32 copy is not strictly increasing (two shell surfaces rounding to
    # one radius) would silently drop a layer, so such inputs are refused here.
    with np.errstate(over='ignore'):
        for name, values in (('layer edges', edge), ('source heights', heights), ('source solar zenith', chi)):
            single = values.astype('f4')
            if not (np.isfinite(single).all() and (np.diff(single) > 0).all()):
                raise ValueError(f'E_LAYERED_FP32: {name} are not distinct in single precision')
        if not (np.isfinite(beta.astype('f4')).all() and np.isfinite((beta-np.r_[beta[1:], 0.]).astype('f4')).all()):
            raise ValueError('E_LAYERED_FP32: extinction coefficients overflow single precision')
    try:
        import cupy as cp
    except ImportError as exc:
        raise RuntimeError('E_LAYERED_CUPY: the homogeneous-shell solver needs CuPy (install sosfuse2[gpu])') from exc

    started = perf_counter()
    samples, off, mu, weight, first = _geometry(edge, beta, heights, radius_km, nmu, nphi, path_order)
    phi = (np.arange(nphi)+.5)*np.pi/nphi
    f32 = lambda x: cp.asarray(np.ascontiguousarray(x, dtype='f4'))
    constants = (f32(samples), cp.asarray(off), f32(mu), f32(weight),
                 f32(np.column_stack([np.cos(phi), np.sin(phi)])), np.int32(nphi),
                 f32(np.column_stack([np.sin(chi), np.cos(chi)])), f32(heights), f32(chi), np.int32(len(chi)))
    material = (f32(edge), f32(beta-np.r_[beta[1:], 0.]), np.int32(len(beta)),
                np.float32(radius_km), np.float32((1-depolarization)/(1+depolarization/2)))
    kernel = cp.RawKernel(Path(__file__).with_suffix('.cu').read_text(), 'layered_transport',
                          options=('--std=c++14',))
    partial = cp.empty((len(mu), len(chi), 4), dtype='f4')
    # Split launches at ray boundaries, about 1e8 node-direction evaluations
    # each. Every ray retains its original quadrature sequence and writes its
    # single deterministic output slot, so the split does not change any value.
    batch_nodes = max(1, 100_000_000 // (len(chi) * nphi))
    longest = int(np.diff(off).max())
    if longest > 10 * batch_nodes:
        raise ValueError(f'E_LAYERED_LAUNCH: one ray has {longest} path nodes, over ten times the {batch_nodes} per '
                         'launch for this solar zenith grid and nphi')
    batch_nodes = max(batch_nodes, longest)  # a ray is never split; one long ray is still a short launch
    batches = []
    lo = 0
    while lo < len(mu):
        hi = max(lo+1, int(np.searchsorted(off, int(off[lo])+batch_nodes, side='right'))-1)
        batches.append((lo, hi))
        lo = hi
    total = np.zeros((len(heights), len(chi), 4), 'f8')
    packed = cp.zeros(total.shape, 'f4')
    setup = perf_counter()-started
    iterations = []
    threads = 32 if nphi <= 32 else 64
    stream = cp.cuda.get_current_stream()
    for order in range(1, max_orders+1):
        begin = perf_counter()
        slowest = 0.
        for lo, hi in batches:
            launch = perf_counter()
            try:
                kernel((hi-lo, len(chi)), (threads,),
                       (np.int32(lo), np.int32(order == 1), *constants, packed, *material, partial))
                stream.synchronize()
            except (cp.cuda.runtime.CUDARuntimeError, cp.cuda.driver.CUDADriverError) as exc:
                raise RuntimeError(f'E_LAYERED_CUDA: scatter order {order}, rays [{lo}, {hi})') from exc
            slowest = max(slowest, perf_counter()-launch)
        incident = np.add.reduceat(partial.get(), first[:-1], axis=0, dtype='f8')
        if not np.isfinite(incident).all():
            raise ArithmeticError(f'E_LAYERED_NONFINITE: nonfinite Rayleigh field at scattering order {order}')
        total += incident
        trace = total[..., :3].sum(axis=-1)
        inc = incident[..., :3].sum(axis=-1)
        # A relative stop throughout the sunlit and twilight domain; the
        # denominator floor avoids dividing by zero in the deep night.
        denom = np.maximum(trace, max(trace.max()*1e-7, 1e-30))
        relative = float(np.max(np.abs(inc)/denom))
        seconds = perf_counter()-begin
        iterations.append(dict(order=order, relative=relative, seconds=seconds, slowest_launch_seconds=slowest))
        print(f'layered Rayleigh order={order} relative={relative:.6g} seconds={seconds:.3f} slowest_launch={slowest:.3f}',
              flush=True)
        if relative <= tolerance:
            break
        packed = f32(_pack(incident))
    return total, dict(converged=relative <= tolerance, iterations=iterations, setup_seconds=setup,
                       seconds=perf_counter()-started, min_mu=int(np.diff(first).min()),
                       max_mu=int(np.diff(first).max()), path_nodes=len(samples), launches_per_order=len(batches))
