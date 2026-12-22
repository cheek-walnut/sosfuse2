"""Homogeneous shell cuts, densities and solar columns for NumPy transport."""

import numpy as np

from .arithmetic import F, R


def layer_arrays(c):
    """(boundaries, air per shell, the part of each FP64 boundary below its FP32 value) in FP32 from the device tail
    (density.layer_buffer), or None."""
    buf = c.get('layer_buffer')
    if buf is None:
        return None
    n = abs(int(buf[0]))
    return buf[1 : n + 2], buf[n + 2 : 2 * n + 2], buf[2 * n + 2 : 3 * n + 3]


def shell_profile(prof, c, shell):
    """Overwrite density rows with the selected homogeneous shells."""
    air = layer_arrays(c)[1]
    prof[:, 0] = air[shell]
    if c['layer_buffer'][0] < 0:
        # As kernel.cu: an absorbing shell keeps only air and its absorption; aerosol, NO2 and O4 are zero.
        prof[:, [1, 3, 4]] = 0
        prof[:, 2] = c['layer_buffer'][-len(air) :][shell]


def split_layers(g, edges_km, solar=False):
    """Geometry copy whose intervals each lie in one homogeneous shell (kernel.cu LAYERED_AIR walks the same cuts on
    the device). Every stored interval is divided where the ray crosses a shell boundary and, with solar=True (first
    order), where the solar ray through the path point grazes a boundary on the night side: the solar optical depth
    has a square-root kink there. Returns edges, the lower flags and a shell index per interval; zero-length
    intervals stay at the end of each row as in the packed geometry."""
    d = np.asarray(g['d'], 'f8')
    p = np.broadcast_to(np.asarray(g['p'], 'f8'), d.shape)
    stored = np.asarray(g['edges'], 'f8')
    end = stored[:, -1:]
    radii = R.astype('f8') + np.asarray(edges_km, 'f8')[None, :]
    b = np.sum(p * d, -1)[:, None]
    pp = np.sum(p * p, -1)[:, None]
    disc = b * b - pp + radii**2
    root = np.sqrt(np.maximum(disc, 0))
    cuts = [np.where((disc > 0) & (t > 0) & (t < end), t, end) for t in (-b - root, -b + root)]
    if solar:
        a = (d[:, 0] ** 2 + d[:, 1] ** 2)[:, None]
        bxy = (p[:, 0] * d[:, 0] + p[:, 1] * d[:, 1])[:, None]
        c = (p[:, 0] ** 2 + p[:, 1] ** 2)[:, None] - radii**2
        disc = bxy * bxy - a * c
        # Both roots without cancellation (their product is c / a), as the device computes them: a ray almost along
        # the solar axis keeps the root c / q.
        q = -(bxy + np.copysign(np.sqrt(np.maximum(disc, 0)), bxy))
        with np.errstate(divide='ignore', invalid='ignore'):
            for t in (np.where(q != 0, c / q, np.inf), np.where(a > 1e-20, q / a, np.inf)):
                night = p[:, 2:3] + t * d[:, 2:3] < 0
                cuts.append(np.where((disc > 0) & (t > 0) & (t < end) & night, t, end))
    edges = np.sort(np.column_stack([stored, *cuts]), axis=-1)
    # Keep the first of equal neighbours and move the rest to the end, then drop the columns no ray uses.
    repeat = np.column_stack([np.zeros(len(edges), bool), np.diff(edges, axis=1) <= 0])
    edges = np.sort(np.where(repeat, np.inf, edges), axis=-1)
    width = max(2, int((~np.isinf(edges)).sum(axis=1).max()))
    edges = np.where(np.isinf(edges), end, edges)[:, :width]
    left, right = edges[:, :-1], edges[:, 1:]
    radius2 = lambda t: pp + t * (2 * b + t)  # noqa: E731
    mid = np.sqrt(radius2((left + right) / 2)) - float(R)
    layer = np.clip(np.searchsorted(np.asarray(edges_km, 'f8'), mid, side='right') - 1, 0, np.shape(edges_km)[0] - 2)
    return dict(g, edges=edges, lower=radius2(left) <= radius2(right), layer=layer.astype('i4'))


def layer_sun_column(h, z, c, values=None):
    """Air column from a point at FP32 height h toward the Sun (+z), z its coordinate along the solar axis: the length
    of the solar ray inside each shell times the air of the shell (kernel.cu layer_sun_column, same FP32 order). The
    length in a shell is a difference of two half chords, taken as a quotient so that a thin shell between two large
    balls keeps its relative accuracy; the thickness in it is the FP64 thickness (density.layer_buffer)."""
    edges, air, fine = layer_arrays(c)
    if values is not None:
        air = values
    column = np.zeros(len(h), 'f4')
    exact, h8, z8 = edges.astype('f8') + fine, np.asarray(h, 'f8'), np.asarray(z, 'f8')

    def half_chord(i):
        # z * z + (e - h) * (12742 + e + h) for the FP64 boundary, rounded once (kernel.cu grazing_square reaches the
        # same value in FP32 with error-free sums): the terms cancel when the solar ray grazes the ball, and a
        # rounded factor or square would lose the whole chord.
        return np.sqrt(np.maximum((z8 * z8 + (exact[i] - h8) * ((12742.0 + exact[i]) + h8)).astype('f4'), F(0)))

    def offset(i):
        return ((edges[i] - h) + fine[i]) * ((F(12742) + edges[i]) + h)

    with np.errstate(divide='ignore', invalid='ignore'):
        d_lo = offset(0)
        g_lo = half_chord(0)
        for i in range(len(air)):
            lo, hi = edges[i], edges[i + 1]
            d_hi = offset(i + 1)
            g_hi = half_chord(i + 1)
            thickness = (hi - lo) + (fine[i + 1] - fine[i])
            full = np.where(g_lo > F(0), thickness * ((F(12742) + hi) + lo) / (g_hi + g_lo), g_hi)
            length = np.where(
                d_hi <= F(0),
                np.where(z < F(0), F(2) * full, F(0)),
                np.where(
                    d_lo > F(0),
                    full,
                    np.where(z >= F(0), d_hi / (g_hi + z), np.where(g_lo > F(0), full - d_lo / (g_lo - z), g_hi - z)),
                ),
            )
            column += np.where(g_hi > F(0), air[i] * length, F(0)).astype('f4')
            d_lo, g_lo = d_hi, g_hi
    return column
