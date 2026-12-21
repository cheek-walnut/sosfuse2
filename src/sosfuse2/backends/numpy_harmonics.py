"""Spherical-harmonic source contractions for the FP32 NumPy transport.

The input coefficients have one row per (degree, order). The cache holds
one sum per order and interpolation corner, ready for the warp reduction.
"""

import numpy as np

from ..foundation.harmonics import count, degree_slices
from .arithmetic import warp_sum
from .sh_layout import combined_coefficients


def reuse_corners(cache, tags, q, nc):
    """Exact adjacent-stencil aliases, identical fixed-index CUDA copies."""
    old = tags[:, 0].copy()
    di = q['cells'][:, 0] // nc - old // nc
    dj = q['cells'][:, 0] % nc - old % nc
    cases = (
        (0, 1, ((0, 1), (2, 3))),
        (0, -1, ((1, 0), (3, 2))),
        (1, 0, ((0, 2), (1, 3))),
        (-1, 0, ((2, 0), (3, 1))),
        (1, 1, ((0, 3),)),
        (1, -1, ((1, 2),)),
        (-1, 1, ((2, 1),)),
        (-1, -1, ((3, 0),)),
    )
    copied = 0
    for ri, cj, copies in cases:
        mask = (di == ri) & (dj == cj) & (old >= 0) & q['valid']
        rr = np.flatnonzero(mask)
        for dst, src in copies:
            cache[rr, dst] = cache[rr, src]
            tags[rr, dst] = q['cells'][rr, dst]
            copied += len(rr)
    return copied


class CornerHarmonics:
    """Per-ray contractions, valid only while the ray direction stays fixed.

    The source field, optional transposed sidecar and combined-density layout
    all expose [cell, mode, wavelength] views here. The two aerosol layers
    share the same corner tags, so one move always copies both planes.
    """

    def __init__(self, rays, c, field, sh_source):
        degree = c.get('L', 32)
        modes = count(degree)
        self.by_degree = degree_slices(degree)
        self.nc = len(c['chi'])
        self.combined = c.get('sh_combine', False)
        if self.combined:
            self.planes = (combined_coefficients(field, c, degree, skip_thin=c.get('sh_combine_skip', False)),)
        else:
            if 'strato_ext' in c and (field.ndim != 3 or field.shape[1] != 10 + 2 * modes):
                raise ValueError(f'E_STRATO_SOURCE_SHAPE: expected {10 + 2 * modes} coefficients')
            tropo = field[:, 10 : 10 + modes] if sh_source is None else sh_source[:, :, :modes].transpose(0, 2, 1)
            self.planes = (tropo,)
            if 'strato_ext' in c:
                self.planes += (field[:, 10 + modes :],)
        self.tags = np.full((rays, 4), -1, 'i4')
        # warp_sum combines order 32 with order 0 before reducing 32 lanes.
        self.values = np.zeros((rays, 4, 33, len(self.planes), c['W']), 'f4')

    def prepare(self, q, statistics):
        """A curved ray has a new tangent, so even the same cell needs a fresh contraction."""
        if 'target' in q:
            self.tags.fill(-1)
        else:
            statistics['corner_aliases'] += reuse_corners(self.values, self.tags, q, self.nc)

    def _contract(self, rows, corner, cells, Y):
        # Within one degree each order updates a different accumulator.
        # Vectorizing those independent products preserves the degree order
        # of the FP32 additions for every ray, order and wavelength.
        partial = np.empty((len(rows), 33, self.values.shape[-1]), 'f4')
        for plane, source in enumerate(self.planes):
            partial.fill(0)
            for degree, modes in enumerate(self.by_degree):
                partial[:, : degree + 1] += Y[rows, modes, None] * source[cells, modes]
            self.values[rows, corner, :, plane] = partial
        self.tags[rows, corner] = cells

    def evaluate(self, q, corner, Y, c, statistics):
        """Refresh changed cells and return one aerosol value per ray and wavelength."""
        cell = q['cells'][:, corner]
        rows = np.flatnonzero((self.tags[:, corner] != cell) & q['valid'])
        if rows.size:
            self._contract(rows, corner, cell[rows], Y)
            statistics['angular_pairs'] += len(rows)
        values = warp_sum(q['cm'][:, :, None, None] * self.values[:, corner])
        height = q['ir'] + corner // 2
        tropo = values[:, 0]
        if not self.combined:
            tropo *= c['ha'][height, None]
        strato = values[:, 1] * c['strato_density'][height, None] if len(self.planes) == 2 else None
        return tropo, strato
