"""Fill density and stratosphere sidecars from cached ray endpoints."""

import numpy as np

from ..foundation.top import Domain
from .component_options import MOLECULAR_COLUMNS
from . import slant_columns


def fill(out, kind, starts, cell_off, dirs, old, parameter):
    """Sidecars from cached endpoints; also handles one worker and tiny bundles."""
    for lo in range(0, len(dirs), 32768):
        hi = min(lo + 32768, len(dirs))
        owner = np.searchsorted(cell_off, np.arange(lo, hi), side='right') - 1
        p = starts[owner]
        d = dirs[lo:hi]
        end = old.probe.boundaries(p, d)[:, -1]
        c = slant_columns.coordinates(p, d, end, getattr(old, 'domain', Domain()).top_km)
        if kind == 'density' and 'absorption_wavelength_nm' in parameter:
            from .density import exact_profile_columns

            out[lo:hi, list(MOLECULAR_COLUMNS)] = exact_profile_columns(p, d, end, parameter)
        elif kind == 'strato':
            out[lo:hi] = slant_columns.column(slant_columns.strato(parameter), p, d, end, c)
        else:
            for k, col in enumerate(MOLECULAR_COLUMNS):
                if k >= 2 or parameter['mask'] & (1 << k):
                    out[lo:hi, col] = slant_columns.column(slant_columns.molecular(parameter, k), p, d, end, c)
    return True
