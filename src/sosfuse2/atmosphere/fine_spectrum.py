"""Fine-grid solar and ozone data and piecewise-linear band means."""

import hashlib
import json

import numpy as np

from ..foundation import paths, content_identity as source_identity

ASSET = paths.ASSETS / 'spectra_fine.json'
OZONE_COLUMNS = (213, 233, 253)
_CACHE = {}


def asset():
    data = ASSET.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if _CACHE.get('raw_sha256') != digest:
        doc = json.loads(data)
        _CACHE.update(
            sha=source_identity.asset_identity(data, 'spectra_fine.json'),
            raw_sha256=digest,
            wl=np.asarray(doc['wavelength_nm'], float),
            solar=np.asarray(doc['solar'], float),
            **{f'ozone_{t}K': np.asarray(doc[f'ozone_{t}K'], float) for t in OZONE_COLUMNS},
        )
    return _CACHE


def check_block_asset(name, saved, current):
    """A spectral block names the assets it was made with. Values of another asset are not the ones it describes."""
    if source_identity.asset_digest(name, saved) != current:
        raise ValueError(f'E_SPECTRAL_MISMATCH: assets/{name} changed since the block was made')


def fine_grid(lo, hi, g=None):
    """Fine nodes inside [lo, hi] plus the two ends (trapezoid of the linear interpolant, exact for non-grid edges)."""
    if g is None:
        g = asset()['wl']
    return np.unique(np.r_[lo, g[(g > lo) & (g < hi)], hi])


def band_mean(y, lo, hi, grid=None):
    if grid is None:
        grid = asset()['wl']
    x = fine_grid(lo, hi, grid)
    return np.trapezoid(np.interp(x, grid, y), x) / (hi - lo)
