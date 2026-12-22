"""Pinned upper-atmosphere effective Rayleigh density; no generator dependencies."""

import hashlib
import json

import numpy as np

from ..foundation import paths
from ..foundation.top import UPPER_AIR_ASSET_SHA256 as ASSET_SHA256

ASSET_NAME = 'upper_air_us76_neff.json'


def load():
    raw = (paths.ASSETS / ASSET_NAME).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ASSET_SHA256:
        raise ValueError('E_UPPER_AIR_ASSET_SHA256: upper air asset differs from the pin')
    data = json.loads(raw)
    z, ratio = np.asarray(data['z_km'], 'f8'), np.asarray(data['neff_ratio'], 'f8')
    return data, z, ratio


def sample(heights):
    """PROFILE grids are exact subsets of the asset's geometric-height grid."""
    data, z, values = load()
    h = np.asarray(heights, 'f8')
    if not np.isfinite(h).all() or np.any(h < z[0]) or np.any(h > z[-1]):
        raise ValueError('E_ASSET_RANGE: upper_air_us76_neff.json: requested height outside asset')
    index = (h - z[0]) / .125
    if np.any(index != np.rint(index)):
        raise ValueError('E_PROFILE_GRID: upper-air samples must lie on the asset grid')
    return values[index.astype('i8')], data['metadata']
