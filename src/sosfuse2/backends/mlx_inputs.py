"""Tile bound and input checks shared by the MLX modules. Nothing here imports mlx, which is optional."""

import os

import numpy as np

from .sh_layout import count as harmonic_count
from .transport_settings import mlx_tile_samples

TILE_ENV = 'SOSFUSE2_MLX_TILE_SAMPLES'
DEFAULT_TILE_SAMPLES = 1 << 20


def tile_samples() -> int:
    """Upper bound on the path samples one device tile may hold (SOSFUSE2_MLX_TILE_SAMPLES, default 2**20)."""
    return mlx_tile_samples(os.environ.get(TILE_ENV, ''))


def domain_key(domain):
    """Identify the atmospheric bounds used by the device."""
    return (domain.top_km, domain.step_km, domain.lower_end, domain.air_end)


def validate_source(c, field):
    """Check source dimensions against the transport grid."""
    planes = 2 if 'strato_ext' in c else 1
    expected = (len(c['h']) * len(c['chi']), 10 + harmonic_count(c['L']) * planes, c['W'])
    if np.shape(field) != expected:
        raise ValueError(f"expected source shape {expected}, received {np.shape(field)}")


def check_extended_profile(c):
    """Reject unsupported extended profiles."""
    from ..atmosphere.density import check_consumed

    optics = c.get('density_optics')
    if optics is None or 'table' not in optics:
        raise RuntimeError('E_PROFILE_N_MISMATCH: an extended domain requires density_optics')
    domain = c['domain']
    check_consumed(optics, compiled_n=domain.n, where='mlx', domain=domain)
