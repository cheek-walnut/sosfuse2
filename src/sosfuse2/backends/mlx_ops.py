"""MLX transport for lower-atmosphere and extended-top HG sources with optional stratosphere and arbitrary Lambertian surface albedo."""

import numpy as np

from .flags import GROUND_FLUX, MOMENTS
from .mlx_inputs import DEFAULT_TILE_SAMPLES, check_extended_profile as _check_extended_profile


def _refuse_layers(constants):
    """Refuse homogeneous shells in any of `constants`, before a NumPy fallback for another entry could hide them.

    Both entry points call it on all their constants before `_supported` checks each one, so E_LAYERS_BACKEND comes
    before the errors of those checks (such as E_PROFILE_N_MISMATCH of another constant)."""
    if any(c.get('layer_buffer') is not None for c in constants):
        raise ValueError('E_LAYERS_BACKEND: MLX does not read homogeneous shells')


def _supported(c, first=False):
    if 'tropo_lut' in c:
        return False
    domain = c.get('domain')
    if domain is not None and domain.top_km > domain.lower_end:
        _check_extended_profile(c)
    if 'strato_ext' in c:
        if 'strato_profile' not in c or 'strato_density' not in c:
            return False
        if first and not all(k in c for k in ('strato_sca', 'strato_chi', 'strato_sun_col')):
            return False
        return True
    return not c.get('sh_combine', False)


def evaluate(geometry, s, field, first, phase, ground_only, boundary, *, tile_samples=DEFAULT_TILE_SAMPLES):
    count = len(s.geo.chi) if ground_only else s.geo.ns
    cells = [geometry.cell(i) for i in range(count)]
    by_order = {n: s.kernel.setup(s, n) for n in {g['nq'] for g in cells}}
    _refuse_layers(by_order.values())
    if not all(_supported(c, first=first) for c in by_order.values()):
        return None
    if not count or (phase == GROUND_FLUX and all(c['albedo'] == 0 for c in by_order.values())):
        # With a black surface the Lambert flux is identically zero.
        return np.zeros((count, 4 + s.kernel.K, s.W), 'f8'), np.zeros((count, s.W), 'f8')
    if phase not in (MOMENTS, GROUND_FLUX):
        return None

    from .mlx_rays import CompactRays
    from .mlx_warm import evaluate as evaluate_tiles

    # ground_only selects cells. Phase selects the direction mask and reduction.
    upward_only = phase == GROUND_FLUX
    include_empty = boundary is not None and bool(np.any(boundary))
    key = (bool(ground_only), include_empty, upward_only)
    cache = getattr(geometry, '_mlx_rays_cache', None)
    if cache is None:
        cache = geometry._mlx_rays_cache = {}
    packed = cache.get(key)
    if packed is None or not packed.matches(cells):
        packed = cache[key] = CompactRays(cells, include_empty=include_empty, upward_only=upward_only)
    constants = [by_order[g['nq']] for g in cells]
    return evaluate_tiles(
        cells, constants, field, boundary, packed, first=first, ground_only=upward_only, tile_samples=tile_samples
    )


def query(packs, constants, field, first, *, tile_samples=DEFAULT_TILE_SAMPLES):
    """Integrate the four observer tensor components for each input ray."""
    _refuse_layers(constants)
    if not all(_supported(c, first=first) for c in constants):
        return None
    from .mlx_query import query as query_rays

    return query_rays(packs, constants, field, first, tile_samples=tile_samples)
