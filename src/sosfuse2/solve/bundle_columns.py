"""Optical columns attached to ray bundles for a particular integration method.

A bundle stores the arrays next to the rays. The optional on-disk cache stores
host arrays only. A resident GPU process receives the arrays and profile keys
without the CPU integration routines, so a cache hit must never require them.
"""


def strato_key(profile):
    return tuple(profile[name] for name in ('center', 'sigma', 'norm'))


def density_key(optics):
    from ..atmosphere.density import profile_identity

    return profile_identity(optics)['sha256']


def _integrate(kernel, bundle, c, kind):
    import numpy as np
    from ..precompute.column_parallel import fill_columns

    coordinates = getattr(bundle, 'host_coordinates', bundle.arrays)
    if kind == 'strato':
        out = np.empty(bundle.rays, 'f4')
        return fill_columns(out, kind, coordinates, c['strato_old'], c['strato_profile'])
    optics = c['density_optics']
    out = kernel.host(bundle.arrays['end_col']).copy()
    return fill_columns(out, kind, coordinates, optics['old'], optics)


def end_columns(kernel, bundle, c, kind):
    """Resolve a profile once per bundle, using the original FP64 coordinates on a miss."""
    import numpy as np
    from ..backends import vram_trace
    from ..precompute.column_cache import cached_columns

    if kind == 'strato':
        key = strato_key(c['strato_profile'])
    elif kind == 'density':
        key = density_key(c['density_optics'])
    else:
        raise ValueError(f'E_COLUMN_KIND: {kind}')

    attr = f'{kind}_columns'
    if not hasattr(bundle, attr):
        setattr(bundle, attr, {})
    columns = getattr(bundle, attr)
    if key not in columns:
        value = cached_columns(kernel, bundle, c, kind, lambda: _integrate(kernel, bundle, c, kind))
        with vram_trace.item(f'geometry.{attr}'):
            columns[key] = kernel.xp.asarray(np.ascontiguousarray(value, 'f4'))
    return columns[key]


def prepare_bundle(kernel, s, bundle):
    """Attach any columns already integrated with the geometry before using the lazy path."""
    c = kernel.setup(s, bundle.nq)
    if 'solar_beams' in c and bundle.arrays['edges'].ndim == 1:
        bundle.refraction_edges = bundle.arrays['edge_off'], bundle.arrays['edges']
    if 'density_optics' in c:
        kernel.density_end_columns(bundle, c)
    if 'strato_ext' in c:
        prepared = bundle.__dict__.pop('prepared_strato', None)
        if prepared is not None:
            from ..precompute.column_cache import cached_columns

            key = strato_key(c['strato_profile'])
            value = cached_columns(kernel, bundle, c, 'strato', lambda: prepared)
            bundle.strato_columns[key] = kernel.xp.asarray(value)
        kernel.strato_end_columns(bundle, c)
    return bundle


def require_prepared(kernel, bundle, c):
    """Reject incomplete persistent-service payloads before sending them."""
    if 'strato_ext' in c:
        key = strato_key(c['strato_profile'])
        if key not in getattr(bundle, 'strato_columns', {}):
            raise RuntimeError('E_PREPARED_STRATO_COLUMNS')
    if 'density_optics' in c:
        optics = c['density_optics']
        kernel.check_profile(optics, 'payload')
        if density_key(optics) not in getattr(bundle, 'density_columns', {}):
            raise RuntimeError('E_PREPARED_DENSITY_COLUMNS')
