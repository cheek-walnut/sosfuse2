"""Optical columns attached to ray bundles for a particular integration method.

A bundle stores the arrays next to the rays. The optional on-disk cache stores
host arrays only. A resident GPU process receives the arrays and profile keys
without the CPU integration routines, so a cache hit must never require them.
"""


def strato_key(profile, columns):
    from ..atmosphere.stratosphere import walk_key

    walk = walk_key(columns) if columns.main_method == 'gl24' else ()
    return (columns.main_method, *walk) + tuple(profile[name] for name in ('center', 'sigma', 'norm'))


def density_key(optics, columns):
    from ..atmosphere.density import profile_identity

    return columns.main_method, profile_identity(optics)['sha256']


def _integrate(context, bundle, c, kind):
    import numpy as np
    from ..precompute.column_parallel import fill_columns

    coordinates = getattr(bundle, 'host_coordinates', bundle.arrays)
    if kind == 'strato':
        out = np.empty(bundle.rays, 'f4')
        return fill_columns(out, kind, coordinates, c['strato_old'], c['strato_profile'], c['preparation'].column_workers)
    optics = c['density_optics']
    out = context.host(bundle.arrays['end_col']).copy()
    return fill_columns(out, kind, coordinates, optics['old'], optics, c['preparation'].column_workers)


def end_columns(context, bundle, c, kind):
    """Resolve a profile once per bundle, using the original FP64 coordinates on a miss."""
    import numpy as np
    from ..backends import vram_trace
    from ..precompute.column_cache import cached_columns

    if kind == 'strato':
        key = strato_key(c['strato_profile'], c['columns'])
    elif kind == 'density':
        key = density_key(c['density_optics'], c['columns'])
    else:
        raise ValueError(f'E_COLUMN_KIND: {kind}')

    attr = f'{kind}_columns'
    if not hasattr(bundle, attr):
        setattr(bundle, attr, {})
    columns = getattr(bundle, attr)
    if key not in columns:
        value = cached_columns(context, bundle, c, kind, lambda: _integrate(context, bundle, c, kind))
        with vram_trace.item(f'geometry.{attr}'):
            columns[key] = context.xp.asarray(np.ascontiguousarray(value, 'f4'))
    return columns[key]


def prepare_bundle(context, c, bundle):
    """Attach any columns already integrated with the geometry before using the lazy path."""
    if 'solar_beams' in c and bundle.arrays['edges'].ndim == 1:
        bundle.refraction_edges = bundle.arrays['edge_off'], bundle.arrays['edges']
    if 'density_optics' in c:
        end_columns(context, bundle, c, 'density')
    if 'strato_ext' in c:
        prepared = bundle.__dict__.pop('prepared_strato', None)
        if prepared is not None:
            from ..precompute.column_cache import cached_columns

            key = strato_key(c['strato_profile'], c['columns'])
            value = cached_columns(context, bundle, c, 'strato', lambda: prepared)
            bundle.__dict__.setdefault('strato_columns', {})[key] = context.xp.asarray(value)
        end_columns(context, bundle, c, 'strato')
    return bundle


def require_prepared(context, bundle, c):
    """Reject incomplete persistent-service payloads before sending them."""
    if 'strato_ext' in c:
        key = strato_key(c['strato_profile'], c['columns'])
        if key not in getattr(bundle, 'strato_columns', {}):
            raise RuntimeError('E_PREPARED_STRATO_COLUMNS')
    if 'density_optics' in c:
        optics = c['density_optics']
        context.check_profile(optics, 'payload')
        if density_key(optics, c['columns']) not in getattr(bundle, 'density_columns', {}):
            raise RuntimeError('E_PREPARED_DENSITY_COLUMNS')
