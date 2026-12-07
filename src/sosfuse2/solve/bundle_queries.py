"""Prepare optical sidecars and evaluate captured observer rays."""


def prepare_bundle(kernel, s, bundle):
    """Compute the same lazy optical sidecars while every array is on the CPU."""
    c = kernel.setup(s, bundle.nq)
    if 'solar_beams' in c and bundle.arrays['edges'].ndim == 1:
        bundle.refraction_edges = bundle.arrays['edge_off'], bundle.arrays['edges']
    if 'density_optics' in c:
        kernel.density_end_columns(bundle, c)
    if 'strato_ext' in c:
        prepared = bundle.__dict__.pop('prepared_strato', None)
        if prepared is not None:
            from ..precompute.column_cache import cached_columns

            key = tuple(c['strato_profile'][k] for k in ('center', 'sigma', 'norm'))
            value = cached_columns(kernel, bundle, c, 'strato', lambda: prepared)
            bundle.strato_columns[key] = kernel.xp.asarray(value)
        kernel.strato_end_columns(bundle, c)
    return bundle


def _groups(raws, group):
    """Block partition: consecutive `group`-ray slices of every captured pack."""
    from sosfuse2.solve.ray_geometry import subset

    groups = []
    sizes = []
    for g in raws:
        n = len(g['d'])
        sizes.append(n)
        for k in range(0, n, group):
            groups.append(subset(g, slice(k, min(k + group, n))))
    return groups, sizes


def _bundle(s, raws, group):
    """One Bundle per captured batch, shared by the first and multiple launches
    (the ray set/order is identical; only the source field and FIRST differ)."""
    import numpy as np
    from sosfuse2.solve.ray_geometry import Bundle
    from sosfuse2.foundation.timers import stage

    if s.kernel.xp is np:
        return None
    with stage('table_bundle'):
        groups, sizes = _groups(raws, group)
        bundle = Bundle(groups, s.kernel.xp, refraction=hasattr(s, 'solar_beams'))
        bundle.sizes = sizes
    return bundle


def _evaluate(s, raws, field, first, group, bundle=None, *, table_query=False, intensity_out=None):
    """Per-chunk phase-2 values (n,W,4) float32 for every captured raw pack."""
    import numpy as np
    from sosfuse2.backends import numpy_reference
    from sosfuse2.foundation.timers import stage

    kernel = s.kernel
    xp = kernel.xp
    if xp is np:
        if intensity_out is not None:
            raise ValueError('E_EVALUATE_INTENSITY_OUT: intensity_out requires the CuPy backend')
        # NumPy has no block partition: `group` cannot change these values.
        packed = np.ascontiguousarray(field, 'f4')
        with stage('table_launch'):
            constants = [kernel.setup(s, g['nq']) for g in raws]
            from sosfuse2.backends import mlx_backend

            if mlx_backend.enabled():
                values = mlx_backend.query(raws, constants, packed, first)
                if values is not None:
                    return values
            return [numpy_reference.transport(g, c, packed, first, statistics=kernel.metrics) for g, c in zip(raws, constants)]
    if bundle is None:
        bundle = _bundle(s, raws, group)
    sizes = bundle.sizes
    with stage('table_launch', device=True):
        _, _, query = kernel.launch(bundle, s, field, first, 2, table_query=table_query)
    with stage('table_d2h', device=True):
        value = kernel.host(query)
    if value.shape != (sum(sizes), s.W, 4):
        raise RuntimeError('E_QUERY_SHAPE')
    if intensity_out is not None:
        np.add(value[..., 0], value[..., 1], dtype=np.float64, out=intensity_out)
        np.add(intensity_out, value[..., 2], out=intensity_out)
        return intensity_out
    return np.split(value, np.cumsum(sizes)[:-1])
