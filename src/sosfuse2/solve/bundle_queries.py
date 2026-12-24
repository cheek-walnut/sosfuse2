"""Capture, pack and evaluate observer rays and replay their results."""

from ..backends.flags import QUERY
from .bundle_columns import prepare_bundle as prepare_bundle


def capture(query, *args, first):
    """Record the packs a query or a set of monitor boxes requests, without a transport launch."""
    import numpy as np

    raws = []

    def record(raw, solver, field, first_flag):
        raws.append(raw)
        return np.zeros((len(raw['d']), solver.W, 2, 4), 'f8')

    query(*args, first=first, transport=record)
    return raws


def check_count(what, captured, received):
    """The one rule of a replay: nothing that was captured lacks a result, and no result is left over."""
    if captured != received:
        raise RuntimeError(f'E_REPLAY_COUNT: {what}: {captured} captured, {received} received')


def pair_packs(raws, values, *, flat=False):
    """(captured pack, its result) in capture order. A flat array holds one row per ray and is cut into packs."""
    import numpy as np

    if not flat:
        check_count('ray packs', len(raws), len(values))
        return list(zip(raws, values))
    stops = np.cumsum([len(raw['d']) for raw in raws], dtype='i8')
    check_count('rays', int(stops[-1]) if len(stops) else 0, len(values))
    return list(zip(raws, np.split(values, stops[:-1])))


def replay(query, *args, packs, first, paired=False):
    """Replay the pairs of pair_packs through the solver's reshape, weights and solar factor.

    Full results contain four components per ray in each pack. A paired result
    contains the FP64 intensity sums for both orders.
    """
    import numpy as np

    index = 0

    def token(position, directions, nodes):
        nonlocal index
        if not np.array_equal(directions, packs[index][0]['d']):
            raise RuntimeError('E_REPLAY_DRIFT: ray order changed')
        index += 1
        return index - 1

    def fetch(i, solver, field, first_flag):
        if bool(first_flag) != bool(first):
            raise RuntimeError('E_REPLAY_FLAG')
        raw, pack = packs[i]
        if paired:
            return pack[:, :, :, None]
        n = len(raw['d'])
        if pack.shape != (n, solver.W, 4):
            raise RuntimeError(f'E_REPLAY_SHAPE: expected {(n, solver.W, 4)}, received {pack.shape}')
        out = np.zeros((n, solver.W, 2, 4), 'f8')
        out[:, :, 0] = pack
        return out

    result = query(*args, first=first, pack=token, transport=fetch)
    check_count('ray packs used by the query', len(packs), index)
    return result


def subset(g, index):
    import numpy as np

    return {k: v[index] if isinstance(v, np.ndarray) else v for k, v in g.items()}


def query_groups(raws, group):
    """Block partition: consecutive `group`-ray slices of every captured pack."""
    groups = []
    sizes = []
    for g in raws:
        n = len(g['d'])
        sizes.append(n)
        for k in range(0, n, group):
            groups.append(subset(g, slice(k, min(k + group, n))))
    return groups, sizes


def query_bundle(raws, group, xp, *, geometry_workers=None, refraction=False):
    """Pack one batch and remember the raw pack sizes for both scattering orders."""
    from .ray_bundle import Bundle

    if group == 1:
        # Each sightline keeps its own frame. Avoid one Python dictionary per ray.
        bundle = Bundle(raws, xp, per_ray=True, refraction=refraction, geometry_workers=geometry_workers)
        bundle.sizes = [len(g['d']) for g in raws]
    else:
        groups, sizes = query_groups(raws, group)
        bundle = Bundle(groups, xp, refraction=refraction, geometry_workers=geometry_workers)
        bundle.sizes = sizes
    return bundle


def state_bundle(s, raws, group):
    """Only device evaluation needs an explicit block partition."""
    import numpy as np
    from ..foundation.timers import stage

    if s.kernel.xp is np:
        return None
    with stage('table_bundle'):
        return query_bundle(
            raws, group, s.kernel.xp, refraction=hasattr(s, 'solar_beams'),
            geometry_workers=s.ctx.preparation.geometry_workers,
        )


def launch_query(s, field, first, bundle, table_query):
    """Launch phase 2 and collect all four components in original ray order."""
    from ..foundation.timers import stage

    with stage('table_launch', device=True):
        _, _, query = s.kernel.launch(bundle, s, field, first, QUERY, table_query=table_query)
    with stage('table_d2h', device=True):
        value = s.kernel.host(query)
    if value.shape != (sum(bundle.sizes), s.W, 4):
        raise RuntimeError('E_QUERY_SHAPE')
    return value


def evaluate_query(s, raws, field, first, group, bundle=None, *, table_query=False, intensity_out=None):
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

            if kernel.mlx.enabled:
                values = mlx_backend.query(raws, constants, packed, first, mlx=kernel.mlx)
                if values is not None:
                    return values
            return [numpy_reference.transport(g, c, packed, first, statistics=kernel.metrics) for g, c in zip(raws, constants)]
    if bundle is None:
        bundle = state_bundle(s, raws, group)
    value = launch_query(s, field, first, bundle, table_query)
    if intensity_out is not None:
        np.add(value[..., 0], value[..., 1], dtype=np.float64, out=intensity_out)
        np.add(intensity_out, value[..., 2], out=intensity_out)
        return intensity_out
    return np.split(value, np.cumsum(bundle.sizes)[:-1])
