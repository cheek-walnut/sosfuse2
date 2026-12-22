"""Transport endpoints shared by cells, fixed observers and meridian-frame Stokes queries."""

from types import SimpleNamespace

import numpy as np
import pytest

from sosfuse2.outputs.stokes import cell_bundle
from sosfuse2.solve.bundle_queries import query_groups, launch_query, query_bundle
from sosfuse2.solve.ray_bundle import Bundle


def rays(seed, width, n=5):
    rng = np.random.default_rng(seed)
    steps = rng.random((n, width))
    steps[0] = 0
    steps[1, :3] = [1e-12, 0, 1.]
    edges = np.column_stack([np.zeros(n), np.cumsum(steps, axis=1)])
    return dict(
        p=np.broadcast_to([6372., 0., 0.], (n, 3)), d=rng.normal(size=(n, 3)),
        target=rng.normal(size=(n, 3, 3)), weight=rng.random(n),
        edges=edges, lower=rng.random((n, width)) > 0.5, nq=8,
        end_index=rng.integers(0, 3, size=n), end_fraction=rng.random(n),
        end_columns=rng.random((n, 5)), hits_ground=rng.random(n) > 0.5,
    )


def assert_same_bundle(actual, reference):
    assert (actual.cells, actual.rays, actual.nq, actual.bytes) == (
        reference.cells, reference.rays, reference.nq, reference.bytes,
    )
    assert actual.arrays.keys() == reference.arrays.keys()
    for key, values in reference.arrays.items():
        np.testing.assert_array_equal(actual.arrays[key], values, err_msg=key, strict=True)
    assert actual.refraction_edges[0] is actual.arrays['edge_off']
    assert actual.refraction_edges[1] is actual.arrays['edges']


@pytest.mark.parametrize('group', [1, 2, 32])
def test_mixed_width_packs_match_individual_rays(group):
    raw = [rays(0, 8), rays(1, 8, 3), rays(2, 4), rays(3, 16)]
    raw[0]['curved_view'] = True
    groups, sizes = query_groups(raw, group)
    reference = Bundle(groups, loop=True, refraction=True, geometry_workers=None)
    bundle = query_bundle(raw, group, np, refraction=True, geometry_workers=None)
    assert bundle.curved_view and bundle.sizes == sizes
    assert_same_bundle(bundle, reference)
    np.testing.assert_array_equal(bundle.arrays['edges'][:4], [0., 0., 1e-12, 1 + 1e-12])
    if group == 1:
        from sosfuse2.precompute.preparation_settings import Preparation

        solver = SimpleNamespace(kernel=SimpleNamespace(xp=np), solar_beams={}, ctx=SimpleNamespace(preparation=Preparation()))
        stokes = cell_bundle(solver, raw)
        assert_same_bundle(stokes, reference)
        np.testing.assert_array_equal(stokes.arrays['targets'], np.concatenate([g['target'] for g in raw]))


def test_each_cell_has_one_origin_but_sightlines_can_differ():
    raw = rays(4, 8)
    raw['p'] = raw['p'].copy()
    raw['p'][2, 1] = 2.
    with pytest.raises(ValueError, match='E_START'):
        Bundle([raw], geometry_workers=None)
    bundle = query_bundle([raw], 1, np, geometry_workers=None)
    np.testing.assert_array_equal(bundle.arrays['starts'], raw['p'])
    for group in (1, 32):
        with pytest.raises(ValueError, match='E_QUADRATURE'):
            query_bundle([raw, dict(raw, nq=4)], group, np, geometry_workers=None)


def test_lower_flag_does_not_wrap_and_packs_only_positive_intervals():
    raw = rays(5, 17)
    raw['lower'][:] = True
    with pytest.raises(OverflowError, match='E_LOWER_BITS'):
        Bundle([raw], geometry_workers=None)
    raw['edges'][:, -1] = raw['edges'][:, -2]
    assert Bundle([raw], geometry_workers=None).arrays['lower'][-1] == 65535


def test_query_requires_all_components_and_rays():
    result = np.zeros((3, 1, 4), 'f4')
    bundle = query_bundle([rays(6, 4, 3)], 1, np, geometry_workers=None)

    def launch(b, s, field, first, phase, *, table_query):
        assert b is bundle and first and phase == 2 and table_query
        return None, None, result

    solver = SimpleNamespace(kernel=SimpleNamespace(launch=launch, host=np.asarray), W=1)
    assert launch_query(solver, None, True, bundle, True) is result
    for shape in ((2, 1, 4), (3, 1, 3), (3, 2, 4)):
        result = np.empty(shape, 'f4')
        with pytest.raises(RuntimeError, match='E_QUERY_SHAPE'):
            launch_query(solver, None, True, bundle, True)
