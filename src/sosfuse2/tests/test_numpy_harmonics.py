"""Check transport contractions independently of the production cache and vectorized degree loop."""

import numpy as np
import pytest

from sosfuse2.backends import arithmetic
from sosfuse2.backends.numpy_harmonics import CornerHarmonics
from sosfuse2.foundation.harmonics import count
from sosfuse2.solve.sh_sidecar import sh_aux


def scalar_orders(source, Y, cm, degree):
    """One cell and ray. Add each degree to its own order, then run the shuffle tree."""
    partial = np.zeros((33, source.shape[1]), 'f4')
    k = 0
    for ell in range(degree + 1):
        for m in range(ell + 1):
            partial[m] += Y[k] * source[k]
            k += 1
    lanes = partial * cm[:, None]
    lanes[0] += lanes[32]
    for stride in (16, 8, 4, 2, 1):
        old = lanes.copy()
        for lane in range(32 - stride):
            lanes[lane] = old[lane] + old[lane + stride]
    return lanes[0]


@pytest.mark.parametrize(('degree', 'width', 'layout'), [(16, 1, 'field'), (24, 15, 'sidecar'), (32, 15, 'combined')])
def test_corner_moves_and_direction_changes(degree, width, layout):
    """A horizontal move reuses two corners. A curved ray invalidates all four."""
    rng = np.random.default_rng(1024)
    c = dict(
        L=degree, W=width, chi=np.arange(3), ha=np.array([.5, .9], 'f4'),
        strato_density=np.array([.6, .2], 'f4'), strato_ext=np.zeros(width, 'f4'),
        sh_combine=layout == 'combined',
    )
    modes = count(degree)
    field = rng.normal(size=(6, 10 + 2 * modes, width)).astype('f4')
    field[:, :10] = np.nan  # tensor coefficients must never appear in the SH sum
    tropo = field[:, 10 : 10 + modes].copy()
    strato = field[:, 10 + modes :]
    sidecar = None
    if layout == 'sidecar':
        sidecar = sh_aux(field, L=degree)
        sidecar[:, :, modes:] = np.nan
        field[:, 10 : 10 + modes] = np.nan
    cache = CornerHarmonics(2, c, field, sidecar)
    statistics = dict(corner_aliases=0, angular_pairs=0)
    Y = rng.normal(size=(2, modes)).astype('f4')
    q = dict(
        cells=np.array([[0, 1, 3, 4], [1, 2, 4, 5]]), valid=np.array([True, True]), ir=np.zeros(2, 'i4'),
        cm=arithmetic.cosine(np.array([.2, -.7], 'f4')),
    )

    def check(aliases, pairs):
        cache.prepare(q, statistics)
        for corner in range(4):
            a, b = cache.evaluate(q, corner, Y, c, statistics)
            row = corner // 2
            ha, hs = c['ha'][row], c['strato_density'][row]
            for ray in np.flatnonzero(q['valid']):
                cell = q['cells'][ray, corner]
                args = Y[ray], q['cm'][ray], degree
                if layout == 'combined':
                    weighted = tropo[cell] * ha + strato[cell] * hs
                    np.testing.assert_array_equal(a[ray], scalar_orders(weighted, *args))
                    assert b is None
                else:
                    np.testing.assert_array_equal(a[ray], scalar_orders(tropo[cell], *args) * ha)
                    np.testing.assert_array_equal(b[ray], scalar_orders(strato[cell], *args) * hs)
        assert statistics == dict(corner_aliases=aliases, angular_pairs=pairs)

    check(0, 8)
    q['cells'] = q['cells'][::-1].copy()
    q['valid'][1] = False
    check(2, 10)
    q['valid'][1] = True
    check(4, 12)
    q['target'] = np.eye(3)
    Y *= -1
    check(4, 20)


def test_warp_sum_preserves_input_and_right_hand_axes():
    rng = np.random.default_rng(78)
    x = rng.normal(size=(2, 33, 3, 15)).astype('f4')
    before = x.copy()
    result = arithmetic.warp_sum(x)
    np.testing.assert_array_equal(x, before)
    assert result.shape == (2, 3, 15)
    np.testing.assert_allclose(result, x.sum(axis=1, dtype='f8'), atol=3e-6, rtol=1e-6)


def test_flush_to_zero_restores_the_callers_mode_after_an_exception():
    def half_minimum():
        x = np.full(64, arithmetic.TRACE_MIN, 'f4')
        return (x * np.float32(.5)).view('u4')

    before = half_minimum()
    with pytest.raises(ValueError, match='test interruption'):
        with arithmetic.flush_to_zero():
            with arithmetic.flush_to_zero():
                assert not half_minimum().any()
            assert not half_minimum().any()
            raise ValueError('test interruption')
    np.testing.assert_array_equal(half_minimum(), before)
