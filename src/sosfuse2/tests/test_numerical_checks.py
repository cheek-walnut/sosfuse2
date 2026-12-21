"""The equivalence helper of the tests: a relative tolerance plus an absolute floor of 1e-12 of the largest value."""

import numpy as np
import pytest

from sosfuse2.checks.numerical_checks import assert_equivalent, within_tol


def test_rounding_noise_below_the_floor_is_accepted():
    expected = np.array([2e-4, 0.0, 1e-20])
    actual = np.array([2e-4, 1e-17, 3e-20])  # floor = 1e-12 x 2e-4 = 2e-16
    assert_equivalent(actual, expected)
    assert within_tol(actual, expected)


def test_a_difference_above_the_floor_fails():
    expected = np.array([1.0, 0.0])
    with pytest.raises(AssertionError):
        assert_equivalent(np.array([1.0, 1e-10]), expected)  # floor = 1e-12
    assert not within_tol(np.array([1.0, 1e-10]), expected)
    assert not within_tol(np.array([1.0 + 1e-5, 0.0]), expected)  # relative tolerance 1e-6


def test_shape_dtype_and_nan_differences_fail():
    expected = np.ones(3, 'f8')
    for actual in (np.ones(4, 'f8'), np.ones(3, 'f4'), np.array([1.0, np.nan, 1.0])):
        assert not within_tol(actual, expected)
    assert within_tol(expected.copy(), expected)


def test_shape_and_dtype_count_under_optimized_python():
    import subprocess
    import sys

    from sosfuse2.foundation import paths

    code = ('import numpy as np; from sosfuse2.checks.numerical_checks import within_tol as w; a = np.ones(3); '
            "print(w(a, a), w(a, a.astype('f4')), w(a, 1.0))")
    out = subprocess.run([sys.executable, '-B', '-O', '-c', code], env=paths.child_env(), capture_output=True, text=True, check=True)
    assert out.stdout.split() == ['True', 'False', 'False']
