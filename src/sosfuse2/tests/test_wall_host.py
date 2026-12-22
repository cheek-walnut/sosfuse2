"""r11 host port: NOPREFIX geometry parity."""

import itertools
from sosfuse2.atmosphere.column_settings import ColumnSettings
import unittest
from unittest.mock import patch

import numpy as np
from sosfuse2.checks.numerical_checks import assert_equivalent
from sosfuse2.atmosphere import stratosphere


class WallHost(unittest.TestCase):
    def test_noprefix_real_geometry(self):
        from sosfuse2.checks.testkit import sun_scope

        old = sun_scope()
        profile = stratosphere.profile_config({})
        rng = np.random.default_rng(17)
        for height, n in itertools.product((0.0, 0.1, 10.0, 21.0, 25.0, 40.0, 79.0), (24, 32)):
            d = rng.normal(size=(65, 3))
            d /= np.linalg.norm(d, axis=1)[:, None]
            d[:5] = [[0, 0, 1], [0, 0, -1], [1, 0, 0], [1, 0, 1e-10], [1, 0, -1e-10]]
            p = np.broadcast_to([0.0, 0.0, 6371.0 + height], d.shape)
            with patch.object(old, 'columns', ColumnSettings(strato_walk='segments')):
                expected = stratosphere.columns(p, d, old, profile, n)
            with patch.object(old, 'columns', ColumnSettings(strato_walk='nodes')):
                with patch.object(
                    old, 'geometry_segments', side_effect=AssertionError('unused optical prefix evaluated')
                ):
                    actual = stratosphere.columns(p, d, old, profile, n)
            assert_equivalent(actual, expected, rtol=1e-3)


if __name__ == '__main__':
    unittest.main(verbosity=2)
