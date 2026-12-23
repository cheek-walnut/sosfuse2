"""Four-channel table: values, axes and units against the spectral weights."""

import json

import numpy as np

from sosfuse2.atmosphere import spectral
from sosfuse2.outputs import table_files, xyz_table


def test_channels_match_spectral_weights(tmp_path):
    centres = (spectral.LEGACY_EDGES[1:] + spectral.LEGACY_EDGES[:-1]) / 2
    axes = np.array([0.0, -6.0]), np.array([89.55, 45.0, 0.45]), np.array([0.5, 179.5])
    radiance = np.random.default_rng(3).uniform(1e-9, 1e-2, (2, 3, 2, 15)).astype('f4')
    table_files.save_table(tmp_path / 'table.npz', radiance, centres, *axes)
    (tmp_path / 'meta.json').write_text(json.dumps({}))

    xyz_table.main([str(tmp_path / 'table.npz'), str(tmp_path / 'xyz.npz')])

    weights, _ = spectral.table_weights(None, centres)
    with np.load(tmp_path / 'xyz.npz', allow_pickle=False) as saved:
        np.testing.assert_allclose(saved['xyzs'], np.einsum('...w,wc->...c', radiance.astype('f8'), weights), rtol=1e-5)
        assert saved['channels'].tolist() == ['X', 'Y', 'Z', 'S'] and saved['units'].item() == 'cd m^-2'
        for name, axis in zip(table_files.TABLE_AXES, axes):
            np.testing.assert_allclose(saved[name], axis, rtol=1e-6)
