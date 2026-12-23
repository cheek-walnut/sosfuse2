"""Reduce a spectral radiance table to four channels: CIE XYZ and scotopic luminance.

python -m sosfuse2 xyz_table table.npz xyz.npz

The metadata beside the table (meta.json, or <name>.meta.json) gives the spectral bands. The result holds `xyzs`
(solar elevation, view elevation, relative azimuth, channel) as float32, `channels` (X, Y, Z, S), the three angle axes
of the table and `units`. Y is photopic luminance and S scotopic luminance, both in cd m^-2.
"""

import argparse
from pathlib import Path

import numpy as np

from ..atmosphere import spectral
from ..foundation.atomic_io import atomic_output
from .quantized_table import table_meta
from .table_files import TABLE_AXES, read_table

CHANNELS = ('X', 'Y', 'Z', 'S')
UNITS = 'cd m^-2'


def save(table_npz, out_path):
    """Write the four-channel table and return it."""
    axes, radiance = read_table(table_npz)
    weights, _ = spectral.table_weights(spectral.table_block(table_meta(table_npz)), axes[3])
    xyzs = (radiance @ weights).astype('f4')
    with atomic_output(Path(out_path)) as stream:
        np.savez(stream, xyzs=xyzs, channels=np.array(CHANNELS), units=np.array(UNITS), **dict(zip(TABLE_AXES[:3], axes)))
    return xyzs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('table', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args(argv)
    if a.out.resolve() == a.table.resolve():
        p.error('output must differ from the input table')
    print(a.out, save(a.table, a.out).shape)


if __name__ == '__main__':
    main()
