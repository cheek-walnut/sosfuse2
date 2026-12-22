"""Radiance table files: the table archive, its metadata record and the first-order side file."""

import json
import zipfile
import zlib
from pathlib import Path

import numpy as np

from ..foundation.atomic_io import atomic_output, write_json

UNITS = 'W m^-2 sr^-1 nm^-1'
TABLE_AXES = ('solar_elevation_deg', 'view_elevation_deg', 'relative_azimuth_deg', 'wavelength_nm')


def table_arrays(table, wl, hs, el, az):
    """The five numeric arrays shared by saved tables and the offline walkthrough."""
    return dict(
        radiance=table,
        wavelength_nm=wl.astype('f4'),
        solar_elevation_deg=hs.astype('f4'),
        view_elevation_deg=el.astype('f4'),
        relative_azimuth_deg=az.astype('f4'),
    )


def save_table(path, table, wl, hs, el, az, *, compressed=True):
    """Store one radiance table. Run archives defer compression to the packer."""
    from sosfuse2.foundation.timers import stage

    save = np.savez_compressed if compressed else np.savez
    with stage('table_save'), atomic_output(path) as stream:
        save(stream, **table_arrays(table, wl, hs, el, az), units=np.array(UNITS))


def read_table(path):
    with np.load(path, allow_pickle=False) as archive:
        axes = tuple(archive[k] for k in TABLE_AXES)
        radiance = archive['radiance']
        if (
            any(
                axis.ndim != 1 or not axis.size or axis.dtype.kind not in 'fiu' or not np.isfinite(axis).all()
                for axis in axes
            )
            or radiance.shape != tuple(len(axis) for axis in axes)
            or radiance.dtype != np.dtype('f4')
            or not np.isfinite(radiance).all()
            or archive['units'].item() != UNITS
        ):
            raise ValueError('E_TABLE_ARRAY: invalid axes, radiance or units')
        return axes, radiance


def table_meta_path(path):
    path = Path(path)
    return path.with_name('meta.json' if path.name == 'table.npz' else path.name + '.meta.json')


def mark_incomplete(table):
    meta_path = table_meta_path(table)
    if not (meta_path.exists() or table.exists()):
        return
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    meta['complete'] = False
    write_json(meta_path, meta)


def exports_first_order(meta):
    settings = meta.get('settings')
    return bool(settings.get('export_first_order')) if settings is not None else False


def save_first_order(out, parts, wl, hs, el, az, *, filename='first_order.npz'):
    """Save the observed first-order term, including direct-ground reflection, with the table axes."""
    table = np.concatenate(parts, axis=-1)
    save_table(Path(out) / filename, table, wl, hs, el, az)
    return dict(
        first_order=dict(file=filename, shape=list(table.shape), dtype='float32', includes_ground_reflection=True)
    )


def first_order_complete(out, meta=None, *, first_path=None):
    """Check the stored first-order array, axes and units before reusing an export.

    Without readable metadata the export setting is unknown and the table/pack rule of the caller decides.
    """
    if meta is None:
        try:
            meta = json.loads((Path(out) / 'meta.json').read_text())
        except (OSError, ValueError):
            return True
    if not isinstance(meta, dict) or meta.get('complete') is False:
        return False
    try:
        exported = exports_first_order(meta)
    except AttributeError:
        return False
    if not exported:
        return True
    first = meta.get('first_order')
    if not isinstance(first, dict) or first.get('file') != 'first_order.npz':
        return False
    try:
        with (
            np.load(first_path or Path(out) / first['file'], allow_pickle=False) as saved,
            np.load(Path(out) / 'table.npz', allow_pickle=False) as total,
        ):
            radiance = saved['radiance']
            shape = []
            for key in ('solar_elevation_deg', 'view_elevation_deg', 'relative_azimuth_deg', 'wavelength_nm'):
                axis = saved[key]
                if axis.ndim != 1 or not np.isfinite(axis).all() or not np.array_equal(axis, total[key]):
                    return False
                shape.append(len(axis))
            return (
                radiance.shape == tuple(shape)
                and list(radiance.shape) == first.get('shape')
                and radiance.dtype == np.dtype('f4')
                and np.isfinite(radiance).all()
                and saved['units'].item() == UNITS
            )
    except (OSError, ValueError, TypeError, RuntimeError, EOFError, KeyError, zipfile.BadZipFile, zlib.error):
        return False
