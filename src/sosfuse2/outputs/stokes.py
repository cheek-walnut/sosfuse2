"""Export linear Stokes spectra for selected sky directions from a stored source."""

import argparse
import json
import os
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..backends import flags_env, numpy_reference
from ..precompute import host_cache
from ..solve.build import create_configured
from . import radiance_table


def meridian_pack(raw, elevation, azimuth):
    """Put the sightline on local y so the stored xx, zz and xz span the entire transverse tensor."""
    ex, ey, up = raw['target'].transpose(2, 0, 1)
    e, a = np.deg2rad(elevation)[:, None], np.deg2rad(azimuth)[:, None]
    horizontal = np.cos(a) * ex + np.sin(a) * ey
    x = np.cos(e) * up - np.sin(e) * horizontal
    d = raw['d']
    target = np.stack([x, d, np.cross(x, d)], axis=-1)
    dloc = np.broadcast_to([0., 1., 0.], d.shape)
    return dict(raw, target=target, dloc=dloc)


def query_stokes(s, field, suns, views):
    """Return I, Q, U in (solar elevation, paired view, wavelength, component) order.

    field has the packed source.npz layout. Angles are in degrees. Each view is
    (elevation, signed azimuth from the Sun). The NumPy observer uses one frame per ray.
    """
    suns, views = np.asarray(suns, dtype=float), np.asarray(views, dtype=float)
    if suns.ndim != 1 or not suns.size or not np.isfinite(suns).all() or np.any(abs(suns) > 90):
        raise ValueError('E_STOKES_SUN: expected solar elevations in [-90, 90]')
    if (views.ndim != 2 or not len(views) or views.shape[1] != 2 or not np.isfinite(views).all()
            or np.any((views[:, 0] < 0) | (views[:, 0] > 90))):
        raise ValueError('E_STOKES_VIEW: expected sky elevations in [0, 90] and finite azimuths')
    field = np.ascontiguousarray(field, dtype='f4')
    expected = (s.geo.ns, 10 + s.kernel.K * (2 if getattr(s, 'strato', None) is not None else 1), s.W)
    if field.shape != expected:
        raise ValueError(f'E_SOURCE_SHAPE: {field.shape}')
    result = np.empty((len(suns), len(views), s.W, 3), dtype='f8')
    for i, sun in enumerate(suns):
        offset = 0
        for raw in radiance_table._capture(s, sun, *views.T, np.empty(0, 'f4')):
            rows = slice(offset, offset + len(raw['d']))
            ray = meridian_pack(raw, *views[rows].T)
            constants = s.kernel.setup(s, raw['nq'])
            first = numpy_reference.transport(ray, constants, field, first=True)
            multiple = numpy_reference.transport(ray, constants, field, first=False)
            xx, _, zz, xz = np.moveaxis(np.add(first, multiple, dtype='f8'), -1, 0)
            result[i, rows] = np.stack([xx + zz, xx - zz, 2 * xz], axis=-1) * s.solar[:, None]
            offset = rows.stop
    if not np.isfinite(result).all() or np.any(result[..., 0] < 0):
        raise ValueError('E_STOKES_RADIANCE: nonfinite Stokes component or negative intensity')
    return result


def linear_polarisation(i, q, u):
    amplitude = np.hypot(q, u)
    degree = np.divide(amplitude, i, where=i > 0, out=np.full_like(amplitude, np.nan))
    angle = np.where((i > 0) & (amplitude > 0), 0.5 * np.rad2deg(np.arctan2(u, q)), np.nan)
    return degree, angle


def export_stokes(source, prepare, out, suns, views):
    """Query one source snapshot and publish one self-describing archive at a new path."""
    if out.exists():
        raise FileExistsError(f'E_STOKES_OUTPUT_EXISTS: {out}')
    if not out.parent.is_dir():
        raise NotADirectoryError(f'E_STOKES_OUTPUT_DIR: {out.parent}')
    with source.open('rb') as snapshot:
        with np.load(snapshot, allow_pickle=False) as saved:
            try:
                record = json.loads(str(saved['source_contract']))
                state, backend, settings = record['state'], record['backend'], record['settings']
                reduced = settings['nr'] == 4
                physics = json.loads(str(saved['physics']))
                wl = saved['wavelength_nm']
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError('E_STOKES_SOURCE: invalid stored source metadata') from exc
        if backend not in ('cupy', 'numpy'):
            raise ValueError('E_STOKES_SOURCE_BACKEND: expected cupy or numpy')
        snapshot.seek(0)
        cfg = radiance_table.restored_settings(snapshot, state, reduced, backend)
        snapshot.seek(0)
        if cfg is None:
            s, _, legacy = radiance_table.build_solver(state, prepare, reduced, 'numpy')
            field = radiance_table.load_source(snapshot, s, wl, settings=legacy, backend=backend)
            values = query_stokes(s, field, suns, views)
        else:
            create = partial(create_configured, geometry_cache=host_cache.default_root())
            chunks = radiance_table.source_chunks(snapshot, state, cfg, prepare, backend, 'numpy', create)
            parts = [query_stokes(s, field, suns, views)[:, :, :len(chunk)] for s, field, chunk, _, _ in chunks]
            values = np.concatenate(parts, axis=2)
    i, q, u = np.moveaxis(values, -1, 0)
    degree, angle = linear_polarisation(i, q, u)
    from ..solve.configuration import refraction_metadata

    meta = dict(
        **refraction_metadata(settings),
        axes=['solar_elevation_deg', 'view', 'wavelength_nm'],
        view_coordinates=['view_elevation_deg', 'relative_azimuth_deg'], units=radiance_table.UNITS,
        state=state, settings=settings, physics=physics, source_backend=backend, observer_backend='numpy',
        reference='x points toward increasing view elevation at the supplied azimuth, including at zenith. '
                  'z = x cross the observer-to-sky direction. Q = Jxx - Jzz, U = 2 Jxz.',
        angle='AoLP_deg = atan2(U,Q)/2 from x toward z, modulo 180 degrees. NaN at zero I or zero linear amplitude.',
        degree='DoLP = hypot(Q,U)/I, dimensionless and unclipped. NaN at zero I.',
        scattering='First plus multiple scattering. Rayleigh transports linear polarisation at every order '
                   'with a fixed depolarisation factor of 0.03. Tropospheric and stratospheric aerosols fully '
                   'depolarise. Lambertian reflection is unpolarised. Circular polarisation V is not modelled.',
    )
    el, az = np.asarray(views).T
    with TemporaryDirectory(dir=out.parent) as staging:
        archive = Path(staging) / 'stokes.npz'
        with archive.open('xb') as tmp:
            np.savez_compressed(tmp, I=i, Q=q, U=u, DoLP=degree, AoLP_deg=angle, wavelength_nm=wl,
                                solar_elevation_deg=suns, view_elevation_deg=el, relative_azimuth_deg=az,
                                units=radiance_table.UNITS, meta=json.dumps(meta, allow_nan=False))
        os.link(archive, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='source.npz from run_state')
    parser.add_argument('--prepare', type=Path, required=True, help='solver scratch directory')
    parser.add_argument('--out', type=Path, required=True, help='new output archive')
    parser.add_argument('--sun', nargs='+', type=float, required=True, help='solar elevations in degrees')
    parser.add_argument('--view', nargs=2, type=float, action='append', required=True, metavar=('EL', 'AZ'),
                        help='sky elevation and relative azimuth in degrees (repeat for more sightlines)')
    flags_env.add_run_options(parser)
    args = parser.parse_args()
    with flags_env.run_options_environment(args, os.environ):
        if os.environ.get('STRATO_ATTACH_CACHE', '').strip().lower() == 'off':
            os.environ.pop('STRATO_ATTACH_CACHE')
        export_stokes(args.source, args.prepare, args.out, args.sun, args.view)


if __name__ == '__main__':
    main()
