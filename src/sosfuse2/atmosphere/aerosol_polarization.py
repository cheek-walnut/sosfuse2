"""Scattering of linearly polarized light by the packaged Mie aerosols (opt-in; the default depolarizes).

The settings key "polarization_model": "preserving" (command line: --polarization-model preserving) enables it.
Single scattering of the direct sun uses the full P12. Every other scattering couples I, E and B at degrees 2 to 4
(foundation/spin2.py). V and P34 are not modelled. Each layer loads one table written by
asset_tools/generate_aerosol_polarization.py and checks that it belongs to the scalar table the layer has loaded.
"""

import hashlib
import json
import math
from typing import Any

import numpy as np

from ..foundation import paths, spin2
from . import strato_options, stratosphere, tropo_mie

MODEL = 'preserving'
TABLES = {
    'troposphere': paths.ASSETS / 'tropo_rural_sf79_rh70_polarization.json',
    'stratosphere': paths.ASSETS / 'strato_sulfate_rg0.08_sg1.6_n1.43_polarization.json',
}
COEFFICIENTS = ('beta', 'alpha_e', 'alpha_b')


def enabled(settings):
    return settings.get('polarization_model') == MODEL


def _scatters(state):
    p = state.get('parameters', {})
    return p.get('aod550', 0) != 0 and p.get('ssa', 0) != 0


def layers(state):
    """Names of the layers whose table a state needs. Raises for an aerosol without a polarization table."""
    names = []
    if tropo_mie.config(state) is not None:
        if tropo_mie.table_path(tropo_mie.config(state)).resolve() != tropo_mie.DEFAULT.resolve():
            raise ValueError('E_POL_ASSET: polarized aerosols need the packaged tropospheric optics table')
        names.append('troposphere')
    elif _scatters(state):
        raise ValueError(
            'E_POL_PHASE: polarized aerosols need a Mie troposphere (troposphere_phase with model "mie"); '
            'the Henyey-Greenstein phase function has no scattering matrix'
        )
    if strato_options.tau_of(state) > 0:
        if stratosphere.table_path(state).resolve() != stratosphere.DEFAULT.resolve():
            raise ValueError('E_POL_ASSET: polarized aerosols need the packaged stratospheric optics table')
        names.append('stratosphere')
    return names


def asset_hashes(state):
    """Package-relative name and SHA-256 of every polarization table the state reads."""
    return {paths.rel(TABLES[name]): hashlib.sha256(TABLES[name].read_bytes()).hexdigest() for name in layers(state)}


def load_table(name, scalar_sha256):
    raw = TABLES[name].read_bytes()
    table = json.loads(raw)
    if table['scalar_sha256'] != scalar_sha256:
        raise ValueError(f'E_POL_ASSET: {TABLES[name].name} was made for another scalar table')
    rows = table['rows']
    arrays = {key: np.array([row[key] for row in rows], float) for key in (*COEFFICIENTS, 'p12')}
    wavelengths, theta = (np.array(table[key], float) for key in ('wavelengths_nm', 'theta_deg'))
    if arrays['p12'].shape != (len(wavelengths), len(theta)) or not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError(f'E_POL_ASSET: {TABLES[name].name}')
    return dict(arrays, wavelengths_nm=wavelengths, theta_deg=theta, sha256=hashlib.sha256(raw).hexdigest())


def _in_wavelength(wanted, grid, rows):
    """Linear interpolation, as for the scalar phase functions."""
    j = np.searchsorted(grid, wanted, side='right').clip(1, len(grid) - 1)
    f = ((wanted - grid[j - 1]) / (grid[j] - grid[j - 1]))[:, None]
    return rows[j - 1] * (1 - f) + rows[j] * f


def layer_optics(name, scalar_sha256, wavelengths_nm):
    """Coefficients [degree - 2, wavelength], and P12 per steradian [angle, wavelength] at the angles of the table.

    P12 changes sign, so it is linear in angle where P11 is log-linear. It keeps the angles of the table: the uniform
    cosine grid of the scalar phase functions has no node between 179.1 and 180 degrees, where P12 can change sign."""
    table = load_table(name, scalar_sha256)
    wanted, grid = np.asarray(wavelengths_nm, float), table['wavelengths_nm']
    optics = {key: _in_wavelength(wanted, grid, table[key]).T for key in COEFFICIENTS}
    return dict(optics, p12=_in_wavelength(wanted, grid, table['p12']).T / (4 * math.pi),
                angles=np.deg2rad(table['theta_deg']), sha256=table['sha256'])


def _depolarizing_layer(waves):
    zero, angles = np.zeros((spin2.MAX_DEGREE - 1, waves)), np.array([0, math.pi])
    return dict({key: zero for key in COEFFICIENTS}, p12=np.zeros((2, waves)), angles=angles, sha256=None)


def attach(s, settings):
    """Set s.aerosol_polarization once the scalar layers are attached: one entry per source plane, or None."""
    s.aerosol_polarization = None
    if not enabled(settings):
        return None
    names = layers(s.fuse_state)
    planes: list[dict[str, Any]] = [
        layer_optics('troposphere', s.tropo['meta']['optics_sha256'], s.wl)
        if 'troposphere' in names else _depolarizing_layer(s.W)
    ]
    if 'stratosphere' in names:
        planes.append(layer_optics('stratosphere', s.strato['meta']['optics_sha256'], s.wl))
        s.strato['meta'].update(
            polarization='linear, degrees 2 to 4; full P12 for direct sunlight',
            source_stride=s.strato['meta']['source_stride'] + spin2.MODE_COUNT * len(planes),
        )
    # Both packaged tables have the same angles. A layer that does not scatter takes those of the other one.
    angles = max((plane['angles'] for plane in planes), key=len)
    for plane in planes:
        if plane['sha256'] is None:
            plane['p12'] = np.zeros((len(angles), s.W))
        elif not np.array_equal(plane['angles'], angles):
            raise ValueError('E_POL_ASSET: the two polarization tables have different angles')
    s.aerosol_polarization = dict(
        {key: np.stack([plane[key] for plane in planes]).astype('f4') for key in (*COEFFICIENTS, 'p12')},
        angles=angles.astype('f4'),
        meta=dict(model=MODEL, tables={name: paths.rel(TABLES[name]) for name in names},
                  sha256={name: plane['sha256'] for name, plane in zip(('troposphere', 'stratosphere'), planes)
                          if name in names}),
    )
    return s.aerosol_polarization
