"""Fixed separable optical components; stratospheric aerosol is a separate field.

CUDA's compile-time NCOMP is checked against this order by test_optical_components.
B2 uses Bodhaine Rayleigh and the NO2/O4 cross sections on those columns.

Physics identity of a product (table meta, spectral block, source.npz, q16 header):
- physics() is what this code writes.
- A product without the field was written before B2 and reads as LEGACY: it is
  read on its own, never refused for the missing field.
- Combining products (table + weights, a source with this solver, merges, comparisons) needs one identity:
  check_same refuses legacy with current as E_PHYSICS_MIXED.
- A declared value this code does not know is E_PHYSICS_UNKNOWN.
"""

import copy
from contextlib import contextmanager
from contextvars import ContextVar
import math
import re

import numpy as np

from ..foundation import paths
from ..foundation.content_identity import raw_sha, state_identity

COMPONENTS = ('air', 'tropo_aerosol', 'o3', 'no2', 'o4')
NCOMP = len(COMPONENTS)
MOLECULAR_COLUMNS = (0, 2, 3, 4)

# KSPLIT stores one unit-basis wave per slot, with a separate control header.
STRATO_COLUMN_SLOT = NCOMP
SINV_F = STRATO_COLUMN_SLOT + 1
COLUMN_VALUE_DTYPE = np.dtype('f4')
_COLUMN_HEADER_BYTES = 16 * 4

LEGACY = dict(rayleigh='lambda4_v0', minor_absorbers='off')
S1_REFERENCE = dict(rayleigh='lambda4_v0', components=list(COMPONENTS), minor_absorbers='off', fixture='s1_reference')
_REFERENCE = ContextVar('sosfuse2_s1_reference', default=False)


def column_record_bytes(points):
    """Byte offset of row `points`, also the size of a buffer holding that many rows."""
    return _COLUMN_HEADER_BYTES + int(points) * SINV_F * COLUMN_VALUE_DTYPE.itemsize


def allocate_column_records(xp, points):
    """Allocate contiguous records and initialize the two integer views of their header."""
    storage = xp.empty(column_record_bytes(points), dtype='u1')
    header = storage[:column_record_bytes(0)]
    hdr64 = header.view('i8')
    hdr64.fill(0)
    return storage.view(COLUMN_VALUE_DTYPE), header.view('i4'), hdr64


def column_record_chunk(buf, first, count):
    """Flat view of just the requested rows for a chunk dump."""
    data = buf.view('u1')[column_record_bytes(first) : column_record_bytes(first + count)]
    return data.view(COLUMN_VALUE_DTYPE)


@contextmanager
def _s1_reference():
    """Private in-process test or reference fixture; never a production environment switch."""
    token = _REFERENCE.set(True)
    try:
        yield
    finally:
        _REFERENCE.reset(token)


def reference_active():
    return _REFERENCE.get()


def production_only():
    if reference_active():
        raise ValueError('E_PHYSICS_REFERENCE: s1_reference is only for test or reference fixtures')


def _b2(o4_sha):
    from .minor_absorbers import CIA_SHA, RULES_VERSION, load

    return dict(
        rayleigh='bodhaine_iprt450air_vac_v1',
        phase_depolarization=0.03,
        components=list(COMPONENTS),
        minor_absorbers=dict(
            no2=dict(asset_sha256=load('no2')['sha256'], temperature_K=220),
            o4=dict(source_sha256=CIA_SHA, rules_version=RULES_VERSION, asset_sha256=o4_sha),
            o4_density=dict(o2_vmr=0.20946, shape='q^2', n0_rule='usstd76 asset; exp8 2.5469e25; external explicit'),
            no2_normalization='maximum=1, coefficient divided by actual H_f_km',
        ),
    )


def physics():
    if reference_active():
        return copy.deepcopy(S1_REFERENCE)
    from .minor_absorbers import hashes

    return _b2(hashes()['o4'])


def identity(value):
    """The physics identity a product declares: None (no field) = LEGACY; otherwise one this code knows."""
    if value is None:
        return dict(LEGACY)
    if isinstance(value, dict):
        if value == LEGACY or value == S1_REFERENCE:
            return copy.deepcopy(value)
        try:
            from .minor_absorbers import canonical_hashes

            value = copy.deepcopy(value)
            minors = value['minor_absorbers']
            for kind, digest in canonical_hashes({k: minors[k]['asset_sha256'] for k in ('no2', 'o4')}).items():
                minors[kind]['asset_sha256'] = digest
            sha = value['minor_absorbers']['o4']['asset_sha256']
            if (sha is None or isinstance(sha, str) and re.fullmatch('[0-9a-f]{64}', sha)) and value == _b2(sha):
                return copy.deepcopy(value)
        except (KeyError, TypeError):
            pass
    raise ValueError(f'E_PHYSICS_UNKNOWN: unknown optical physics identity {value!r}')


def check_physics(value):
    """Reading one product on its own: any known identity, legacy included. Returns the identity."""
    return identity(value)


def check_same(*values, what='products'):
    """Combining products: all must have one identity (missing = LEGACY). Returns it."""
    ids = [identity(v) for v in values]
    if any(i != ids[0] for i in ids[1:]):
        raise ValueError(f'E_PHYSICS_MIXED: {what} of different optical physics {ids}')
    return ids[0]


def check_current(value, what='product'):
    """A product used together with this code (a source re-queried by this solver): its identity must be physics()."""
    return check_same(value, physics(), what=f'{what} and this code')


def no2_du(state):
    value = state.get('parameters', {}).get('no2_du', 0.207)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError('E_NO2_DU: finite non-negative no2_du required')
    return float(value)


def o4_enabled(state):
    value = state.get('parameters', {}).get('o4', True)
    if type(value) is not bool:
        raise ValueError('E_O4_SWITCH: o4 must be a bool')
    return value


def optics_state(state, optics=None):
    """Resolved optical amounts, separate from shape/cache identities."""
    if optics is None:
        from .density import build

        optics = build(state)
    return dict(no2_du=no2_du(state), o4=o4_enabled(state), n0=optics['meta']['o4']['n0'])


def optics_table_hashes(state, *, external_only=False, solver=None):
    """File digests of active optical tables, optionally from the bytes a solver loaded."""
    from . import stratosphere, tropo_mie

    tables = []
    if stratosphere.tau_of(state) > 0:
        tables.append(('stratosphere', 'strato', stratosphere.table_path(state)))
    block = tropo_mie.config(state)
    if block is not None:
        tables.append(('troposphere', 'tropo', tropo_mie.table_path(block)))
    hashes = {}
    for layer, attr, path in tables:
        if path.is_relative_to(paths.PKG) and path.resolve().is_relative_to(paths.PKG):
            if external_only:
                continue
            key = paths.rel(path)
        else:
            key = f'external/{layer}/{path.name}'
        if solver is None:
            try:
                hashes[key] = raw_sha(path)
            except OSError as exc:
                raise ValueError(f'E_OPTICS_TABLE_READ: cannot read {key} ({type(exc).__name__})') from exc
        else:
            optics = getattr(solver, attr, None)
            if optics is None:
                raise ValueError(f'E_SOURCE_OPTICS: solver has no optics for {key}')
            hashes[key] = optics['meta']['optics_sha256']
    return hashes


def external_optics_manifest(hashes):
    prefixes = ('external/stratosphere/', 'external/troposphere/')
    return {key: digest for key, digest in hashes.items() if key.startswith(prefixes)}


def check_external_optics(recorded, current):
    if not isinstance(recorded, dict) or recorded.keys() != current.keys():
        raise ValueError('E_SOURCE_OPTICS: external optics digest list missing or different. Solve the source again.')
    for key, digest in current.items():
        if recorded[key] != digest:
            raise ValueError(f'E_SOURCE_OPTICS: digest differs for {key}. Solve the source again.')


def canonical_state(state):
    """The state as records and signatures carry it: state_identity (no note or label keys) with the
    resolved density options and NO2 and O4 amounts filled in."""
    from .density import layers, options

    result = state_identity(state)
    result['density'] = dict(result.get('density', {}), **options(state))
    profile = result['density'].get('external_profile')
    if isinstance(profile, dict) and profile.get('kind') == 'layers' and 'absorption_km_inv' in profile:
        if 'absorption_km_inv' not in layers(result):
            profile.pop('absorption_km_inv')
            profile.pop('absorption_wavelength_nm')
    result.setdefault('parameters', {}).update(no2_du=no2_du(state), o4=o4_enabled(state))
    return result


def check_optics(*values):
    """Same-state source reuse/merge/resume must retain all resolved amounts."""
    for value in values:
        if not isinstance(value, dict) or set(value) != {'no2_du', 'o4', 'n0'}:
            raise ValueError('E_OPTICS_STATE_MIXED: missing or incomplete optics_state')
        no2_du(dict(parameters=value))
        o4_enabled(dict(parameters=value))
        n0 = value['n0']
        if n0 is not None and (
            isinstance(n0, bool) or not isinstance(n0, (int, float)) or not math.isfinite(n0) or n0 <= 0
        ):
            raise ValueError('E_OPTICS_STATE_MIXED: invalid n0')
        if value['o4'] and n0 is None:
            raise ValueError('E_OPTICS_STATE_MIXED: enabled O4 needs n0')
    if any(value != values[0] for value in values[1:]):
        raise ValueError('E_OPTICS_STATE_MIXED: optical amounts differ')
    return copy.deepcopy(values[0])


def check_same_state(*metas):
    """Combining same-state products, including unsigned derived tables."""
    result = check_same(*(meta.get('physics') for meta in metas))
    if result != LEGACY:
        check_optics(*(meta.get('optics_state') for meta in metas))
    return result
