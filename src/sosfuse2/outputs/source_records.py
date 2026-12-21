"""Read a saved source and reconstruct its settings for table or Stokes queries.

Check the metadata before constructing a solver. Once the solver exists,
compare the spatial grid and loaded optical assets with the same record.
"""

from dataclasses import dataclass
import json
import zipfile
import zlib

import numpy as np

from ..atmosphere.components import (
    canonical_state,
    check_current,
    check_external_optics,
    check_optics,
    optics_state,
    optics_table_hashes,
)
from ..foundation import content_identity
from ..solve.configuration import (
    check_refraction_backend,
    default_table_settings,
    effective_tol,
    kernel_settings,
    refraction_metadata,
    resolve_settings,
    validate_settings,
)


def check_source_density(record, state):
    """The density configuration a source records in its saved state (canonical_state) must be the reader's."""

    def brief(d):
        keys = ('density_profile', 'ozone_profile', 'rayleigh_column', 'profile_step_km')
        return json.dumps(
            dict({k: d[k] for k in keys if k in d}, external_profile='external_profile' in d), sort_keys=True
        )

    saved = record.get('state') if isinstance(record, dict) else None
    density = saved.get('density') if isinstance(saved, dict) else None
    if not isinstance(density, dict):
        raise ValueError('E_SOURCE_DENSITY: the source records no density configuration')
    want = canonical_state(state)['density']
    if density != want:
        raise ValueError(f'E_SOURCE_DENSITY: source {brief(density)} vs requested {brief(want)}')


class SourceArchiveError(ValueError):
    """The archive itself could not be read, before comparing its contents with the run."""


def _read_archive(path, *, members=None):
    """Load a small selection for preflight, or all arrays for the solver check."""
    try:
        with np.load(path, allow_pickle=False) as data:
            if members is None:
                return {name: data[name] for name in data.files}
            # A current record takes precedence over the old spelling. Do not
            # deserialize a second record just because a legacy member exists.
            key = 'source_record' if 'source_record' in data.files else 'source_contract'
            return {name: data[name] for name in (*members, key) if name in data.files}
    except (EOFError, zipfile.BadZipFile, zlib.error, ValueError, TypeError) as exc:
        raise SourceArchiveError(f'E_SOURCE_RECORD: unreadable source archive ({type(exc).__name__})') from exc


def read_source_record(data):
    """Prefer the current archive member even if the older one is also present."""
    key = 'source_record' if 'source_record' in data else 'source_contract'
    try:
        record = json.loads(str(data[key]))
    except KeyError as exc:
        raise ValueError('E_SOURCE_RECORD: source record missing') from exc
    except (TypeError, ValueError) as exc:
        raise ValueError('E_SOURCE_RECORD: source record unreadable') from exc
    if not isinstance(record, dict):
        raise ValueError('E_SOURCE_RECORD: expected a source record object')
    return record


@dataclass(frozen=True, slots=True)
class SourceHeader:
    """Small source members shared by density restoration, replay and output identity checks."""

    record: dict
    wavelengths: np.ndarray
    physics: dict | None = None

    @property
    def settings(self):
        return self.record['settings']


def read_source_header(path, *, include_physics=False):
    """Keep the coefficient field on disk until a solver is ready to validate it."""
    members = ('wavelength_nm', 'physics') if include_physics else ('wavelength_nm',)
    data = _read_archive(path, members=members)
    if 'wavelength_nm' not in data:
        raise ValueError('E_SOURCE_RECORD: missing wavelength_nm')
    record = read_source_record(data)
    if not isinstance(record.get('settings'), dict):
        raise ValueError('E_SOURCE_RECORD: settings missing')
    physics = json.loads(str(data['physics'])) if include_physics else None
    return SourceHeader(record, np.asarray(data['wavelength_nm']), physics)


def with_source_density(path, state):
    """A bundled state without a density block takes the density options its source was solved with.

    run_state adds --density-profile, --ozone-profile and --rayleigh-column to the state; the bundled states file has
    none, so without this a source solved with an extended top could not be queried again (E_SETTINGS_TOP).
    A state that names its own density keeps it, and check_source_density still compares the two."""
    if 'density' in state:
        return state
    if isinstance(path, SourceHeader):
        record = path.record
    else:
        try:
            record = read_source_record(_read_archive(path, members=()))
        except (OSError, ValueError):
            return state  # the source readers report a damaged archive as E_SOURCE_RECORD
    saved = record.get('state')
    if not isinstance(saved, dict) or saved.get('id') != state.get('id') or not isinstance(saved.get('density'), dict):
        return state
    return dict(state, density=dict(saved['density']))


def check_source_tol(record, requested):
    if not isinstance(record, dict):
        raise ValueError('E_SOURCE_TOL: source record must be an object')
    saved = record.get('anderson_tol')
    cfg = record.get('settings')
    if not isinstance(cfg, dict) or not isinstance(requested, dict):
        raise ValueError('E_SOURCE_TOL: source or requested settings missing')
    if saved != effective_tol(cfg) or saved != effective_tol(requested):
        raise ValueError('E_SOURCE_TOL: source tolerance missing or different')
    return saved


def check_source_refraction(record, requested):
    """Validate the saved beam model; the observer path can be selected at query time."""
    saved = record['settings']
    for cfg in (saved, requested):
        if any(type(cfg[k]) is not bool for k in ('solar_refraction', 'observer_refraction') if k in cfg):
            raise ValueError('E_SOURCE_RECORD: unreadable refraction settings')
        if cfg.get('observer_refraction') and not cfg.get('solar_refraction'):
            raise ValueError('E_SOURCE_RECORD: observer refraction needs a refracted source')
    # Only the fields that select paths are compared; the descriptive sentences of the block may change between versions.
    expected, recorded = refraction_metadata(saved).get('refraction'), record.get('refraction')
    same = (
        expected is None
        and recorded is None
        or (
            isinstance(expected, dict)
            and isinstance(recorded, dict)
            and all(recorded.get(k) == expected[k] for k in ('mode', 'bent_paths', 'straight_paths'))
        )
    )
    if not same:
        raise ValueError('E_SOURCE_RECORD: missing or inconsistent refraction record')
    if saved.get('solar_refraction', False) != requested.get('solar_refraction', False):
        raise ValueError('E_SOURCE_RECORD: solar refraction differs')


def _real_axis(axis):
    return axis.ndim == 1 and axis.size > 0 and axis.dtype.kind in 'fiu' and np.isfinite(axis).all()


def _same_wavelengths(stored, expected):
    """Check the physical lanes before slicing the source or choosing a grid."""
    stored, expected = np.asarray(stored), np.asarray(expected)
    return (
        stored.shape == expected.shape
        and _real_axis(stored)
        and _real_axis(expected)
        and np.allclose(stored, expected, rtol=0, atol=1e-9)
    )


def _check_arrays(data, s, wl):
    missing = {'wavelength_nm', 'h', 'chi', 'source'} - data.keys()
    if missing:
        raise ValueError('E_SOURCE_RECORD: missing ' + ', '.join(sorted(missing)))
    if not _same_wavelengths(data['wavelength_nm'], wl):
        raise ValueError('E_SOURCE_WAVELENGTH')
    field = data['source']
    if not isinstance(field, np.ndarray) or field.dtype.kind not in 'fiu':
        raise ValueError('E_SOURCE_RECORD: source must be a real numeric array')
    if field.ndim != 3 or not field.size or field.shape[-1] != len(wl):
        raise ValueError(f'E_SOURCE_SHAPE: {field.shape}')
    for name, expected in (('h', s.geo.h), ('chi', s.geo.chi)):
        axis = np.asarray(data[name])
        if not _real_axis(axis) or not np.array_equal(axis, expected):
            raise ValueError('E_SOURCE_GRID')


def check_source_identity(record, state, backend):
    """Compare the physical state, solve backend and polarization model at each point of reuse."""
    if content_identity.state_identity(record['state']) != canonical_state(state):
        raise ValueError('E_SOURCE_RECORD: state differs')
    if record.get('backend') != backend or record.get('polarization_model') != 'depolarizing':
        raise ValueError('E_SOURCE_RECORD: backend or polarization differs')


def _check_solver_settings(stored, requested, full_settings):
    grid = ('nr', 'nchi', 'nmu', 'nphi', 'path_n', 'L', 'interpolation', 'observer_km')
    if any(k not in stored or k not in requested for k in grid):
        raise ValueError('solver settings missing')
    if full_settings:
        from ..atmosphere.spectral import same_settings

        # The observer can change at replay time. Solar refraction is
        # checked separately against the source's refraction record.
        def without_refraction(settings):
            return {k: v for k, v in settings.items() if k not in ('observer_refraction', 'solar_refraction')}

        if not same_settings(without_refraction(stored), without_refraction(requested)):
            raise ValueError('solver settings differ')
    else:
        if any(stored[k] != requested[k] for k in grid):
            raise ValueError('solver settings differ')
        if stored.get('spectral') is not None:
            raise ValueError('spectral settings unsupported')
        if stored.get('kernel') != kernel_settings(recorded_block(requested)):
            raise ValueError('kernel settings differ')


def _check_solver(record, state, settings, backend, full_settings):
    stored = record.get('settings')
    if not isinstance(stored, dict) or not isinstance(settings, dict):
        raise ValueError('E_SOURCE_RECORD: settings missing')
    check_source_identity(record, state, backend)
    try:
        _check_solver_settings(stored, settings, full_settings)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('E_SOURCE_RECORD: ' + str(exc)) from exc
    check_source_tol(record, settings)
    check_source_refraction(record, settings)


def load_source(path, s, wl, *, settings=None, backend=None, full_settings=False):
    """Check stored coefficients against the assembled solver before any slicing or upload."""
    data = _read_archive(path)
    # A source without the physical model is a legacy input to check_current.
    try:
        physical = json.loads(str(data['physics'])) if 'physics' in data else None
    except ValueError as exc:
        raise ValueError('E_PHYSICS_UNKNOWN: source physics unreadable') from exc
    check_current(physical, what='source')
    record = read_source_record(data)
    if not isinstance(record.get('state'), dict):
        raise ValueError('E_SOURCE_RECORD: source record has no state')
    check_source_density(record, s.fuse_state)
    check_external_optics(
        record.get('external_optics_sha256', {}), optics_table_hashes(s.fuse_state, external_only=True, solver=s)
    )
    try:
        amounts = json.loads(str(data['optics_state'])) if 'optics_state' in data else None
    except ValueError as exc:
        raise ValueError('E_OPTICS_STATE_MIXED: source optics_state unreadable') from exc
    check_optics(amounts, optics_state(s.fuse_state))
    _check_arrays(data, s, wl)
    _check_solver(record, s.fuse_state, settings, backend, full_settings)
    return data['source']


def recorded_block(settings):
    """Block size recorded in settings.kernel (None: not recorded, the default 128). A value the runner cannot record
    (not an object, a block size other than 128 or 256) is refused like any other unreadable setting."""
    kernel = settings.get('kernel')
    if kernel is None:
        return None
    block = kernel.get('block_size') if isinstance(kernel, dict) else None
    if type(block) is not int or block not in (128, 256):
        raise ValueError('kernel settings unreadable')
    return block


def _uses_legacy_grid(cfg, state, wl, reduced, current_kernel, external_optics):
    from ..atmosphere import density
    from ..solve.engine import preset_settings

    defaults = default_table_settings(reduced)
    legacy_wl = np.asarray(defaults['wavelengths_nm'])
    # build_solver rebuilds the unrefined 'selftest' or 'full' grid, so every grid count, quadrature and the observer
    # must be that grid's (a source with L=32 but its own nr, nphi or path_n is restored from its settings below).
    legacy_grid = preset_settings('selftest' if reduced else 'full')
    return (
        not external_optics  # Rebuild the configured solver that loaded these optical tables.
        and density.layers(state) is None
        and cfg.get('spectral') is None
        and cfg.get('kernel') == current_kernel
        and not any(k in cfg for k in ('top_km', 'export_first_order', 'solar_refraction', 'query_n'))
        and effective_tol(cfg) == effective_tol({})
        and cfg.get('view_shape') == defaults['view_shape']
        and np.array_equal(cfg.get('solar_elevation_deg'), defaults['solar_elevation_deg'])
        and all(cfg.get(k) == v for k, v in legacy_grid.items())
        and recorded_block(cfg) in (None, 128)  # build_solver constructs block 128; another size restores below
        and cfg.get('h_refine', 'none') == 'none'
        and not cfg.get('chi_refine_deg')
        and cfg.get('wavelengths', len(legacy_wl)) == len(legacy_wl)
        and _same_wavelengths(wl, legacy_wl)
        and _same_wavelengths(wl, cfg.get('wavelengths_nm', legacy_wl))
    )


def _settings_input(cfg, state, reduced):
    from ..atmosphere import density

    raw = {k: v for k, v in cfg.items() if k not in ('spectral', 'kernel')}
    if density.layers(state) is not None and not reduced:
        # settings_for validates the grid before resolve_settings adds shell boundaries.
        from ..rays.shell_segments import grids
        from ..solve.configuration import refined_heights

        raw['nr'] = len(refined_heights(grids(1)[0], cfg['h_refine'])) + len(cfg.get('upper_heights_km', ()))
    block = cfg.get('spectral')
    if block is None:
        raw['spectral_mode'] = 'legacy'
    else:
        raw.update(spectral_mode=block['mode'], bin_edges_nm=block['bin_edges_nm'])
        if block.get('ozone_temperature') == 'profile_mean':
            raw.update(ozone_temperature='profile_mean', ozone_profile=block['ozone_profile']['name'])
        else:
            raw['ozone_temperature_K'] = {'ozone_213K': 213, 'ozone_233K': 233, 'ozone_253K': 253}[
                block['ozone_column']
            ]
    return raw


def restored_settings(path, state, reduced, backend, external_optics=None):
    """Validate a path, file or previously read header before choosing a solver grid."""
    header = path if isinstance(path, SourceHeader) else read_source_header(path)
    record, cfg, wl = header.record, header.settings, header.wavelengths
    check_source_density(record, state)
    if external_optics is None:
        external_optics = optics_table_hashes(state, external_only=True)
    check_external_optics(record.get('external_optics_sha256', {}), external_optics)
    check_source_tol(record, cfg)
    check_source_refraction(record, cfg)
    check_refraction_backend(cfg, backend)
    check_source_identity(record, state, backend)
    try:
        # The legacy grid is rebuilt with the kernel of the environment, so it serves only a source recorded with that
        # kernel; one recorded with another block size (--block-size alone) is restored from its own settings below.
        current_kernel = kernel_settings()
    except ValueError as exc:
        raise ValueError('E_SOURCE_RECORD: ' + str(exc)) from exc
    try:
        if _uses_legacy_grid(cfg, state, wl, reduced, current_kernel, external_optics):
            return None
        raw = _settings_input(cfg, state, reduced)

        # A recorded --block-size can override the environment. Validate the
        # decoded settings directly and require finite values throughout.
        json.dumps(raw, allow_nan=False)
        inputs = validate_settings(raw, reduced=reduced, block_size=recorded_block(cfg))
        expected = resolve_settings(inputs, state)
        from ..atmosphere.spectral import same_settings

        if not same_settings(cfg, expected):
            raise ValueError('solver settings differ from current code')
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError('E_SOURCE_RECORD: ' + str(exc)) from exc
    if not _same_wavelengths(wl, cfg['wavelengths_nm']):
        raise ValueError('E_SOURCE_WAVELENGTH')
    return cfg
