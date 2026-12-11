#!/usr/bin/env python3
"""Fast folded radiance table from a stored fused source (source.npz + state -> table.npz).

Same rays, same endpoint packs, same CUDA kernel (phase 2), same host
post-processing as `s.query` (Solver.query):

* capture: `s.query` is run with a recording transport, so directions and the
  64-ray endpoint packs are produced by the unchanged accepted code;
* launch: all captured rays of many solar elevations go into ONE multi-block
  Bundle per `first` flag (the original launched one CUDA block per 64 rays,
  i.e. one SM of the GPU, and re-packed/uploaded the whole source per launch);
* replay: `s.query` is run again with a transport that returns the computed
  per-ray values, so reshape, [...,:3].sum(-1) and the solar factor are the
  accepted operations.

Per-ray kernel arithmetic does not depend on the block partition (phase 2 has
no cross-warp reduction in the `K_PHASE == 2` path of `sos_fused` in kernel.cu), so no approximation is introduced.
"""

import argparse, json, os, sys, time
import zipfile
import zlib
from pathlib import Path

if __name__ == '__main__':
    sys.dont_write_bytecode = True
from sosfuse2.foundation import paths, content_identity
from sosfuse2.backends import vram_trace
from ..solve.bundle_queries import _bundle, _evaluate, _groups as _groups
from ..atmosphere.components import check_external_optics, optics_table_hashes
import numpy as np

UNITS = 'W m^-2 sr^-1 nm^-1'


def axes(reduced=False):
    wl = np.array([550.0]) if reduced else 360 + (np.arange(15) + 0.5) * 470 / 15
    hs = np.array([-3.0, -6.0]) if reduced else np.arange(6.0, -19.0, -1.0)
    nr, nc = (4, 6) if reduced else (100, 180)
    el = 90 - (np.arange(nr) + 0.5) * 90 / nr
    az = (np.arange(nc) + 0.5) * 180 / nc
    return wl, hs, el, az


def _capture(s, h, ee, aa, dummy):
    """Run the accepted query once with a recording transport; returns raw packs."""
    raws = []
    kernel = s.kernel

    def record(raw, solver, field, first=False):
        raws.append(raw)
        return np.zeros((len(raw['d']), solver.W, 2, 4), 'f8')

    kernel.transport = record
    try:
        s.query(float(h), ee, aa, field=dummy, first=True)
    finally:
        del kernel.transport
    return raws


def _replay(s, h, ee, aa, dummy, raws, values, first, *, paired=False):
    """Run the accepted query again, returning precomputed per-chunk values."""
    kernel = s.kernel
    geo = s.geo
    index = iter(range(len(raws)))
    pack = geo.pack
    offset = 0

    def token(p, d, n):
        i = next(index)
        if len(d) != len(raws[i]['d']) or not np.array_equal(d, raws[i]['d']):
            raise RuntimeError('E_REPLAY_DRIFT: ray order changed')
        return i

    def fetch(i, solver, field, first_flag=False):
        nonlocal offset
        if bool(first_flag) != bool(first):
            raise RuntimeError('E_REPLAY_FLAG')
        if paired:
            # Each lane already contains the FP64 sum of its three intensities.
            # query applies the same solar weight to the two scattering orders.
            start = offset
            offset += len(raws[i]['d'])
            return values[start:offset, :, :, None]
        value = values[i]
        out = np.zeros((len(value), solver.W, 2, 4), 'f8')
        out[:, :, 0] = value
        return out

    geo.pack = token
    kernel.transport = fetch
    try:
        result = s.query(float(h), ee, aa, field=dummy, first=first)
    finally:
        geo.pack = pack
        del kernel.transport
    if next(index, None) is not None:
        raise RuntimeError('E_REPLAY_COUNT')
    return result


def make_table(s, source, hs, el, az, group=32, batch=25, log=print):
    """Return (table[len(hs),nr,nc,W] float32, per-batch seconds).

    export_first_order keeps a separate host array in s.first_order_table before addition.
    This observed first-order term includes reflection of direct sunlight by the ground.
    """
    from sosfuse2.foundation.timers import stage

    if group < 1:
        raise ValueError('E_TABLE_GROUP: group must be positive')
    if batch < 1:
        raise ValueError('E_TABLE_BATCH: batch must be positive')
    kernel = s.kernel
    xp = kernel.xp
    source = np.ascontiguousarray(source, 'f4')
    if source.shape != (s.geo.ns, 10 + s.kernel.K * (2 if getattr(s, "strato", None) is not None else 1), s.W):
        raise ValueError(f'E_SOURCE_SHAPE: {source.shape}')
    with vram_trace.item('query.source'):
        field = source if xp is np else xp.asarray(source)
    dummy = np.empty(0, 'f4')
    ee, aa = np.meshgrid(el, az, indexing='ij')
    table = np.empty((len(hs), len(el), len(az), s.W), 'f4')
    first_table = first_order_buffer(s, table.shape)
    seconds = []
    for b0 in range(0, len(hs), batch):
        t = time.monotonic()
        part = list(range(b0, min(b0 + batch, len(hs))))
        with stage('table_capture'):
            captured = [_capture(s, hs[j], ee, aa, dummy) for j in part]
        flat = [g for raws in captured for g in raws]
        results = {}
        bundle = _bundle(s, flat, group)
        for first in (True, False):
            results[first] = _evaluate(s, flat, field, first, group, bundle, table_query=True)
        kernel.sync()
        del bundle
        offset = 0
        for j, raws in zip(part, captured):
            with stage('table_replay'):
                one = _replay(s, hs[j], ee, aa, dummy, raws, results[True][offset : offset + len(raws)], True)
                multiple = _replay(s, hs[j], ee, aa, dummy, raws, results[False][offset : offset + len(raws)], False)
                offset += len(raws)
                spec = (one + multiple)[..., 0].astype('f4')
                if not np.isfinite(spec).all() or (spec < 0).any():
                    raise RuntimeError('E_RADIANCE_INVALID: nonfinite/negative')
                table[j] = spec
                if first_table is not None:
                    first_table[j] = one[..., 0]
        seconds.append(time.monotonic() - t)
        log(
            f'TABLE_FAST sun={hs[part[0]]:+g}..{hs[part[-1]]:+g} rays={sum(len(g["d"]) for g in flat)} seconds={seconds[-1]:.2f}'
        )
    return table, seconds


def first_order_buffer(s, shape):
    """Allocate only host storage for the optional observed term, including direct-ground reflection."""
    if not getattr(s, 'export_first_order', False):
        return None
    s.first_order_table = np.empty(shape, 'f4')
    return s.first_order_table


def save_first_order(out, parts, wl, hs, el, az, *, filename='first_order.npz'):
    """Save the observed first-order term, including direct-ground reflection, with the table axes."""
    if not parts:
        raise RuntimeError('E_FIRST_ORDER_MISSING: no first-order arrays collected')
    table = np.concatenate(parts, axis=-1)
    if table.shape != (len(hs), len(el), len(az), len(wl)) or table.dtype != np.dtype('f4') or not np.isfinite(table).all():
        raise RuntimeError('E_FIRST_ORDER_ARRAY: invalid shape, dtype or values')
    save_table(Path(out) / filename, table, wl, hs, el, az)
    return dict(first_order=dict(file=filename, shape=list(table.shape), dtype='float32', includes_ground_reflection=True))


def exports_first_order(meta):
    settings = meta.get('settings')
    if settings is None:
        return False
    if not isinstance(settings, dict):
        raise ValueError('E_FIRST_ORDER_SETTINGS: expected a settings object or null')
    return bool(settings.get('export_first_order'))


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
    except ValueError:
        return False
    if not exported:
        return True
    first = meta.get('first_order')
    if not isinstance(first, dict) or first.get('file') != 'first_order.npz':
        return False
    try:
        with (np.load(first_path or Path(out) / first['file'], allow_pickle=False) as saved,
              np.load(Path(out) / 'table.npz', allow_pickle=False) as total):
            radiance = saved['radiance']
            shape = []
            for key in ('solar_elevation_deg', 'view_elevation_deg', 'relative_azimuth_deg', 'wavelength_nm'):
                axis = saved[key]
                if axis.ndim != 1 or not np.isfinite(axis).all() or not np.array_equal(axis, total[key]):
                    return False
                shape.append(len(axis))
            return (radiance.shape == tuple(shape)
                    and list(radiance.shape) == first.get('shape') and radiance.dtype == np.dtype('f4')
                    and np.isfinite(radiance).all() and saved['units'].item() == UNITS)
    except (OSError, ValueError, TypeError, RuntimeError, EOFError, KeyError, zipfile.BadZipFile, zlib.error):
        return False


TABLE_AXES = ('solar_elevation_deg', 'view_elevation_deg', 'relative_azimuth_deg', 'wavelength_nm')


def read_table(path):
    with np.load(path, allow_pickle=False) as archive:
        axes = tuple(archive[k] for k in TABLE_AXES)
        radiance = archive['radiance']
        if (any(axis.ndim != 1 or not axis.size or axis.dtype.kind not in 'fiu' or not np.isfinite(axis).all() for axis in axes)
                or radiance.shape != tuple(len(axis) for axis in axes)
                or radiance.dtype != np.dtype('f4') or not np.isfinite(radiance).all()
                or archive['units'].item() != UNITS):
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
    tmp = meta_path.with_name(meta_path.name + '.tmp')
    tmp.write_text(json.dumps(meta, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, meta_path)


def save_table(path, table, wl, hs, el, az):
    from sosfuse2.foundation.timers import stage

    with stage('table_save'):
        _save_table(path, table, wl, hs, el, az)


def _save_table(path, table, wl, hs, el, az):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(
            f,
            radiance=table,
            wavelength_nm=wl.astype('f4'),
            solar_elevation_deg=hs.astype('f4'),
            view_elevation_deg=el.astype('f4'),
            relative_azimuth_deg=az.astype('f4'),
            units=np.array(UNITS),
        )
    os.replace(tmp, path)


def check_source_density(contract, state):
    """The density configuration a source records in its contract state (canonical_state) must be the reader's."""
    from ..atmosphere.components import canonical_state

    def brief(d):
        keys = ('density_profile', 'ozone_profile', 'rayleigh_column', 'profile_step_km')
        return json.dumps(dict({k: d[k] for k in keys if k in d}, external_profile='external_profile' in d), sort_keys=True)

    saved = contract.get('state') if isinstance(contract, dict) else None
    density = saved.get('density') if isinstance(saved, dict) else None
    if not isinstance(density, dict):
        raise ValueError('E_SOURCE_DENSITY: the source records no density configuration')
    want = canonical_state(state)['density']
    if density != want:
        raise ValueError(f'E_SOURCE_DENSITY: source {brief(density)} vs requested {brief(want)}')


def with_source_density(path, state):
    """A bundled state without a density block takes the density options its source was solved with.

    run_state adds --density-profile, --ozone-profile and --rayleigh-column to the state; the bundled states file has
    none, so without this a source solved with an extended top could not be queried again (E_SETTINGS_TOP).
    A state that names its own density keeps it, and check_source_density still compares the two."""
    if 'density' in state:
        return state
    try:
        with np.load(path) as data:
            contract = json.loads(str(data['source_contract'])) if 'source_contract' in data.files else None
    except (OSError, EOFError, zipfile.BadZipFile, zlib.error, ValueError, TypeError):
        return state  # the source readers report a damaged archive as E_SOURCE_CONTRACT
    saved = contract.get('state') if isinstance(contract, dict) else None
    if not isinstance(saved, dict) or saved.get('id') != state.get('id') or not isinstance(saved.get('density'), dict):
        return state
    return dict(state, density=dict(saved['density']))


def check_source_tol(contract, requested):
    from ..solve.configuration import effective_tol

    if not isinstance(contract, dict):
        raise ValueError('E_SOURCE_TOL: source contract must be an object')
    saved = contract.get('anderson_tol')
    cfg = contract.get('settings')
    if not isinstance(cfg, dict) or not isinstance(requested, dict):
        raise ValueError('E_SOURCE_TOL: source or requested settings missing')
    if saved != effective_tol(cfg) or saved != effective_tol(requested):
        raise ValueError('E_SOURCE_TOL: source tolerance missing or different')
    return saved


def check_source_refraction(contract, requested):
    """Validate the saved beam model; the observer path can be selected at query time."""
    from ..solve.configuration import refraction_metadata

    saved = contract['settings']
    for cfg in (saved, requested):
        if any(type(cfg[k]) is not bool for k in ('solar_refraction', 'observer_refraction') if k in cfg):
            raise ValueError('E_SOURCE_CONTRACT: unreadable refraction settings')
        if cfg.get('observer_refraction') and not cfg.get('solar_refraction'):
            raise ValueError('E_SOURCE_CONTRACT: observer refraction needs a refracted source')
    # Only the fields that select paths are compared; the descriptive sentences of the block may change between versions.
    expected, recorded = refraction_metadata(saved).get('refraction'), contract.get('refraction')
    same = expected is None and recorded is None or (
        isinstance(expected, dict) and isinstance(recorded, dict)
        and all(recorded.get(k) == expected[k] for k in ('mode', 'bent_paths', 'straight_paths')))
    if not same:
        raise ValueError('E_SOURCE_CONTRACT: missing or inconsistent refraction record')
    if saved.get('solar_refraction', False) != requested.get('solar_refraction', False):
        raise ValueError('E_SOURCE_CONTRACT: solar refraction differs')


def load_source(path, s, wl, *, settings=None, backend=None, full_settings=False):
    try:
        with np.load(path) as f:
            data = {k: f[k] for k in f.files}
    except (EOFError, zipfile.BadZipFile, zlib.error, ValueError, TypeError) as exc:
        raise ValueError(f'E_SOURCE_CONTRACT: unreadable source archive ({type(exc).__name__})') from exc
    # A source is re-queried by this solver: its physics must be this code's (a source without the field is legacy, so
    # E_PHYSICS_MIXED; components.check_current).
    from ..atmosphere.components import check_current, check_optics, optics_state

    try:
        physical = json.loads(str(data['physics'])) if 'physics' in data else None
    except ValueError as exc:
        raise ValueError('E_PHYSICS_CONTRACT: source physics unreadable') from exc
    check_current(physical, what='source')
    if 'source_contract' not in data:
        raise ValueError('E_SOURCE_CONTRACT: source contract missing')
    try:
        contract = json.loads(str(data['source_contract']))
    except (TypeError, ValueError) as exc:
        raise ValueError('E_SOURCE_CONTRACT: source contract unreadable') from exc
    if not (isinstance(contract, dict) and isinstance(contract.get('state'), dict)):
        raise ValueError('E_SOURCE_CONTRACT: source contract has no state')
    check_source_density(contract, s.fuse_state)
    check_external_optics(contract.get('external_optics_sha256', {}),
                          optics_table_hashes(s.fuse_state, external_only=True, solver=s))
    try:
        amounts = json.loads(str(data['optics_state'])) if 'optics_state' in data else None
    except ValueError as exc:
        raise ValueError('E_OPTICS_STATE_MIXED: source optics_state unreadable') from exc
    check_optics(amounts, optics_state(s.fuse_state))
    missing = {'wavelength_nm', 'h', 'chi', 'source'} - data.keys()
    if missing:
        raise ValueError('E_SOURCE_CONTRACT: missing ' + ', '.join(sorted(missing)))
    source_wl = np.asarray(data['wavelength_nm'])
    wl = np.asarray(wl)
    if source_wl.shape != wl.shape or not np.allclose(source_wl, wl, rtol=0, atol=1e-9):
        raise ValueError('E_SOURCE_WAVELENGTH')
    if data['source'].ndim != 3 or data['source'].shape[-1] != source_wl.size:
        raise ValueError(f"E_SOURCE_SHAPE: {data['source'].shape}")
    if not (np.array_equal(data['h'], s.geo.h) and np.array_equal(data['chi'], s.geo.chi)):
        raise ValueError('E_SOURCE_GRID')
    from ..atmosphere.components import canonical_state
    from ..solve.configuration import kernel_settings

    try:
        source_settings = contract['settings']
        if not isinstance(source_settings, dict) or not isinstance(settings, dict):
            raise ValueError('settings missing')
        if content_identity.state_identity(contract['state']) != canonical_state(s.fuse_state):
            raise ValueError('state differs')
        grid_keys = ('nr', 'nchi', 'nmu', 'nphi', 'path_n', 'L', 'interpolation', 'observer_km')
        if any(k not in source_settings or k not in settings for k in grid_keys):
            raise ValueError('solver settings missing')
        if full_settings:
            from ..atmosphere.spectral import same_settings

            if not same_settings({k: v for k, v in source_settings.items() if k not in ('observer_refraction', 'solar_refraction')},
                                 {k: v for k, v in settings.items() if k not in ('observer_refraction', 'solar_refraction')}):
                raise ValueError('solver settings differ')
        else:
            if any(source_settings[k] != settings[k] for k in grid_keys):
                raise ValueError('solver settings differ')
            if source_settings.get('spectral') is not None:
                raise ValueError('spectral settings unsupported')
            # Flags come from the environment; the block size is the one this run records (--block-size alone too).
            if source_settings.get('kernel') != kernel_settings(recorded_block(settings)):
                raise ValueError('kernel settings differ')
        if contract['backend'] != backend or contract['polarization_model'] != 'depolarizing':
            raise ValueError('backend or polarization differs')
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('E_SOURCE_CONTRACT: ' + str(exc)) from exc
    check_source_tol(contract, settings)
    check_source_refraction(contract, settings)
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


def restored_settings(path, state, reduced, backend, external_optics=None):
    """Require a matching recorded solve tolerance before restoring settings or selecting the legacy grid."""
    from types import SimpleNamespace
    from ..atmosphere.components import canonical_state
    from ..atmosphere import density
    from ..solve.configuration import check_refraction_backend, effective_tol, kernel_settings, resolve_settings, settings_for
    from ..solve.engine import preset_settings

    try:
        with np.load(path) as data:
            if 'wavelength_nm' not in data:
                raise ValueError('E_SOURCE_CONTRACT: missing wavelength_nm')
            wl = np.asarray(data['wavelength_nm'])
            if 'source_contract' not in data.files:
                raise ValueError('E_SOURCE_CONTRACT: source contract missing')
            try:
                contract = json.loads(str(data['source_contract']))
                cfg = contract['settings']
                if not isinstance(cfg, dict):
                    raise ValueError('settings missing')
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError('E_SOURCE_CONTRACT: ' + str(exc)) from exc
    except (EOFError, zipfile.BadZipFile, zlib.error, ValueError, TypeError) as exc:
        if str(exc).startswith('E_SOURCE_CONTRACT:'):
            raise
        raise ValueError(f'E_SOURCE_CONTRACT: unreadable source archive ({type(exc).__name__})') from exc
    check_source_density(contract, state)
    if external_optics is None:
        external_optics = optics_table_hashes(state, external_only=True)
    check_external_optics(contract.get('external_optics_sha256', {}), external_optics)
    check_source_tol(contract, cfg)
    check_source_refraction(contract, cfg)
    check_refraction_backend(cfg, backend)
    if content_identity.state_identity(contract['state']) != canonical_state(state):
        raise ValueError('E_SOURCE_CONTRACT: state differs')
    if contract.get('backend') != backend or contract.get('polarization_model') != 'depolarizing':
        raise ValueError('E_SOURCE_CONTRACT: backend or polarization differs')
    try:
        # The legacy grid is rebuilt with the kernel of the environment, so it serves only a source recorded with that
        # kernel; one recorded with another block size (--block-size alone) is restored from its own settings below.
        current_kernel = kernel_settings()
    except ValueError as exc:
        raise ValueError('E_SOURCE_CONTRACT: ' + str(exc)) from exc
    legacy_wl, legacy_hs, el, az = axes(reduced)
    recorded = np.asarray(cfg.get('wavelengths_nm', legacy_wl))
    # build_solver rebuilds the unrefined 'selftest' or 'full' grid, so every grid count, quadrature and the observer
    # must be that grid's (a source with L=32 but its own nr, nphi or path_n is restored from its settings below).
    legacy_grid = preset_settings('selftest' if reduced else 'full')
    if (
        not external_optics  # Rebuild the configured solver that loaded these optical tables.
        and density.layers(state) is None
        and cfg.get('spectral') is None
        and cfg.get('kernel') == current_kernel
        and not any(k in cfg for k in ('top_km', 'export_first_order', 'solar_refraction', 'query_n'))
        and effective_tol(cfg) == effective_tol({})
        and cfg.get('view_shape') == [len(el), len(az)]
        and np.array_equal(cfg.get('solar_elevation_deg'), legacy_hs)
        and all(cfg.get(k) == v for k, v in legacy_grid.items())
        and recorded_block(cfg) in (None, 128)  # build_solver constructs block 128; another size restores below
        and cfg.get('h_refine', 'none') == 'none'
        and not cfg.get('chi_refine_deg')
        and cfg.get('wavelengths', len(legacy_wl)) == len(legacy_wl)
        and wl.shape == recorded.shape == legacy_wl.shape
        and np.allclose(wl, recorded, rtol=0, atol=1e-9)
        and np.allclose(wl, legacy_wl, rtol=0, atol=1e-9)
    ):
        return None
    try:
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

        class SettingsFile:
            def read_text(self):
                return json.dumps(raw, allow_nan=False)

        # A recorded block size (from --block-size, not only SOSFUSE2_BLOCK_SIZE) is part of the settings to restore.
        expected = resolve_settings(
            settings_for(SimpleNamespace(reduced=reduced, settings_json=SettingsFile(), block_size=recorded_block(cfg))),
            state,
        )
        from ..atmosphere.spectral import same_settings

        if not same_settings(cfg, expected):
            raise ValueError('solver settings differ from current code')
        expected_wl = np.asarray(cfg['wavelengths_nm'])
        if wl.shape != expected_wl.shape or not np.allclose(wl, expected_wl, rtol=0, atol=1e-9):
            raise ValueError('E_SOURCE_WAVELENGTH')
    except (KeyError, TypeError, ValueError) as exc:
        if str(exc) == 'E_SOURCE_WAVELENGTH':
            raise
        raise ValueError('E_SOURCE_CONTRACT: ' + str(exc)) from exc
    return cfg


def query_signature(state, backend, reduced, wl, hs, nr, nc, settings, hashes):
    """Identity of a re-queried table, including its selected observer path."""
    import hashlib
    from ..atmosphere.components import canonical_state, optics_state, physics
    from ..solve.configuration import effective_tol

    contract = dict(
        physics=physics(),
        optics_state=optics_state(state),
        state=canonical_state(state),
        backend=backend,
        reduced=reduced,
        wavelengths_nm=wl.tolist(),
        solar_elevation_deg=hs.tolist(),
        view_shape=[nr, nc],
        tolerance=effective_tol(settings or {}),
        code_hashes=hashes,
    )
    if settings is not None:
        contract['settings'] = settings
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()


def restored_axes(cfg):
    wl = np.asarray(cfg['wavelengths_nm'])
    hs = np.asarray(cfg['solar_elevation_deg'])
    nr, nc = cfg['view_shape']
    return wl, hs, 90 - (np.arange(nr) + 0.5) * 90 / nr, (np.arange(nc) + 0.5) * 180 / nc


def source_chunks(path, state, cfg, prepare, source_backend, query_backend, create):
    """Restore and check a configured source once, yielding padded fields and their unpadded wavelength axes.

    The last item of each tuple is the external optics table hashes of the first chunk: every later chunk is checked
    against that same dictionary, and callers record it rather than looking the tables up again."""
    wl = np.asarray(cfg['wavelengths_nm'])
    block_size = (cfg.get('kernel') or {}).get('block_size', 128)
    for start in range(0, len(wl), 15):
        chunk = wl[start:start + 15]
        waves = np.pad(chunk, (0, 15 - len(chunk)), mode='edge') if len(wl) > 1 and len(chunk) < 15 else chunk
        t = time.monotonic()
        s, _ = create(prepare / f'prepare_{start // 15}', cfg, waves, query_backend, state, block_size)
        seconds = time.monotonic() - t
        loaded_optics = optics_table_hashes(state, external_only=True, solver=s)
        if start == 0:
            full = load_source(path, s, wl, settings=cfg, backend=source_backend, full_settings=True)
            first_optics = loaded_optics
            expected = (s.geo.ns, 10 + s.kernel.K * (2 if getattr(s, 'strato', None) is not None else 1), len(wl))
            if full.shape != expected:
                raise ValueError(f'E_SOURCE_SHAPE: {full.shape}')
        else:
            check_external_optics(first_optics, loaded_optics)  # each chunk must load the tables the source was solved with
        field = full[..., start:start + len(chunk)]
        if len(chunk) < s.W:
            field = np.concatenate([field, np.repeat(field[..., -1:], s.W - len(chunk), -1)], -1)
        yield s, field, chunk, seconds, first_optics
        if len(wl) > 15:
            s.kernel.constants.clear()
            s.kernel.device_constants.clear()


def restored_table(path, state, cfg, prepare, backend, group, batch, log, *, first_order_out=None, first_order_name='first_order.npz', table_path=None):
    """Replay the production source in the same FW=15 chunks as run_extra()."""
    from ..solve.build import create_configured

    if cfg.get('export_first_order') and first_order_out is None:
        raise ValueError('E_FIRST_ORDER_MISSING: restored output requires first_order_out')
    wl, hs, el, az = restored_axes(cfg)
    tables = []
    first_tables = []
    seconds = []
    create_seconds = 0.0
    table_seconds = 0.0
    from ..atmosphere.density import chunk_metadata

    table_density = None
    external_optics = None
    for s, field, chunk, elapsed, external_optics in source_chunks(path, state, cfg, prepare, backend, backend,
                                                                   create_configured):
        count = len(chunk)
        create_seconds += elapsed
        table_density = chunk_metadata(s, chunk, table_density)
        s.ms = np.zeros((*field.shape[:2], 2 * s.W), 'f4')
        s.ms[..., ::2] = field
        t = time.monotonic()
        part, times = make_table(s, field, hs, el, az, group, batch, log)
        table_seconds += time.monotonic() - t
        tables.append(part[..., :count])
        if cfg.get('export_first_order'):
            first_tables.append(s.first_order_table[..., :count])
        seconds.extend(times)
    from ..atmosphere.stratosphere import computed_metadata
    from ..solve.configuration import refraction_metadata

    if table_path is not None and cfg.get('export_first_order'):
        mark_incomplete(table_path)
    first_meta = save_first_order(first_order_out, first_tables, wl, hs, el, az, filename=first_order_name) if cfg.get('export_first_order') else {}

    return (
        np.concatenate(tables, -1),
        seconds,
        create_seconds,
        table_seconds,
        dict(computed_metadata(state, getattr(s, 'strato', None)), density=table_density,
             external_optics_sha256=external_optics, **refraction_metadata(cfg), **first_meta),
    )


def build_solver(state, prepare, reduced, backend):
    """Same constructor call as run_state (optics, ground pool, sun columns)."""
    from sosfuse2.solve import ray_geometry as geometry_module

    wl, _, _, _ = axes(reduced)
    return geometry_module.create(prepare, 'selftest' if reduced else 'full', wl, backend, 128, state)


def parser():
    p = argparse.ArgumentParser(prog='python -m sosfuse2 radiance_table', description=__doc__.splitlines()[0])
    p.add_argument('--id', required=True, help='state id in --states')
    p.add_argument(
        '--states', type=Path, default=paths.ASSETS / 'states_v2.json', help='default: the packaged states_v2.json'
    )
    p.add_argument('--source', type=Path, required=True, help='stored source field of the state (source.npz)')
    p.add_argument('--prepare', type=Path, required=True, help='solver scratch folder (sun columns cache)')
    p.add_argument('--out', type=Path, required=True, help='table.npz path')
    p.add_argument(
        '--backend', choices=['cupy', 'numpy'], default='cupy', help='backend that solved the source (default cupy)'
    )
    p.add_argument(
        '--reduced', action='store_true', help='the source was solved on the reduced grid (run_state --reduced)'
    )
    p.add_argument('--observer-refraction', action=argparse.BooleanOptionalAction, default=None,
                   help='override the stored view path when querying a refracted source')
    p.add_argument(
        '--group',
        type=int,
        default=32,
        help='rays per CUDA block',
    )
    p.add_argument('--batch', type=int, default=25, help='solar elevations per launch (default 25)')
    return p


def main():
    p = parser()
    a = p.parse_args()
    if a.group < 1:
        p.error('E_TABLE_GROUP: group must be positive')
    if a.batch < 1:
        p.error('E_TABLE_BATCH: batch must be positive')
    # The table replaces the file at --out, so a source named there would be lost; stop before anything is read.
    if a.out.resolve() == a.source.resolve() or (
        a.out.exists() and a.source.exists() and os.path.samefile(a.out, a.source)
    ):
        p.error('E_TABLE_OUTPUT_IS_SOURCE: --out is the --source file; choose a different --out')
    from ..solve.configuration import numerical_environment, read_states

    state = next((s for s in read_states(a.states, True) if s['id'] == a.id), None)
    if state is None:
        p.error(f'E_STATE_ID: no state {a.id!r} in {a.states}')
    state = with_source_density(a.source, state)
    settings = restored_settings(a.source, state, a.reduced, a.backend)
    if a.observer_refraction is not None:
        if a.observer_refraction and not (settings or {}).get('solar_refraction'):
            raise ValueError('E_REFRACTION_VIEW: observer_refraction requires solar_refraction')
        if settings is not None:
            settings = dict(settings)
            if a.observer_refraction:
                settings['observer_refraction'] = True
            else:
                settings.pop('observer_refraction', None)
    query_environment = numerical_environment('query')
    first_order_name = 'first_order.npz'
    meta_path = table_meta_path(a.out)
    if a.out.name != 'table.npz':
        first_order_name = a.out.name + '.first_order.npz'
    names = (a.out.name.casefold(), a.out.resolve().name.casefold())
    if (any(n in ('first_order.npz', 'meta.json') or n.endswith(('.first_order.npz', '.meta.json')) for n in names)
            or a.out.resolve() in (a.out.with_name(first_order_name).resolve(), meta_path.resolve())):
        p.error('E_FIRST_ORDER_OUTPUT_CONFLICT: choose a different --out')
    optical_meta = None
    if settings is None:
        t = time.monotonic()
        s, scope, settings = build_solver(state, a.prepare, a.reduced, a.backend)
        create_seconds = time.monotonic() - t
        wl, hs, el, az = axes(a.reduced)
        source = load_source(a.source, s, wl, settings=settings, backend=a.backend)
        t = time.monotonic()
        table, seconds = make_table(s, source, hs, el, az, a.group, a.batch, lambda m: print(m, flush=True))
        total = time.monotonic() - t
        from ..atmosphere.stratosphere import computed_metadata

        from ..atmosphere.density import metadata as density_metadata

        optical_meta = dict(computed_metadata(state, getattr(s, 'strato', None)), density=density_metadata(s))
    else:
        wl, hs, el, az = restored_axes(settings)
        table, seconds, create_seconds, total, optical_meta = restored_table(
            a.source, state, settings, a.prepare, a.backend, a.group, a.batch, lambda m: print(m, flush=True),
            first_order_out=a.out.parent, first_order_name=first_order_name, table_path=a.out,
        )
    if not settings.get('export_first_order'):
        mark_incomplete(a.out)
    save_table(a.out, table, wl, hs, el, az)
    from ..atmosphere.components import physics, optics_state
    from ..solve.configuration import CONTRACT_VERSION, effective_tol

    meta = dict(
        complete=True,
        contract=CONTRACT_VERSION,
        physics=physics(),
        optics_state=optics_state(state),
        id=a.id,
        numerical_environment=query_environment,
        settings=settings,
        anderson_tol=effective_tol(settings),
        backend=a.backend,
        shape=list(table.shape),
        dtype=str(table.dtype),
    )
    if optical_meta is not None:
        meta.update(optical_meta, unsupported_parameters=[])
    if settings.get('solar_refraction'):
        hashes = content_identity.package_hashes()
        hashes.update(optical_meta['external_optics_sha256'])
        meta['signature'] = query_signature(state, a.backend, a.reduced, wl, hs, len(el), len(az), settings, hashes)
    tmp = meta_path.with_name(meta_path.name + '.tmp')
    tmp.write_text(json.dumps(meta, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, meta_path)
    print(
        f'TABLE_FAST_DONE id={a.id} create_seconds={create_seconds:.2f} table_seconds={total:.2f} shape={list(table.shape)}',
        flush=True,
    )


if __name__ == '__main__':
    main()
