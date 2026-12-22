"""State selection, input validation and the grid rules used by solver assembly."""

import contextlib
import copy
import hashlib
import json
import os
import re

from sosfuse2.foundation import top
from sosfuse2.foundation.top import TOP_KM

# Production kernel SH order. 16 = production with SH_COMBINE in backends/configs/C3.json (measured:
# CUDA measurement: L16+SH_COMBINE+nphi16+sun4 vs L32+nphi32+sun1 3.3-5.2x faster, order 2 vs direct L8 equal or 0.03 %p
# better, full radiance within 0.40 %). settings_json may still choose 24 or 32.
SH_L = 16
# Production Anderson fixed-point tolerance (observer and source relative residual). .001 = production (measured:
# .005 left up to 0.75 % iteration error at -9 deg, .001 -> .0002
# changes <= 0.16 %); was .005. The persistent service (pipeline_execution.py) uses the same validated setting.
ANDERSON_TOLERANCE = 0.001
RECORD_FORMAT = 'v6'  # Readers also accept v3 through v5.


def effective_tol(settings):
    value = settings.get('anderson_tol', ANDERSON_TOLERANCE)
    if type(value) not in (int, float) or not 1e-6 <= value <= 1e-2:
        raise ValueError('E_SETTINGS_TOL: anderson_tol must be a number in [1e-6, 1e-2]')
    return float(value)


AUTO_FLAGS = ('STRATO', 'TROPO_MIE', 'AEROSOL_2L', 'LAYERED_AIR', 'AEROSOL_POL')


def numerical_environment(scope, environ=None):
    """Settings of the invocation that generated a table. A query can reuse an older source."""
    from sosfuse2.atmosphere.column_settings import ColumnSettings
    from sosfuse2.backends.transport_settings import Mlx

    if environ is None:
        environ = os.environ
    # Validate MLX options here even though the record keeps the raw strings.
    Mlx.from_environment(environ)
    return numerical_record(scope, environ, ColumnSettings.from_environment(environ))


def numerical_record(scope, environ, columns):
    from sosfuse2.foundation.host_limits import THREAD_ENV

    # Include explicit overrides only. Unset values may depend on the device, geometry or memory.
    # Preserve whitespace because some switches distinguish an empty value from an unset one.
    names = (
        'DETERMINISTIC', 'MLX', 'MLX_TILE_SAMPLES', 'SUN_METHOD', 'COLUMN_METHOD',
        'COLUMN_WORKERS', 'SUN_WORKERS', 'GROUND_WORKERS', 'GEOMETRY_WORKERS', 'HOST_CACHE',
        'KERNEL_FLAGS', 'BLOCK_SIZE', 'FMAD', 'FASTMATH', 'DEVICE_PROFILE',
        'LAUNCH_BUDGET_SECONDS', 'LAUNCH_TARGET_SECONDS', 'LAUNCH_CELLS', 'LAUNCH_PAUSE_MS',
        'POOL_LIMIT_GIB', 'FIELD_RESERVE', 'FIELD_RESERVE_MIN', 'ANDERSON_HISTORY', 'GROUND_SH_L',
        'KSPLIT', 'KSPLIT_FALLBACK', 'KSPLIT_AERO_MB', 'KSPLIT_VERIFY', 'FL_PROJECT',
        'STRATO_HOST_COMPONENT_RADIUS', 'STRATO_HOST_NOPREFIX',
    )
    keys = ['SOSFUSE2_' + name for name in names]
    keys.extend(THREAD_ENV)
    return dict(scope=scope, sun_method=columns.sun_method, column_method=columns.main_method,
                overrides={key: environ[key] for key in keys if key in environ})


def kernel_settings(block_size=None, *, settings=None):
    """Resolve the kernel variant and block size. None selects default transport with block 128."""
    from sosfuse2.backends.flags import KERNEL_FLAGS, resolve_config
    from sosfuse2.solve.ground_sh import GRID_INTERVALS
    from sosfuse2.solve.solver_settings import SolverSettings

    if settings is None:
        # Python callers can ask for the current kernel without running a command.
        settings = SolverSettings.from_environment(os.environ)
    flags = list(resolve_config(settings.transport.flags).flags)
    allowed = [f for f in KERNEL_FLAGS if f not in AUTO_FLAGS]
    if set(flags) - set(allowed):
        raise ValueError(
            'E_KERNEL_FLAGS: SOSFUSE2_KERNEL_FLAGS from ' + ','.join(allowed) + ' (physical selectors are automatic)'
        )
    requested = settings.block_size
    if requested and block_size is not None and block_size != requested:
        raise ValueError('E_KERNEL_BLOCK_SIZE: --block-size disagrees with SOSFUSE2_BLOCK_SIZE')
    block = block_size or requested or 128
    ground_order = settings.transport.ground_sh
    if not flags and block == 128 and not ground_order:
        return None
    record = dict(flags=flags, block_size=block, source='env SOSFUSE2_KERNEL_FLAGS/SOSFUSE2_BLOCK_SIZE')
    if ground_order:
        record['ground_sh'] = dict(order=ground_order, grid_intervals=GRID_INTERVALS, interpolation='cubic')
    return record


# Height grid rules (settings key h_refine). The 20 base heights of shell_segments.grids have 14 intervals at or below
# 13 km and 5 above. 'b<m>a<k>' splits every interval at or below 13 km into m parts and every interval above into k parts;
# 'b<m>a<k1>.<k2>.<k3>.<k4>.<k5>' gives the five intervals above 13 km their own counts; m and k are 1-12. The names of
# 1.3.4 and earlier are aliases and give the same heights.
H_REFINE_ALIASES = {'none': 'b1a1', 'mid': 'b2a2', 'below13mid_above13thirds': 'b2a3'}
_H_RULE = re.compile(r'b([1-9]|1[0-2])a([1-9]|1[0-2])((?:\.(?:[1-9]|1[0-2])){4})?')
CHI_STEPS_DEG = (0.5, 0.25, 0.125)


def height_rule(rule):
    """(parts below 13 km, (parts of the five intervals above)) for an h_refine value, or None when it is not a rule."""
    match = _H_RULE.fullmatch(H_REFINE_ALIASES.get(rule, rule)) if isinstance(rule, str) else None
    if match is None:
        return None
    above = (int(match.group(2)),) * 5
    if match.group(3):
        above = (above[0], *(int(x) for x in match.group(3)[1:].split('.')))
    return int(match.group(1)), above


def refined_heights(h, rule):
    """Base heights h refined by an h_refine rule, sorted. Two parts add the midpoint (u + v) / 2, n parts add
    u + (v - u) * (j / n), so the aliases reproduce the 1.3.4 grids; 'none' returns h itself.
    The solver's h is a 1-D CPU float64 array of heights in km. Reads any stride without
    modifying h. New nodes are returned in a contiguous array when refinement is requested."""
    import numpy as np

    below, above = height_rule(rule)
    if below == 1 and set(above) == {1}:
        return h
    pairs = list(zip(h[:-1], h[1:]))
    low = [(u, v) for u, v in pairs if v <= 13 + 1e-9]
    high = [(u, v) for u, v in pairs if u >= 13 - 1e-9]
    if len(low) + len(high) != len(pairs) or len(high) != len(above):
        raise ValueError('E_SETTINGS_GRID: height rule %r does not fit the base heights' % rule)

    def inner(u, v, n):
        return [(u + v) / 2] if n == 2 else [u + (v - u) * (j / n) for j in range(1, n)]

    return np.sort(
        np.r_[
            h,
            [x for u, v in low for x in inner(u, v, below)],
            [x for (u, v), n in zip(high, above) for x in inner(u, v, n)],
        ]
    )


def refined_chi(ch, step, window=None, day_step=None):
    """Solar zenith nodes in radians: the base nodes outside 85-110 deg, `step` deg inside (0.5 = the base nodes), and the
    midpoint of every pair of neighbouring nodes inside `window` = [lo, hi] deg. Built in degrees, converted once.
    The solver's ch is a 1-D CPU float64 array in radians. Reads any stride without modifying
    ch. Refinement produces a contiguous array. Step None or 0.5 without a window returns ch itself."""
    import numpy as np

    if step in (None, 0.5) and window is None and day_step is None:
        return ch
    degrees = np.round(np.rad2deg(ch), 12)
    if day_step is not None:
        degrees = np.union1d(degrees, np.arange(0, 85, day_step))
    if step not in (None, 0.5):
        degrees = np.unique(np.r_[degrees[(degrees < 85) | (degrees > 110)], np.arange(85, 110 + step / 2, step)])
    if window is not None:
        windows = window if isinstance(window[0], list) else [window]
        for lo, hi in windows:
            middle = [(u + v) / 2 for u, v in zip(degrees[:-1], degrees[1:]) if u >= lo - 1e-9 and v <= hi + 1e-9]
            degrees = np.unique(np.r_[degrees, middle])
    return np.deg2rad(degrees)


def _chi_window(value, step, base_chi):
    """Checked chi_refine_deg as [lo, hi] floats: two numbers within 1e-9 deg of two different nodes of the step grid in
    85-110 deg, lo below hi; each is replaced by its node."""
    import numpy as np

    if isinstance(value, list) and value and isinstance(value[0], list):
        nodes = refined_chi(base_chi, step)
        windows = []
        for window in value:
            checked = _chi_window(window, None, nodes)
            windows.append(checked)
            nodes = refined_chi(nodes, None, checked)
        return windows
    if isinstance(value, list) and len(value) == 2 and all(type(x) in (int, float) for x in value):
        nodes = np.round(np.rad2deg(refined_chi(base_chi, step)), 12)
        nodes = nodes[(nodes >= 85) & (nodes <= 110)]
        with contextlib.suppress(OverflowError):  # a JSON integer too large for a float is refused like any other value
            near = [nodes[np.argmin(np.abs(nodes - float(x)))] for x in value]
            if all(abs(n - float(x)) < 1e-9 for n, x in zip(near, value)) and near[0] < near[1]:
                return [float(near[0]), float(near[1])]
    raise ValueError(
        'E_SETTINGS_GRID: chi_refine_deg must be [lo, hi] with 85 <= lo < hi <= 110 on the chi_step_deg nodes'
    )


def _parse_feature_flags(raw, reduced):
    day_step = raw.pop('chi_day_step_deg', None)
    if day_step is not None:
        if reduced or type(day_step) not in (int, float) or day_step not in (5, 2.5, 1.25, .625, .3125):
            raise ValueError('E_SETTINGS_GRID: chi_day_step_deg requires the full grid and 5, 2.5, 1.25, 0.625 or 0.3125 degrees')
        raw['chi_day_step_deg'] = float(day_step)
    if 'query_n' in raw and (type(raw['query_n']) is not int or not 1 <= raw['query_n'] <= 128):
        raise ValueError('E_SETTINGS_VALUE: query_n must be an integer from 1 to 128')
    raw['anderson_tol'] = effective_tol(raw)
    domain = top.resolve(raw, 0.125, reduced=reduced)
    for key in ('solar_refraction', 'observer_refraction'):
        if key in raw:
            if type(raw[key]) is not bool:
                raise ValueError(f'E_SETTINGS_VALUE: {key} must be bool')
            if not raw[key]:
                del raw[key]
    if raw.get('observer_refraction') and not raw.get('solar_refraction'):
        raise ValueError('E_REFRACTION_VIEW: observer_refraction requires solar_refraction')
    if 'export_first_order' in raw:
        if type(raw['export_first_order']) is not bool:
            raise ValueError('E_SETTINGS_VALUE: export_first_order must be bool')
        if not raw['export_first_order']:
            del raw['export_first_order']
    if domain.top_km > TOP_KM:
        raw.update(top_km=domain.top_km, upper_heights_km=list(domain.upper_heights_km), upper_air=domain.upper_air)
    return day_step, domain


def _validate_axes_and_wavelengths(cfg, raw, reduced, domain):
    import numpy as np

    pairs = {20: 'none', 39: 'mid', 44: 'below13mid_above13thirds'}
    for k in ('nr', 'nchi', 'nmu', 'nphi', 'path_n', 'L', 'wavelengths'):
        if type(cfg[k]) is not int or cfg[k] < 1:
            raise ValueError('E_SETTINGS_VALUE: ' + k)
    if 'nr' in raw and 'h_refine' not in raw and domain.top_km == TOP_KM:
        cfg['h_refine'] = 'none' if reduced else pairs.get(cfg['nr'])
    if 'wavelengths' in raw and 'wavelengths_nm' not in raw:
        n = cfg['wavelengths']
        cfg['wavelengths_nm'] = (360 + (np.arange(n) + 0.5) * 470 / n).tolist()
    if len(cfg['wavelengths_nm']) != cfg['wavelengths']:
        raise ValueError('E_SETTINGS_WAVELENGTHS: inconsistent count')
    wl = np.asarray(cfg['wavelengths_nm'], float)
    if not np.isfinite(wl).all() or np.any(wl <= 0) or np.any(np.diff(wl) <= 0):
        raise ValueError('E_SETTINGS_WAVELENGTHS: positive ordered wavelengths required')
    return wl


def _resolve_grid_counts(cfg, raw, reduced, domain, day_step):
    if cfg['L'] not in (16, 24, 32) or cfg['interpolation'] != 'log':
        raise ValueError('E_SETTINGS_FIXED: L in {16,24,32} and log interpolation required')
    if cfg.get('chi_refine_deg', 0) is None:
        del cfg['chi_refine_deg']
    if reduced:
        # The reduced smoke grid is fixed: 4 heights, no refinement, its own 10 chi nodes.
        fixed = (cfg['nr'], cfg['h_refine'], cfg['nchi'], cfg['chi_step_deg']) == (4, 'none', 10, None)
        if not fixed or 'chi_refine_deg' in cfg:
            raise ValueError(
                'E_SETTINGS_GRID: received=%r; the reduced grid is nr 4, h_refine none, nchi 10, no chi_step_deg or '
                'chi_refine_deg' % ((cfg['nr'], cfg['h_refine']),)
            )
    else:
        from sosfuse2.rays.shell_segments import grids

        base_h, base_chi = grids(1)
        if height_rule(cfg['h_refine']) is None:
            raise ValueError(
                'E_SETTINGS_GRID: received=%r; h_refine must be none, mid, below13mid_above13thirds or '
                'b<m>a<k>[.<k2>.<k3>.<k4>.<k5>] with m, k in 1-12 (nr 20, 39, 44 alone name the first three)'
                % ((cfg['nr'], cfg['h_refine']),)
            )
        want = len(source_heights(base_h, cfg, domain.upper_heights_km))
        if ('h_refine' in raw or domain.top_km > TOP_KM) and 'nr' not in raw:
            cfg['nr'] = want
        if cfg['nr'] != want:
            raise ValueError(
                'E_SETTINGS_GRID: received=%r; h_refine gives nr %d' % ((cfg['nr'], cfg['h_refine']), want)
            )
        step = cfg['chi_step_deg']
        if type(step) not in (int, float) or step not in CHI_STEPS_DEG:
            raise ValueError('E_SETTINGS_GRID: chi_step_deg must be 0.5, 0.25 or 0.125')
        if 'chi_refine_deg' in cfg:
            cfg['chi_refine_deg'] = _chi_window(cfg['chi_refine_deg'], step, base_chi)
        want = len(refined_chi(base_chi, step, cfg.get('chi_refine_deg'), day_step))
        if 'nchi' in raw and cfg['nchi'] != want:
            axes = 'chi_step_deg and chi_refine_deg' if day_step is None else 'chi_step_deg, chi_refine_deg and chi_day_step_deg'
            raise ValueError(
                'E_SETTINGS_GRID: received nchi %d; %s give %d' % (cfg['nchi'], axes, want)
            )
        cfg['nchi'] = want


def _validate_observer(cfg, domain):
    import numpy as np

    if not 0 <= cfg['observer_km'] <= domain.top_km:
        raise ValueError('E_SETTINGS_OBSERVER')
    if (
        not isinstance(cfg['view_shape'], list)
        or len(cfg['view_shape']) != 2
        or any(type(x) is not int or x < 1 for x in cfg['view_shape'])
    ):
        raise ValueError('E_SETTINGS_VIEW')
    hs = np.asarray(cfg['solar_elevation_deg'], float)
    if hs.ndim != 1 or not np.isfinite(hs).all() or len(set(hs)) != len(hs) or -3 not in hs or -6 not in hs:
        raise ValueError('E_SETTINGS_SOLAR: unique finite elevations including -3,-6 required')


def _validate_polarization(cfg):
    """The key exists only for polarized aerosols. Their modes need a direction set that integrates degree L + 4."""
    if 'polarization_model' not in cfg:
        return
    if cfg['polarization_model'] != 'preserving':
        raise ValueError('E_SETTINGS_VALUE: polarization_model')
    if cfg['nmu'] < 6 or 2 * cfg['nphi'] <= cfg['L'] + 4:
        raise ValueError(
            f"E_POL_QUADRATURE: polarized aerosols need nmu >= 6 and 2 nphi > L + 4 "
            f"(got nmu {cfg['nmu']}, nphi {cfg['nphi']}, L {cfg['L']})"
        )


def _read_json(path):
    return json.loads(path.read_text())


def settings_for(a, *, read_json=_read_json, settings=None):
    raw = read_json(a.settings_json) if a.settings_json else {}
    if isinstance(raw, dict) and 'polarization_model' in raw:
        raise ValueError('E_SETTINGS_KEYS: select polarization_model with --polarization-model')
    if getattr(a, 'polarization_model', 'depolarizing') != 'depolarizing' and isinstance(raw, dict):
        raw = dict(raw, polarization_model=a.polarization_model)
    return validate_settings(raw, reduced=a.reduced, block_size=getattr(a, 'block_size', None), settings=settings)


def default_table_settings(reduced):
    """The legacy table axes, also used when a new run omits its grid settings."""
    import numpy as np

    return dict(
        wavelengths=1 if reduced else 15,
        wavelengths_nm=[550.0] if reduced else (360 + (np.arange(15) + 0.5) * 470 / 15).tolist(),
        solar_elevation_deg=[-3.0, -6.0] if reduced else np.arange(6.0, -19.0, -1.0).tolist(),
        view_shape=[4, 6] if reduced else [100, 180],
    )


def validate_settings(raw, *, reduced, block_size=None, settings=None):
    """Apply grid defaults and execution options to a single decoded settings document."""
    from sosfuse2.atmosphere import spectral

    if not isinstance(raw, dict):
        raise ValueError('E_SETTINGS_KEYS: unknown settings')
    # Defaults and aliases can add or consume keys. Preserve which options were explicit.
    raw = raw.copy()
    cfg = dict(
        nr=4 if reduced else 44,
        h_refine='none' if reduced else 'below13mid_above13thirds',
        chi_step_deg=None if reduced else 0.5,
        nchi=10 if reduced else 75,
        nmu=1 if reduced else 12,
        nphi=2 if reduced else 16,
        path_n=4 if reduced else 12,
        L=SH_L,
        anderson_tol=effective_tol({}),
        interpolation='log',
        observer_km=0.1,
        **default_table_settings(reduced),
    )

    # Spectral keys leave raw before the key check; legacy adds nothing, so explicit-legacy settings bytes are unchanged.
    spectral_raw = {k: raw.pop(k) for k in spectral.KEYS if k in raw}
    optional = {
        'chi_refine_deg', 'chi_day_step_deg', 'top_km', 'upper_heights_km', 'upper_air',
        'export_first_order', 'solar_refraction', 'observer_refraction', 'query_n', 'polarization_model',
    }
    if set(raw) - set(cfg) - optional:
        raise ValueError('E_SETTINGS_KEYS: unknown settings')
    day_step, domain = _parse_feature_flags(raw, reduced)
    # Product grid default band BM45; the reduced 550 nm smoke grid stays legacy unless a mode is named.
    if not reduced:
        spectral.product_default(spectral_raw, raw)
    cfg.update(raw)
    wl = _validate_axes_and_wavelengths(cfg, raw, reduced, domain)
    _resolve_grid_counts(cfg, raw, reduced, domain, day_step)
    _validate_observer(cfg, domain)
    _validate_polarization(cfg)
    # After the settings_json key check, so a settings file can never set or override it.
    kernel = kernel_settings(block_size, settings=settings)
    if kernel is not None:
        cfg['kernel'] = kernel
    block = spectral.block(spectral_raw, wl, 'wavelengths_nm' in raw)
    if block is not None:
        cfg['spectral'] = block
    json.dumps(cfg, allow_nan=False)
    return cfg


def execution_domain(cfg, state):
    """Resolve a calculation domain and reject unsupported density inputs before preparation."""
    from sosfuse2.atmosphere import density

    if cfg.get('solar_refraction'):
        raw = state.get('density', {})
        if not isinstance(raw, dict) or 'external_profile' in raw or raw.get('density_profile', density.DEFAULTS['density_profile']) != 'usstd76':
            raise ValueError('E_REFRACTION_DENSITY: requires usstd76 air without an external profile')
    if density.layers(state) is not None:
        layer_scope(cfg, state)
        # settings_for records the default upper_air for every extended top, so only vacuum can be told apart.
        if cfg.get('upper_air') == 'vacuum':
            raise ValueError('E_LAYERS_TOP: upper_air vacuum would remove the upper shells; omit upper_air')
        base = top.resolve(cfg, density.profile_step_km(state), reduced=cfg.get('nr') == 4)
        return density.layer_domain(state, base)
    domain = top.resolve(cfg, 0.125, reduced=cfg.get('nr') == 4)
    if domain.top_km > TOP_KM:
        raw = state.get('density', {})
        if not isinstance(raw, dict) or raw.get('density_profile') != 'usstd76' or 'external_profile' in raw:
            raise ValueError('E_SETTINGS_TOP: extended top requires an explicit usstd76 air profile without external PROFILE')
        density.options(state)
    return top.resolve(cfg, density.profile_step_km(state), reduced=cfg.get('nr') == 4)


def layer_scope(cfg, state):
    """Homogeneous shells are implemented for one wavelength of pure Rayleigh scattering over a black surface."""
    from sosfuse2.atmosphere.components import no2_du, o4_enabled
    from sosfuse2.atmosphere.stratosphere import tau_of

    p = state.get('parameters', {})
    found = [k for k in ('aod550', 'ozone_du', 'albedo') if p.get(k) != 0]
    found += ['no2_du'] if no2_du(state) != 0 else []
    found += ['o4'] if o4_enabled(state) else []
    found += ['stratosphere'] if tau_of(state) > 0 else []
    found += [k for k in ('troposphere_profile', 'troposphere_phase') if k in state]
    if found:
        raise ValueError('E_LAYERS_COMPONENTS: homogeneous shells need pure Rayleigh air over a black surface; '
                         'set aod550, ozone_du, albedo, stratosphere_tau550 and no2_du to 0, o4 to false, '
                         'and remove stratosphere and troposphere blocks; found: ' + ', '.join(found))
    if cfg.get('wavelengths', 1) != 1:
        raise ValueError(f"E_LAYERS_BACKEND: homogeneous shells run one wavelength per solve (got {cfg['wavelengths']})")


def layer_heights(h, edges):
    """Source heights of a layered state: the settings' heights and every shell boundary, so the source is not
    interpolated across a jump of the extinction. A height within 1e-9 km of a boundary gives way to it."""
    import numpy as np

    h, edges = np.asarray(h, float), np.asarray(edges, float)
    keep = np.abs(h[:, None] - edges[None, :]).min(axis=1) > 1e-9
    out = np.sort(np.r_[h[keep], edges])
    if len(out) > 128:
        raise ValueError(f'E_SETTINGS_GRID: {len(out)} source heights with the shell boundaries; at most 128')
    return out


def source_heights(base, cfg, upper=(), edges=()):
    """Build the full source axis in the same order for settings, signatures and the solver."""
    import numpy as np

    heights = refined_heights(base, cfg['h_refine'])
    if len(upper):
        heights = np.r_[heights, upper]
    return layer_heights(heights, edges) if len(edges) else heights


def configured_grid(cfg, domain, mode, heights, chi, *_counts):
    """Apply production refinements and quadrature counts to an engine grid."""
    if mode == 'full':
        heights = source_heights(heights, cfg, domain.upper_heights_km, domain.layer_edges_km)
        chi = refined_chi(chi, cfg['chi_step_deg'], cfg.get('chi_refine_deg'), cfg.get('chi_day_step_deg'))
    if len(heights) != cfg['nr'] or len(chi) != cfg['nchi']:
        raise ValueError('E_SETTINGS_GRID_COUNT: actual grid disagrees with nr/nchi')
    return heights, chi, cfg['nmu'], cfg['nphi'], cfg['path_n']


def check_layer_backend(cfg, backend, state, transport, mlx, *, persistent):
    """Refuse the transports that do not read homogeneous shells, before any preparation."""
    from sosfuse2.atmosphere import density

    if density.layers(state) is None:
        return
    recorded = cfg.get('kernel') or {}
    if not isinstance(recorded, dict):
        raise ValueError('E_LAYERS_BACKEND: unreadable kernel settings')
    reasons = [] if backend in ('numpy', 'cupy') else [f'backend {backend}']
    reasons += ['MLX transport'] if mlx.enabled else []
    reasons += ['persistent service'] if persistent else []
    if recorded.get('flags') or recorded.get('ground_sh') or transport.flags or transport.ground_sh:
        reasons.append('kernel flags or ground SH')
    if transport.ksplit:
        reasons.append('SOSFUSE2_KSPLIT')
    if transport.verify:
        reasons.append('SOSFUSE2_KSPLIT_VERIFY')
    if transport.fl_project:
        reasons.append('SOSFUSE2_FL_PROJECT')
    if reasons:
        raise ValueError('E_LAYERS_BACKEND: homogeneous shells need standalone NumPy or default CUDA transport; found '
                         + ', '.join(reasons))


def check_polarization(cfg, backend, state, transport, mlx, *, persistent):
    """Refuse the states and transports that polarized aerosols do not support, before any preparation.

    KernelContext.check_general_transport repeats the transport part for kernels built without these settings."""
    from sosfuse2.atmosphere import aerosol_polarization, density

    if not aerosol_polarization.enabled(cfg):
        return
    if density.layers(state) is not None:
        raise ValueError('E_POL_LAYERS: polarized aerosols do not support homogeneous shells')
    if cfg.get('solar_refraction'):
        raise ValueError('E_POL_REFRACTION: polarized aerosols need straight solar and viewing paths')
    aerosol_polarization.layers(state)
    recorded = cfg.get('kernel') or {}
    if not isinstance(recorded, dict):
        raise ValueError('E_POL_BACKEND: unreadable kernel settings')
    reasons = [] if backend in ('numpy', 'cupy') else [f'backend {backend}']
    reasons += ['MLX transport'] if mlx.enabled else []
    reasons += ['persistent service'] if persistent else []
    if recorded.get('flags') or recorded.get('ground_sh') or transport.flags or transport.ground_sh:
        reasons.append('kernel flags or ground SH')
    if transport.ksplit:
        reasons.append('SOSFUSE2_KSPLIT')
    if transport.verify:
        reasons.append('SOSFUSE2_KSPLIT_VERIFY')
    if reasons:
        raise ValueError('E_POL_BACKEND: polarized aerosols need the NumPy or the general CUDA transport; found '
                         + ', '.join(reasons))


def resolve_settings(cfg, state):
    """Per-state settings (A′ resolver): a profile_mean spectral block takes
    its q identity from this (effective) state; the shared cfg is never changed (a new copy is returned). Without a
    profile_mean block the same cfg object comes back. Callers: run, run_extra, geometry_only, plan_queue.probe, reference-run worker."""
    from sosfuse2.atmosphere import spectral

    domain = execution_domain(cfg, state)
    block = cfg.get('spectral')
    resolved = spectral.resolve(block, state)
    nr = cfg.get('nr')
    if domain.layer_edges_km and nr != 4:
        from sosfuse2.rays.shell_segments import grids

        nr = len(source_heights(grids(1)[0], cfg, domain.upper_heights_km, domain.layer_edges_km))
    if resolved is block and nr == cfg.get('nr'):
        return cfg
    out = copy.deepcopy(cfg)
    if resolved is not block:
        out['spectral'] = resolved
    out['nr'] = nr
    return out


def grid_metadata(cfg, h=None, *, state=None):
    """Sign the height bytes without constructing solar tables or a solver."""
    import numpy as np

    if h is None:
        from sosfuse2.rays.shell_segments import grids, small_heights

        if cfg['nr'] == 4:
            h = small_heights()
        else:
            from ..atmosphere import density

            layers = density.layers(state) if state is not None else None
            upper = cfg['upper_heights_km'] if cfg.get('top_km', TOP_KM) > TOP_KM else ()
            h = source_heights(grids(1)[0], cfg, upper, layers['edges'] if layers else ())
    result = dict(h_refine=cfg['h_refine'], h_sha256=hashlib.sha256(np.ascontiguousarray(h).tobytes()).hexdigest())
    result.update({k: cfg[k] for k in ('top_km', 'upper_heights_km', 'upper_air') if k in cfg})
    return result


def check_queue_transport(cfg, states, *, persistent, gpu_lock):
    """Reject queue modes that cannot transport the requested state before preparation."""
    from sosfuse2.atmosphere import density

    if (persistent or gpu_lock) and any(density.layers(state) is not None for state in states):
        raise ValueError('E_LAYERS_BACKEND: layered states require --legacy --workers 1 without --persistent or --gpu-lock')
    if persistent and cfg.get('polarization_model'):
        raise ValueError('E_POL_BACKEND: polarized aerosols require a queue without --persistent')
    if persistent and cfg.get('solar_refraction'):
        raise ValueError('E_REFRACTION_BACKEND: refraction requires a queue without --persistent; use --legacy --workers 1')


def effective_state(state, a):
    from sosfuse2.atmosphere.density import with_options

    # with_options already makes a private copy, including any external profile table.
    state = with_options(state, a)
    if getattr(a, 'stratosphere', None) == 'on':
        layer = state.setdefault('stratosphere', {})
        if not isinstance(layer, dict):
            raise ValueError('E_STRATO_PROFILE')
        layer['status'] = 'enabled'
    return state


def parse_elevations(text):
    values = [float(x) for x in str(text).split(',') if x.strip()]
    if not values or len(set(values)) != len(values) or not all(abs(v) < 90 for v in values):
        raise ValueError('E_EXTRA_ELEVATIONS: unique finite |h|<90 list required')
    return values


_KERNEL_WAVES = 15


def wavelength_chunks(wavelengths):
    """Physical wavelengths per launch, in output order and without padding."""
    return [wavelengths[i : i + _KERNEL_WAVES] for i in range(0, len(wavelengths), _KERNEL_WAVES)]


def kernel_wavelengths(chunk, *, single_chunk):
    """Use width one only for a monochromatic job. Even a one-lane tail stays wide."""
    import numpy as np

    if len(chunk) == _KERNEL_WAVES or (single_chunk and len(chunk) == 1):
        return chunk
    return np.pad(chunk, (0, _KERNEL_WAVES - len(chunk)), mode='edge')


def extra_record(cfg, extra, source_out_name):
    """M3 (shared by scheduler and runner): rows = extra elevations + the -3/-6
    anchors (previews, pack format and a bit-level reuse check against the
    source job's table).  cfg stays the SOURCE job's settings unchanged."""
    if not re.fullmatch('[A-Za-z0-9_-]+', str(source_out_name or '')):
        raise ValueError('E_EXTRA_SOURCE: safe source_out_name required')
    extra = parse_elevations(extra) if isinstance(extra, str) else [float(x) for x in extra]
    if set(extra) & set(float(x) for x in cfg['solar_elevation_deg']):
        raise ValueError('E_EXTRA_ELEVATIONS: already a source table row')
    rows = sorted(set(extra) | {-3.0, -6.0}, reverse=True)
    return dict(
        mode='extra_elevations',
        extra_elevations=sorted(extra, reverse=True),
        table_elevations=rows,
        source_out_name=source_out_name,
    )


def read_states(path, include_parent=False, *, read_json=_read_json):
    """Child IDs shadow entries in the immediate parent, even when marked inactive.

    A queue can hash or verify the bytes in read_json before decoding those same bytes.
    """
    doc = read_json(path)
    states = list(doc['states'])
    if include_parent and doc.get('parent'):
        parent = read_json(path.parent / doc['parent'])['states']
        own = {s['id'] for s in states}
        states.extend(s for s in parent if s['id'] not in own)
    return states


def runnable_by_id(states):
    """Keep file order and duplicates so callers can require one runnable match per requested ID."""
    groups = {}
    for state in states:
        identifier = state['id']
        if state.get('runnable'):
            groups.setdefault(identifier, []).append(state)
    return groups


def refraction_metadata(cfg):
    """Optional table/source record. An absent block denotes straight propagation."""
    if not cfg.get('solar_refraction'):
        return {}
    bent = ['sun_to_scatter', 'sun_to_ground']
    straight = ['scatter_to_scatter', 'ground_to_scatter']
    view = cfg.get('observer_refraction', False)
    (bent if view else straight).append('observer_view')
    return dict(refraction=dict(
        mode='solar_view' if view else 'solar', bent_paths=bent, straight_paths=straight,
        density='US76 hydrostatic dry air below the optical boundary; effective air above; vacuum at air_end',
        dispersion='Ciddor 1996 standard dry air, Eq. 1, at vacuum wavelength',
        solar_elevation='geometric, unrefracted', view_elevation='apparent at the observer',
    ))


def check_refraction_backend(cfg, backend, transport, mlx, *, persistent):
    if cfg.get('observer_refraction') and not cfg.get('solar_refraction'):
        raise ValueError('E_REFRACTION_VIEW: observer_refraction requires solar_refraction')
    if cfg.get('solar_refraction'):
        recorded = cfg.get('kernel') or {}
        if not isinstance(recorded, dict):
            raise ValueError('E_REFRACTION_BACKEND: unreadable kernel settings')
        if (backend not in ('numpy', 'cupy') or mlx.enabled or persistent
                or recorded.get('flags') or recorded.get('ground_sh') or transport.flags or transport.ground_sh
                or transport.ksplit or transport.verify or transport.deterministic or transport.fastmath
                or transport.fmad or transport.fl_project):
            raise ValueError('E_REFRACTION_BACKEND: select standalone NumPy or default CUDA transport')


def state_settings(a, *, geometry_only=False, resolve=None, persistent=False, settings=None):
    """Return the effective state and its cfg using only the input options and assets.

    Geometry prefetch validates grid settings before state overrides, preserving its CLI
    error order. The runner can supply its public per-state resolver at call time.
    """
    found = [s for s in read_states(a.states, True) if s['id'] == a.id and s.get('runnable')]
    if len(found) != 1:
        raise ValueError(f'E_STATE_ID: exactly one runnable state {a.id!r} required in {a.states}')
    if settings is None:
        from .solver_settings import SolverSettings

        settings = SolverSettings.from_environment(os.environ)
    if geometry_only:
        cfg = settings_for(a, settings=settings)
        state = effective_state(found[0], a)
    else:
        state = effective_state(found[0], a)
        cfg = settings_for(a, settings=settings)
        backend = getattr(a, 'backend', 'numpy')
        check_refraction_backend(cfg, backend, settings.transport, settings.mlx, persistent=persistent)
        check_layer_backend(cfg, backend, state, settings.transport, settings.mlx, persistent=persistent)
        check_polarization(cfg, backend, state, settings.transport, settings.mlx, persistent=persistent)
    if resolve is None:
        resolve = resolve_settings
    return state, resolve(cfg, state)
