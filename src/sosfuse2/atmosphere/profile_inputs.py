"""Validate density settings, sampled air and ozone, and homogeneous shells.

The caller supplies either a sampled profile (version 1) or a list of shells
(version 2). Both forms serialize to a state's density.external_profile. These
functions can validate them without loading assets or constructing a solver.
Atmosphere tables and device buffers are assembled in density_profiles.py.
"""

import copy
import json
import math
from typing import Any

import numpy as np

from ..foundation import top
from .density_options import DEFAULTS, options

DEFAULT_STEP = 0.5
PROFILE_STEPS = {step: top.profile_n(step) for step in (0.5, 0.25, 0.125)}
STEP_OF_N = {n: step for step, n in PROFILE_STEPS.items()}
# kernel.cu profile_value literals (inverse spacing, last interval) per node count.
KERNEL_LITERALS = {n: top.profile_kernel_constants(step) for step, n in PROFILE_STEPS.items()}
EXTERNAL_KEYS = ('version', 'z_km', 'table', 'mask', 'normalize_ozone', 'scale')
LAYER_KEYS = ('version', 'kind', 'edges_km', 'air', 'scale')
MAX_LAYERS = 128
MIN_LAYER_KM = 1e-6  # the device skips path pieces of 1e-8 km and less


def _positive(value, error):
    """Check the stored float as well as the input type, including large Python integers."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(error)
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(error) from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(error)
    return number


def check_number_density(value):
    """A supplied O4 reference density must be a finite, positive JSON number."""
    if value is not None:
        error = 'E_O4_N0: air_surface_number_density_m3 must be finite and positive'
        if not isinstance(value, (int, float)):
            raise ValueError(error)
        _positive(value, error)


def profile_n(step):
    """Node count of an allowed step in km."""
    error = 'E_PROFILE_STEP: profile_step_km must be 0.5, 0.25 or 0.125'
    value = _positive(step, error)
    if value not in PROFILE_STEPS:
        raise ValueError(f'{error} (got {step!r})')
    return PROFILE_STEPS[value]


def kernel_kwargs(step):
    """source_solver.Kernel keyword for a resolved step: none at 0.5 km, so the default construction is the historical call."""
    return {} if profile_n(step) == PROFILE_STEPS[DEFAULT_STEP] else dict(profile_step_km=float(step))


def grid(n, *, step=None, top_km=None):
    """PROFILE nodes for n rows; the default grid is np.arange(161)*.5."""
    if step is None:
        if n not in STEP_OF_N:
            raise ValueError(f'E_PROFILE_N: {n} rows ({sorted(STEP_OF_N)} allowed)')
        step = STEP_OF_N[n]
        if top_km is None:
            return np.arange(n) * step
    if top.profile_n(step, top_km) != n:
        raise ValueError('E_PROFILE_N_MISMATCH: profile coordinates disagree with T and S')
    return np.arange(n) * step


def normalization_integral(z, values):
    """Integrate a linear profile over the fixed lower-atmosphere normalization range."""
    z, values = np.asarray(z), np.asarray(values)
    boundary = top.NORMALIZATION_TOP_KM
    if z[-1] < boundary:
        raise ValueError('E_PROFILE_GRID: profile does not cover the normalization range')
    count = int(np.searchsorted(z, boundary, side='right'))
    if z[count - 1] == boundary:
        return np.trapezoid(values[:count], z[:count])
    return np.trapezoid(np.r_[values[:count], np.interp(boundary, z, values)], np.r_[z[:count], boundary])


def validated(z_km, table, mask, normalize_ozone, scale):
    """Checked FP64 copies of an injected profile; every failure is a stable E_PROFILE_* code."""
    try:
        z = np.asarray(z_km)
    except (TypeError, ValueError) as e:
        raise ValueError('E_PROFILE_GRID: z_km not numeric') from e
    if z.ndim != 1 or z.dtype.kind not in 'fiu' or len(z) not in STEP_OF_N:
        raise ValueError(f'E_PROFILE_GRID: z_km must have {sorted(STEP_OF_N)} real nodes')
    z = np.array(z, 'f8')
    if not np.isfinite(z).all() or not np.array_equal(z, grid(len(z))):
        raise ValueError(f'E_PROFILE_GRID: z_km must equal arange(N)*{STEP_OF_N[len(z)]} km (0..{top.TOP_KM:g})')
    try:
        t = np.asarray(table)
    except (TypeError, ValueError) as e:
        raise ValueError('E_PROFILE_TABLE: table not numeric') from e
    if t.dtype.kind not in 'fiu' or t.shape != (len(z), 2):
        raise ValueError(f'E_PROFILE_TABLE: real ({len(z)}, 2) table required (got {t.dtype.str} {t.shape})')
    t = np.array(t, 'f8')
    if not np.isfinite(t).all() or np.any(t < 0):
        raise ValueError('E_PROFILE_TABLE: finite non-negative values required')
    with np.errstate(over='ignore'):
        t32 = t.astype('f4')
        if not np.isfinite(t32).all():
            raise ValueError('E_PROFILE_TABLE: values overflow the FP32 upload')
    if isinstance(mask, (bool, np.bool_)) or not isinstance(mask, (int, np.integer)) or not 0 <= int(mask) <= 3:
        raise ValueError('E_PROFILE_MASK: integer 0..3 required (bit 1 air, bit 2 ozone)')
    mask = int(mask)
    if mask & 1 and t32[0, 0] < np.finfo(np.float32).tiny:
        raise ValueError('E_PROFILE_AIR: surface air density is too small for FP32')
    if mask & 1 and np.any(t[:, 0] <= 0):
        raise ValueError('E_PROFILE_AIR: an active air column must be positive')
    if not isinstance(normalize_ozone, (bool, np.bool_)):
        raise ValueError('E_PROFILE_NORMALIZE: normalize_ozone must be bool')
    scale = _positive(scale, 'E_PROFILE_SCALE: finite positive Rayleigh scale required')
    return z, t, mask, bool(normalize_ozone), scale


def _is_layers(ext):
    return isinstance(ext, dict) and ext.get('kind') == 'layers'


def _validated_layers(edges_km, air, scale, absorbing=False):
    """Checked FP64 copies of homogeneous air shells; every failure is a stable code that names the value."""
    try:
        edges, values = np.asarray(edges_km), np.asarray(air)
    except (TypeError, ValueError) as e:
        raise ValueError('E_LAYERS_AXIS: edges_km and air must be numeric') from e
    if edges.ndim != 1 or edges.dtype.kind not in 'fiu' or not 2 <= len(edges) <= MAX_LAYERS + 1:
        raise ValueError(
            f'E_LAYERS_AXIS: edges_km needs 2 to {MAX_LAYERS + 1} real boundaries (got shape {edges.shape})'
        )
    edges = np.array(edges, 'f8')
    if not np.isfinite(edges).all() or edges[0] != 0:
        raise ValueError(f'E_LAYERS_AXIS: boundaries must be finite and start at 0 km (first is {edges[0]!r})')
    thickness = np.diff(edges)
    with np.errstate(over='ignore', invalid='ignore'):
        uploaded = edges.astype('f4')
        bad = (thickness <= 0) | ~np.isfinite(uploaded[1:]) | ~(np.diff(uploaded) > 0)
    if bad.any():
        i = int(np.argmax(bad))
        raise ValueError(
            f'E_LAYERS_AXIS: boundaries must increase and stay distinct in FP32 ({edges[i]!r}, {edges[i + 1]!r} at {i})'
        )
    if thickness.min() < MIN_LAYER_KM:
        i = int(np.argmin(thickness))
        raise ValueError(
            f'E_LAYERS_AXIS: a shell must be at least {MIN_LAYER_KM} km thick (shell {i} is {edges[i + 1] - edges[i]!r})'
        )
    if values.ndim != 1 or values.dtype.kind not in 'fiu' or len(values) != len(edges) - 1:
        raise ValueError(
            f'E_LAYERS_AIR: one real air value per shell required ({len(edges) - 1}; got shape {values.shape})'
        )
    values = np.array(values, 'f8')
    if not np.isfinite(values).all() or np.any(values < 0):
        i = int(np.argmax(~np.isfinite(values) | (values < 0)))
        raise ValueError(f'E_LAYERS_AIR: finite non-negative values required (shell {i} is {values[i]!r})')
    tiny = np.finfo(np.float32).tiny
    with np.errstate(over='ignore'):
        v32 = values.astype('f4')
    if not np.isfinite(v32).all() or np.any((values > 0) & (v32 < tiny)) or (not absorbing and v32[0] < tiny):
        raise ValueError('E_LAYERS_AIR: values must survive the FP32 upload and the lowest shell must be positive')
    # The O4 profile is this ratio squared in FP32. A path ends at the ground or the top, so its column is at most that
    # times the longest chord of the outer sphere above the ground, the one tangent to the ground.
    chord = 2 * np.sqrt((6371.0 + edges[-1]) ** 2 - 6371.0**2)
    with np.errstate(over='ignore'):
        ratio = v32.max() / (v32[0] if v32[0] > 0 else np.float32(1))
        column = ratio * ratio * np.float32(chord)
    if not np.isfinite(column):
        limit = np.sqrt(float(np.finfo(np.float32).max) / chord)
        raise ValueError(
            f'E_LAYERS_AIR: each shell air must stay below about {limit:.1e} times the lowest shell air '
            '(the O4 column of the shells must be finite in FP32)'
        )
    scale = _positive(scale, 'E_PROFILE_SCALE: finite positive Rayleigh scale required')
    return edges, values, scale


def _layer_absorption(beta, wavelength, air) -> dict[str, Any]:
    if beta is None and wavelength is None:
        return {}
    try:
        values, shape = np.asarray(beta), np.shape(air)
    except (TypeError, ValueError) as exc:
        raise ValueError('E_LAYERS_ABSORPTION: expected one real coefficient per shell') from exc
    if values.ndim != 1 or values.shape != shape or values.dtype.kind not in 'fiu':
        raise ValueError('E_LAYERS_ABSORPTION: expected one real coefficient in km^-1 per shell')
    with np.errstate(over='ignore'):
        uploaded = values.astype('f4')
    if not np.isfinite(uploaded).all() or np.any(values < 0) or np.any((values > 0) & (uploaded < np.finfo('f4').tiny)):
        raise ValueError('E_LAYERS_ABSORPTION: absorption must be nonnegative and representable in FP32')
    if wavelength is not None:
        wavelength = _positive(wavelength, 'E_LAYERS_WAVELENGTH: expected positive wavelength in nm')
    if not np.any(values):
        return {}
    if wavelength is None:
        raise ValueError('E_LAYERS_WAVELENGTH: nonzero absorption needs its wavelength in nm')
    return dict(absorption_km_inv=np.array(values, 'f8'), absorption_wavelength_nm=wavelength)


def layers(state):
    """Validated homogeneous-shell payload dict(edges, air, scale) of a state, or None for every other state."""
    raw = state.get('density', {})
    if not isinstance(raw, dict) or not _is_layers(raw.get('external_profile')):
        return None
    ext = raw['external_profile']
    extra = {'absorption_km_inv', 'absorption_wavelength_nm'}
    if set(ext) not in (set(LAYER_KEYS), set(LAYER_KEYS) | extra) or ext['version'] != 2:
        raise ValueError('E_PROFILE_PAYLOAD: expected version 2 layer fields and optional paired absorption fields')
    absorption = _layer_absorption(ext.get('absorption_km_inv'), ext.get('absorption_wavelength_nm'), ext['air'])
    edges, values, scale = _validated_layers(ext['edges_km'], ext['air'], ext['scale'], bool(absorption))
    return dict(edges=edges, air=values, scale=scale, **absorption)


def layer_domain(state, base=None):
    """Calculation domain of a layered state: the shells own the air up to the boundary, so no upper-air model applies.
    base supplies the boundary and source heights chosen by the settings; without it they follow the shells."""
    lay = layers(state)
    if lay is None:
        raise ValueError('E_LAYERS_TOP: expected an external profile with shell boundaries')
    return domain_for_layers(lay['edges'], profile_step_km(state), base)


def domain_for_layers(edges, step, base=None):
    """Resolve the top once the shell payload and spacing have been checked."""
    if base is None:
        # The last shell boundary must satisfy the same limits as the settings.
        lower = top.Domain().lower_end
        last = float(edges[-1])
        settings: dict[str, float | list[float]] = dict(top_km=last)
        if last > lower:
            settings['upper_heights_km'] = [float(x) for x in edges if x > lower]
        try:
            base = top.resolve(settings, step)
        except ValueError as exc:
            raise ValueError(
                f'E_LAYERS_TOP: the last boundary {last!r} km is not a valid calculation boundary'
            ) from exc
    if base.top_km != edges[-1]:
        raise ValueError(f'E_LAYERS_TOP: the last boundary {edges[-1]!r} km must equal top_km {base.top_km!r}')
    return top.Domain(base.top_km, float(step), base.upper_heights_km, None, tuple(float(x) for x in edges))


def external(state) -> dict[str, Any] | None:
    """Validated external payload (z, FP64 table, mask, normalize_ozone, scale) or None. A layers payload (version 2)
    is validated here too and returns None: layers() reads it."""
    raw = state.get('density', {})
    if not isinstance(raw, dict) or 'external_profile' not in raw:
        return None
    ext = raw['external_profile']
    if _is_layers(ext):
        layers(state)
        return None
    if (
        not isinstance(ext, dict)
        or set(ext) - {'air_surface_number_density_m3'} != set(EXTERNAL_KEYS)
        or ext['version'] != 1
    ):
        raise ValueError(
            'E_PROFILE_PAYLOAD: external_profile needs exactly ' + ', '.join(EXTERNAL_KEYS) + ' (version 1)'
        )
    z, t, mask, normalize, scale = validated(
        ext['z_km'], ext['table'], ext['mask'], ext['normalize_ozone'], ext['scale']
    )
    return dict(
        z=z,
        table=t,
        mask=mask,
        normalize_ozone=normalize,
        scale=scale,
        air_surface_number_density_m3=ext.get('air_surface_number_density_m3'),
    )


def profile_step_km(state):
    """Resolved PROFILE step: an explicit density.profile_step_km, else the external grid, else 0.5 (omitted)."""
    raw = state.get('density', {})
    if not isinstance(raw, dict):
        raise ValueError('E_DENSITY_OPTIONS')
    explicit = 'profile_step_km' in raw
    n = profile_n(raw['profile_step_km']) if explicit else None
    if _is_layers(raw.get('external_profile')):
        return STEP_OF_N[n] if explicit else DEFAULT_STEP  # shells carry no grid of their own
    if 'external_profile' in raw:
        ext = raw['external_profile']
        z = ext.get('z_km') if isinstance(ext, dict) else None
        if isinstance(z, np.ndarray):
            m = z.shape[0] if z.ndim else None
        else:
            m = len(z) if isinstance(z, (list, tuple)) else None
        if m not in STEP_OF_N:
            raise ValueError(f'E_PROFILE_GRID: z_km must have {sorted(STEP_OF_N)} real nodes')
        if explicit and m != n:
            raise ValueError(
                f'E_PROFILE_STEP_CONFLICT: profile_step_km {raw["profile_step_km"]} vs external grid {STEP_OF_N[m]} km'
            )
        return STEP_OF_N[m]
    return STEP_OF_N[n] if explicit else DEFAULT_STEP


def with_options(state, args):
    """CLI string options over the state; profile_step_km/external_profile are kept as given (an omitted step stays
    omitted). A block or any CLI selection must supply all three strings after merging."""
    state = copy.deepcopy(state)
    raw = state.get('density', {})
    if not isinstance(raw, dict):
        raise ValueError('E_DENSITY_OPTIONS')
    raw = dict(raw)
    for key in DEFAULTS:
        value = getattr(args, key, None)
        if value is not None:
            raw[key] = value
    step = getattr(args, 'profile_step_km', None)
    if step is not None:
        count = profile_n(step)
        if 'profile_step_km' in raw and profile_n(raw['profile_step_km']) != count:
            raise ValueError(f'E_PROFILE_STEP_CONFLICT: state {raw["profile_step_km"]} vs requested {step}')
        raw['profile_step_km'] = STEP_OF_N[count]
    if raw or 'density' in state:
        state['density'] = raw
    options(state)
    profile_step_km(state)
    external(state)  # E_PROFILE_* before any expensive work
    return state


def with_profile(state, *, z_km, table, mask, normalize_ozone=False, scale=1.0, air_surface_number_density_m3=None):
    """Deep-copied JSON-serializable state whose density.external_profile is the given table (see module doc).

    The grid fixes profile_step_km; an explicitly different step already in the state is E_PROFILE_STEP_CONFLICT.
    normalize_ozone=False uses column 2 as given (q_eff); True scales the lower normalization range to 15.
    scale is the Rayleigh factor applied to ext[0] (build()['scale'] of the adapted state keeps it)."""
    z, t, mask, normalize, scale = validated(z_km, table, mask, normalize_ozone, scale)
    if normalize and not normalization_integral(z, t[:, 1]) > 0:
        raise ValueError('E_PROFILE_OZONE_ZERO: normalize_ozone needs a positive ozone integral')
    state = copy.deepcopy(state)
    raw = state.get('density', {})
    if not isinstance(raw, dict):
        raise ValueError('E_DENSITY_OPTIONS')
    step = STEP_OF_N[len(z)]
    if 'profile_step_km' in raw and profile_n(raw['profile_step_km']) != len(z):
        raise ValueError(
            f'E_PROFILE_STEP_CONFLICT: profile_step_km {raw["profile_step_km"]} vs external grid {step} km'
        )
    raw: dict[str, Any] = dict(
        dict(raw, **options(state)),
        profile_step_km=step,
        external_profile=dict(
            version=1, z_km=z.tolist(), table=t.tolist(), mask=mask, normalize_ozone=normalize, scale=scale
        ),
    )
    check_number_density(air_surface_number_density_m3)
    if air_surface_number_density_m3 is not None:
        raw['external_profile']['air_surface_number_density_m3'] = air_surface_number_density_m3
    state['density'] = raw
    json.dumps(state, allow_nan=False)
    return state


def with_layers(state, *, edges_km, air, scale=1.0, absorption_km_inv=None, absorption_wavelength_nm=None):
    """Deep-copied JSON-serializable state whose air is constant inside spherical shells (see module doc).

    edges_km are the shell boundaries from 0 km to the calculation boundary (settings top_km), air the value of each
    shell in the units of the air table (scattering = air x Rayleigh coefficient x scale). Optional absorption
    is monochromatic in inverse km, including above 80 km. At most 128 shells."""
    absorption = _layer_absorption(absorption_km_inv, absorption_wavelength_nm, air)
    edges, values, scale = _validated_layers(edges_km, air, scale, bool(absorption))
    if absorption:
        absorption['absorption_km_inv'] = absorption['absorption_km_inv'].tolist()
    state = copy.deepcopy(state)
    raw = state.get('density', {})
    if not isinstance(raw, dict):
        raise ValueError('E_DENSITY_OPTIONS')
    state['density'] = dict(
        dict(raw, **options(state)),
        external_profile=dict(
            version=2, kind='layers', edges_km=edges.tolist(), air=values.tolist(), scale=scale, **absorption
        ),
    )
    profile_step_km(state)
    json.dumps(state, allow_nan=False)
    return state
