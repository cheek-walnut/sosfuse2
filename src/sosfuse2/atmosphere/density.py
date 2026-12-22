"""Density profile API, column corrections and solver attachment."""

import hashlib
import json
import os

import numpy as np

from ..foundation import paths as paths, top
from .component_options import MOLECULAR_COLUMNS

# Keep the existing density API for callers that construct states here.
from .density_options import (
    CHOICES as CHOICES,
    DEFAULTS as DEFAULTS,
    EXTRA as EXTRA,
    LEGACY,
    add_arguments as add_arguments,
    options as options,
)
from .profile_inputs import (
    DEFAULT_STEP as DEFAULT_STEP,
    EXTERNAL_KEYS as EXTERNAL_KEYS,
    KERNEL_LITERALS as KERNEL_LITERALS,
    LAYER_KEYS as LAYER_KEYS,
    MAX_LAYERS as MAX_LAYERS,
    MIN_LAYER_KM as MIN_LAYER_KM,
    PROFILE_STEPS as PROFILE_STEPS,
    STEP_OF_N as STEP_OF_N,
    _validated as _validated,
    check_number_density as check_number_density,
    domain_for_layers as domain_for_layers,
    external as external,
    grid as grid,
    kernel_kwargs as kernel_kwargs,
    layer_domain as layer_domain,
    layers as layers,
    normalization_integral as normalization_integral,
    profile_n as profile_n,
    profile_step_km as profile_step_km,
    with_layers as with_layers,
    with_options as with_options,
    with_profile as with_profile,
)
from .density_profiles import (
    ASSET_KEY as ASSET_KEY,
    ASSET_SHA256 as ASSET_SHA256,
    ASSET_SHA256_SUPERSEDED as ASSET_SHA256_SUPERSEDED,
    asset_path as asset_path,
    LEGACY_COLUMN as LEGACY_COLUMN,
    ASSET_TOP_KM as ASSET_TOP_KM,
    ASSET_STEP_KM as ASSET_STEP_KM,
    ASSET_N as ASSET_N,
    load_asset as load_asset,
    require_asset_range as require_asset_range,
    no2_asset as no2_asset,
    no2_profile as no2_profile,
    EXP8_NUMBER_DENSITY as EXP8_NUMBER_DENSITY,
    domain_of as domain_of,
    build as build,
    NORMALIZATION_ASSET as NORMALIZATION_ASSET,
    layer_values as layer_values,
    layer_buffer as layer_buffer,
    profile_identity as profile_identity,
    check_consumed as check_consumed,
    optics_n as optics_n,
    upload_buffer as upload_buffer,
    evidence as evidence,
    interpolate32 as interpolate32,
    profiles as profiles,
    molecular_profiles as molecular_profiles,
)


def __getattr__(name):  # PEP 562: density.ASSET materialises the asset on first use
    if name == 'ASSET':
        return asset_path()
    raise AttributeError(name)


def column_identity(optics):
    """Only integrated shapes/grid/normalization, without optical coefficients."""
    from .slant_columns import molecular

    fields = dict(components=[molecular(optics, k) for k in range(4)])
    if 'absorption_wavelength_nm' in optics:
        fields['layers'] = profile_identity(optics)['layers']
    return dict(fields, sha256=hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest())


SUN_METHOD_ENV = 'SOSFUSE2_SUN_METHOD'
SUN_METHODS = ('gl', 'exact')


def sun_method():
    """The one reading of SOSFUSE2_SUN_METHOD.

    gl (unset/empty = default) = the accepted rules: GL32 solar-table rows, GL24 cell->ground rays.
    exact = the selected PROFILE columns of those two tables by the FP64 closed form (exact_profile_columns).
    Main-ray endpoint columns (correct_columns, column_table.method) never read it. Callers resolve it once and pass
    the value to their workers; host_cache (sun02/ground) and stratosphere._geometry_key key on it."""
    value = os.environ.get(SUN_METHOD_ENV, '').strip() or 'gl'
    if value not in SUN_METHODS:
        raise ValueError('E_SUN_METHOD: expected gl or exact')
    return value


def exact_profile_columns(p, d, end, optics, selected=(0, 1, 2, 3)):
    """Integrate the selected air/O3/NO2/O4 profiles along the straight path [0, end].
    The result has shape (n, 4), with values filled only for the selected components.

    = column_table.exact_columns (closed shell integrals of the piecewise-linear table, both tangent sides; q=0 outside
    0..domain.top_km) + q(0) times the path length inside the ground sphere. Above the top, the default domain
    uses the top value and extended domains contribute zero.
    Real paths have neither (they end on the ground or the top), but the ground-shell half chord sqrt((R-rho)(R+rho))
    of a ray leaving the ground almost horizontally loses digits (rho~R): without the q(0) term such a ray dropped up to
    4e-5 km of air (stage 0(b) exact_check). The extra lengths use the closed form's own first/last shell chords, so the
    two partition the path consistently. The path is the caller's: unchanged ray (x=0 mu=mg+1e-9) and
    end=probe.boundaries(p,d)[:,-1] (ground end, zero length at the top). Base/unselected columns, strato columns and the
    Rayleigh scale are not touched here."""
    from .slant_columns import R as RADIUS, exact_columns, molecular

    domain = domain_of(optics)
    TOP = domain.top_km

    d = np.asarray(d, 'f8')
    p = np.broadcast_to(p, d.shape)
    end = np.asarray(end, 'f8')
    out = np.zeros((len(d), 4))
    sa = np.sum(p * d, axis=-1)
    rho = np.sqrt(np.maximum(np.sum(p * p, axis=-1) - sa * sa, 0))
    sb = sa + end  # as exact_columns

    def inside(radius):
        c = np.sqrt(np.maximum((radius - rho) * (radius + rho), 0))
        return np.maximum(np.minimum(sb, c) - np.maximum(sa, -c), 0)

    below = inside(RADIUS)
    above = np.maximum(end - inside(RADIUS + TOP), 0) if TOP == top.TOP_KM else np.zeros_like(end)
    t = molecular_profiles(np.array([0.0, TOP]), optics)
    if (
        type(selected) is tuple
        and len(selected) == 2
        and all(type(k) is int for k in selected)
        and selected == (2, 3)
        and type(optics) is dict
        and optics['mask'] & 1
    ):
        from . import slant_columns

        pair = slant_columns._minor_pair(optics, rho, sa, sb, molecular, exact_columns)
        if pair is not None:
            out[:, 2] = pair[1] + t[0, 2] * below + t[-1, 2] * above
            out[:, 3] = pair[0] + t[0, 3] * below + t[-1, 3] * above
            if not np.isfinite(out).all():
                raise ValueError('E_SUN_METHOD_NONFINITE')
            return out
    for k in selected:
        if 'absorption_wavelength_nm' in optics and k in (0, 1):
            lay = optics['layers']
            values = lay['air' if k == 0 else 'absorption_km_inv']
            last = below
            for edge, value in zip(lay['edges'][1:], values):
                total = inside(RADIUS + edge)
                out[:, k] += (total - last) * value
                last = total
            continue
        if k >= 2 or optics['mask'] & (1 << k):
            out[:, k] = exact_columns(molecular(optics, k), p, d, end) + t[0, k] * below + t[-1, k] * above
    if not np.isfinite(out).all():
        raise ValueError('E_SUN_METHOD_NONFINITE')
    return out


_DEFAULT_EXACT_PROFILE_COLUMNS = exact_profile_columns


def correct_columns(p, d, base, old, optics, n=24, *, end=None):
    """Only selected columns change; accepted segment decomposition and GL order."""
    out = np.array(base, copy=True)
    selected = [(col, k) for k, col in enumerate(MOLECULAR_COLUMNS) if k >= 2 or optics['mask'] & (1 << k)]
    sums = np.zeros((len(d), 4))
    p = np.broadcast_to(p, np.shape(d))
    for active, q, r, ds, prefix in old.geometry_segments(p, d, n):
        sums[active] += np.sum(molecular_profiles(r - 6371.0, optics) * ds[..., None], axis=1)
    # New absorbers split at their profile knots even in the historical GL mode;
    # the original air/ozone quadrature and its rounding remain unchanged.
    if end is None:
        end = old.probe.boundaries(p, d)[:, -1]
    sums[:, 2:] = exact_profile_columns(p, d, end, optics, selected=(2, 3))[:, 2:]
    if 'absorption_wavelength_nm' in optics:
        sums[:, :2] = exact_profile_columns(p, d, end, optics, selected=(0, 1))[:, :2]
    for col, k in selected:
        out[:, col] = sums[:, k]
    return out


def replace(base, corrected, optics):
    out = np.array(base, copy=True)
    if corrected is not None:
        for k, col in enumerate(MOLECULAR_COLUMNS):
            if k >= 2 or optics['mask'] & (1 << k):
                out[:, col] = corrected[:, k]
    return out


def attach(s, scope, defer_ground=False):
    if hasattr(s, 'density_optics'):
        return s.density_optics
    ext = s.ext[[0, 2]].copy()
    sun_col = s.geo.sun.col
    saved = {name: getattr(s, name) for name in ('hr', 'density_sun_method') if hasattr(s, name)}
    try:
        return _attach(s, scope, defer_ground)
    except BaseException:
        s.ext[[0, 2]] = ext
        s.geo.sun.col = sun_col
        for name in ('hr', 'density_sun_method'):
            if name in saved:
                setattr(s, name, saved[name])
            elif hasattr(s, name):
                delattr(s, name)
        raise


def _attach(s, scope, defer_ground):
    optics = build(s.fuse_state, getattr(scope, 'domain', None))
    old = scope.b.sh.old
    sun = s.geo.sun
    optics['old'] = old
    if 'absorption_wavelength_nm' in optics:
        if list(s.wl) != [optics['absorption_wavelength_nm']]:
            raise ValueError('E_LAYERS_WAVELENGTH: absorption and solver wavelengths differ')
        # Ozone is excluded by layer_scope. Its attenuation-only slot carries shell beta_a in km^-1.
        s.ext[2] = 1.0
    s.ext[0] *= optics['scale']
    if optics['mask'] & 1:
        s.hr = profiles(s.geo.h, optics)[:, 0]
    method = sun_method()  # once for the sun table and the first-ground rays, cached or not
    s.density_sun_method = method  # run record (run_state meta.json profile.sun_method); not part of optics
    if scope.prepare_cached_profile(s, optics, method, defer_ground):
        s.density_optics = optics
        return optics
    grid = sun.col.copy()
    for i, h in enumerate(sun.h):
        r = 6371.0 + h
        mg = -np.sqrt(max(0.0, 1 - (6371.0 / r) ** 2))
        mu = mg + (1 - mg) * sun.x**2
        mu[0] = mg + 1e-9
        p = np.column_stack([np.zeros(len(mu)), np.zeros(len(mu)), np.full(len(mu), r)])
        d = np.column_stack([np.sqrt(np.maximum(1 - mu * mu, 0)), np.zeros(len(mu)), mu])
        if method == 'exact':
            grid[i] = replace(grid[i], exact_profile_columns(p, d, old.probe.boundaries(p, d)[:, -1], optics), optics)
        else:
            grid[i] = correct_columns(p, d, grid[i], old, optics, 32)
    sun.col = grid  # In-memory only: saved legacy sun_columns.npz is untouched.
    original = old.total_columns
    if method == 'exact':
        old.total_columns = lambda p, d, n: replace(
            original(p, d, n), exact_profile_columns(p, d, old.probe.boundaries(p, d)[:, -1], optics), optics
        )
    else:
        old.total_columns = lambda p, d, n: correct_columns(p, d, original(p, d, n), old, optics, n)
    try:
        if not defer_ground:
            s.prepare_ground()
    finally:
        old.total_columns = original
    s.density_optics = optics
    return optics


def connection_metadata(s, optics):
    """Measure the final, already scaled coefficient; do not apply normalization again."""
    from . import rayleigh
    from .upper_air import ASSET_SHA256, sample

    step = optics['domain'].step_km
    boundary_value = optics['table'][int(80. / step), 0]
    beta = np.asarray(s.ext[0], 'f8') * boundary_value
    _, meta = sample([80.])
    _, _, lower_air, _ = load_asset()
    # sigma() is cm²/molecule; cm² -> m² and m^-1 -> km^-1.
    absolute = rayleigh.sigma(rayleigh.vacuum_nm(s.wl)) * 1e-4 * meta['n_tot_80_m3'] * 1e3
    return dict(policy='continuous Rayleigh coefficient at lower support boundary',
                wavelength_nm=np.asarray(s.wl, 'f8').tolist(), beta_rayleigh_80_minus_per_km=beta.tolist(),
                lower_profile_80=float(boundary_value), normalization_scale=float(optics['scale']),
                lower_profile_normalization_factor=float(boundary_value / lower_air[-1]),
                absolute_us76_ratio=(beta / absolute).tolist(),
                absolute_cross_section='On Rayleigh Optical Depth Calculations, engine air-to-vacuum wavelength conversion',
                n_tot_80_m3=meta['n_tot_80_m3'], asset_sha256=ASSET_SHA256)


def metadata(s):
    optics = getattr(s, 'density_optics', None)
    if optics is None:
        return dict(LEGACY)
    result = dict(optics['meta'])
    if domain_of(optics).upper_air == 'us76_neff':
        result['upper_air_connection'] = connection_metadata(s, optics)
    return result


def chunk_metadata(s, wavelengths, previous):
    """Append only measured lanes from this solver to the table's density metadata."""
    result = metadata(s)
    connection = result.get('upper_air_connection')
    if connection is None:
        return result
    count = len(wavelengths)
    prior = previous['upper_air_connection'] if previous is not None else {}
    for key in ('beta_rayleigh_80_minus_per_km', 'absolute_us76_ratio', 'wavelength_nm'):
        connection[key] = prior.get(key, []) + connection[key][:count]
    return result
