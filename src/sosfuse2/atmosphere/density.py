"""Density tables; immutable endpoint caches retain historical columns.

PROFILE grid: nodes from the surface to the calculation boundary at density.profile_step_km in {0.5, 0.25, 0.125}
(by default 0..80 km and 161/321/641 rows, linear interpolation, air/ozone plus NO2, mask bits 1/2 select air/ozone). Omitted = 0.5 = the historical air/ozone table,
built by the unchanged expressions (no interpolation, no renormalization). The asset (v1, 161 x 0.5 km) is normalized on
its own grid first; 0.25/0.125 are the same piecewise-linear function sampled on the finer grid (no new information).

External tables (with_profile) carry their own grid, mask and Rayleigh scale; normalize_ozone=False uses the ozone/q_eff
column as given. A caller that replaces only q_eff keeps the air table, air mask and scale of the state it adapts:

    base = build(dict(state, density=dict(state.get('density', {}), **options(state), profile_step_km=.125)))   # asset air on the grid
    z = grid(len(base['table']))   # 641 nodes, 0.125 km
    q = <q_eff evaluated on z>     # e.g. Model.effective(shape, i, step=.125); never an upsampled 0.5 km table
    state2 = with_profile(state, z_km=z, table=np.column_stack([base['table'][:, 0], q]),
                          mask=base['mask'] | 2, normalize_ozone=False, scale=base['scale'],
                          air_surface_number_density_m3=base['meta']['o4']['n0'])   # O4 (on by default) needs it: E_O4_N0

The external API remains two columns; NO2 is supplied from its packaged shape. Errors are E_PROFILE_* codes.

Homogeneous shells (with_layers) are a second kind of external profile, version 2: boundaries from the surface to the
calculation boundary, one air value per shell, and optional monochromatic absorption in inverse km. Transport splits
the path at shell boundaries (kernel symbol LAYERED_AIR, backends/numpy_reference.py split_layers) and integrates
the solar column in closed form. Rayleigh supplies the scattering over a black surface
(solve/configuration.py layer_scope). Errors are E_LAYERS_* codes.
"""

import hashlib
import json
import os
from uuid import uuid4
from functools import lru_cache

import numpy as np

from ..foundation import paths, top
from .components import MOLECULAR_COLUMNS

# Keep the existing density API for callers that construct states here.
from .density_options import (
    CHOICES as CHOICES,
    DEFAULTS as DEFAULTS,
    EXTRA as EXTRA,
    LEGACY,
    add_arguments as add_arguments,
    options,
)
from .profile_inputs import (
    DEFAULT_STEP,
    EXTERNAL_KEYS as EXTERNAL_KEYS,
    KERNEL_LITERALS as KERNEL_LITERALS,
    LAYER_KEYS as LAYER_KEYS,
    MAX_LAYERS as MAX_LAYERS,
    MIN_LAYER_KM as MIN_LAYER_KM,
    PROFILE_STEPS,
    STEP_OF_N,
    _validated as _validated,
    check_number_density,
    domain_for_layers,
    external,
    grid,
    kernel_kwargs as kernel_kwargs,
    layer_domain as layer_domain,
    layers,
    normalization_integral,
    profile_n as profile_n,
    profile_step_km,
    with_layers as with_layers,
    with_options as with_options,
    with_profile as with_profile,
)

# The US1976 + IPRT ozone-shape profile asset is not redistributed with the package: it is generated once, on first use, from the IPRT inputs (iprt.fetch, pinned sha256) into the work root and
# checked against the pinned digest. The pin is the platform-independent (decimal) generator's output, measured identical on
# arm64/Python 3.14 and x86_64/Python 3.12; the earlier float64 asset a7ccf7b1… differed per platform in the last
# ulp and is superseded (values within 4.7e-15 relative, generate_density_profile docstring). Provenance (code_hashes, reference
# identity, block identity) always uses the logical key ASSET_KEY, wherever the file physically lives. `density.ASSET`
# stays usable as a Path (module __getattr__).
ASSET_KEY = 'sosfuse2/assets/usstd76_profile.json'
ASSET_SHA256 = '05dfeb6e158e97fcccd2af30e3fd55ad1ea11fa0c8a58be51bd214de506c5795'
# Digests of earlier generations of the same logical asset (same formulas, inputs and normalization; only the arithmetic
# implementation differed). Readers of blocks and tables made with them accept them as the same ozone profile
# (ozone_temperature.same_profile_identity, docs/PROVENANCE_V3.md "Superseded asset digests"); they are never produced again.
# a7ccf7b1…: the float64/numpy generator, values within 4.7e-15 of the decimal asset and platform dependent in the
# last ulp, which is why the decimal generator replaced it.
ASSET_SHA256_SUPERSEDED = ('a7ccf7b152de5d82c3c47759e55b92cd558e64f8d4e8584623d92e78670c3020',)
_PACKAGED = paths.ASSETS / 'usstd76_profile.json'  # present only in a tree that still carries the file


def asset_path(offline=None):
    """Path of usstd76_profile.json: the packaged copy if the tree has one (checked against the pin like every other copy), else the work-root copy, generated from the IPRT inputs when missing and refused (E_DENSITY_ASSET_SHA256)
    unless it reproduces the pinned bytes."""
    if _PACKAGED.is_file():
        got = hashlib.sha256(_PACKAGED.read_bytes()).hexdigest()
        if got != ASSET_SHA256:
            raise RuntimeError(
                f'E_DENSITY_ASSET_SHA256: packaged usstd76_profile.json is {got}, expected {ASSET_SHA256}'
            )
        return _PACKAGED
    target = paths.work_root() / 'assets' / 'usstd76_profile.json'
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == ASSET_SHA256:
        return target
    from . import usstd76

    text = usstd76.text(offline)
    digest = hashlib.sha256(text.encode()).hexdigest()
    if digest != ASSET_SHA256:
        raise RuntimeError(
            f'E_DENSITY_ASSET_SHA256: regenerated usstd76_profile.json is {digest}, expected {ASSET_SHA256}'
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(f'.{os.getpid()}.{uuid4().hex}.tmp')
    try:
        tmp.write_text(text)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def __getattr__(name):  # PEP 562: density.ASSET materialises the asset on first use
    if name == 'ASSET':
        return asset_path()
    raise AttributeError(name)


LEGACY_COLUMN = 8 * (-np.expm1(-top.NORMALIZATION_TOP_KM / 8))
# Coordinates of the v1 density, NO2 and temperature assets.
ASSET_TOP_KM = 80.0
ASSET_STEP_KM = 0.5
ASSET_N = int(ASSET_TOP_KM / ASSET_STEP_KM) + 1


def load_asset():
    # Preserve the download and digest errors from the asset provider.
    path = asset_path()
    try:
        data = json.loads(path.read_text())
        z = np.asarray(data['altitude_km'], float)
        air = np.asarray(data['air_number_density_ratio'], float)
        oz = np.asarray(data['ozone_number_density_m3'], float)
        if data['version'] != 1 or not np.array_equal(z, np.arange(ASSET_N) * ASSET_STEP_KM):
            raise ValueError()
        if (
            air.shape != z.shape
            or oz.shape != z.shape
            or not np.isfinite([air, oz]).all()
            or np.any(air <= 0)
            or np.any(oz < 0)
            or not np.any(oz > 0)
            or air[0] != 1
        ):
            raise ValueError()
        tau = float(data['rayleigh_tau550_0_80'])
        if not np.isfinite(tau) or tau <= 0:
            raise ValueError()
    except (KeyError, ValueError, TypeError, OSError) as e:
        raise ValueError('E_DENSITY_ASSET') from e
    return data, z, air, oz


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def require_asset_range(name, asset_z, requested_z):
    """Refuse requests above an asset's coordinates before interpolation."""
    requested = np.asarray(requested_z)
    if not np.isfinite(requested).all():
        raise ValueError(f'E_ASSET_RANGE: {name}: non-finite requested altitude')
    if requested.size:
        end = float(np.max(requested))
        asset_end = float(np.asarray(asset_z)[-1])
        if end > asset_end:
            raise ValueError(f'E_ASSET_RANGE: {name}: asset end {asset_end:.17g} km, requested end {end:.17g} km')


def _freeze(optics):
    optics['table'].flags.writeable = False  # attach() consumers share it; a changed table needs a new optics/Solver
    return optics


@lru_cache(None)
def no2_asset():
    path = paths.ASSETS / 'no2_afglus_profile.json'
    raw = path.read_bytes()
    data = json.loads(raw)
    z = np.asarray(data['altitude_km'], 'f8')
    v = np.asarray(data['no2_number_density_m3'], 'f8')
    if (
        not np.array_equal(z, np.arange(ASSET_N) * ASSET_STEP_KM)
        or v.shape != z.shape
        or not np.isfinite(v).all()
        or np.any(v < 0)
        or not v.max() > 0
    ):
        raise ValueError('E_NO2_PROFILE_ASSET')
    f = v / v.max()
    if not np.isfinite(f.astype('f4')).all() or np.any((f > 0) & (f.astype('f4') == 0)):
        raise ValueError('E_NO2_PROFILE_FP32')
    z.flags.writeable = f.flags.writeable = False
    from ..foundation.content_identity import asset_identity

    return z, f, asset_identity(raw, 'no2_afglus_profile.json')


def no2_profile(h):
    z, f, _ = no2_asset()
    require_asset_range('no2_afglus_profile.json', z, h)
    return np.interp(h, z, f)


EXP8_NUMBER_DENSITY = 2.5469e25  # molecules per cubic metre at the surface


def _minor_columns(optics, step, state, n0):
    z = grid(PROFILE_STEPS[step])
    f = no2_profile(z)
    optics['table'] = np.column_stack([optics['table'], f])
    optics['air_surface'] = float(optics['table'][0, 0]) if optics['mask'] & 1 else 1.0
    if optics['air_surface'] == 0 and optics['meta'].get('origin') == 'layers':
        optics['air_surface'] = 1.0  # O4 is disabled for shells, including an absorption-only lowest shell
    if not np.isfinite(optics['air_surface']) or optics['air_surface'] <= 0:
        raise ValueError('E_PROFILE_AIR: air_surface must be finite and positive')
    from .components import o4_enabled, reference_active

    check_number_density(n0)
    if o4_enabled(state) and n0 is None and not reference_active():
        raise ValueError('E_O4_N0: external profile needs air_surface_number_density_m3 when O4 is enabled')
    from .rayleigh import coefficient

    air_column = float(normalization_integral(z, optics['table'][:, 0])) if optics['mask'] & 1 else LEGACY_COLUMN
    optics['meta']['rayleigh_tau550'] = (
        air_column * optics['scale'] * float(0.013558 if reference_active() else coefficient(550.0))
    )
    optics['meta'].update(
        no2=dict(
            asset_sha256=no2_asset()[2],
            normalization='maximum=1',
            H_f_km=float(normalization_integral(z, f)),
            source='afglus asset (also for external air/ozone)',
            grid_step_km=step,
        ),
        o4=dict(shape='square of interpolated air / air_surface', air_surface=optics['air_surface'], n0=n0),
    )


def domain_of(optics):
    """Read the explicit grid or recover the step of a lower-atmosphere profile."""
    if 'domain' in optics:
        return optics['domain']
    return top.Domain(step_km=optics.get('meta', {}).get('profile_step_km', DEFAULT_STEP))


def _resolve_domain(state, domain, step, lay):
    if domain is None:
        domain = top.Domain(step_km=step) if lay is None else domain_for_layers(lay['edges'], step)
    if domain.step_km != step:
        raise ValueError('E_SETTINGS_TOP: PROFILE spacing differs from the execution domain')
    if lay is not None or domain.layer_edges_km:
        if (
            lay is None
            or domain.layer_edges_km != tuple(float(x) for x in lay['edges'])
            or domain.top_km != lay['edges'][-1]
        ):
            raise ValueError('E_LAYERS_TOP: the execution domain does not carry the shell boundaries of this state')
        return domain
    if domain.top_km > top.NORMALIZATION_TOP_KM:
        raw = state.get('density', {})
        if raw.get('density_profile') != 'usstd76' or 'external_profile' in raw:
            raise ValueError('E_SETTINGS_TOP: extended top requires explicit usstd76 air without external PROFILE')
        if domain.upper_air not in ('vacuum', 'us76_neff'):
            raise ValueError('E_SETTINGS_TOP: upper_air must be vacuum or us76_neff')
    return domain


def _apply_domain(optics, domain, lay):
    """Keep the lower normalization and extend only the sampled air column."""
    if lay is None and domain.top_km == top.TOP_KM:
        return

    lower = optics['table']
    table = np.zeros((domain.n, 3), 'f8')
    table[: len(lower)] = lower
    if lay is not None:
        from .rayleigh import coefficient

        table[:, 0] = layer_values(np.arange(domain.n) * domain.step_km, lay)
        shells = dict(edges=lay['edges'], air=lay['air'])
        if 'absorption_km_inv' in lay:
            shells['absorption_km_inv'] = lay['absorption_km_inv']
            optics['absorption_wavelength_nm'] = lay['absorption_wavelength_nm']
        # The validation step already made private FP64 copies of every array.
        for values in shells.values():
            values.flags.writeable = False
        optics['layers'] = shells
        air_column = optics['meta']['layers']['air_integral_km']
        optics['meta']['rayleigh_tau550'] = air_column * optics['scale'] * float(coefficient(550.0))
    elif domain.upper_air == 'us76_neff':
        from .upper_air import sample

        last = len(lower) - 1
        heights = np.arange(last, domain.n) * domain.step_km
        ratio, _ = sample(heights)
        table[last:, 0] = lower[last, 0] * ratio

    optics.update(table=table, domain=domain)
    optics['meta'].update(domain=domain.identity(), profile_step_km=domain.step_km)


def build(state, domain=None):
    """Build a private table, then sign and freeze its final, domain-specific values."""
    from .components import no2_du

    opt = options(state)
    lay = layers(state)
    step = profile_step_km(state)
    domain = _resolve_domain(state, domain, step, lay)
    no2_du(state)  # Validate the amount. Only its profile shape enters the cache identity.

    if lay is not None:
        optics, n0 = _layered(opt, step, lay), None
    elif (ext := external(state)) is not None:
        optics, n0 = _external(opt, step, ext), ext.get('air_surface_number_density_m3')
    elif opt == LEGACY:
        optics, n0 = _analytic(opt, step), EXP8_NUMBER_DENSITY
    else:
        optics, n0 = _from_asset(opt, step)

    _minor_columns(optics, step, state, n0)
    _apply_domain(optics, domain, lay)
    optics['meta']['profile_identity'] = profile_identity(optics)['sha256']
    return _freeze(optics)


def _analytic(opt, step):
    z = grid(PROFILE_STEPS[step])
    return dict(
        table=np.column_stack([np.exp(-z / 8), np.maximum(0, 1 - np.abs(z - 25) / 15)]),
        mask=0,
        scale=1.0,
        meta=dict(
            **opt,
            asset_sha256=None,
            origin='analytic',
            profile_step_km=step,
            normalization='analytic exp8/triangle',
            rayleigh_tau550=0.013558 * LEGACY_COLUMN,
        ),
    )


def _from_asset(opt, step):
    data, z, air, oz = load_asset()
    require_asset_range('usstd76_profile.json', z, [top.NORMALIZATION_TOP_KM])
    table = np.column_stack(
        [air * LEGACY_COLUMN / normalization_integral(z, air), oz * 15 / normalization_integral(z, oz)]
    )
    mask = (1 if opt['density_profile'] == 'usstd76' else 0) | (2 if opt['ozone_profile'] == 'usstd76' else 0)
    scale = 1.0 if opt['rayleigh_column'] == 'keep' else data['rayleigh_tau550_0_80'] / (0.013558 * LEGACY_COLUMN)
    optics = dict(
        table=table,
        mask=mask,
        scale=scale,
        meta=dict(
            **opt,
            asset_sha256=hashlib.sha256(asset_path().read_bytes()).hexdigest(),
            rayleigh_tau550=0.013558 * LEGACY_COLUMN * scale,
            ozone_column='state ozone_du preserved',
            interpolation='linear 0.5 km',
        ),
    )
    if step != DEFAULT_STEP or len(z) != PROFILE_STEPS[step]:
        # Normalized on the asset's own 161 nodes above; linear refinement keeps the function (and its integrals).
        fine = grid(PROFILE_STEPS[step])
        require_asset_range('usstd76_profile.json', z, fine)
        optics['table'] = np.column_stack([np.interp(fine, z, table[:, k]) for k in (0, 1)])
        optics['meta'].update(
            interpolation=f'linear {step} km (asset 0.5 km nodes, linear refinement)',
            profile_step_km=step,
            origin='asset',
            normalization=NORMALIZATION_ASSET,
        )
    n0 = data['air_sea_level_number_density_m3'] if opt['density_profile'] == 'usstd76' else EXP8_NUMBER_DENSITY
    return optics, n0


NORMALIZATION_ASSET = 'asset: air*LEGACY_COLUMN/trapezoid, ozone*15/trapezoid on the 0.5 km asset nodes'


def _external(opt, step, ext):
    z, table = ext['z'], np.array(ext['table'], 'f8')
    if ext['normalize_ozone']:
        total = normalization_integral(z, table[:, 1])
        if not total > 0:
            raise ValueError('E_PROFILE_OZONE_ZERO: normalize_ozone needs a positive ozone integral')
        table[:, 1] = table[:, 1] * 15 / total
    scale = ext['scale']
    optics = dict(
        table=table,
        mask=ext['mask'],
        scale=scale,
        meta=dict(
            **opt,
            asset_sha256=None,
            origin='external',
            profile_step_km=step,
            interpolation=f'linear {step} km (external nodes)',
            normalization=(
                (
                    'ozone column scaled to 15 on the injected grid'
                    if top.TOP_KM == top.NORMALIZATION_TOP_KM
                    else f'ozone column scaled to 15 on 0..{top.NORMALIZATION_TOP_KM:g} km'
                )
                if ext['normalize_ozone']
                else 'none: injected values used as given'
            ),
            input_table_sha256=_sha(ext['table']),
            air_integral_km=float(np.trapezoid(table[:, 0], z)),
            ozone_integral_km=float(np.trapezoid(table[:, 1], z)),
            rayleigh_tau550=0.013558 * LEGACY_COLUMN * scale,
            ozone_column='state ozone_du times ozone_integral_km/15',
            note='density/ozone/rayleigh strings are metadata only; mask and scale come from the external payload',
        ),
    )
    return optics


def layer_values(h, lay):
    """Air of the shell that holds each height: a boundary belongs to the shell above it, the top to the last shell."""
    h = np.asarray(h, float)
    index = np.clip(np.searchsorted(lay['edges'], h, side='right') - 1, 0, len(lay['air']) - 1)
    return np.where(h > lay['edges'][-1], 0.0, lay['air'][index])


def layer_buffer(optics):
    """FP32 tail the transport reads after the solar-table heights: shell count, boundaries, air per shell, and for
    each boundary the part of its FP64 value that the FP32 boundary drops. The differences of boundaries on the
    device add that part, so the thickness of a shell is the FP64 thickness also when its boundaries are not FP32
    numbers; it is zero for boundaries that are."""
    lay = optics['layers']
    edges = np.asarray(lay['edges'], 'f8')
    count = len(lay['air'])
    tail = [edges, lay['air'], edges - edges.astype('f4')]
    if 'absorption_km_inv' in lay:
        count = -count  # signed count tags the optional array after the boundary residuals
        tail.append(lay['absorption_km_inv'])
    return np.concatenate([[count], *tail]).astype('f4')


def _layered(opt, step, lay):
    """Lower-range optics of homogeneous shells. The table samples the shells on the PROFILE grid for host by-products
    (node densities, end columns, ground preparation); the transport reads the shells themselves."""
    z = grid(PROFILE_STEPS[step])
    return dict(
        table=np.column_stack([layer_values(z, lay), np.zeros_like(z)]),
        mask=3,
        scale=lay['scale'],
        meta=dict(
            **opt,
            asset_sha256=None,
            origin='layers',
            profile_step_km=step,
            interpolation='homogeneous shells; the table samples them for host by-products only',
            normalization='none: shell values used as given',
            layers=dict(
                count=len(lay['air']),
                edges_sha256=_sha(lay['edges']),
                air_sha256=_sha(lay['air']),
                air_integral_km=float(lay['air'] @ np.diff(lay['edges'])),
            ),
            ozone_column='none: ozone is refused for shells',
            note='density/ozone/rayleigh strings are metadata only; air and scale come from the shells',
        ),
    )


def profile_identity(optics):
    """What every PROFILE consumer (host sun/endpoint/ground, device memo, column tables, strato memo) must key on:
    grid, interpolation, mask, scale, normalization, origin and the effective FP64 table bytes (after validation and
    normalization). Two tables with equal integrals but different shapes, or two wavelengths' q_eff, differ here."""
    check_consumed(optics, where='profile_identity')
    t = np.ascontiguousarray(optics['table'], 'f8')
    n = int(t.shape[0])
    meta = optics.get('meta', {})
    fields = dict(
        version=1,
        n=n,
        step_km=domain_of(optics).step_km,
        top_km=domain_of(optics).top_km,
        interpolation='linear',
        mask=int(optics['mask']),
        scale=float(optics['scale']).hex(),
        origin=meta.get('origin', 'asset'),
        normalization=meta.get('normalization', NORMALIZATION_ASSET),
        source_sha256=meta.get('asset_sha256'),
        table=dict(shape=list(t.shape), dtype=t.dtype.str, sha256=_sha(t)),
    )
    if 'domain' in optics:
        fields['domain'] = domain_of(optics).identity()
    if 'layers' in optics:
        lay = optics['layers']
        fields['layers'] = dict(
            count=len(lay['air']),
            edges_sha256=_sha(np.asarray(lay['edges'], 'f8')),
            air_sha256=_sha(np.asarray(lay['air'], 'f8')),
        )
        if 'absorption_km_inv' in lay:
            fields['layers'].update(
                absorption_km_inv_sha256=_sha(lay['absorption_km_inv']),
                absorption_wavelength_nm=optics['absorption_wavelength_nm'],
            )
    return dict(fields, sha256=hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest())


def column_identity(optics):
    """Only integrated shapes/grid/normalization, without optical coefficients."""
    from .slant_columns import molecular

    fields = dict(components=[molecular(optics, k) for k in range(4)])
    if 'absorption_wavelength_nm' in optics:
        fields['layers'] = profile_identity(optics)['layers']
    return dict(fields, sha256=hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest())


def check_consumed(optics, compiled_n=None, rows=None, where='consume', domain=None):
    """The one PROFILE N check before any consumer: the declared step (meta.profile_step_km, 0.5 when unstated)
    == table rows (shape (N,3)) [== uploaded rows] [== compiled PROFILE_N]. Every path calls it, whether or not setup()
    ran and on either backend: source_solver.Kernel.check_profile (setup hit/miss, upload, launch, payload, installed constants),
    numpy_reference.profile_at, profiles, profile_identity. Returns N; E_PROFILE_N_MISMATCH otherwise."""
    meta = optics.get('meta', {})
    declared = meta.get('profile_step_km', DEFAULT_STEP)
    actual_domain = domain_of(optics)
    try:
        n = top.profile_n(declared, actual_domain.top_km) if declared in PROFILE_STEPS else None
    except (ValueError, TypeError):
        n = None
    shape = np.shape(optics['table'])
    table_rows = int(shape[0]) if len(shape) else -1
    bad = (
        n is None
        or shape != (n, 3)
        or (rows is not None and int(rows) != n)
        or (compiled_n is not None and int(compiled_n) != n)
        or (domain is not None and domain != actual_domain)
    )
    if bad:
        raise RuntimeError(
            f'E_PROFILE_N_MISMATCH: {where}: declared step {declared!r} km (N={n}), table {shape} ({table_rows} rows)'
            + ('' if rows is None else f', uploaded rows {rows}')
            + ('' if compiled_n is None else f', compiled PROFILE_N={compiled_n}')
        )
    return n


optics_n = check_consumed  # Earlier name


def upload_buffer(optics):
    """The exact FP32 PROFILE upload (source_solver.constants_device): the f4 audit SHA is taken from this buffer."""
    return np.ascontiguousarray(optics['table'], 'f4')


def evidence(optics, compiled_n=None, uploaded=None):
    """Run metadata: compiled N, uploaded N, consumed mask, effective f8/f4 table SHA, identity, normalization, origin."""
    if optics is None:
        return dict(compiled_n=compiled_n, uploaded_n=None, mask=0, profile_identity=None, origin='analytic')
    ident = profile_identity(optics)
    buf = upload_buffer(optics) if uploaded is None else uploaded
    return dict(
        compiled_n=compiled_n,
        uploaded_n=int(buf.shape[0]),
        optics_n=optics_n(optics),
        mask=int(optics['mask']),
        step_km=ident['step_km'],
        origin=ident['origin'],
        normalization=ident['normalization'],
        scale=float(optics['scale']),
        table_f8_sha256=ident['table']['sha256'],
        table_f4_sha256=_sha(buf),
        profile_identity=ident['sha256'],
    )


def interpolate32(h, table, domain=None):
    """Operation order shared with kernel.cu; no FMA. Node count follows the selected grid."""
    t = np.asarray(table, 'f4')
    domain = domain or top.Domain(step_km=STEP_OF_N[t.shape[0]])
    inv, last = top.profile_kernel_constants(domain.step_km, domain.top_km)
    raw_h = np.asarray(h, 'f4')
    h = np.clip(raw_h, np.float32(0), np.float32(domain.top_km))
    x = h * np.float32(inv)
    i = np.minimum(x.astype('i4'), last)
    f = x - i.astype('f4')
    values = t[i] + f[..., None] * (t[i + 1] - t[i])
    if domain.top_km > top.NORMALIZATION_TOP_KM:
        values = np.where(
            raw_h[..., None] > np.asarray([domain.air_end, domain.lower_end, domain.lower_end]), 0, values
        )
    return values


def profiles(h, optics):
    domain = domain_of(optics)
    z = grid(check_consumed(optics, where='profiles'), step=domain.step_km, top_km=domain.top_km)
    raw_h = np.asarray(h, float)
    h = np.clip(raw_h, 0, domain.top_km)
    t = optics['table']
    values = np.stack([np.interp(h, z, t[:, k]) for k in (0, 1, 2)], -1)
    if domain.top_km > top.NORMALIZATION_TOP_KM:
        values = np.where(
            raw_h[..., None] > np.asarray([domain.air_end, domain.lower_end, domain.lower_end]), 0, values
        )
    return values


def molecular_profiles(h, optics):
    """Air, O3, NO2, O4 values; O4 squares the interpolated active air."""
    tab = profiles(h, optics)
    air = tab[..., 0] if optics['mask'] & 1 else np.exp(-np.maximum(h, 0) / 8)
    oz = tab[..., 1] if optics['mask'] & 2 else np.maximum(0, 1 - np.abs(h - 25) / 15)
    surface = optics['table'][0, 0] if optics['mask'] & 1 else 1.0
    q = air / (optics.get('air_surface', surface) if 'absorption_wavelength_nm' in optics else surface)
    values = np.stack([air, oz, tab[..., 2], q * q], -1)
    domain = domain_of(optics)
    if domain.top_km > top.NORMALIZATION_TOP_KM:
        values = np.where(
            np.asarray(h)[..., None]
            > np.asarray([domain.air_end, domain.lower_end, domain.lower_end, domain.lower_end]),
            0,
            values,
        )
    return values


_GRID = grid
_PROFILE_N = top.profile_n
_DOMAIN = top.Domain
_MOLECULAR_BINDINGS = (molecular_profiles, profiles, check_consumed, domain_of)
_DESCRIPTOR_BINDINGS = (profile_identity, _sha)
_NO2_BINDINGS = (no2_profile, no2_asset, require_asset_range)


def _standard_grid():
    return grid is _GRID and top.profile_n is _PROFILE_N


def _standard_molecular():
    return (
        _standard_grid()
        and top.Domain is _DOMAIN
        and all(a is b for a, b in zip((molecular_profiles, profiles, check_consumed, domain_of), _MOLECULAR_BINDINGS))
    )


def _standard_descriptors():
    return _standard_molecular() and profile_identity is _DESCRIPTOR_BINDINGS[0] and _sha is _DESCRIPTOR_BINDINGS[1]


def _standard_no2():
    return all(a is b for a, b in zip((no2_profile, no2_asset, require_asset_range), _NO2_BINDINGS))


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


def metadata(s):
    optics = getattr(s, 'density_optics', None)
    if optics is None:
        return dict(LEGACY)
    result = dict(optics['meta'])
    if domain_of(optics).upper_air == 'us76_neff':
        from .upper_air import connection_metadata

        result['upper_air_connection'] = connection_metadata(s, optics)
    return result


def chunk_metadata(s, wavelengths, previous):
    """Append only measured lanes from this solver to the table's density metadata."""
    result = metadata(s)
    connection = result.get('upper_air_connection')
    if connection is None:
        return result
    count = len(wavelengths)
    if not np.array_equal(connection['wavelength_nm'][:count], wavelengths):
        raise ValueError('E_UPPER_AIR_WAVELENGTH: connection differs from table wavelengths')
    prior = previous['upper_air_connection'] if previous is not None else {}
    for key in ('beta_rayleigh_80_minus_per_km', 'absolute_us76_ratio', 'wavelength_nm'):
        lanes = connection[key][:count]
        if len(lanes) != count:
            raise ValueError(f'E_UPPER_AIR_WAVELENGTH: incomplete {key}')
        connection[key] = prior.get(key, []) + lanes
    return result
