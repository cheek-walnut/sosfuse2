"""Device constants and bounded scattering-table caches for Metal transport."""

import hashlib
from typing import Any

import mlx.core as mx
import numpy as np

from . import numpy_reference as ref
from .arithmetic import norm_constants
from .mlx_inputs import check_extended_profile as _check_extended_profile, domain_key as _domain_key
from .mlx_runtime import DeviceCache, device as _device, launch as _launch


_HG_TABLE_CACHE = DeviceCache(max_entries=4)
_ST_TABLE_CACHE = DeviceCache(max_entries=4)
_STRATO_LUT_CACHE = DeviceCache(max_entries=8)
_CONST_CACHE = DeviceCache(max_entries=8)
_HG_TABLE_CACHE_BYTES = 32 << 20
_HG_TABLE_LIMIT_BYTES = 256 << 20
_HG_NODES = 37


def _digest(arr):
    return hashlib.blake2b(arr.tobytes(), digest_size=16).digest()


def _arr_key(x):
    arr = np.ascontiguousarray(x, 'f4')
    return arr.shape, arr.tobytes() if arr.nbytes <= 1024 else _digest(arr)


def _strato_lut(chi, W):
    """Build and cache the 1D Mie phase LUT [16385, W] on device from strato_chi [33, W]."""
    arr = np.ascontiguousarray(chi, 'f4')
    key = (int(W), arr.shape, _digest(arr))
    cached = _STRATO_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    total = 16385 * int(W)
    grid_x = ((total + 255) // 256) * 256
    (lut,) = _launch(
        'strato_lut',
        [_device(arr)],
        dict(W=int(W)),
        (grid_x, 1, 1),
        (256, 1, 1),
        [((16385, int(W)), mx.float32)],
    )
    _STRATO_LUT_CACHE.put(key, lut)
    return lut


def _ground_csr(c):
    """Extract (gm, goff, gdir, gval, has_ground) from constants in CSR form."""
    nh, nc, W = len(c['h']), len(c['chi']), int(c['W'])
    ns = nh * nc
    gm = np.ascontiguousarray(c['gm'], 'f4') if 'gm' in c else np.zeros((ns, 4, W), 'f4')
    if 'goff' in c and 'gdir' in c and 'gval' in c:
        goff = np.ascontiguousarray(c['goff'], 'i4')
        gdir = np.ascontiguousarray(c['gdir'], 'f4')
        gval = np.ascontiguousarray(c['gval'], 'f4')
    elif 'gd' in c and 'gv' in c and np.any(np.asarray(c['gv'], 'f4')):
        gd = np.asarray(c['gd'], 'f4')
        gv = np.asarray(c['gv'], 'f4')
        keep = np.any(gv != 0, axis=2)
        counts = keep.sum(axis=1, dtype='i4')
        goff = np.r_[0, np.cumsum(counts, dtype='i4')].astype('i4')
        gdir = np.ascontiguousarray(gd[keep], 'f4')
        gval = np.ascontiguousarray(gv[keep], 'f4')
    else:
        goff = np.zeros(ns + 1, 'i4')
        gdir = np.zeros((0, 3), 'f4')
        gval = np.zeros((0, W), 'f4')
    has_gm = bool(np.any(gm))
    has_gv = bool(int(goff[-1]) > 0 and np.any(gval))
    return gm, goff, gdir, gval, has_gm or has_gv


def _smooth_phase(c):
    """Only tabulate lobes the fixed angular grid can resolve."""
    if not abs(float(c['g'])) <= 0.78:
        return False
    if 'strato_ext' not in c:
        return True
    chi = np.asarray(c['strato_chi'], 'f4')
    return float(np.max(np.abs(chi[1]) / 3.0)) <= 0.78 and float(np.max(np.abs(chi[16:]))) <= 0.05


def _ground_tables(c, owners, goff, gdir, gval, physics, st_lut, table_bytes):
    """HG and Mie use the same sparse geometry but different phase inputs."""
    W = int(c['W'])
    ns = len(goff) - 1
    common = (float(c['albedo']), W, ns, _digest(goff), _digest(gdir), _digest(gval))
    geometry = None

    def build(name, phase):
        nonlocal geometry
        if geometry is None:
            geometry = [_device(owners, 'i4'), _device(goff, 'i4'), _device(gdir), _device(gval)]
        n = _HG_NODES
        (table,) = _launch(
            name,
            [*geometry, phase],
            dict(W=W, WG=(W + 15) // 16),
            (((n + 7) // 8) * 128, n, len(owners)),
            (128, 1, 1),
            [((len(owners), n, n, W), mx.float32)],
        )
        return table

    key = (common, float(c['g']))
    cached = _HG_TABLE_CACHE.get(key)
    if cached is None:
        hg_map = np.full(ns, -1, 'i4')
        hg_map[owners] = np.arange(len(owners), dtype='i4')
        cached = build('hg_table', physics), _device(hg_map, 'i4')
        if table_bytes <= _HG_TABLE_CACHE_BYTES:
            _HG_TABLE_CACHE.put(key, cached)
    hg, indices = cached

    if 'strato_ext' not in c:
        return indices, hg, st_lut
    key = (common, _arr_key(c['strato_chi']))
    mie = _ST_TABLE_CACHE.get(key)
    if mie is None:
        mie = build('mie_table', st_lut)
        if table_bytes <= _HG_TABLE_CACHE_BYTES:
            _ST_TABLE_CACHE.put(key, mie)
    return indices, hg, mie


def _ground_device(c, phys_dev):
    """Prepare device ground buffers, using angular tables when cost-effective."""
    nh, nc, W = len(c['h']), len(c['chi']), int(c['W'])
    strat = 'strato_ext' in c
    gm, goff, gdir, gval, has_ground = _ground_csr(c)
    zero_f = _device([0.0])
    zero_i = _device([0], 'i4')
    if not has_ground:
        return dict(
            has_ground=False,
            hg_table=False,
            gm=zero_f,
            cell_gflag=zero_i,
            g_idx=zero_i,
            g_f0=zero_f,
            g_f1=zero_f,
            st_lut=zero_f,
        )
    cell_nz = (np.any(gm != 0, axis=(1, 2)) | (np.diff(goff) > 0)).reshape(nh, nc)
    flag_grid = np.zeros((nh, nc), 'i4')
    if nh > 1 and nc > 1:
        flag_grid[:-1, :-1] = (cell_nz[:-1, :-1] | cell_nz[:-1, 1:] | cell_nz[1:, :-1] | cell_nz[1:, 1:]).astype('i4')
    counts = np.diff(goff)
    owners = np.flatnonzero(counts).astype('i4')
    table_bytes = len(owners) * _HG_NODES**2 * W * 4
    st_lut = _strato_lut(c['strato_chi'], W) if strat and len(owners) else zero_f
    use_table = bool(
        len(owners)
        and counts.max() >= 16
        and _smooth_phase(c)
        and (2 if strat else 1) * table_bytes <= _HG_TABLE_LIMIT_BYTES
    )
    if use_table:
        indices, values, extra = _ground_tables(c, owners, goff, gdir, gval, phys_dev, st_lut, table_bytes)
    else:
        indices = _device(goff, 'i4')
        values = _device(gdir if len(gdir) else np.zeros((1, 3), 'f4'))
        extra = _device(gval if len(gval) else np.zeros((1, W), 'f4'))
    return dict(
        has_ground=True,
        hg_table=use_table,
        gm=_device(gm),
        cell_gflag=_device(flag_grid.ravel(), 'i4'),
        g_idx=indices,
        g_f0=values,
        g_f1=extra,
        st_lut=st_lut,
    )


def optical_key(c):
    """Value key for inputs shared by cell transport and observer node preparation."""
    optics = c.get('density_optics')
    profile = None
    if optics is not None:
        table = np.ascontiguousarray(optics['table'])
        profile = (int(optics['mask']), optics.get('air_surface'), table.shape, table.dtype.str, _digest(table))
    strat = 'strato_ext' in c
    combine = bool(strat and c.get('sh_combine', False))
    parts = [
        _domain_key(c['domain']),
        int(c['L']),
        int(c['W']),
        profile,
        float(c['height']),
        float(c['mix']),
        float(c['g']),
        _arr_key(c['aer2']) if 'aer2' in c else None,
        strat,
        combine,
        bool(combine and c.get('sh_combine_skip', False)),
    ]
    for k in ('h', 'chi', 'u', 'wu', 'hr', 'ha', 'ext'):
        parts.append(_arr_key(c[k]))
    if strat:
        sp = c['strato_profile']
        parts.append((float(sp['center']), float(sp['sigma']), float(sp['norm']), sp.get('end_km')))
        for k in ('strato_ext', 'strato_density'):
            parts.append(_arr_key(c[k]))
    return tuple(parts)


def _physics(c, air0):
    """Encode profile parameters and both FP32 neighbors of the support boundaries."""
    domain = c['domain']
    if 'strato_ext' in c:
        sp = c['strato_profile']
        st_p = [float(sp['center']), 1.0 / float(sp['sigma']), 1.0 / float(sp['norm'])]
    else:
        st_p = [0.0, 1.0, 0.0]
    lo_f32 = np.float32(domain.lower_end)
    air_f32 = np.float32(domain.air_end)
    return _device(
        [
            domain.top_km,
            1 / domain.step_km,
            1 / c['height'],
            1 / air0,
            c['mix'],
            c['g'],
            *st_p,
            float(lo_f32),
            float(air_f32),
            float(np.nextafter(lo_f32, np.float32(-np.inf))),
            float(np.nextafter(lo_f32, np.float32(np.inf))),
            float(np.nextafter(air_f32, np.float32(-np.inf))),
            float(np.nextafter(air_f32, np.float32(np.inf))),
        ]
    )


def _densities(c, combine):
    """Pack the density pairs used by each SH plane and the combined observer path."""
    hr = np.asarray(c['hr'], 'f4')
    ha = np.asarray(c['ha'], 'f4')
    pairs = np.stack([hr, np.ones_like(ha) if combine else ha], axis=1)
    if 'strato_ext' not in c:
        return dict(densities=_device(pairs))
    hs = np.asarray(c['strato_density'], 'f4')
    upper = np.stack([hr, hs], axis=1)
    return dict(
        densities=_device(pairs if combine else np.vstack([pairs, upper])),
        densities2=_device(upper),
        st_comb=_device(np.stack([hr, ha, hs], axis=1)),
        hr_dev=_device(hr),
        ha_dev=_device(ha),
        hs_dev=_device(hs),
    )


def _base_constants(c: dict, key: tuple) -> dict[str, Any]:
    from ..atmosphere.density import LEGACY, build

    domain = c['domain']
    optics = c.get('density_optics')
    if optics is None:
        optics = build(dict(density=dict(LEGACY)))
    mask = optics['mask'] if 'density_optics' in c else 0
    air0 = optics.get('air_surface', optics['table'][0, 0] if optics['mask'] & 1 else 1.0)
    strat = 'strato_ext' in c
    combine = bool(strat and c.get('sh_combine', False))
    aa, bb, dd = norm_constants(c['L'])
    ext_arr = np.asarray(c['ext'], 'f4')
    if strat:
        ext_arr = np.vstack([ext_arr, np.asarray(c['strato_ext'], 'f4')[None, :]])
    nonneg_ext = bool(np.all(ext_arr >= 0))
    ext_min = np.min(ext_arr, axis=1) if nonneg_ext else np.zeros(len(ext_arr), 'f4')
    return dict(
        bkey=key,
        profile=_device(optics['table']),
        heights=_device(c['h']),
        angles=_device(c['chi']),
        quad=_device(np.stack([c['u'], c['wu']], axis=1)),
        physics=_physics(c, air0),
        layer=_device(c.get('aer2', np.zeros(7))),
        shnorm=_device(np.r_[aa, bb, dd]),
        ext=_device(ext_arr),
        ext_min=_device(ext_min),
        nonneg_ext=nonneg_ext,
        strato=strat,
        sh_combine=combine,
        templates=dict(
            NH=len(c['h']),
            NC=len(c['chi']),
            NQ=len(c['u']),
            L=c['L'],
            W=c['W'],
            MASK=int(mask),
            LAYER='aer2' in c,
            NT=len(optics['table']),
            STRATO=strat,
            EXTENDED=bool(ref.support_extended(domain)),
        ),
        **_densities(c, combine),
    )


def _active_layers(c, combine):
    ha = np.asarray(c['ha'], 'f4')
    if 'strato_ext' not in c:
        return ha != 0
    hs = np.asarray(c['strato_density'], 'f4')
    if combine and c.get('sh_combine_skip', False) and len(ha) <= 128:
        cutoff = np.float32(1e-7) * np.asarray(c['hr'], 'f4')
        return (ha > cutoff) | (hs > cutoff)
    return (ha != 0) | (hs != 0)


def _first_light(c, out):
    """Add solar and ground inputs to this invocation's private template."""
    strat = out['strato']
    out['sun_h'] = _device(c['sun_h'])
    if strat:
        sc_comb = np.concatenate(
            [np.asarray(c['sun_col'], 'f4'), np.asarray(c['strato_sun_col'], 'f4')[..., None]], axis=-1
        )
        out['sun_col'] = _device(sc_comb)
        out['asca'] = _device(np.vstack([np.asarray(c['asca'], 'f4'), np.asarray(c['strato_sca'], 'f4')]))
    else:
        out['sun_col'] = _device(c['sun_col'])
        out['asca'] = _device(c['asca'])
    out['templates']['NSH'] = len(c['sun_h'])
    out['templates']['NSX'] = int(c['sun_col'].shape[1])
    out.update(_ground_device(c, out['physics']))
    if strat:
        st_chi = _device(c['strato_chi'])
        if out['has_ground'] and not out['hg_table'] and out['st_lut'].ndim == 2:
            out['st_phase'] = mx.concatenate([st_chi, out['st_lut']], axis=0)
        else:
            out['st_phase'] = st_chi
    else:
        out['st_phase'] = _device([0.0])


def constants(c: dict, first: bool = False, scheduling: np.ndarray | None = None) -> dict[str, Any]:
    """Cache static optics only. The source and live layer mask can change every pass."""
    if ref.support_extended(c['domain']):
        _check_extended_profile(c)
    key = optical_key(c)
    base = _CONST_CACHE.get(key)
    if base is None:
        base = _base_constants(c, key)
        _CONST_CACHE.put(key, base)
    live_mask = _active_layers(c, base['sh_combine']) if scheduling is None else scheduling
    live_ir = np.flatnonzero(live_mask).astype('i4')
    live_map = np.full(len(c['h']), -1, 'i4')
    live_map[live_ir] = np.arange(len(live_ir), dtype='i4')
    out = dict(
        base,
        templates=dict(base['templates']),
        live_map=_device(live_map, 'i4'),
        live_ir=_device(live_ir if len(live_ir) else np.zeros(1, 'i4'), 'i4'),
        live_key=live_ir.tobytes(),
        nlive=int(len(live_ir)),
    )
    if first:
        _first_light(c, out)
    return out
