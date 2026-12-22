"""Prepare host constants and pack the corresponding device buffers for transport.

Kernel owns the caches. A prepared service payload may supply the host constants
directly, so the same device packing and validation apply on both entry paths.
"""

from dataclasses import replace

import numpy as np

from ..atmosphere.tropo_mie import LUT_BINS as PHASE_BINS
from .kernel_context import STRATO_COEFFICIENTS, sha_f4
from ..backends import numpy_polarization, vram_trace
from ..backends.arithmetic import F, norm_constants

_DEVICE_ARRAYS = ('h', 'chi', 'hr', 'ha', 'ext', 'asca', 'sun_h', 'sun_col', 'gm', 'goff', 'gdir', 'gval', 'u', 'wu')
_POLARIZATION_ARRAYS = ('pol_beta', 'pol_angles', 'pol_p12', 'pol_ground')
_STRATO_ARRAYS = ('strato_ext', 'strato_sca', 'strato_chi', 'strato_density', 'strato_sun_col')


def state_features(context, s):
    """Attach components in dependency order and match each one to its CUDA symbol."""
    from ..atmosphere import density, stratosphere, tropo_mie, tropo_profile

    flags = set(context.flags)

    def enable(name, present, error):
        if present:
            flags.add(name)
        elif name in flags:
            raise ValueError(error)

    air = density.attach(s, s.ctx)
    if air is not None:
        context.check_profile(air, 'setup')
    layered = air is not None and 'layers' in air
    enable('LAYERED_AIR', layered, 'E_LAYERS_FLAG: LAYERED_AIR is automatic for a state with homogeneous shells')

    strato = stratosphere.attach(s, s.ctx)
    enable('STRATO', strato is not None, 'E_STRATO_FLAG_ZERO: STRATO is automatic for nonzero tau')
    tropo = tropo_mie.attach(s)
    if context.ground_sh_l and (tropo is not None or strato is None):
        raise ValueError('E_GROUND_SH_PHASE: requires tropospheric HG and enabled stratosphere')
    enable(
        'TROPO_MIE', tropo is not None, 'E_TROPO_FLAG_DEFAULT: TROPO_MIE is automatic for an enabled troposphere_phase'
    )
    aerosol = tropo_profile.attach(s)
    enable(
        'AEROSOL_2L',
        aerosol is not None,
        'E_AEROSOL_2L_FLAG_DEFAULT: AEROSOL_2L is automatic for an enabled troposphere_profile',
    )
    polarization = getattr(s, 'aerosol_polarization', None)
    enable(
        'AEROSOL_POL',
        polarization is not None,
        'E_AEROSOL_POL_FLAG: AEROSOL_POL is automatic for the setting polarization_model "preserving"',
    )
    if layered and (strato is not None or tropo is not None or aerosol is not None):
        raise ValueError(
            'E_LAYERS_COMPONENTS: homogeneous shells exclude the stratospheric layer and '
            'the tropospheric phase and profile options'
        )
    context.transport_settings = replace(context.transport_settings, flags=tuple(sorted(flags)))
    return air, strato, tropo, aerosol


def _ground_rows(s):
    """Dense padded ground rows for the reference transport. CUDA uses the compact originals."""
    width = int(max(np.diff(s.goff), default=0))
    directions = np.zeros((s.geo.ns, width, 3), 'f4')
    values = np.zeros((s.geo.ns, width, s.W), 'f4')
    for cell in range(s.geo.ns):
        a, b = s.goff[cell : cell + 2]
        directions[cell, : b - a] = s.gdir[a:b]
        values[cell, : b - a] = s.gval[a:b]
    return directions, values


def host_constants(context, s, nq, features):
    """Build the immutable host arrays after all components have updated ground illumination."""
    air, strato, tropo, aerosol = features
    nodes, weights = np.polynomial.legendre.leggauss(nq)
    directions, values = _ground_rows(s)
    constants = dict(
        domain=context.domain,
        columns=s.ctx.columns,
        preparation=s.ctx.preparation,
        L=context.L,
        W=s.W,
        height=F(context.height),
        g=F(context.g),
        mix=F((1 - s.delta) / (1 + s.delta / 2)),
        albedo=float(s.fuse_state['parameters']['albedo']),
        u=(nodes + 1) / 2,
        wu=weights / 2,
        h=s.geo.h.astype('f4'),
        chi=s.geo.chi.astype('f4'),
        hr=s.hr.astype('f4'),
        ha=s.ha.astype('f4'),
        ext=s.ext.astype('f4'),
        asca=s.asca.astype('f4'),
        sun_h=s.geo.sun.h.astype('f4'),
        sun_col=s.geo.sun.col.astype('f4'),
        gm=s.gm.astype('f4'),
        gd=directions,
        gv=values,
        goff=s.goff,
        gdir=s.gdir,
        gval=s.gval,
    )
    if hasattr(s, 'solar_beams'):
        constants['solar_beams'] = s.solar_beams
    if context.config().c3_fw15:
        constants.update(sh_combine=True, sh_combine_skip=True)
    if strato is not None:
        constants.update(
            strato_ext=strato['ext'].astype('f4'),
            strato_sca=strato['sca'].astype('f4'),
            strato_chi=strato['chi'].astype('f4'),
            strato_density=strato['source_density'].astype('f4'),
            strato_sun_col=strato['sun_col'].astype('f4'),
            strato_profile=strato['profile'],
            strato_old=strato['old'],
        )
    if air is not None:
        constants['density_optics'] = air
        if 'layers' in air:
            from ..atmosphere.density import layer_buffer

            constants['layer_buffer'] = layer_buffer(air)
    if tropo is not None:
        constants.update(tropo_lut=np.ascontiguousarray(tropo['lut'], 'f4').ravel(), tropo_bins=int(tropo['bins']))
    if aerosol is not None:
        constants['aer2'] = np.ascontiguousarray(aerosol['kernel'], 'f4')
    if getattr(s, 'aerosol_polarization', None) is not None:
        constants.update(
            pol_beta=s.aerosol_polarization['beta'],
            pol_angles=s.aerosol_polarization['angles'],
            pol_p12=s.aerosol_polarization['p12'],
            pol_ground=numpy_polarization.ground_moments(s.goff, s.gdir, s.gval, s.geo.chi, len(s.geo.h)),
        )
    return constants


def _packed_inputs(c, flags):
    """Preserve the CUDA pointer layout while appending optional data before the upload."""
    if ('tropo_lut' in c) != ('TROPO_MIE' in flags):
        raise RuntimeError('E_TROPO_LUT_FLAGS: table and TROPO_MIE must come together')
    if ('aer2' in c) != ('AEROSOL_2L' in flags):
        raise RuntimeError('E_AEROSOL_2L_FLAGS: profile vector and AEROSOL_2L must come together')
    if ('layer_buffer' in c) != ('LAYERED_AIR' in flags) or ('layer_buffer' in c and 'aer2' in c):
        raise RuntimeError('E_LAYERS_FLAGS: shell arrays and LAYERED_AIR must come together, without AEROSOL_2L')

    if ('pol_beta' in c) != ('AEROSOL_POL' in flags):
        raise RuntimeError('E_AEROSOL_POL_FLAGS: polarization tables and AEROSOL_POL must come together')

    arrays = {name: c[name] for name in _DEVICE_ARRAYS}
    if 'pol_beta' in c:
        arrays.update((name, c[name]) for name in _POLARIZATION_ARRAYS)
    if 'strato_ext' in c:
        arrays.update((name, c[name]) for name in _STRATO_ARRAYS)
    if 'tropo_lut' in c:
        # TROPO_LUT starts at asca + FW.
        if c['tropo_lut'].size != (PHASE_BINS + 1) * c['W'] or c['tropo_bins'] != PHASE_BINS:
            raise ValueError('E_TROPO_LUT_SHAPE')
        arrays['asca'] = np.concatenate((c['asca'], c['tropo_lut']), dtype='f4')
    # air_layers and aerosol_two_layer share the tail at sun_h + nsh.
    if 'layer_buffer' in c:
        arrays['sun_h'] = np.concatenate((c['sun_h'], c['layer_buffer']), dtype='f4')
    elif 'aer2' in c:
        if c['aer2'].shape != (7,):
            raise ValueError('E_AEROSOL_2L_SHAPE')
        arrays['sun_h'] = np.concatenate((c['sun_h'], c['aer2']), dtype='f4')
    return arrays


def _upload_profile(context, c, device):
    """Bind verification evidence to the actual arrays that own the uploaded values."""
    from ..atmosphere.density import evidence, upload_buffer

    optics = c['density_optics']
    buf = upload_buffer(optics)
    context.check_profile(optics, 'upload', buf.shape[0])
    device['profile_table'] = context.xp.asarray(buf)
    context.profile_consumed = evidence(optics, context.profile_n, buf)
    identities = context.__dict__.setdefault('device_profile_identity', {})
    identities[id(device['profile_table'])] = context.profile_consumed['profile_identity']


def _ground_table(context, state, c, phase):
    """Share the same ground illumination across all quadrature orders of one state."""
    from .ground_sh import lut_eigenvalues, project, synthesize

    order = context.ground_sh_l
    key = id(state), order
    if key not in context.ground_sh_tables:
        lut = context.host(phase).reshape(-1, c['W'])[STRATO_COEFFICIENTS:]
        eigen = lut_eigenvalues(lut, order)
        coeff = project(c['goff'], c['gdir'], c['gval'], c['g'], eigen, order)
        with vram_trace.item('lut.ground_sh'):
            context.ground_sh_tables[key] = synthesize(coeff, order, context.xp)
    table = context.ground_sh_tables[key]
    context.metrics.update(ground_sh_order=order, ground_sh_bytes=int(table.nbytes))
    return table


def strato_lut_device(context, coeff, W):
    """Same pointer argument, enlarged private allocation; nodes built on GPU."""
    bins = PHASE_BINS
    xp = context.xp
    if xp is np:
        raise RuntimeError('E_STRATO_LUT_BACKEND: this builder requires CuPy; use native phase tests on CPU')
    if coeff.size != STRATO_COEFFICIENTS * W:
        raise ValueError('E_STRATO_CHI_SHAPE: 33*W coefficients required')
    out = xp.empty((STRATO_COEFFICIENTS + bins + 1) * W, dtype='f4')
    out[: STRATO_COEFFICIENTS * W] = coeff.ravel()
    builder = context.strato_lut_kernel(W)
    builder((((bins + 1) * W + 255) // 256,), (256,), (out,))
    # Same stream orders the table producer before all consumers.
    context.metrics['strato_lut_bytes'] = int(out.nbytes)
    context.metrics['strato_lut_intervals'] = bins
    return out


def upload_constants(context, state, c):
    """Create one set of device arrays. The caller checks the result again on every reuse."""
    xp = context.xp
    device = {}
    for name, array in _packed_inputs(c, context.flags).items():
        with vram_trace.item(f'constants.{name}'):
            dtype = 'f4' if name in ('u', 'wu') else None
            device[name] = xp.asarray(np.ascontiguousarray(array, dtype=dtype))
    if 'strato_ext' in c and context.config().strato:
        with vram_trace.item('lut.strato'):
            device['strato_chi'] = strato_lut_device(context, device['strato_chi'], c['W'])
    if context.ground_sh_l and c['gval'].size:
        device['ground_sh'] = _ground_table(context, state, c, device['strato_chi'])
    if 'density_optics' in c:
        _upload_profile(context, c, device)
    if 'layer_buffer' in c:
        hashes = context.__dict__.setdefault('device_layer_sha256', {})
        hashes[id(device['sun_h'])] = sha_f4(c['layer_buffer'])
    for name, values in zip(('aa', 'bb', 'dd'), norm_constants(context.L), strict=True):
        device[name] = xp.asarray(values, dtype='f4')
    return device


def clear_transport_buffers(context, split):
    """After synchronization, drop the solve's arrays but keep programs and run diagnostics."""
    context.constants.clear()
    context.device_constants.clear()
    split.ksplit_aero = None
    context.ground_sh_tables.clear()
    # Some paths only create these maps on first use. The verification maps
    # refer to buffer identities that can be reused after the allocation dies.
    if fast := vars(context).get('fast'):
        fast.clear_bases()
    if held := getattr(split, '_ksplit_held', None):
        held.clear()
    for name in ('device_profile_identity', 'device_layer_sha256'):
        if cache := getattr(context, name, None):
            cache.clear()
    split.__dict__.pop('_ksplit_preflight_state', None)
