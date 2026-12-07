"""CuPy RawKernel wrapper and NumPy reference, with no sample cache.

Only contiguous arrays are passed to NVRTC. Source layout is cell,10+K,wave
or cell,10+2*K,wave for an explicitly enabled stratosphere, where K is the SH mode count;
the inactive scalar diagnostic lane is omitted and never substitutes for the
polarized calculation. Boundary and source outputs retain all K SH modes.

This module keeps Kernel with its constants, compiled programs and launch entry point. Launch sizing is in
launch_budget.py, the steps of one launch in transport_launch.py, direction tables and the fast launch in
fast_transport.py, the SH sidecars in sh_sidecar.py and the split transport in ksplit.py.
"""

from dataclasses import replace  # noqa: F401
import importlib.util
import json  # noqa: F401
import os
import math  # noqa: F401
import time  # noqa: F401
import warnings
from pathlib import Path  # noqa: F401
import numpy as np
from ..backends import numpy_reference
from sosfuse2.backends import vram_budget, vram_trace  # noqa: F401
from ..atmosphere.components import NCOMP, STRATO_COLUMN_SLOT  # noqa: F401
from ..backends.arithmetic import F, norm_constants
from ..backends.sh_layout import (  # noqa: F401
    live_sh_cells,
    count,
    padded,
    workspace,
    source_size,
    kernel_source,
    combined_aux,
    combined_aux_waves,
    FastTransport,
)
from ..foundation.timers import TIMERS, stage
from ..foundation import top
from ..backends.flags import STAGE1_FLAGS, KSPLIT_VARIANTS, resolve_config, deterministic
from .ground_sh import GRID_INTERVALS
from .source_iteration import Solver  # noqa: F401


from ..foundation import paths  # noqa: E402  (public split: package-relative resources, work root for caches)

# R1 split (SOSFUSE2_KSPLIT=1): warm/ground launches become a column
# record pass once per bundle (SINV mode 1), then per chunk a producer (PROD: SH contraction -> own_aero) and a consumer
# (SLIM: transport from own_aero and the columns). Internal compile variants, never user kernel flags.
KSPLIT_DEFAULT = '3'  # SOSFUSE2_KSPLIT when unset (Kernel.__init__)
from .ksplit import (  # noqa: E402,F401 (re-exported: KSPLIT host side, ksplit.py)
    KsplitMixin,
    SLIM_PROJ_THREADS,
    SLIM_PROJ_MOMENTS,
    KSPLIT_BLOCK,
    VPROD_VISITORS,
    VPROD_ORDER,
    VPROD_THREADS,
    aero_w,
    VPROD_SENTINEL,
    VPROD_VERIFY_STAGE,
    VPROD_VERIFY_WINDOW,
    VPROD_STORE_BPP,
    VPROD_COUNT_BLOCKS,
    VPROD_COUNT_SHARED,
    VPROD_PLAN_SRC,
)
# Launch sizing, the steps of one launch, the direction tables and the SH sidecars live in their own modules and stay
# importable from here.
from .sh_sidecar import (  # noqa: E402,F401
    sh_aux,
    sh_aux_pair,
    sh_aux_waves,
    sh_spline_basis,
    sh_quad_spline_basis,
)
from .launch_budget import (  # noqa: E402,F401
    LaunchBudgetMixin,
    FIRST_RAY_SPAN_CAP,
    TABLE_WORK_RATE,
    _bounded_end,
    _budget_seconds,
    _first_ray_spans,
    _work_seconds,
)
from .fast_transport import (  # noqa: E402,F401
    FastTransportMixin,
    _FastResourceError,
    _hg_fits,
    _live_sh_cells,
    _transport_resource_error,
)
from .transport_launch import (  # noqa: E402,F401
    SECTION_CLOCK_NAMES,
    section_clock_summary,
    _TransportLaunch,
    _section_clock_directory,
    _prepare_transport_constants,
    _allocate_transport_outputs,
    _assemble_transport_arguments,
    _use_fast_vprod,
    _transport_geometry,
    _transport_limits,
    _prepare_fast_transport,
    _prepare_launch_order,
    _select_transport_kernels,
    _launch_ray_ranges,
    _project_ray_ranges,
    _launch_cell_ranges,
    _dispatch_transport,
    _record_transport_clocks,
)
# Kernel variants (kernel.cu header); each independent, all off = original kernel.
# Stage-1 compile options: SOSFUSE2_<NAME>=1/0 overrides,
# unset = device profile stage1_defaults (backends/configs/devices.json: cuda FMAD+FASTMATH, split/mac none).
# None active = the exact pre-r17 options, key and kernel tokens.
KPAD = padded()


def _sha_f4(values):
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(values, 'f4').tobytes()).hexdigest()


def default_flags():
    import os

    names = tuple(f for f in os.environ.get('SOSFUSE2_KERNEL_FLAGS', '').replace(' ', '').split(',') if f)
    return names


def load_engine():
    """A fresh, private copy of the accepted engine module (callers patch its namespace; never the shared import).
    The module name keeps the package context so its relative imports resolve; the solver modules stay shared."""
    spec = importlib.util.spec_from_file_location('sosfuse2.solve.engine_readonly', paths.ACCEPTED / 'engine.py')
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    return engine


from ..backends.device_profile import first_light_split_error  # noqa: E402,F401 (stdlib-only module; pipeline preflight uses it too)


def ksplit_setting(backend, flags, L, W=15):
    """Resolve KSPLIT for the given wavelength count.
    The default needs CuPy, W=15, STRATO, L<=16 and uninstrumented transport.
    """
    return _ksplit_request(backend, resolve_config(flags, W=W), L)[0]


def _ksplit_request(backend, config, L):
    text = os.environ.get('SOSFUSE2_KSPLIT', '').strip()
    if text not in ('', '0', '1', '2', '3'):
        raise ValueError(f'E_KSPLIT_FLAGS: SOSFUSE2_KSPLIT must be 0, 1, 2 or 3 (got {text!r})')
    if config.instrumented:
        return '0', 'instrumented'
    if text:
        return text, 'explicit_zero' if text == '0' else None
    if backend != 'cupy':
        return '0', 'numpy'
    if config.W == 1:
        return '0', 'fw1'
    if L > 16:
        return '0', 'sh_order_gt_16'
    if not config.ksplit_supported:
        return '0', 'no_strato' if not config.strato else 'warm_raysplit'
    return KSPLIT_DEFAULT, None


class Kernel(KsplitMixin, LaunchBudgetMixin, FastTransportMixin):
    """Transport kernel of one state: constants, compiled programs and the launch entry points.

    Launch sizing comes from LaunchBudgetMixin (launch_budget.py), direction tables and the fast launch from
    FastTransportMixin (fast_transport.py) and the split transport from KsplitMixin (ksplit.py). launch() runs the
    steps of transport_launch.py.
    """

    def __init__(
        self, threads=4, height=1.2, g=0.8, backend='numpy', block_size=128, flags=None, L=32, *, profile_step_km=0.5, domain=None
    ):
        if backend not in ('numpy', 'cupy'):
            raise ValueError('E_BACKEND: select numpy or cupy explicitly')
        if block_size not in (32, 64, 128, 256):
            raise ValueError('E_BLOCK_SIZE: select 32,64,128,256')
        self.deterministic = deterministic()
        self.L = L
        self.K = count(L)
        self.height, self.g, self.backend, self.block_size = height, g, backend, block_size
        # PROFILE boundary and spacing are compile constants.
        from ..atmosphere.density import profile_n

        profile_n(profile_step_km)
        self.domain = domain or top.Domain(step_km=float(profile_step_km))
        self.profile_n = self.domain.n
        self.profile_step_km = self.domain.step_km
        self.flags = resolve_config(default_flags() if flags is None else flags).flags
        from .ground_sh import configured_order

        self.ground_sh_l = configured_order()
        # Production default:
        # unset means KSPLIT=3 (VPROD + warm ray consumer + projection) where it applies (CuPy, STRATO/FW15, L<=16)
        # and the unsplit kernel elsewhere; SOSFUSE2_KSPLIT=0 forces the unsplit kernel, and an
        # explicit 1-3 still fails loudly on an unsupported configuration.
        ks_text, self._ksplit_zero_reason = _ksplit_request(backend, self.config(15), L)
        self.ksplit = ks_text in ('1', '2', '3')
        self.ksplit_mode = (
            int(ks_text) if self.ksplit else 0
        )  # 2: VPROD instead of PROD; 3: + warm ray consumer and projection
        if self.ksplit_mode >= 2 and self.L > 16:
            raise ValueError(
                'E_KSPLIT_FLAGS: SOSFUSE2_KSPLIT=2 or 3 (VPROD) is compiled for SH order L<=16 only (kernel.cu sos_vprod)'
            )
        self.ksplit_verify = os.environ.get('SOSFUSE2_KSPLIT_VERIFY', '').strip() == '1'
        if self.ksplit_verify and self.ksplit_mode not in (2, 3) and os.environ.get('SOSFUSE2_KSPLIT', '').strip():
            raise ValueError(
                'E_KSPLIT_VERIFY: SOSFUSE2_KSPLIT_VERIFY=1 compares PROD and VPROD and needs SOSFUSE2_KSPLIT=2 or 3'
            )
        self.xp = np
        if backend == 'cupy':
            import cupy

            if cupy.cuda.runtime.getDeviceCount() < 1:
                raise RuntimeError('E_CUDA_DEVICE: no CUDA device')
            self.xp = cupy
            # A NumPy kernel can coexist with queued and future work on this device.
            TIMERS.bind(cupy)
            trace = vram_trace.current.get()
            if trace is not None:
                trace.bind(cupy)
        self.raw = {}
        self.constants = {}
        self.device_constants = {}
        self.ground_sh_tables = {}
        self._sh_spline_bases = {}
        self.metrics = dict(samples=0, angular_pairs=0, launches=0, query_launches=0)
        self.attributes = {}
        self.cuda_events = []
        self.pool_peaks = dict(used_bytes_sampled=0, reserved_bytes_sampled=0)

    def config(self, W=None):
        return resolve_config(self.flags, W=W if W is not None else getattr(self, '_W', 15))

    def memory(self):
        if self.xp is not np:
            pool = self.xp.get_default_memory_pool()
            self.pool_peaks['used_bytes_sampled'] = max(self.pool_peaks['used_bytes_sampled'], int(pool.used_bytes()))
            self.pool_peaks['reserved_bytes_sampled'] = max(
                self.pool_peaks['reserved_bytes_sampled'], int(pool.total_bytes())
            )

    def sync(self):
        if self.xp is not np:
            self.xp.cuda.get_current_stream().synchronize()

    def host(self, array):
        if self.xp is np:
            return np.asarray(array)
        if getattr(array, 'nbytes', 0) >= 8 << 20 and hasattr(array, 'get') and array.flags.c_contiguous:
            # Copy into the final pageable array in bounded DMA windows.
            out = np.empty(array.shape, array.dtype)
            source = array.reshape(-1)
            target = out.reshape(-1)
            step = (8 << 20) // array.itemsize
            for start in range(0, array.size, step):
                source[start:start + step].get(out=target[start:start + step])
            return out
        return self.xp.asnumpy(array)

    def basis(self, dirs, L):
        count(L)
        if L != self.L:
            raise ValueError('E_SH_L_MISMATCH: basis and kernel degree differ')
        y = numpy_reference.basis(np.asarray(dirs)[:, 2], L)
        st = np.sqrt(np.maximum(0.0, 1 - np.asarray(dirs)[:, 2] ** 2))
        cp = np.where(st > 1e-12, dirs[:, 0] / np.maximum(st, 1e-30), 1.0).astype('f4')
        cm = numpy_reference.cosine(cp)
        for l in range(L + 1):
            for m in range(l + 1):
                y[:, l * (l + 1) // 2 + m] *= cm[:, m]
        return y.astype('f8')

    def _configure_wavelengths(self, s, W):
        cfg = self.config(W)
        if self.ground_sh_l and not cfg.ground_sh_supported:
            raise ValueError('E_GROUND_SH_FLAGS: requires fused strato ground, split first light and HG')
        ks, self._ksplit_zero_reason = _ksplit_request(self.backend, cfg, self.L)
        if hasattr(s, 'solar_beams'):
            ks, self._ksplit_zero_reason = '0', 'refraction'
        if cfg.layered:
            if W != 1:
                raise ValueError(f'E_LAYERS_BACKEND: homogeneous shells run one wavelength per solve (got {W})')
            if ks != '0' or self.ground_sh_l or cfg.split_warm or cfg.instrumented:
                raise ValueError('E_LAYERS_BACKEND: homogeneous shells need the default transport roles')
        if ks != '0' and not cfg.ksplit_supported:
            raise ValueError('E_KSPLIT_FLAGS: needs STRATO, FW15 and an uninstrumented transport role')
        decision = getattr(s, 'ksplit_decision', None)
        mode = decision['effective'] if decision is not None else int(ks)
        memory_fallback = (
            decision is not None and decision.get('requested') in (2, 3) and mode == 0
            and decision.get('reason') == 'state_minimum_exceeds_solo_budget'
        )
        if memory_fallback:
            self._ksplit_zero_reason = decision['reason']
        if self.ksplit_verify and mode not in (2, 3) and not memory_fallback:
            if self.xp is not np and W == 15:
                raise ValueError('E_KSPLIT_VERIFY: requires KSPLIT=2 or 3')
            warnings.warn(
                'W_KSPLIT_VERIFY_INACTIVE: SOSFUSE2_KSPLIT_VERIFY=1 does not apply to this kernel (NumPy backend or FW1)',
                RuntimeWarning,
                stacklevel=3,
            )
        self._W = W
        self.ksplit_mode = mode
        self.ksplit = bool(mode)

    def setup(self, s, nq):
        key = (id(s), nq)
        c = self.constants.get(key)
        if c is None:
            with stage('kernel_setup'):
                from ..atmosphere.stratosphere import attach
                from ..atmosphere.density import attach as attach_density

                density = attach_density(s, s.ctx)
                if density is not None:
                    self.check_profile(density, 'setup')
                layered = density is not None and 'layers' in density
                if layered:
                    self.flags = tuple(sorted(set(self.flags) | {'LAYERED_AIR'}))
                elif 'LAYERED_AIR' in self.flags:
                    raise ValueError('E_LAYERS_FLAG: LAYERED_AIR is automatic for a state with homogeneous shells')
                optics = attach(s, s.ctx)
                if optics is not None:
                    self.flags = tuple(sorted(set(self.flags) | {'STRATO'}))
                elif 'STRATO' in self.flags:
                    raise ValueError('E_STRATO_FLAG_ZERO: STRATO is automatic for nonzero tau')
                from ..atmosphere.tropo_mie import attach as attach_tropo

                tropo = attach_tropo(s)
                if self.ground_sh_l and (tropo is not None or optics is None):
                    raise ValueError('E_GROUND_SH_PHASE: requires tropospheric HG and enabled stratosphere')
                if tropo is not None:
                    self.flags = tuple(sorted(set(self.flags) | {'TROPO_MIE'}))
                elif 'TROPO_MIE' in self.flags:
                    raise ValueError('E_TROPO_FLAG_DEFAULT: TROPO_MIE is automatic for an enabled troposphere_phase')
                from ..atmosphere.tropo_profile import attach as attach_profile

                aer = attach_profile(s)
                if aer is not None:
                    self.flags = tuple(sorted(set(self.flags) | {'AEROSOL_2L'}))
                elif 'AEROSOL_2L' in self.flags:
                    raise ValueError(
                        'E_AEROSOL_2L_FLAG_DEFAULT: AEROSOL_2L is automatic for an enabled troposphere_profile'
                    )
                if layered and (optics is not None or tropo is not None or aer is not None):
                    raise ValueError('E_LAYERS_COMPONENTS: homogeneous shells exclude the stratospheric layer and '
                                     'the tropospheric phase and profile options')
                self._configure_wavelengths(s, s.W)
                u, wu = np.polynomial.legendre.leggauss(nq)
                u = (u + 1) / 2
                wu = wu / 2
                ng = int(max(np.diff(s.goff), default=0))
                gd = np.zeros((s.geo.ns, ng, 3), 'f4')
                gv = np.zeros((s.geo.ns, ng, s.W), 'f4')
                for cell in range(s.geo.ns):
                    a, b = s.goff[cell : cell + 2]
                    gd[cell, : b - a] = s.gdir[a:b]
                    gv[cell, : b - a] = s.gval[a:b]
                c = dict(
                    domain=self.domain,
                    L=self.L,
                    W=s.W,
                    height=F(self.height),
                    g=F(self.g),
                    mix=F((1 - s.delta) / (1 + s.delta / 2)),
                    albedo=float(s.fuse_state['parameters']['albedo']),
                    u=u,
                    wu=wu,
                    h=s.geo.h.astype('f4'),
                    chi=s.geo.chi.astype('f4'),
                    hr=s.hr.astype('f4'),
                    ha=s.ha.astype('f4'),
                    ext=s.ext.astype('f4'),
                    asca=s.asca.astype('f4'),
                    sun_h=s.geo.sun.h.astype('f4'),
                    sun_col=s.geo.sun.col.astype('f4'),
                    gm=s.gm.astype('f4'),
                    gd=gd,
                    gv=gv,
                    goff=s.goff,
                    gdir=s.gdir,
                    gval=s.gval,
                )
                if hasattr(s, 'solar_beams'):
                    c['solar_beams'] = s.solar_beams
                if self.config().c3_fw15:
                    c.update(sh_combine=True, sh_combine_skip=True)
                if optics is not None:
                    c.update(
                        strato_ext=optics['ext'].astype('f4'),
                        strato_sca=optics['sca'].astype('f4'),
                        strato_chi=optics['chi'].astype('f4'),
                        strato_density=optics['source_density'].astype('f4'),
                        strato_sun_col=optics['sun_col'].astype('f4'),
                        strato_profile=optics['profile'],
                        strato_old=optics['old'],
                    )
                if density is not None:
                    c['density_optics'] = density
                    if 'layers' in density:
                        from ..atmosphere.density import layer_buffer

                        c['layer_buffer'] = layer_buffer(density)
                if tropo is not None:
                    c.update(tropo_lut=np.ascontiguousarray(tropo['lut'], 'f4').ravel(), tropo_bins=int(tropo['bins']))
                if aer is not None:
                    c['aer2'] = np.ascontiguousarray(aer['kernel'], 'f4')
                self.constants[key] = c
        elif getattr(self, '_W', None) != c['W']:
            # Prepared constants can be the first setup on a new service kernel.
            self._configure_wavelengths(s, c['W'])
        # Every setup() call, cache hit or miss and installed constants alike (NumPy transport, geometry,
        # radiance_table and the persistent service all read prepared constants through here).
        if 'density_optics' in c:
            self.check_profile(c['density_optics'], 'setup')
            if ('layers' in c['density_optics']) != ('LAYERED_AIR' in self.flags):
                raise RuntimeError('E_LAYERS_FLAGS: shell constants and LAYERED_AIR must come together')
            if 'layers' in c['density_optics']:
                # Read from the constants on every call, also when they were prepared by another kernel.
                self.layer_edges_km = np.asarray(c['density_optics']['layers']['edges'], 'f8')
        return c

    def tile_width(self, W, first=False, phase=0):
        return W

    def bs(self, first=False, variant=None):
        if variant:
            return KSPLIT_BLOCK
        return self.block_size

    def shared_bytes(self, W, phase, first=False, variant=None, *, boundary=False, ray_limit=False, ground_sh_l=0):
        W = self.tile_width(W, first, phase)
        warps = self.bs(first, variant) // 32
        cfg = self.config(W)
        layout = FastTransport.select(
            self.L, cfg, first, phase, boundary, ray_limit, bool(variant), ground_sh_l=ground_sh_l
        )
        if layout.role in ('warm', 'first'):
            return layout.shared_bytes(warps)
        # ACC_GLOBAL: the first-light phase-0 moment accumulator is the moments output (no shared rows).
        acc = (
            (4 + self.K)
            if phase == 0 and not ((first or cfg.split_warm) or (W == 15 and not first))
            else 0
        )
        size = (acc + 1) * W * 8 + warps * ((workspace(self.L) + 8 * W + 33) * 4 + 300 + 40 * W + 4)
        size += warps * (8 + 16 * W) if 'STRATO' in self.flags else 0
        # Ray constants occupy 15 floats per warp.
        size += warps * 15 * 4
        size += warps * 128
        # GROUND_FUSED (first-light phase 0): per-warp scratch 32 phases + 65 int2 LUT nodes (162 floats).
        # (with FL_RAYSPLIT the scratch lives in the warp's Y rows: no extra shared)
        size += (
            warps * 520 if (self.config(W).strato and not self.config(W).split_first and first and phase == 0) else 0
        )
        # PT_BATCH (R4): 16 PointData slots per warp, non-first-light kernels only; RAY_SORT keys+perm.
        # KSPLIT=3 consumer (variant slimray): kernel.cu PointM2, 112 B (16-byte aligned) per batched sample instead of
        # PointData, plus 16 B slack for the aligned batch base
        pt_bytes = 112 if (variant or '').startswith('slimray') else 300 + (8 if 'STRATO' in self.flags else 0)
        size += (
            warps * 16 * pt_bytes + (16 if (variant or '').startswith('slimray') else 0)
            if self.config(W).strato and (not first)
            else 0
        )
        size += 512 if (self.config(W).strato and not first) else 0
        return size

    def stage1_flags(self):
        _, profile, _ = self.device()
        defaults = tuple(profile.get('stage1_defaults') or ())
        if set(defaults) - set(STAGE1_FLAGS):
            raise ValueError(f'E_DEVICE_PROFILE: unknown stage1_defaults {sorted(set(defaults) - set(STAGE1_FLAGS))}')
        out = []
        for name in STAGE1_FLAGS:
            text = os.environ.get('SOSFUSE2_' + name, '').strip()
            if text not in ('', '0', '1'):
                raise ValueError(f'E_STAGE1_FLAG: SOSFUSE2_{name} must be 0 or 1')
            if text == '1' or (not text and name in defaults):
                out.append(name)
        return tuple(out)

    def kernel_key(self, flags, W, width, first, phase, boundary, *, ground_sh_l=0, ray_limit=False, stage1=()):
        """The one RawKernel memo-key rule (raw_kernel, fl_project_kernel, vprod_kernels, slim_proj_kernel): shared raw dicts
        (persistent service, payload restore) must not mix SH orders or PROFILE grids."""
        key = (tuple(flags), W, width, int(first), int(phase), int(boundary), ('L', self.L))
        key += (('PROFILE_N', self.profile_n), ('TOP_KM', self.domain.top_km), ('PROFILE_STEP', self.profile_step_km),
                ('AIR_END_KM', self.domain.air_end), ('LOWER_END_KM', self.domain.lower_end))
        cfg = self.config(W)
        layout = FastTransport.select(
            self.L, cfg, first, phase, boundary, ray_limit, 'SINV' in flags, ground_sh_l=ground_sh_l
        )
        if layout.defines():
            key += (layout.defines(),)
        if self.deterministic:
            key += ('DETERMINISTIC',)
        if ground_sh_l:
            key += (('GROUND_SH_L', ground_sh_l),)
        if ray_limit:
            key += ('LAUNCH_RAY_LIMIT',)
        return (key, stage1) if stage1 else key

    def attribute_suffix(self):
        return f'_profileN{self.profile_n}_top{float(self.domain.top_km).hex()}_step{self.profile_step_km.hex()}_air{float(self.domain.air_end).hex()}_lower{float(self.domain.lower_end).hex()}'

    def check_profile(self, optics, where, rows=None):
        """compiled N == declared optics N == table rows (== uploaded rows): density.check_consumed with this Kernel's
        PROFILE_N. Also on restored/persistent kernels whose setup() never ran (installed constants)."""
        from ..atmosphere.density import check_consumed

        return check_consumed(optics, self.profile_n, rows, where, domain=self.domain)

    def check_upload(self, c, dc, where):
        """The uploaded PROFILE buffer still is the optics' table: N as check_profile, and the identity
        recorded at upload equals the current optics identity; a rebound table/mask/policy is E_PROFILE_STALE."""
        if 'density_optics' not in c:
            return
        from ..atmosphere.density import profile_identity

        optics = c['density_optics']
        if 'layers' in optics:
            # The uploaded shell tail still is this optics' shells (two states with equal tables differ here).
            from ..atmosphere.density import layer_buffer

            uploaded = self.__dict__.get('device_layer_sha256', {}).get(id(dc['sun_h']))
            if uploaded != _sha_f4(layer_buffer(optics)):
                raise RuntimeError(f'E_PROFILE_STALE: {where}: uploaded shell values differ from the current optics')
        self.check_profile(optics, where, dc['profile_table'].shape[0])
        # Keyed by the uploaded buffer object: launch-local dict copies (KSPLIT record) share it.
        uploaded = self.__dict__.get('device_profile_identity', {}).get(id(dc['profile_table']))
        current = profile_identity(optics)['sha256']
        if uploaded != current:
            raise RuntimeError(
                f'E_PROFILE_STALE: {where}: uploaded PROFILE identity {str(uploaded)[:12]} != current optics '
                f'{current[:12]}; a changed table needs a new optics/Solver (no rebinding after attach)'
            )

    def transport_options(self, layout, flags, stage1, first, phase, boundary):
        return (
            '-std=c++17',
            '--fmad=true' if 'FMAD' in stage1 else '--fmad=false',
            '--prec-div=false' if 'FASTMATH' in stage1 else '--prec-div=true',
            '--prec-sqrt=false' if 'FASTMATH' in stage1 else '--prec-sqrt=true',
            f'-DFW={layout.W}', f'-DSOSFUSE2_DETERMINISTIC={int(self.deterministic)}',
            *(f'-DSOSFUSE2_{f}' for f in stage1 if f != 'FMAD'),
            *(f'-D{f}' for f in flags),
            f'-DK_FIRST={int(first)}', f'-DK_PHASE={int(phase)}', f'-DK_BOUNDARY={int(boundary)}',
            *self.domain.defines(), *layout.defines(),
        )

    def raw_kernel(self, W, first=0, phase=0, boundary=0, ray_limit=False, variant=None, ground_sh_l=0):
        if W not in (1, 15):
            raise ValueError('E_WAVELENGTHS: kernel specializes to 1 or 15 wavelengths')
        width = self.tile_width(W, first, phase)
        flags = (
            tuple(sorted(set(self.config(W).defines) | set(KSPLIT_VARIANTS[variant])))
            if variant
            else self.config(W).defines
        )
        stage1 = self.stage1_flags()
        # kernel_source(L) differs per SH order and PROFILE_N per node count; shared raw dicts must not mix them
        key = self.kernel_key(
            flags, W, width, first, phase, boundary, ground_sh_l=ground_sh_l, ray_limit=ray_limit, stage1=stage1
        )
        akey = ('+'.join(flags) or 'default') + ':' + f'{W}_first{int(first)}_phase{int(phase)}_boundary{int(boundary)}'
        akey += f'_tile{width}' + ('_raylimit' if ray_limit else '')
        if ground_sh_l:
            akey += f'_groundsh{ground_sh_l}'
        akey += self.attribute_suffix()
        programs = self.__dict__.setdefault('raw_options', {})
        if key not in programs:
            code = kernel_source(self.L, combine=(self.config(W).c3_fw15 and not first))
            layout = FastTransport.select(
                self.L, self.config(W), first, phase, boundary, ray_limit, bool(variant), ground_sh_l=ground_sh_l
            )
            options = self.transport_options(layout, flags, stage1, first, phase, boundary)
            if ray_limit:
                options += ('-DLAUNCH_RAY_LIMIT',)
            if ground_sh_l:
                options += (f'-DGROUND_SH_L={ground_sh_l}', f'-DGROUND_SH_GRID={GRID_INTERVALS}')
            programs[key] = (code, options)
        required = self.shared_bytes(
            width, phase, first=first, variant=variant, boundary=boundary, ray_limit=ray_limit, ground_sh_l=ground_sh_l
        )
        if key not in self.raw:
            code, options = programs[key]
            with stage('raw_compile'):
                raw = self.xp.RawKernel(code, 'sos_fused', options=options, backend='nvrtc')
                raw.compile()
            props = self.xp.cuda.runtime.getDeviceProperties(self.xp.cuda.runtime.getDevice())
            maximum = int(props.get('sharedMemPerBlockOptin', props['sharedMemPerBlock']))
            if required > maximum:
                raise RuntimeError(
                    f'E_SHARED_MEMORY: need {required} bytes, device supports {maximum}; reduce --block-size'
                )
            raw.preferred_shared_memory_carveout = 100
            self.raw[key] = raw
            self.attributes[akey] = dict(
                raw.attributes,
                compiler='NVRTC',
                implicit_fma='--fmad=true' in options,
                stage1=list(stage1),
                coordinate_precision='FP32',
                flags=list(flags),
                profile_n=self.profile_n,
            )
            if ground_sh_l:
                self.attributes[akey]['ground_sh'] = dict(order=ground_sh_l, grid_intervals=GRID_INTERVALS)
        self.raw[key].max_dynamic_shared_size_bytes = required
        self.attributes[akey].update(
            block_size=self.bs(first, variant) if variant else self.block_size, shared_bytes=required
        )
        if not variant:
            self.attributes[str(W)] = self.attributes[akey]
        return self.raw[key]

    def fl_project_kernel(self, W, boundary=0, ground_sh_l=0, first=True, *, options=None):
        """kernel.cu fl_project from the same source and options as the ray-range kernel of this pass: the first-light
        kernel, or with first=False the warm kernel of WARM_RAYSPLIT, which compiles its own specialization."""
        if options is None:
            stage1 = self.stage1_flags()
            key = self.kernel_key(
                self.config(W).defines,
                W,
                self.tile_width(W, first, 0),
                int(bool(first)),
                0,
                boundary,
                ground_sh_l=ground_sh_l,
                ray_limit=True,
                stage1=stage1,
            )  # same key as raw_kernel(W, first, 0, boundary, ray_limit=True)
        else:
            key = ('refraction_projection', self.L, options)
        pkey = key + ('fl_project',)
        if pkey not in self.raw:
            if options is None:
                code, options = self.raw_options[key]
            else:
                code = kernel_source(self.L)
            with stage('raw_compile'):
                raw = self.xp.RawKernel(code, 'fl_project', options=options, backend='nvrtc')
                raw.compile()
            self.raw[pkey] = raw
        return self.raw[pkey]

    def constants_device(self, s, nq):
        key = (id(s), nq)
        if key not in self.device_constants:
            c = self.setup(s, nq)
            with stage('constants_device', device=self.xp is not np):
                names = (
                    'h',
                    'chi',
                    'hr',
                    'ha',
                    'ext',
                    'asca',
                    'sun_h',
                    'sun_col',
                    'gm',
                    'goff',
                    'gdir',
                    'gval',
                    'u',
                    'wu',
                )
                dc = {}
                for name in names:
                    with vram_trace.item(f'constants.{name}'):
                        dc[name] = self.xp.asarray(np.ascontiguousarray(c[name], dtype='f4' if name in ('u', 'wu') else None))
                if 'strato_ext' in c:
                    for name in ('strato_ext', 'strato_sca', 'strato_chi', 'strato_density', 'strato_sun_col'):
                        with vram_trace.item(f'constants.{name}'):
                            dc[name] = self.xp.asarray(np.ascontiguousarray(c[name]))
                if 'strato_ext' in c and self.config().strato:
                    with vram_trace.item('lut.strato'):
                        dc['strato_chi'] = self.strato_lut_device(dc['strato_chi'], c['W'])
                if self.ground_sh_l and c['gval'].size:
                    from .ground_sh import lut_eigenvalues, project, synthesize

                    # The accepted state is immutable, and ground illumination
                    # does not depend on the ray quadrature order nq. Observer,
                    # first-light and table transport share this one allocation.
                    ground_key = (id(s), self.ground_sh_l)
                    if ground_key not in self.ground_sh_tables:
                        lut = self.host(dc['strato_chi']).reshape(-1, c['W'])[33:]
                        eigen = lut_eigenvalues(lut, self.ground_sh_l)
                        coeff = project(c['goff'], c['gdir'], c['gval'], c['g'], eigen, self.ground_sh_l)
                        with vram_trace.item('lut.ground_sh'):
                            self.ground_sh_tables[ground_key] = synthesize(coeff, self.ground_sh_l, self.xp)
                    dc['ground_sh'] = self.ground_sh_tables[ground_key]
                    self.metrics['ground_sh_order'] = self.ground_sh_l
                    self.metrics['ground_sh_bytes'] = int(dc['ground_sh'].nbytes)
                if 'density_optics' in c:
                    from ..atmosphere.density import upload_buffer, evidence

                    buf = upload_buffer(c['density_optics'])
                    self.check_profile(c['density_optics'], 'upload', buf.shape[0])
                    dc['profile_table'] = self.xp.asarray(buf)
                    self.profile_consumed = evidence(c['density_optics'], self.profile_n, buf)
                    # The identity this upload belongs to (checked on every reuse and at launch).
                    self.__dict__.setdefault('device_profile_identity', {})[id(dc['profile_table'])] = (
                        self.profile_consumed['profile_identity']
                    )
                if ('tropo_lut' in c) != ('TROPO_MIE' in self.flags):
                    raise RuntimeError('E_TROPO_LUT_FLAGS: table and TROPO_MIE must come together')
                if 'tropo_lut' in c:
                    # kernel.cu TROPO_LUT = asca+FW: asca[0:W] unchanged, the per-wavelength phase table follows.
                    if c['tropo_lut'].size != (c['tropo_bins'] + 1) * c['W'] or c['tropo_bins'] != 16384:
                        raise ValueError('E_TROPO_LUT_SHAPE')
                    dc['asca'] = self.xp.asarray(
                        np.ascontiguousarray(np.concatenate([np.asarray(c['asca'], 'f4'), c['tropo_lut']]), 'f4')
                    )
                if ('aer2' in c) != ('AEROSOL_2L' in self.flags):
                    raise RuntimeError('E_AEROSOL_2L_FLAGS: profile vector and AEROSOL_2L must come together')
                if ('layer_buffer' in c) != ('LAYERED_AIR' in self.flags) or ('layer_buffer' in c and 'aer2' in c):
                    raise RuntimeError('E_LAYERS_FLAGS: shell arrays and LAYERED_AIR must come together, without AEROSOL_2L')
                if 'layer_buffer' in c:
                    # kernel.cu air_layers reads sun_h+nsh: sun_h[0:nsh] unchanged, then count, boundaries, air.
                    dc['sun_h'] = self.xp.asarray(
                        np.ascontiguousarray(np.concatenate([np.asarray(c['sun_h'], 'f4'), c['layer_buffer']]), 'f4')
                    )
                    # Recorded on the array that holds the shells, so another sun_h never passes check_upload.
                    self.__dict__.setdefault('device_layer_sha256', {})[id(dc['sun_h'])] = _sha_f4(c['layer_buffer'])
                if 'aer2' in c:
                    # kernel.cu aerosol_two_layer reads sun_h+nsh: sun_h[0:nsh] unchanged (nsh = len(c['sun_h'])), the 7 parameters follow.
                    if c['aer2'].shape != (7,):
                        raise ValueError('E_AEROSOL_2L_SHAPE')
                    dc['sun_h'] = self.xp.asarray(
                        np.ascontiguousarray(np.concatenate([np.asarray(c['sun_h'], 'f4'), c['aer2']]), 'f4')
                    )
                constants = norm_constants(self.L)
                dc.update(zip(('aa', 'bb', 'dd'), [self.xp.asarray(v, dtype='f4') for v in constants]))
            self.device_constants[key] = dc
        self.check_upload(self.setup(s, nq), self.device_constants[key], 'device_constants')
        if self.config().strato and 'strato_chi' in self.device_constants[key]:
            bins = 16384
            expected = (33 + bins + 1) * self.setup(s, nq)['W']
            if self.device_constants[key]['strato_chi'].size != expected:
                raise RuntimeError('E_STRATO_LUT_CACHE: phase flags changed after setup; create a fresh Kernel')
        return self.device_constants[key]

    def strato_lut_kernel(self, W):
        """strato_lut_build, compiled before its first launch (precompile.py compiles the same source/options)."""
        code = paths.KERNEL_CU.read_text()
        options = ('-std=c++17', '--fmad=false', '--prec-div=true', '--prec-sqrt=true', f'-DFW={W}')
        options += (f'-DSOSFUSE2_DETERMINISTIC={int(self.deterministic)}',)
        options += tuple('-D' + f for f in resolve_config(self.flags, role='lut', W=W).flags)
        options += self.domain.defines()
        with stage('raw_compile'):
            builder = self.xp.RawKernel(code, 'strato_lut_build', options=options, backend='nvrtc')
            builder.compile()
        return builder

    def strato_lut_device(self, coeff, W):
        """Same pointer argument, enlarged private allocation; nodes built on GPU."""
        bins = 16384
        xp = self.xp
        if xp is np:
            raise RuntimeError('E_STRATO_LUT_BACKEND: this builder requires CuPy; use native phase tests on CPU')
        if coeff.size != 33 * W:
            raise ValueError('E_STRATO_CHI_SHAPE: 33*W coefficients required')
        out = xp.empty((33 + bins + 1) * W, dtype='f4')
        out[: 33 * W] = coeff.ravel()
        builder = self.strato_lut_kernel(W)
        builder((((bins + 1) * W + 255) // 256,), (256,), (out,))
        # Same stream orders the table producer before all consumers.
        self.metrics['strato_lut_bytes'] = int(out.nbytes)
        self.metrics['strato_lut_intervals'] = bins
        return out

    def strato_end_columns(self, bundle, c):
        """Bounded-memory sidecar on immutable Bundle; never part of cache schema."""
        from ..atmosphere.stratosphere import columns

        profile = c['strato_profile']
        key = tuple(profile[k] for k in ('center', 'sigma', 'norm'))
        if not hasattr(bundle, 'strato_columns'):
            bundle.strato_columns = {}
        if key not in bundle.strato_columns:
            from ..precompute.column_cache import cached_columns

            def build():
                original = getattr(bundle, 'host_coordinates', bundle.arrays)
                starts, co, dirs = (original[k] for k in ('starts', 'cell_off', 'dirs'))
                out = np.empty(bundle.rays, 'f4')
                from ..precompute.column_parallel import parallel_columns

                if parallel_columns(out, 'strato', starts, co, dirs, c['strato_old'], profile):
                    return out  # parallel preparation, rtol 1e-6
                # Do not generate full-grid [ray,GLnode,xyz] arrays on the host.
                for start in range(0, bundle.rays, 2048):
                    end = min(start + 2048, bundle.rays)
                    index = np.searchsorted(co, np.arange(start, end), side='right') - 1
                    out[start:end] = columns(starts[index], dirs[start:end], c['strato_old'], profile, 24)
                return out

            out = cached_columns(self, bundle, c, 'strato', build)
            with vram_trace.item('geometry.strato_columns'):
                bundle.strato_columns[key] = self.xp.asarray(out)
        return bundle.strato_columns[key]

    def density_end_columns(self, bundle, c):
        from ..atmosphere.density import correct_columns
        from ..atmosphere.density import profile_identity

        optics = c['density_optics']
        key = profile_identity(optics)['sha256']  # effective table, grid, mask, policy
        if not hasattr(bundle, 'density_columns'):
            bundle.density_columns = {}
        if key not in bundle.density_columns:
            from ..precompute.column_cache import cached_columns

            def build():
                original = getattr(bundle, 'host_coordinates', bundle.arrays)
                starts, co, dirs = (original[k] for k in ('starts', 'cell_off', 'dirs'))
                out = self.host(bundle.arrays['end_col']).copy()
                from ..precompute.column_parallel import parallel_columns

                if parallel_columns(out, 'density', starts, co, dirs, optics['old'], optics):
                    return out  # parallel preparation, rtol 1e-6
                for start in range(0, bundle.rays, 2048):
                    end = min(start + 2048, bundle.rays)
                    index = np.searchsorted(co, np.arange(start, end), side='right') - 1
                    out[start:end] = correct_columns(
                        starts[index], dirs[start:end], out[start:end], optics['old'], optics, 24
                    )
                return out

            out = cached_columns(self, bundle, c, 'density', build)
            with vram_trace.item('geometry.density_columns'):
                bundle.density_columns[key] = self.xp.asarray(np.ascontiguousarray(out, 'f4'))
        return bundle.density_columns[key]

    def launch(self, bundle, s, field, first=False, phase=0, boundary=None, timed=False, _ksplit=None, *,
               table_query=False, _direct_sun=True):
        if _direct_sun and hasattr(s, 'solar_beams') and (first or getattr(bundle, 'curved_view', False)):
            from .refracted_transport import launch as refracted_launch

            return refracted_launch(self, bundle, s, field, first, phase, boundary, timed=timed,
                                    table_query=table_query)
        launch = _TransportLaunch()
        launch.table_query = table_query
        launch.section_dir = _section_clock_directory(self)
        _prepare_transport_constants(self, launch, bundle, s, field, first, phase, boundary, _ksplit)
        if not _direct_sun:
            # The refracted path adds its own direct beam. An opaque solar column, in the arguments
            # of this launch only, leaves the ground-reflected first-order terms.
            launch.dc = dict(launch.dc, sun_col=launch.xp.full_like(launch.dc['sun_col'], 1e20))
        _allocate_transport_outputs(self, launch, s, field, first, phase, boundary)
        _assemble_transport_arguments(self, launch, bundle, s, first, phase, boundary)
        allow_table = allow_fast = True
        while True:
            _prepare_launch_order(self, launch, bundle, first, phase, allow_fast, allow_table)
            try:
                _select_transport_kernels(self, launch, bundle, first, phase, boundary, _ksplit)
                if timed or launch.section_buffer is not None:
                    launch.begin = launch.xp.cuda.Event()
                    launch.end = launch.xp.cuda.Event()
                    launch.begin.record()
                _dispatch_transport(self, launch, bundle, s, first, phase, boundary, _ksplit)
                break
            except Exception as exc:
                if not launch.fast_vprod or not _transport_resource_error(exc):
                    raise
                # Retry from cell zero; all outputs stay private until the complete pass returns.
                allow_fast, allow_table = launch.angular, False
                warnings.warn(f'Transport fallback ({type(exc).__name__}): {exc}', RuntimeWarning)
        _record_transport_clocks(self, launch, first, phase, timed)
        self.metrics['launches'] += 1
        if phase == 2:
            self.metrics['query_launches'] += 1
        self.memory()
        return launch.moments, launch.flux, launch.query

    def transport(self, geometry, s, field, first=False):
        """Accepted query adapter, but with regenerated geometry, not raw points."""
        if 'edges' not in geometry:
            raise ValueError('E_SAMPLE_CACHE: fused path requires starts/directions/segments, not legacy point arrays')
        c = self.setup(s, geometry['nq'])
        packed = (
            np.ascontiguousarray(self.host(field)[..., ::2], 'f4')
            if np.size(field)
            else np.zeros((s.geo.ns, source_size(s), s.W), 'f4')
        )
        if self.xp is np:
            from ..backends import mlx_backend

            values = mlx_backend.query([geometry], [c], packed, first) if mlx_backend.enabled() else None
            if values is not None:
                value = np.asarray(values[0])
            else:
                value = numpy_reference.transport(geometry, c, packed, first, statistics=self.metrics)
        else:
            from .ray_geometry import Bundle

            bundle = Bundle([geometry], self.xp, refraction=hasattr(s, 'solar_beams'))
            _, _, value = self.launch(bundle, s, self.xp.asarray(packed), first, 2, table_query=False)
            value = self.host(value)
        out = np.zeros((len(value), s.W, 2, 4), 'f8')
        out[:, :, 0] = value
        return out
