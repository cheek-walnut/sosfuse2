"""Physical settings, common device operations and compiled programs for transport."""

import hashlib
from functools import cached_property
import os
import warnings

import numpy as np

from ..backends import numpy_reference, vram_trace
from ..backends.arithmetic import projection_cosines
from ..backends.cuda_source import kernel_source
from ..backends.flags import (
    MOMENTS,
    default_flags,
    deterministic,
    ksplit_request as _ksplit_request,
    resolve_config,
    stage1_flags,
)
from ..backends.sh_layout import FastTransport, count, general_shared_bytes
from ..foundation import top
from ..foundation.harmonics import degree_slices
from ..foundation.timers import TIMERS
from .ground_sh import GRID_INTERVALS
from .launch_budget import LaunchBudget
from .transport_program import CompileTarget, TransportProgram, compile_entry

KSPLIT_BLOCK = 128  # split kernels only (168 registers: 12 warps/SM at 128 vs 8 at 256)
# Both phase tables use the STRATO_LUT_BINS grid from profiles.cu. The source
# harmonic order can be lower than the fixed degree of the stratospheric phase.
STRATO_COEFFICIENTS = 33


def _sha_f4(values):
    return hashlib.sha256(np.ascontiguousarray(values, 'f4').tobytes()).hexdigest()


def _host_array(xp, array):
    if xp is np:
        return np.asarray(array)
    if getattr(array, 'nbytes', 0) >= 8 << 20 and hasattr(array, 'get') and array.flags.c_contiguous:
        # Copy into the final pageable array in bounded DMA windows.
        out = np.empty(array.shape, array.dtype)
        source = array.reshape(-1)
        target = out.reshape(-1)
        step = (8 << 20) // array.itemsize
        for start in range(0, array.size, step):
            source[start : start + step].get(out=target[start : start + step])
        return out
    return xp.asnumpy(array)


class _TransportLaunch:
    """Owns arguments and scratch arrays until Kernel.launch returns.

    The request fields stay fixed across attempts. Later groups are filled
    by their owning stage. An unused optional buffer has no slot value.
    """

    __slots__ = (
        # request
        'executor', 'split', 'first', 'phase', 'has_boundary', 'record', 'table_query',
        # table time kept across the retries of one query
        'table_seconds', 'table_max_seconds',
        # section clocks and timing events
        'section_dir', 'begin', 'end',
        # constants and split records
        'xp', 'c', 'dc', 'W', 'ncell', 'nr', 'ks', 'kb',
        # output arrays
        'src', 'moments', 'flux', 'query', 'bd',
        # the kernel argument mapping and the ground specialization
        'args', 'ground_sh_l',
        # the fast path
        'fast',
        # the launch order
        'mode', 'step', 'order_cells', 'split_scratch', 'split_flux', 'split_count', 'flux_only', 'section_buffer',
        # the kernels of the pass
        'warm_work', 'warm_rate', 'layer_work', 'fast_first', 'ray_sync', 'ray_mode', 'ray_spans', 'cell_offsets',
        'ray_rads', 'requires_split',
        'variant', 'kind', 'raws', 'raw', 'hg_pages',
        # the chunk loops over cells or ray ranges
        'cum', 'report', 'projection_work', 'nsplit', 'grid_y', 'block', 'shared',
    )  # fmt: skip

    def __init__(self, *, first, phase, has_boundary, record=None, table_query=False):
        self.first = first
        self.phase = phase
        self.has_boundary = has_boundary
        self.record = record
        self.table_query = table_query
        # Retain completed table work if a resource fallback retries the same query.
        self.table_seconds = 0.0
        self.table_max_seconds = 0.0

    def charge(self, seconds):
        """Count each device launch, including multiple kernels in one cell chunk."""
        self.report['gpu_seconds'] += seconds
        self.report['max_seconds'] = max(self.report['max_seconds'], seconds)

    def finish_chunk(self, cells=0, *, rays=None):
        self.report['chunks'] += 1
        self.report['max_cells'] = max(self.report['max_cells'], cells)
        if rays is not None:
            self.report['max_rays'] = max(self.report['max_rays'], rays)

    def charge_table(self, seconds):
        self.table_seconds += seconds
        self.table_max_seconds = max(self.table_max_seconds, seconds)


class KernelContext:
    """Shared transport settings and caches, independent of launch orchestration."""

    layer_edges_km: np.ndarray
    profile_consumed: dict
    raw_options: dict
    _refracted_windows: dict

    def __init__(
        self,
        threads=4,
        height=1.2,
        g=0.8,
        backend='numpy',
        block_size=128,
        flags=None,
        L=32,
        *,
        profile_step_km=0.5,
        domain=None,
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
        config = resolve_config(default_flags() if flags is None else flags)
        self.flags = config.flags
        from .ground_sh import configured_order

        self.ground_sh_l = configured_order()
        # Production default:
        # unset means KSPLIT=3 (VPROD + warm ray consumer + projection) where it applies (CuPy, STRATO/FW15, L<=16)
        # and the unsplit kernel elsewhere; SOSFUSE2_KSPLIT=0 forces the unsplit kernel, and an
        # explicit 1-3 still fails loudly on an unsupported configuration.
        ks_text, self._ksplit_zero_reason = _ksplit_request(backend, config, L)
        self.ksplit_mode = int(ks_text)
        self.ksplit = self.ksplit_mode > 0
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
        self._transport_sources = {}
        self.constants = {}
        self.device_constants = {}
        self.ground_sh_tables = {}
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
        return _host_array(self.xp, array)

    @property
    def work_edges(self):
        return self.layer_edges_km if self.config().layered else None

    @cached_property
    def budget(self):
        return LaunchBudget(self.xp)

    def basis(self, dirs, L):
        count(L)
        if L != self.L:
            raise ValueError('E_SH_L_MISMATCH: basis and kernel degree differ')
        dirs = np.asarray(dirs)
        y = numpy_reference.basis(dirs[:, 2], L)
        cm = projection_cosines(dirs)
        for degree, modes in enumerate(degree_slices(L)):
            y[:, modes] *= cm[:, : degree + 1]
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
            decision is not None
            and decision.get('requested') in (2, 3)
            and mode == 0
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

    def tile_width(self, W, first=False, phase=MOMENTS):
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
        return general_shared_bytes(self.L, cfg, warps, phase, first, slim_rays=variant == 'slimray')

    def stage1_flags(self):
        return stage1_flags(self.budget.device()[1])

    def kernel_key(
        self,
        flags,
        W,
        width,
        first,
        phase,
        boundary,
        *,
        ground_sh_l=0,
        ray_limit=False,
        stage1=(),
        layout=None,
    ):
        return self.compile_target().kernel_key(
            flags,
            W,
            width,
            first,
            phase,
            boundary,
            ground_sh_l=ground_sh_l,
            ray_limit=ray_limit,
            stage1=stage1,
            layout=layout,
        )

    def attribute_suffix(self):
        return self.compile_target().attribute_suffix()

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

    def compile_target(self):
        """Freeze the current atmospheric and arithmetic settings for a family of entries."""
        return CompileTarget(self.L, self.flags, self.domain, self.deterministic, self._transport_sources)

    def transport_spec(
        self, W, first=False, phase=MOMENTS, boundary=False, *, variant=None, ray_limit=False, ground_sh_l=0
    ):
        return TransportProgram.select(
            self.compile_target(),
            W,
            first,
            phase,
            boundary,
            stage1=self.stage1_flags(),
            width=self.tile_width(W, first, phase),
            variant=variant,
            ray_limit=ray_limit,
            ground_sh_l=ground_sh_l,
        )

    def transport_options(self, layout, flags, stage1, first, phase, boundary):
        return self.compile_target().transport_options(layout, flags, stage1, first, phase, boundary)

    def transport_program(self, layout, flags, stage1, first, phase, boundary, *, ray_limit=False, ground_sh_l=0):
        return self.compile_target().transport_program(
            layout, flags, stage1, first, phase, boundary, ray_limit=ray_limit, ground_sh_l=ground_sh_l
        )

    def raw_kernel(self, W, first=0, phase=MOMENTS, boundary=0, ray_limit=False, variant=None, ground_sh_l=0):
        spec = self.transport_spec(
            W, first, phase, boundary, variant=variant, ray_limit=ray_limit, ground_sh_l=ground_sh_l
        )
        key = spec.key()
        akey = spec.attribute_name()
        # A new solver may share a compiled kernel with a previous solver and still
        # need its inputs for a companion entry point that has not been requested yet.
        programs = self.__dict__.setdefault('raw_options', {})
        if key not in programs:
            programs[key] = spec.inputs()
        required = self.shared_bytes(
            W, phase, first=first, variant=variant, boundary=boundary, ray_limit=ray_limit, ground_sh_l=ground_sh_l
        )
        if key not in self.raw:
            raw = compile_entry(self.xp, 'sos_fused', programs[key])
            runtime = self.xp.cuda.runtime
            props = runtime.getDeviceProperties(runtime.getDevice())
            maximum = int(props.get('sharedMemPerBlockOptin') or props['sharedMemPerBlock'])
            if required > maximum:
                raise RuntimeError(
                    f'E_SHARED_MEMORY: need {required} bytes, device supports {maximum}; reduce --block-size'
                )
            raw.preferred_shared_memory_carveout = 100
            attributes = spec.attributes(raw, programs[key][1])
            if ground_sh_l:
                attributes['ground_sh'] = dict(order=ground_sh_l, grid_intervals=GRID_INTERVALS)
            self.attributes[akey] = attributes
            self.raw[key] = raw
        self.raw[key].max_dynamic_shared_size_bytes = required
        self.attributes[akey].update(block_size=self.bs(first, variant), shared_bytes=required)
        if not variant:
            self.attributes[str(W)] = self.attributes[akey]
        return self.raw[key]

    def fl_project_kernel(self, W, boundary=0, ground_sh_l=0, first=True, *, options=None):
        """Project the ray ranges with the exact options of their first-light, warm or refracted pass."""
        if options is None:
            spec = self.transport_spec(W, first, MOMENTS, boundary, ray_limit=True, ground_sh_l=ground_sh_l)
            key = spec.key()
        else:
            key = ('refraction_projection', self.L, options)
        pkey = key + ('fl_project',)
        if pkey not in self.raw:
            inputs = self.raw_options[key] if options is None else (kernel_source(self.L), options)
            self.raw[pkey] = compile_entry(self.xp, 'fl_project', inputs)
        return self.raw[pkey]

    def strato_lut_program(self, W):
        return self.compile_target().strato_lut_program(W)

    def strato_lut_kernel(self, W):
        """Compile the strato_lut_build entry point before its first launch."""
        code, options = self.strato_lut_program(W)
        return compile_entry(self.xp, 'strato_lut_build', (code, options))
