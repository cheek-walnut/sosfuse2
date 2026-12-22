"""CuPy RawKernel wrapper and NumPy reference, with no sample cache.

Only contiguous arrays are passed to NVRTC. Source layout is cell,10+K,wave
or cell,10+2*K,wave for an explicitly enabled stratosphere, where K is the SH mode count;
the inactive scalar diagnostic lane is omitted and never substitutes for the
polarized calculation. Boundary and source outputs retain all K SH modes.

Kernel owns the constants, compiled programs and launch entry point. See transport_constants.py
for host assembly and device packing, transport_arguments.py for the kernel ABI, launch_budget.py
for sizing and transport_launch.py for dispatch. The ray, fast and split paths live in ray_launch.py,
fast_transport.py and ksplit.py.
"""

from functools import cached_property, partial
import importlib.util
import os
import warnings

import numpy as np

from ..backends import numpy_reference, vram_trace
from ..backends.arithmetic import projection_cosines
from ..backends.cuda_source import kernel_source
from ..backends.flags import (
    MOMENTS,
    QUERY,
    default_flags,
    deterministic,
    ksplit_request as _ksplit_request,
    resolve_config,
    stage1_flags,
)
from ..backends.sh_layout import FastTransport, count, general_shared_bytes, padded, source_size
from ..foundation import paths, top
from ..foundation.harmonics import degree_slices
from ..foundation.timers import TIMERS, stage
from . import transport_launch
from .bundle_columns import end_columns
from .fast_transport import FastExecutor
from .ground_sh import GRID_INTERVALS
from .ksplit import KSPLIT_BLOCK, KsplitMixin
from .ksplit_plan import VisitorPlans
from .launch_budget import LaunchBudget
from .transport_constants import PHASE_BINS, STRATO_COEFFICIENTS, _sha_f4, host_constants, upload_constants
from .transport_program import CompileTarget, TransportProgram, compile_entry

# Existing callers import the iteration driver and these helpers from source_solver.
# Import new dependencies from their owning modules.
from ..backends.arithmetic import F as F, norm_constants as norm_constants
from ..backends.flags import KSPLIT_DEFAULT, KSPLIT_VARIANTS, STAGE1_FLAGS, ksplit_setting  # noqa: F401
from ..backends.sh_layout import workspace as workspace
from .ksplit import (  # noqa: F401
    SLIM_PROJ_THREADS,
    SLIM_PROJ_MOMENTS,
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
from .launch_budget import FIRST_RAY_SPAN_CAP, TABLE_WORK_RATE  # noqa: F401
from .sh_sidecar import sh_aux, sh_aux_pair, sh_aux_waves, sh_spline_basis, sh_quad_spline_basis  # noqa: F401
from .source_iteration import Solver as Solver
from .transport_launch import SECTION_CLOCK_NAMES, section_clock_summary  # noqa: F401

KPAD = padded()


def load_engine():
    """A fresh, private copy of the accepted engine module (callers patch its namespace; never the shared import).
    The module name keeps the package context so its relative imports resolve; the solver modules stay shared."""
    spec = importlib.util.spec_from_file_location('sosfuse2.solve.engine_readonly', paths.ACCEPTED / 'engine.py')
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    return engine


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


class Kernel(KsplitMixin):
    """Transport kernel of one state: constants, compiled programs and the launch entry points.

    Launch sizing comes from LaunchBudget (launch_budget.py), direction tables and the fast launch from
    FastExecutor (fast_transport.py) and the split transport from KsplitMixin (ksplit.py). launch() runs the
    steps of transport_launch.py.
    """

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

    @cached_property
    def fast(self):
        return FastExecutor(self.xp, self.budget, self.visitor_plans, partial(_host_array, self.xp))

    @cached_property
    def visitor_plans(self):
        return VisitorPlans(self.xp, self.deterministic, _host_array)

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

    def setup(self, s, nq):
        """Create or recover one quadrature's constants, including preinstalled service inputs."""
        key = (id(s), nq)
        c = self.constants.get(key)
        if c is None:
            with stage('kernel_setup'):
                c = self.constants[key] = host_constants(self, s, nq)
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

    def transport_spec(self, W, first=False, phase=MOMENTS, boundary=False, *, variant=None, ray_limit=False, ground_sh_l=0):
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

    def constants_device(self, s, nq):
        """Check the profile and phase table even on a device cache hit."""
        key = (id(s), nq)
        c = self.setup(s, nq)
        device = self.device_constants.get(key)
        if device is None:
            with stage('constants_device', device=self.xp is not np):
                device = upload_constants(self, s, c)
        self.check_upload(c, device, 'device_constants')
        if self.config().strato and 'strato_chi' in device:
            expected = (STRATO_COEFFICIENTS + PHASE_BINS + 1) * c['W']
            if device['strato_chi'].size != expected:
                raise RuntimeError('E_STRATO_LUT_CACHE: phase flags changed after setup; create a fresh Kernel')
        self.device_constants[key] = device
        return device

    def strato_lut_program(self, W):
        return self.compile_target().strato_lut_program(W)

    def strato_lut_kernel(self, W):
        """Compile the strato_lut_build entry point before its first launch."""
        code, options = self.strato_lut_program(W)
        return compile_entry(self.xp, 'strato_lut_build', (code, options))

    def strato_lut_device(self, coeff, W):
        """Same pointer argument, enlarged private allocation; nodes built on GPU."""
        bins = PHASE_BINS
        xp = self.xp
        if xp is np:
            raise RuntimeError('E_STRATO_LUT_BACKEND: this builder requires CuPy; use native phase tests on CPU')
        if coeff.size != STRATO_COEFFICIENTS * W:
            raise ValueError('E_STRATO_CHI_SHAPE: 33*W coefficients required')
        out = xp.empty((STRATO_COEFFICIENTS + bins + 1) * W, dtype='f4')
        out[: STRATO_COEFFICIENTS * W] = coeff.ravel()
        builder = self.strato_lut_kernel(W)
        builder((((bins + 1) * W + 255) // 256,), (256,), (out,))
        # Same stream orders the table producer before all consumers.
        self.metrics['strato_lut_bytes'] = int(out.nbytes)
        self.metrics['strato_lut_intervals'] = bins
        return out

    def strato_end_columns(self, bundle, c):
        return end_columns(self, bundle, c, 'strato')

    def density_end_columns(self, bundle, c):
        return end_columns(self, bundle, c, 'density')

    def launch(
        self,
        bundle,
        s,
        field,
        first=False,
        phase=MOMENTS,
        boundary=None,
        timed=False,
        _ksplit=None,
        *,
        table_query=False,
        _direct_sun=True,
    ):
        if _direct_sun and hasattr(s, 'solar_beams') and (first or getattr(bundle, 'curved_view', False)):
            from .refracted_transport import launch as refracted_launch

            return refracted_launch(
                self, bundle, s, field, first, phase, boundary, timed=timed, table_query=table_query
            )
        launch = transport_launch.prepare(
            self,
            bundle,
            s,
            field,
            first=first,
            phase=phase,
            boundary=boundary,
            record=_ksplit,
            table_query=table_query,
            direct_sun=_direct_sun,
        )
        transport_launch.execute(self, launch, bundle, timed=timed)
        self.metrics['launches'] += 1
        if phase == QUERY:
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
            from .ray_bundle import Bundle

            bundle = Bundle([geometry], self.xp, refraction=hasattr(s, 'solar_beams'))
            _, _, value = self.launch(bundle, s, self.xp.asarray(packed), first, QUERY, table_query=False)
            value = self.host(value)
        out = np.zeros((len(value), s.W, 2, 4), 'f8')
        out[:, :, 0] = value
        return out
