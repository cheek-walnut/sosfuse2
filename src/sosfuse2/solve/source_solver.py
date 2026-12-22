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

import numpy as np

from ..backends import numpy_reference
from ..backends.flags import (
    MOMENTS,
    QUERY,
)
from ..backends.sh_layout import padded, source_size
from ..foundation import paths
from ..foundation.timers import stage
from . import transport_launch
from .kernel_context import KernelContext, _host_array, _TransportLaunch
from ..backends.flags import GROUND_FLUX, ksplit_request as _ksplit_request  # noqa: F401
from .kernel_context import KSPLIT_BLOCK as KSPLIT_BLOCK
from .fast_transport import FastExecutor
from .ksplit import SplitExecutor
from .ksplit_plan import VisitorPlans
from .transport_constants import PHASE_BINS, STRATO_COEFFICIENTS, _state_features, host_constants, upload_constants

# Existing callers import the iteration driver and these helpers from source_solver.
# Import new dependencies from their owning modules.
from ..backends.arithmetic import F as F, norm_constants as norm_constants
from ..backends.flags import default_flags, deterministic, resolve_config, stage1_flags  # noqa: F401
from ..backends import vram_trace as vram_trace
from ..backends.arithmetic import projection_cosines as projection_cosines
from ..backends.cuda_source import kernel_source as kernel_source
from ..backends.sh_layout import FastTransport, count, general_shared_bytes  # noqa: F401
from ..foundation import top as top
from ..foundation.harmonics import degree_slices as degree_slices
from ..foundation.timers import TIMERS as TIMERS
from .bundle_columns import end_columns as end_columns
from .ground_sh import GRID_INTERVALS as GRID_INTERVALS
from .launch_budget import LaunchBudget as LaunchBudget
from .transport_program import CompileTarget, TransportProgram, compile_entry  # noqa: F401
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


class Kernel(KernelContext):
    """Assemble transport inputs and select the launch path."""

    @cached_property
    def split(self):
        return SplitExecutor(self, self.visitor_plans)

    @cached_property
    def fast(self):
        return FastExecutor(self.xp, self.budget, self.visitor_plans, partial(_host_array, self.xp))

    @cached_property
    def visitor_plans(self):
        return VisitorPlans(self.xp, self.deterministic, _host_array)

    def setup(self, s, nq):
        """Create or recover one quadrature's constants, including preinstalled service inputs."""
        key = (id(s), nq)
        c = self.constants.get(key)
        if c is None:
            with stage('kernel_setup'):
                features = _state_features(self, s)
                self._configure_wavelengths(s, s.W)
                c = self.constants[key] = host_constants(self, s, nq, features)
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

    def _prepare_transport_constants(self, launch, bundle, s, field, boundary):
        launch.xp = self.xp
        launch.c = self.setup(s, bundle.nq)
        launch.dc = self.constants_device(s, bundle.nq)
        launch.W = s.W
        launch.ncell = bundle.cells
        launch.nr = bundle.rays
        launch.ks = self.ksplit and not launch.first and launch.phase in (MOMENTS, GROUND_FLUX)
        if launch.ks:
            if launch.W != 15 or 'strato_ext' not in launch.c:
                raise ValueError(
                    'E_KSPLIT_STATE: SOSFUSE2_KSPLIT=1 needs 15 wavelengths and an enabled stratosphere '
                    '(five separable columns plus the strato profile, kernel.cu SINV)'
                )
            launch.kb = (
                bundle.ksplit if launch.record else self.split.ksplit_columns(self.launch, bundle, s, field, launch.phase, boundary)
            )
            if launch.record == 'record':
                # Each recorded wavelength integrates one unit-basis extinction column.
                launch.dc = transport_launch._recording_constants(launch.xp, launch.dc, launch.W)
            else:
                launch.kb['hdr32'][0:1].fill(2)

    def _prepare_launch(self, bundle, state, field, *, first, phase, boundary, record, table_query, direct_sun):
        """Bind inputs and allocate the outputs that survive a fast-path retry."""
        launch = _TransportLaunch(
            first=first, phase=phase, has_boundary=boundary is not None, record=record, table_query=table_query
        )
        launch.section_dir = transport_launch._section_clock_directory(self)
        self._prepare_transport_constants(launch, bundle, state, field, boundary)
        if not direct_sun:
            # The refracted path adds its own direct beam. An opaque solar column
            # leaves ground-reflected first light intact and is private to this launch.
            launch.dc = dict(launch.dc, sun_col=launch.xp.full_like(launch.dc['sun_col'], 1e20))
        transport_launch._allocate_transport_outputs(self, launch, state, field, boundary)
        launch.executor = self.fast
        launch.split = self.split if launch.ks else None
        transport_launch.assemble_transport_arguments(self, launch, bundle, state)
        return launch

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
            return launch_refracted(
                self, self.launch, bundle, s, field, first, phase, boundary, timed=timed, table_query=table_query
            )
        launch = self._prepare_launch(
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


def launch_refracted(
    kernel, straight_launch, bundle, s, field, first, phase, boundary, *, timed=False, table_query=False
):
    from . import refracted_transport as rt

    curved = getattr(bundle, 'curved_view', False)
    if curved and (phase != QUERY or boundary is not None):
        raise ValueError('E_REFRACTION_VIEW: curved paths require an observer query')
    if not curved and not first:
        raise ValueError('E_REFRACTION_BACKEND: straight rays reach this path for first-order light only')
    if not hasattr(bundle, 'host_coordinates') or 'ray_geometry' not in bundle.arrays:
        raise ValueError('E_REFRACTION_BACKEND: the bundle needs device ray constants')
    metric = 'refracted_view_rays' if curved else 'refracted_solar_rays'
    kernel.metrics[metric] = kernel.metrics.get(metric, 0) + bundle.rays
    if timed:
        begin_event, end_event = kernel.xp.cuda.Event(), kernel.xp.cuda.Event()
        begin_event.record()
    try:
        if curved:
            values = rt._view_rays(
                kernel,
                kernel.setup(s, bundle.nq),
                kernel.constants_device(s, bundle.nq),
                bundle,
                s,
                field,
                first,
                table_query=table_query,
            )
            result = None, None, values
            kernel.metrics['launches'] += 1
            kernel.metrics['query_launches'] += 1
        else:
            # The straight transport supplies ground and boundary light. Add the bent direct beam once.
            ground = straight_launch(
                bundle, s, field, first, phase, boundary, False, table_query=table_query, _direct_sun=False
            )
            result = rt._direct_rays(
                kernel,
                kernel.setup(s, bundle.nq),
                kernel.constants_device(s, bundle.nq),
                bundle,
                s,
                field,
                phase,
                ground,
            )
    except BaseException:
        rt.release_fields(kernel, s)
        raise
    kernel.memory()
    if timed:
        end_event.record()
        end_event.synchronize()
        kernel.cuda_events.append(float(kernel.xp.cuda.get_elapsed_time(begin_event, end_event) / 1000))
    if phase != QUERY:
        rt.release_fields(kernel, s)  # the source iteration follows; view queries keep the table between bundles
    return result


def limb_crossings(kernel, bundle, s):
    """Crossings of the refracted solar limb that the device finds on every ray and wavelength of a
    view bundle: integers [ray, wavelength]."""
    xp = kernel.xp
    from . import refracted_transport as rt

    curved = getattr(bundle, 'curved_view', False)
    field = xp.zeros((s.geo.ns, 1, s.W), 'f4')
    rays = rt._Rays(
        kernel,
        kernel.setup(s, bundle.nq),
        kernel.constants_device(s, bundle.nq),
        bundle,
        s,
        field,
        True,
        curved,
        not curved,
    )
    rays.crossings = xp.zeros((bundle.rays, s.W), 'i4')
    rays.radiance()
    return kernel.host(rays.crossings)
