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

from dataclasses import replace
from functools import cached_property, partial
import importlib.util

import numpy as np

from ..backends import numpy_reference
from ..backends.flags import (
    MOMENTS,
    GROUND_FLUX,
    QUERY,
)
from ..backends.sh_layout import padded, source_size
from ..foundation import paths
from ..foundation.timers import stage
from . import transport_launch
from .launch_state import LaunchRequest, LaunchConstants
from .transport_arguments import assemble_transport_arguments
from .kernel_context import KernelContext, host_array
from .fast_transport import FastExecutor
from .ksplit import SplitExecutor
from .ksplit_plan import VisitorPlans
from .transport_constants import PHASE_BINS, STRATO_COEFFICIENTS, state_features, host_constants, upload_constants

from .source_iteration import Solver as Solver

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
        return FastExecutor(self.xp, self.budget, self.visitor_plans, partial(host_array, self.xp))

    @cached_property
    def visitor_plans(self):
        return VisitorPlans(self.xp, self.deterministic, host_array)

    def setup(self, s, nq):
        """Create or recover one quadrature's constants, including preinstalled service inputs."""
        key = (id(s), nq)
        c = self.constants.get(key)
        if c is None:
            with stage('kernel_setup'):
                features = state_features(self, s)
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

    def _prepare_transport_constants(self, launch: LaunchRequest, bundle, s, field, boundary) -> LaunchConstants:
        kb = None
        c = self.setup(s, bundle.nq)
        dc = self.constants_device(s, bundle.nq)
        W = s.W
        ncell = bundle.cells
        nr = bundle.rays
        ks = self.ksplit and not launch.first and launch.phase in (MOMENTS, GROUND_FLUX)
        if ks:
            if W != 15 or 'strato_ext' not in c:
                raise ValueError(
                    'E_KSPLIT_STATE: SOSFUSE2_KSPLIT=1 needs 15 wavelengths and an enabled stratosphere '
                    '(five separable columns plus the strato profile, kernel.cu SINV)'
                )
            kb = (
                bundle.ksplit
                if launch.record
                else self.split.ksplit_columns(self.launch, bundle, s, field, launch.phase, boundary)
            )
            if launch.record == 'record':
                # Each recorded wavelength integrates one unit-basis extinction column.
                dc = transport_launch.recording_constants(self.xp, dc, W)
            else:
                kb['hdr32'][0:1].fill(2)
        return LaunchConstants(**vars(launch), xp=self.xp, c=c, dc=dc, W=W, ncell=ncell, nr=nr, ks=ks, kb=kb)

    def _prepare_launch(self, bundle, state, field, *, first, phase, boundary, record, table_query, direct_sun):
        """Bind inputs and allocate the outputs that survive a fast-path retry."""
        request = LaunchRequest(
            section_dir=transport_launch.section_clock_directory(self),
            first=first,
            phase=phase,
            has_boundary=boundary is not None,
            record=record,
            table_query=table_query,
        )
        launch = self._prepare_transport_constants(request, bundle, state, field, boundary)
        if not direct_sun:
            # The refracted path adds its own direct beam. An opaque solar column
            # leaves ground-reflected first light intact and is private to this launch.
            dc = dict(launch.dc, sun_col=launch.xp.full_like(launch.dc['sun_col'], 1e20))
            launch = replace(launch, dc=dc)
        outputs = transport_launch.allocate_transport_outputs(
            self, launch, state, field, boundary, executor=self.fast, split=self.split if launch.ks else None
        )
        return assemble_transport_arguments(self, outputs, bundle, state)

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
        launch = transport_launch.execute(self, launch, bundle, timed=timed)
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

            values = mlx_backend.query([geometry], [c], packed, first, mlx=self.mlx) if self.mlx.enabled else None
            if values is not None:
                value = np.asarray(values[0])
            else:
                value = numpy_reference.transport(geometry, c, packed, first, statistics=self.metrics)
        else:
            from .ray_bundle import Bundle

            bundle = Bundle(
                [geometry], self.xp, refraction=hasattr(s, 'solar_beams'),
                geometry_workers=s.ctx.preparation.geometry_workers,
            )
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
            values = rt.view_rays(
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
            result = rt.direct_rays(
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
    rays = rt.Rays(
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
