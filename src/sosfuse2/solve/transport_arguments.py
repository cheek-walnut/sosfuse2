"""Build the ordered host arguments to sos_fused (fused_transport.cu and first_light.cu).

The mapping keys are CUDA parameter names. Insert groups in signature order, then bind
replacements by name. Only the final launch site converts values to a positional tuple.
The host ABI tests compare these keys with the preprocessed CUDA declaration.
"""

from dataclasses import dataclass

import numpy as np

from .launch_state import LaunchInputs, LaunchMetrics, LaunchOutputs

from . import ray_bundle, bundle_columns
from ..backends.flags import MOMENTS, QUERY
from ..backends import vram_trace
from ..backends.arithmetic import F
from ..backends.sh_layout import FastTransport, combined_aux, combined_aux_waves
from ..foundation.timers import stage
from .sh_sidecar import sh_aux_pair, sh_aux_waves


@dataclass(frozen=True, slots=True)
class CellSpan:
    """Absolute starts in the input bundle. Point records and radiances use local indices."""

    start: int
    stop: int
    ray: int
    rays: int
    point: int
    points: int

    @classmethod
    def from_offsets(cls, start, stop, ray_offsets, point_offsets):
        ray, point = int(ray_offsets[start]), int(point_offsets[start])
        return cls(start, stop, ray, int(ray_offsets[stop]) - ray, point, int(point_offsets[stop]) - point)

    @property
    def cells(self):
        return self.stop - self.start


def ksplit_pointer_args(kb, aero):
    """SINV_PARAM order. Resolve at launch time: aero can be resized by another bundle,
    while VERIFY and G/L allocate their buffers after the base argument list was built.
    The c0cp address is passed as a CUDA int2* (including mapped pinned host storage);
    its owning allocation remains in kb until the bundle is released. Zero means unused.
    """
    return dict(
        slim_aero=aero if aero is not None else np.uint64(0),
        vp_records=kb.get('c0cp_ptr', np.uint64(0)),
        slim_dump=kb.get('dump', np.uint64(0)),
    )


def _source_sidecar(context, launch, s, phase):
    """Pack SH coefficients for the consumer selected for this pass."""
    cfg = context.config(launch.W)
    layout = FastTransport.select(context.L, cfg, False, phase, split=launch.ks)
    src, xp = launch.src, launch.xp
    if cfg.general_only:
        # The kernel reads the polarized rows from the source itself.
        src = src[:, : 10 + context.K * (2 if cfg.strato else 1)]
    if 'strato_ext' not in launch.c or not cfg.strato:
        if layout.role == 'warm':
            return sh_aux_waves(src, layout, xp)
        return sh_aux_pair(src, xp, context.L)

    if src.shape != (len(s.geo.h) * len(s.geo.chi), 10 + 2 * context.K, launch.W):
        raise ValueError(f'E_STRATO_SH_SOURCE: expected [nh*nc,{10 + 2 * context.K},W]')
    if cfg.c3_fw15:
        if layout.role == 'warm':
            return combined_aux_waves(src, launch.c, layout, xp, skip_thin=True)
        return combined_aux(src, launch.c, context.L, xp, skip_thin=True)

    from .strato_sh_aux import strato_sh_aux

    return strato_sh_aux(src, xp, pair=True, L=context.L)


def _strato_arguments(launch, columns):
    # Legacy and common endpoint files have no persisted optical sidecar.
    dc = launch.dc
    profile = launch.c['strato_profile']
    return dict(
        st_ext=dc['strato_ext'],
        st_sca=dc['strato_sca'],
        st_chi=dc['strato_chi'],
        st_density=dc['strato_density'],
        st_sun_col=dc['strato_sun_col'],
        st_end_col=columns,
        st_center=F(profile['center']),
        st_sigma=F(profile['sigma']),
        st_norm=F(profile['norm']),
    )


def assemble_transport_arguments(context, launch: LaunchOutputs, bundle, s) -> LaunchInputs:
    """Bind the common parameters through ray_geometry. Scheduling appends the optional tail."""
    if context.config(launch.W).layered:
        ray_bundle.layer_rays(bundle, context.xp, context.host, context.layer_edges_km)
    elif bundle.arrays['ray_geometry'].shape[1] != 3:
        raise RuntimeError(
            'E_LAYERS_BUNDLE: these ray constants were widened for homogeneous shells; build a new bundle'
        )

    c, dc, rays = launch.c, launch.dc, bundle.arrays
    # The SH specialization reads a synthesized convolution table in the gval slot.
    first, phase = launch.first, launch.phase
    ground_sh_l = context.ground_sh_l if first and phase in (MOMENTS, QUERY) and 'ground_sh' in dc else 0
    args = dict(
        cells=np.int32(launch.ncell),
        nh=np.int32(len(s.geo.h)),
        nc=np.int32(len(s.geo.chi)),
        nq=np.int32(bundle.nq),
        nsh=np.int32(len(c['sun_h'])),
        nsx=np.int32(c['sun_col'].shape[1]),
        first_arg=np.int32(first),
        phase_arg=np.int32(phase),
        boundary_arg=np.int32(launch.has_boundary),
        cell_off=rays['cell_off'],
        starts=rays['starts'],
        targets=rays['targets'],
        dirs=rays['dirs'],
        weights=rays['weights'],
        edge_off=rays['edge_off'],
        edges=rays['edges'],
        lower=rays['lower'],
        end_j=rays['end_j'],
        end_f=rays['end_f'],
        end_col=bundle_columns.end_columns(context, bundle, c, 'density') if 'density_optics' in c else rays['end_col'],
        hits=rays['hits'],
        gu=dc['u'],
        gw=dc['wu'],
        aa=dc['aa'],
        bb=dc['bb'],
        dd=dc['dd'],
        h=dc['h'],
        chi=dc['chi'],
        hr=dc['hr'],
        ha=dc['ha'],
        ext=dc['ext'],
        asca=dc['asca'],
        sun_h=dc['sun_h'],
        sun_col=dc['sun_col'],
        gm=dc['gm'],
        goff=dc['goff'],
        gdir=dc['gdir'],
        gval=dc['ground_sh'] if ground_sh_l else dc['gval'],
        height=c['height'],
        aerosol_g=c['g'],
        mix=c['mix'],
        albedo=F(c['albedo']),
        src=launch.src,
        boundary=launch.bd,
        moments=launch.moments,
        flux=launch.flux,
        query=launch.query,
    )
    if launch.ks:
        args.update(ksplit_pointer_args(launch.kb, launch.split.ksplit_aero))
    if first:
        args['src_sh'] = launch.xp.empty(1, 'f4')
    else:
        with stage('sh_aux_build', device=True), vram_trace.item('sh.sidecar'):
            args['src_sh'] = _source_sidecar(context, launch, s, phase)
    if 'strato_ext' in c:
        columns = bundle_columns.end_columns(context, bundle, c, 'strato')
        args.update(_strato_arguments(launch, columns))
    context.check_upload(c, dc, 'launch')
    optics = c.get('density_optics', {})
    args.update(
        profile_table=dc.get('profile_table', np.uint64(0)),
        profile_mask=np.int32(optics.get('mask', 0)),
        air_surface=F(optics.get('air_surface', 1.0)),
        moment_error=launch.xp.empty(1, 'f4'),  # replaced for global moment accumulation
        ray_geometry=rays['ray_geometry'],
    )
    if 'pol_beta' in dc:
        args.update(pol_nodes=np.int32(len(c['pol_angles'])))
        args.update((name, dc[name]) for name in ('pol_beta', 'pol_angles', 'pol_p12', 'pol_ground'))
    return LaunchInputs(**vars(launch), args=args, ground_sh_l=ground_sh_l, metrics=LaunchMetrics())


def _cell_order(xp, offsets, edges, parts):
    """Longest paths first, keeping each cell's split blocks adjacent.

    Each ray has one more edge than segment. Indices in the returned order
    are local to the span even when the first ray offset is nonzero.
    """
    segments = xp.diff(edges[offsets]) - xp.diff(offsets)
    order = xp.argsort(-segments).astype('i4')
    if parts > 1:
        order = (order[:, None] * parts + xp.arange(parts, dtype='i4')).reshape(-1)
    return xp.ascontiguousarray(order)


def cell_arguments(launch, start, stop, *, slim_rays=False):
    """Rebase a cell span. Rays, edge numbers, source cells and scratch indices stay absolute or chunk-local.

    The first cell offset gives the absolute ray base. Only cell-indexed inputs and destinations
    move. The KSPLIT ray consumer replaces the per-cell scheduling tail with a ray queue.
    """
    args = launch.args.copy()
    args['cells'] = np.int32(stop - start)
    for name in ('cell_off', 'starts', 'targets'):
        args[name] = args[name][start:]
    if args['phase_arg'] == MOMENTS:
        args['moments'] = args['moments'][start:stop]
    args['flux'] = args['flux'][start:stop]
    if launch.ks:
        # The aerosol buffer can grow and the verification dump is allocated per chunk.
        args.update(ksplit_pointer_args(launch.kb, launch.split.ksplit_aero))

    # Bind the optional tail in sos_fused declaration order. Sorting here
    # avoids a speculative whole-grid sort before the chunk ranges are known.
    if launch.order_cells and not slim_rays:
        offsets = args['cell_off'][: stop - start + 1]
        args['cell_order'] = _cell_order(launch.xp, offsets, args['edge_off'], launch.nsplit)
        if launch.nsplit > 1:
            args.update(
                split_scratch=launch.split_scratch, split_flux=launch.split_flux, split_count=launch.split_count
            )
    if launch.section_buffer is not None:
        args['section_clocks'] = launch.section_buffer[start:stop]
    if launch.ray_sync is not None:
        args.update(ray_rads=launch.ray_rads, ray_sync=launch.ray_sync)
    return args


def projection_arguments(args, start, stop, ray_base, radiance):
    """fl_project and sh_project use identical arguments. ray_base belongs to the full radiance buffer."""
    return (
        np.int32(stop - start),
        np.int64(ray_base),
        args['cell_off'][start:],
        args['targets'][start:],
        args['dirs'],
        args['weights'],
        args['aa'],
        args['bb'],
        args['dd'],
        radiance,
        args['albedo'],
        args['moments'][start:stop],
        args['flux'][start:stop],
    )


def slim_projection_arguments(args, start, stop, ray_base, radiance, basis, warps):
    """sos_slim_proj reads staged basis rows. Negative warps select the flux-only pass."""
    return (
        np.int32(stop - start),
        np.int32(warps),
        np.int64(ray_base),
        args['cell_off'][start:],
        args['targets'][start:],
        args['dirs'],
        args['weights'],
        args['edge_off'],
        basis,
        radiance,
        args['albedo'],
        args['moments'] if warps < 0 else args['moments'][start:stop],
        args['flux'][start:stop],
    )
