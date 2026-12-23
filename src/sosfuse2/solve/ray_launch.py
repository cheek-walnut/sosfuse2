"""First-light ray queues and the separate projection of their radiances.

A span of whole cells shares one radiance buffer. Within a span, a succession
of shorter ray launches may fill it before projection. Queue indices are local
to the span, while cell offsets and the projection base stay bundle-relative.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..backends import vram_budget, vram_trace
from .launch_budget import (
    LaunchBudget,
    LAYER_FIRST_BLOCK_RATE,
    LAYER_FIRST_RATE,
    TABLE_WORK_RATE,
    bounded_end,
    budget_seconds,
    first_ray_spans,
)
from .transport_arguments import cell_arguments, projection_arguments


@dataclass(frozen=True)
class RayQueue:
    """Inputs shared by ray and projection spans for one launch."""

    launch: object
    bundle: object
    budget: LaunchBudget
    modes: int
    to_host: object

    @cached_property
    def offsets(self):
        if self.launch.cell_offsets is not None:
            return self.launch.cell_offsets
        return np.asarray(self.to_host(self.bundle.arrays['cell_off']), 'i8')

    @cached_property
    def projection_work(self):
        return (self.offsets - self.offsets[0]).astype('f8')


@dataclass(frozen=True)
class RayBuffers:
    ray_mode: bool = False
    ray_sync: object = None
    ray_rads: object = None
    cell_offsets: object = None
    ray_spans: list | None = None


def _radiance_budget(launch):
    tables = (2500 if 'strato_ext' in launch.c else 1200) << 20
    return max(512 << 20, vram_budget.available_memory(launch.xp) - tables - (1 << 30))


def _buffer_shape(launch, bundle, backend, to_host, ray_mode):
    """Choose whole-cell spans if the full first-light buffer crowds out the tables."""
    full = launch.nr, launch.ncell, None, None
    if not (launch.first and ray_mode and launch.nr > 0 and bundle is not None and backend == 'cupy'):
        return full

    full_bytes = launch.nr * 4 * launch.W * 4
    budget = _radiance_budget(launch)
    if full_bytes <= budget:
        return full

    offsets = np.asarray(to_host(bundle.arrays['cell_off']), 'i8')
    parts = -(-full_bytes // budget)
    cap = max(1, -(-launch.nr // parts))
    spans = first_ray_spans(offsets, cap=cap)
    if len(spans) <= 1:
        return launch.nr, launch.ncell, offsets, None
    rays = max(int(offsets[b] - offsets[a]) for a, b in spans)
    cells = max(b - a for a, b in spans)
    return rays, cells, offsets, spans


def prepare_ray_buffers(launch, bundle, backend, to_host, fl_project) -> RayBuffers:
    """Configure the ray queue for phase zero. A single launch can also project in place."""
    if not launch.first and launch.mode != 'single':
        raise ValueError('E_FL_RAYSPLIT_LAUNCH_CELLS: WARM_RAYSPLIT needs one launch per cell grid')
    ray_mode = launch.mode != 'single' or fl_project
    rays, cells, offsets, spans = _buffer_shape(launch, bundle, backend, to_host, ray_mode)
    # Queue head, one completion counter per cell and the ray limit.
    sync = launch.xp.zeros(cells + 2, 'i4')
    with vram_trace.item('transport.ray_radiance'):
        rads = launch.xp.empty((max(rays, 1), 4 * launch.W), 'f4')
    return RayBuffers(ray_mode, sync, rads, offsets, spans)


def _range_end(budget, launch, kind, start, stop, work, *, probe=None):
    """Apply the same device profile to ray ranges and projection cells."""
    if launch.mode == 'single':
        return stop
    step = None
    if launch.mode == 'fixed':
        step = probe if probe is not None else launch.step
        if not launch.requires_split:
            return min(stop, start + step)
    return budget.next_chunk_end(kind, start, stop, step, work, initial=probe)


def _layer_ray_end(work, offsets, start, end, profile):
    """Cap the work in each cell intersected by a ray launch."""
    first = np.searchsorted(offsets, start, side='right') - 1
    last = np.searchsorted(offsets, end - 1, side='right') - 1
    starts = np.maximum(offsets[first : last + 1], start)
    ends = np.minimum(offsets[first + 1 : last + 2], end)
    excess = np.flatnonzero(work[ends] - work[starts] > LAYER_FIRST_BLOCK_RATE * budget_seconds(profile))
    if excess.size:
        cell = int(excess[0])
        return bounded_end(work, int(starts[cell]), int(ends[cell]), 1, LAYER_FIRST_BLOCK_RATE, profile)
    return end


def launch_ray_ranges(queue, *, cell_span=None):
    """Fill one span of radiances before projecting its cells."""
    launch, bundle, budget = queue.launch, queue.bundle, queue.budget
    if cell_span is None:
        nrays = len(launch.cum) - 1
        span_ncell = launch.ncell
        span_args = tuple(cell_arguments(launch, 0, launch.ncell).values())
        ray_base = 0
        cum = launch.cum
    else:
        s0, s1 = cell_span
        span_ncell = s1 - s0
        offsets = queue.offsets
        ray_base = int(offsets[s0] - offsets[0])
        nrays = int(offsets[s1] - offsets[s0])
        cum = launch.cum[ray_base : ray_base + nrays + 1] - launch.cum[ray_base]
        span_args = tuple(cell_arguments(launch, s0, s1).values())

    profile = budget.device_profile()[1]
    # Adaptive launches start with half the estimated rays in the initial cells.
    fixed = launch.mode == 'fixed'
    cells = launch.step if fixed else (profile['launch_cells_initial'] or 1)
    initial = max(1, cells * max(nrays, 1) // max(span_ncell, 1) // (1 if fixed else 2))
    ground_cost = None
    if launch.layer_work is not None:
        offsets = queue.offsets
        layer_offsets = offsets - offsets[0]
    if launch.fast_first:
        owners = np.diff(launch.c['goff'])
        samples = 16 if getattr(launch, 'hg_pages', None) else 2 * int(owners.max(initial=0))
        ground_cost = bundle.nq * (1 + 4 * samples)
        if fixed:
            cell_off = queue.offsets

    q0 = 0
    while q0 < nrays:
        q1 = _range_end(budget, launch, launch.kind, q0, nrays, cum, probe=initial)
        if launch.layer_work is not None:
            # Shell samples can outnumber the stored edges used in the timing model.
            q1 = bounded_end(launch.layer_work[0][ray_base:], q0, q1, 1, LAYER_FIRST_RATE, profile)
            q1 = _layer_ray_end(launch.layer_work[0], layer_offsets, ray_base + q0, ray_base + q1, profile) - ray_base
        if ground_cost is not None:
            if fixed:
                # A ray range starting inside a cell still touches at most step cells.
                first_cell = np.searchsorted(cell_off, cell_off[0] + ray_base + q0, side='right') - 1
                q1 = min(q1, int(cell_off[min(launch.ncell, first_cell + launch.step)] - cell_off[0] - ray_base))
            q1 = bounded_end(cum, q0, q1, ground_cost, TABLE_WORK_RATE, profile, budget=budget, kind=launch.kind)
        launch.ray_sync[0:1].fill(q0)
        launch.ray_sync[span_ncell + 1 : span_ncell + 2].fill(q1)
        seconds = budget.timed_launch(
            launch.kind,
            launch.raw,
            (span_ncell, launch.grid_y),
            launch.block,
            span_args,
            launch.shared,
            q1 - q0,
            cum,
            q0,
            q1,
        )
        launch.metrics.charge(seconds)
        launch.metrics.finish_chunk(rays=q1 - q0)
        q0 = q1


def project_ray_ranges(queue, project_kernel, *, cell_span=None):
    """Project each cell after all its rays have published their radiance."""
    launch, budget = queue.launch, queue.budget
    # Take fl_project from the program that traced the rays, so the other one need not be compiled.
    proj = project_kernel(launch.W, launch.has_boundary, ground_sh_l=launch.ground_sh_l, first=launch.first,
                          hg_table=bool(getattr(launch, 'hg_pages', None)))
    kind = launch.kind.removesuffix('_rays') + '_project'
    offsets = queue.offsets
    work = queue.projection_work
    c0, c_end = (0, launch.ncell) if cell_span is None else cell_span
    ray_lo = int(offsets[c0])
    while c0 < c_end:
        c1 = _range_end(budget, launch, kind, c0, c_end, work)
        if launch.fast_first:
            c1 = bounded_end(
                work,
                c0,
                c1,
                queue.modes,
                vram_budget.FAST_WORK_RATE,
                budget.device_profile()[1],
                budget=budget,
                kind=kind,
            )
        seconds = budget.timed_launch(
            kind,
            proj,
            (c1 - c0,),
            (256,),
            projection_arguments(launch.args, c0, c1, ray_lo, launch.ray_rads),
            0,
            c1 - c0,
            work,
            c0,
            c1,
        )
        launch.metrics.charge(seconds)
        launch.metrics.finish_chunk()
        c0 = c1
