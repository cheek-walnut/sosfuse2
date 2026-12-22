"""Build visitor plans for split and direct aerosol transport.

The kernels in backends/visitor_plan.cu turn four corner slots per point
into runs of one (cell, ray), then blocks of up to VPROD_VISITORS runs.
Only the slot numbers, visitor offsets, rays and block descriptors survive
a plan build. Ray basis rows belong to the pass that consumes the plan.
"""

import numpy as np

from ..backends import vram_budget
from ..foundation import dependencies, paths
from .transport_arguments import CellSpan

VPROD_VISITORS = vram_budget.PLAN_VISITORS
VPROD_ORDER = (64, 4)  # Source tiles in (height, chi). None preserves cell order.
VPROD_COUNT_BLOCKS = 1024
VPROD_COUNT_SHARED = vram_budget.COUNT_SHARED_BYTES
_PLAN_THREADS = 256
VPROD_PLAN_SRC = (paths.PKG / dependencies.VISITOR_CUDA_SOURCE).read_text(encoding='utf-8')


def visitor_options(deterministic):
    return '-std=c++17', f'-DSOSFUSE2_DETERMINISTIC={int(deterministic)}'


class VisitorPlans:
    """Share one lazy visitor module across direct and split transport."""

    def __init__(self, xp, deterministic, host_array):
        self.xp = xp
        self.deterministic = deterministic
        self.host_array = host_array

    def module(self):
        mod = self.__dict__.get('_vprod_plan_mod')
        if mod is None:
            mod = self._vprod_plan_mod = self.xp.RawModule(
                code=VPROD_PLAN_SRC, options=visitor_options(self.deterministic)
            )
        return mod

    def c0cp(self, kb, base, npt):
        """The chunk's (c0, cp) int2 records as an int32 [2*npt] device array (view, or upload of the pinned host copy)."""
        if kb['c0cp_dev'] is not None:
            return kb['c0cp_dev'][2 * base : 2 * (base + npt)]
        stage_ = kb['c0cp_stage'][: 2 * npt]
        stage_.set(kb['c0cp_host'][2 * base : 2 * (base + npt)])
        return stage_

    def plan(self, kb, ci, bundle, c0cp, nh, nc):
        """Visitor plan of fixed chunk ci: the stored one (built once per state by vprod_columns) or a new one."""
        if ci in kb['plans']:
            return kb['plans'][ci], True
        return self.build_plan(kb, ci, bundle, c0cp, nh, nc), False

    def build_plan(self, kb, ci, bundle, c0cp, nh, nc, *, count_blocks=VPROD_COUNT_BLOCKS, measure_blocks=True):
        """Build the visitor plan for one contiguous cell span."""
        span = CellSpan.from_offsets(*kb['chunks'][ci], kb['co'], kb['pcum'])
        builder = _PlanBuilder(self, span, ci, nh, nc)
        return builder.build(bundle, c0cp, count_blocks, measure_blocks)


class _PlanBuilder:
    """Host launch parameters for one chunk. Temporary arrays stay local to each stage."""

    def __init__(self, plans, span, index, nh, nc):
        self.host_array = plans.host_array
        self.xp = plans.xp
        self.span = span
        self.index = index
        self.nc = nc
        self.ncell = nh * nc
        self.slots = 4 * span.points
        # Slot numbers, ray indices and inclusive visitor scans are signed int32 on device.
        if max(self.slots, span.rays, self.ncell) > vram_budget.INT32_MAX:
            raise ValueError(f'E_VPROD_INDEX_RANGE: chunk {index} exceeds signed 32-bit indexing')
        self.module = plans.module()

    def _launch(self, name, size, *args):
        blocks = -(-int(size) // _PLAN_THREADS)
        self.module.get_function(name)((blocks,), (_PLAN_THREADS,), args)

    def _cell_error(self):
        return ValueError(f'E_VPROD_CELL_RANGE: a record cell is outside 0..{self.ncell - 1} (chunk {self.index})')

    def _counting_sort(self, c0cp, nrec, slot, cell, count_blocks):
        xp = self.xp
        segment, blocks = vram_budget.count_segments(self.slots, count_blocks)
        error = xp.zeros(1, 'i4')
        counts = xp.empty(self.ncell * blocks, 'i4')
        shared = 4 * self.ncell
        args = (
            np.int64(self.slots),
            c0cp,
            np.int32(self.nc),
            np.int32(self.ncell),
            np.int32(segment),
            np.int32(blocks),
        )
        count = self.module.get_function('vp_count')
        count((blocks,), (_PLAN_THREADS,), args + (counts, error), shared_mem=shared)
        if int(error[0]):
            # Scatter indexes a shared cursor array by cell, so validate before launching it.
            raise self._cell_error()

        offsets = xp.cumsum(counts, dtype=xp.int32)
        offsets -= counts
        scatter = self.module.get_function('vp_scatter')
        scatter((blocks,), (32,), args + (offsets, slot), shared_mem=shared)
        starts = xp.empty(self.ncell + 1, xp.int64)
        self._launch(
            'vp_rstart', self.ncell + 1, np.int32(self.ncell), np.int32(blocks), np.int64(nrec), offsets, starts
        )
        fill = self.module.get_function('vp_fill_cell')
        fill((self.ncell,), (_PLAN_THREADS,), (np.int32(self.ncell), starts, cell))
        return starts

    def _key_sort(self, c0cp, nrec, slot, cell):
        """Larger grids exceed a block's shared counter capacity. Keys sort by cell then slot."""
        xp = self.xp
        keys = xp.empty(self.slots, xp.uint64)
        self._launch('vp_keys', self.slots, np.int64(self.slots), c0cp, np.int32(self.nc), keys)
        keys.sort()
        # Slots with negative base cells sort after the valid prefix.
        if int(keys[nrec - 1]) >> 32 >= self.ncell:
            raise self._cell_error()
        self._launch('vp_split', nrec, np.int64(nrec), keys, slot, cell)

    def _records(self, c0cp, count_blocks):
        xp = self.xp
        nrec = 4 * int(xp.count_nonzero(c0cp[0::2] >= 0)) if self.span.points else 0
        slot = xp.empty(max(nrec, 1), 'i4')
        cell = xp.empty(max(nrec, 1), 'i4')
        if nrec and 4 * self.ncell <= VPROD_COUNT_SHARED:
            starts = self._counting_sort(c0cp, nrec, slot, cell, count_blocks)
        else:
            if nrec:
                self._key_sort(c0cp, nrec, slot, cell)
            cells = xp.arange(self.ncell + 1, dtype=xp.int32)
            starts = xp.searchsorted(cell[:nrec], cells).astype(xp.int64)
        return nrec, slot, cell, starts

    def _visitors(self, bundle, nrec, slot, cell, starts):
        """Group each cell's consecutive slots with the same ray into one visitor."""
        xp, span = self.xp, self.span
        point_ray = xp.empty(max(span.points, 1), 'i4')
        if span.rays:
            self._launch(
                'vp_point_ray',
                span.rays,
                np.int32(span.rays),
                np.int64(span.ray),
                bundle.arrays['edge_off'],
                np.int32(bundle.nq),
                np.int64(span.point),
                point_ray,
            )
        flags = xp.zeros(max(nrec, 1), xp.uint8)
        if nrec:
            self._launch('vp_flags', nrec, np.int64(nrec), slot, cell, point_ray, flags)
        scan = xp.cumsum(flags, dtype=xp.int32)
        nvis = int(scan[nrec - 1]) if nrec else 0
        begin = xp.empty(nvis + 1, 'i4')
        rays = xp.empty(max(nvis, 1), 'i4')
        if nrec:
            self._launch('vp_visitors', nrec, np.int64(nrec), flags, scan, slot, point_ray, begin, rays)
        begin[nvis:].fill(nrec)
        cell_starts = xp.empty(self.ncell + 1, xp.int64)
        self._launch(
            'vp_cells',
            self.ncell + 1,
            np.int32(self.ncell),
            np.int64(nrec),
            np.int32(nvis),
            starts,
            scan,
            cell_starts,
        )
        return nvis, begin, rays, cell_starts

    def _tile_order(self, descriptors):
        """Group nearby source cells for cache reuse. Blocks of a single cell keep their order."""
        xp = self.xp
        tile_h, tile_c = VPROD_ORDER
        cells = descriptors[:, 0].astype(xp.int64)
        h, c = cells // self.nc, cells % self.nc
        tiles_per_row = (self.nc + tile_c - 1) // tile_c
        tile = (h // tile_h) * tiles_per_row + c // tile_c
        key = tile * (tile_h * tile_c) + (h % tile_h) * tile_c + c % tile_c
        return xp.argsort(key, kind='stable')

    def _blocks(self, cell_starts, begin, measure):
        xp = self.xp
        counts = (xp.diff(cell_starts) + VPROD_VISITORS - 1) // VPROD_VISITORS
        offsets = xp.concatenate([xp.zeros(1, xp.int64), xp.cumsum(counts)])
        nblk = int(offsets[-1])
        blocks = xp.empty(max(3 * nblk, 3), 'i4')
        work = xp.zeros(max(nblk, 1), xp.int64) if measure else np.uint64(0)
        self._launch(
            'vp_blocks',
            self.ncell,
            np.int32(self.ncell),
            cell_starts,
            offsets,
            np.int32(VPROD_VISITORS),
            begin,
            blocks,
            work,
        )
        if VPROD_ORDER and nblk:
            descriptors = blocks[: 3 * nblk].reshape(nblk, 3)
            order = self._tile_order(descriptors)
            blocks = xp.ascontiguousarray(descriptors[order]).reshape(-1)
            if measure:
                work = work[order]
        cumulative = None
        if measure:
            costs = np.asarray(self.host_array(self.xp, work[:nblk]), 'f8')
            cumulative = np.r_[0.0, np.cumsum(costs)]
        return nblk, blocks, cumulative

    def build(self, bundle, c0cp, count_blocks, measure_blocks):
        nrec, slot, cell, starts = self._records(c0cp, count_blocks)
        nvis, begin, rays, cell_starts = self._visitors(bundle, nrec, slot, cell, starts)
        del cell, starts  # Release per-record scratch before allocating block descriptors.
        nblk, blocks, cumulative = self._blocks(cell_starts, begin, measure_blocks)
        return dict(
            slot=slot,
            vis_rbeg=begin,
            vis_ray=rays,
            blk=blocks,
            nrec=nrec,
            nvis=nvis,
            nblk=nblk,
            bcum=cumulative,
            npt=self.span.points,
            nray=self.span.rays,
            bytes=int(sum(a.nbytes for a in (slot, begin, rays, blocks))),
        )
