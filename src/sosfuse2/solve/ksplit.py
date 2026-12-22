"""Coordinate split transport on the host, from recording columns to projection.

ksplit_budget chooses a policy before allocating buffers. ksplit_plan builds
visitor plans, and ksplit_execution consumes them one chunk at a time. The
split executor borrows device state and timing through a weak reference.
"""

import json
import os
import sys
import time
import weakref

import numpy as np

from ..backends.flags import MOMENTS
from ..atmosphere.components import allocate_column_records, column_record_bytes
from ..backends import vram_budget
from ..backends.vram_budget import aero_w
from .kernel_context import KSPLIT_BLOCK
from .transport_program import compile_entry
from .ksplit_budget import (
    StateBudget,
    vprod_budget,
    aerosol_limit,
    bundle_cost,
    cell_chunks,
    point_offsets,
    source_bytes,
)
from .transport_arguments import cell_arguments, slim_projection_arguments
from .ksplit_diagnostics import SplitDiagnostics

VPROD_THREADS = 128
VPROD_SENTINEL = 0xFFFFFFFF  # unwritten aerosol words before each producer
VPROD_VERIFY_WINDOW = 512 << 20  # target bytes per pinned snapshot, rounded to whole cells


SLIM_PROJ_THREADS = 128  # two wavelength groups per moment
SLIM_PROJ_MOMENTS = 64  # includes the final flux row



def _emit_fallback(split, state, decision):
    emit = getattr(split, 'ksplit_emit', None)
    if emit is not None:
        emit(decision)  # the pipeline controller prints the warning
        return

    from ..foundation.host_limits import ksplit_fallback_warning
    from ..foundation.events import emit_phase

    print(ksplit_fallback_warning(decision), file=sys.stderr, flush=True)
    identifier = getattr(state, 'fuse_state', {}).get('id', 'UNKNOWN')
    emit_phase(identifier, 'KSPLIT_FALLBACK', **decision)


def _log(event, phase, **fields):
    print('KSPLIT ' + json.dumps(dict(event=event, phase=int(phase), **fields)), flush=True)


def _column_storage(xp, state, pcum, cap_points):
    buf, hdr32, hdr64 = allocate_column_records(xp, int(pcum[-1]))
    return dict(state=id(state), buf=buf, hdr32=hdr32, hdr64=hdr64, pcum=pcum, cap_points=cap_points)


def _corner_storage(xp, kb, points):
    """The record pass writes (c0, cp) pairs. Skipped segments keep c0 = -1."""
    if kb['resident'] == 'device':
        kb['c0cp_dev'] = xp.full(2 * points, -1, 'i4')
        address = int(kb['c0cp_dev'].data.ptr)
    else:
        # Under unified addressing the kernel can write directly into mapped
        # pinned storage. Stage one chunk at a time on the device for VPROD.
        mem = kb['c0cp_mem'] = xp.cuda.PinnedMemory(8 * max(points, 1), xp.cuda.runtime.hostAllocMapped)
        kb['c0cp_host'] = np.ndarray((2 * max(points, 1),), np.int32, buffer=xp.cuda.PinnedMemoryPointer(mem, 0))
        kb['c0cp_host'].fill(-1)
        address = int(mem.ptr)
        kb['c0cp_stage'] = xp.empty(2 * max(kb['pmax'], 1), 'i4')
    kb['c0cp_ptr'] = np.uint64(address)  # kb owns the device or pinned allocation


class SplitExecutor(SplitDiagnostics):
    """Own split buffers and service reservations independently of compiled programs."""

    def __init__(self, context, visitor_plans):
        self.context = weakref.proxy(context)
        self.visitor_plans = visitor_plans
        self.ksplit_aero = None

    def ksplit_preflight(self, s, bundles):
        """One decision before any split allocation, over all phase-0/1 bundles.

        Spectral chunks have the same geometry and padded W; their caller carries
        this decision forward. Query (phase 2) never allocates split buffers.
        Other service states' measured allocations are added back only to decide
        whether this state could fit alone. Insufficient live room still waits.
        """
        # Geometry survives spectral chunks, but split records belong to the
        # chunk's solver. Release every old bundle before measuring free memory.
        for bundle, _ in bundles:
            if getattr(bundle, 'ksplit', None) is not None and bundle.ksplit['state'] != id(s):
                bundle.ksplit = None
        previous = getattr(s, 'ksplit_decision', None)
        if previous is not None:
            self.context.ksplit_mode = previous['effective']
            self.context.ksplit = bool(self.context.ksplit_mode)
            if not self.context.ksplit or getattr(self, '_ksplit_preflight_state', None) == id(s):
                return previous
        requested = self.context.ksplit_mode
        if not requested:
            s.ksplit_decision = dict(
                requested=0,
                effective=0,
                reason=getattr(self.context, '_ksplit_zero_reason', None),
                items=dict(peak={}, reserve={}),
            )
            return s.ksplit_decision
        flag = os.environ.get('SOSFUSE2_KSPLIT_FALLBACK', '1')
        if flag not in ('0', '1'):
            raise ValueError('E_KSPLIT_FALLBACK: expected 0 or 1')

        sizing = StateBudget(self.context, s, bundles)
        while True:
            live = vram_budget.available_memory(self.context.xp)
            others = int(getattr(self, 'ksplit_other_bytes', lambda: 0)())
            result = sizing.evaluate(live, others)
            if result is not None:
                break
            wait = getattr(self, 'ksplit_wait', None)
            if wait is None or not wait():
                raise MemoryError('E_KSPLIT_MEMORY: other resident states leave insufficient room')

        decision, plans = result
        hold = getattr(self, 'ksplit_hold', None)
        if not decision['effective']:
            if flag == '0' or previous is not None:
                peak, budget = decision['peak'], decision['budget']
                message = f'E_KSPLIT_MEMORY: state minimum peak {peak} exceeds solo budget {budget}'
                if previous is None:
                    message += '; set SOSFUSE2_KSPLIT_FALLBACK=1 to allow mode 0'
                raise MemoryError(message)
            self.context.ksplit_mode = 0
            self.context.ksplit = False
            if hold is not None:
                hold(0)
        else:
            if plans is not None:
                for row, plan in zip(sizing.rows, plans, strict=True):
                    row['bundle']._ksplit_plan = (id(s), plan)
            self.ksplit_planned_bytes = decision.get('planned_peak', decision['peak'])
            if hold is not None:
                hold(self.ksplit_planned_bytes)

        self._ksplit_preflight_state = id(s)
        s.ksplit_decision = decision = previous or decision
        if decision['effective'] == 0:
            _emit_fallback(self, s, decision)
        return decision

    def _record_columns(self, record_launch, bundle, s, field, phase, boundary, kb, free, **details):
        """Use the regular transport launch to fill this state's immutable columns once."""
        _log(
            'columns',
            phase,
            cells=int(bundle.cells),
            rays=int(bundle.rays),
            nq=int(bundle.nq),
            points=int(kb['pcum'][-1]),
            column_bytes=int(kb['buf'].nbytes),
            free_bytes=int(free),
            block=KSPLIT_BLOCK,
            **details,
        )
        kb['hdr32'][0:1].fill(1)
        started = time.perf_counter()
        bundle.ksplit = kb  # the record pass reads its output pointers from the bundle
        try:
            record_launch(bundle, s, field, False, phase, boundary, _ksplit='record')
            self.context.sync()
        finally:
            bundle.ksplit = None  # publish only after all buffers and plans are ready
        _log('recorded', phase, seconds=time.perf_counter() - started)

    def ksplit_columns(self, record_launch, bundle, s, field, phase, boundary):
        """Reuse this state's records, or size its columns and shared aerosol buffer."""
        kb = getattr(bundle, 'ksplit', None)
        if kb is not None and kb['state'] == id(s):
            return kb
        if self.context.ksplit_mode >= 2:
            return self.vprod_columns(record_launch, bundle, s, field, phase, boundary)
        bundle.ksplit = None
        xp = self.context.xp
        W = s.W
        _, pcum = point_offsets(self.context, bundle)
        points = int(pcum[-1])
        cap_points = aerosol_limit(W) or vram_budget.aerosol_cap(1024, W)
        words = cap_points * 4 * aero_w(W)
        aero = self.__dict__.get('ksplit_aero')
        resize = aero is None or aero.size < words
        need = column_record_bytes(points) + (vram_budget.aerosol_bytes(cap_points, W) if resize else 0)
        free = vram_budget.pool_headroom(xp, respect_limit=False)
        if need > 0.9 * free:
            raise MemoryError(
                f'E_KSPLIT_MEMORY: KSPLIT needs {need / 1e9:.2f} GB of device memory for {points} points '
                f'({bundle.cells} cells, phase {phase}), {free / 1e9:.2f} GB free; lower SOSFUSE2_KSPLIT_AERO_MB or unset SOSFUSE2_KSPLIT'
            )
        if resize:
            self.ksplit_aero = aero = None
            self.ksplit_aero = aero = xp.empty(words, 'f4')
        kb = _column_storage(xp, s, pcum, cap_points)
        self._record_columns(
            record_launch,
            bundle,
            s,
            field,
            phase,
            boundary,
            kb,
            free,
            aero_bytes=int(aero.nbytes),
            aero_points=cap_points,
        )
        bundle.ksplit = kb
        return kb

    def _visitor_budget(self, s, row, phase, env_cap, others):
        """Reuse the state-wide plan or wait for room beside other resident states."""
        bundle = row['bundle']
        points = row['points']
        planned = getattr(bundle, '_ksplit_plan', None)
        while True:
            aero = self.__dict__.get('ksplit_aero')
            held = int(aero.nbytes) if aero is not None else 0
            free = vram_budget.pool_headroom(self.context.xp)
            room = self.ksplit_room() if getattr(self, 'ksplit_hold', None) is not None else None
            if room is not None:
                free = min(free, int(room) - sum(others.values()) - held)
            free += held  # release this allocation before building the plans
            if planned is not None and planned[0] == id(s):
                return dict(planned[1]), free

            budget = vprod_budget(
                self.context,
                row['co'],
                row['pcum'],
                points,
                s.W,
                row['fixed'].total(),
                free,
                source_bytes(s),
                env_cap,
            )
            if not budget.get('error'):
                return budget, free
            if room is None or not self.ksplit_wait():
                raise MemoryError(
                    f'E_KSPLIT_MEMORY: KSPLIT=2 for {points} points ({bundle.cells} cells, phase {phase}): '
                    f'{budget["error"]}; {free / 1e9:.2f} GB available; '
                    'lower SOSFUSE2_KSPLIT_AERO_MB or unset SOSFUSE2_KSPLIT'
                )

    def _store_plans(self, kb, bundle, nh, nc, allowed):
        """Retain all plans or none. Return measured bytes even when switching to rebuilds."""
        kb['plans'].clear()
        kb['stored_bytes'] = 0
        measured = 0
        if kb['store']:
            for ci, (start, stop) in enumerate(kb['chunks']):
                base = int(kb['pcum'][start])
                npt = int(kb['pcum'][stop]) - base
                records = self.visitor_plans.c0cp(kb, base, npt)
                plan = self.visitor_plans.build_plan(kb, ci, bundle, records, nh, nc)
                measured += plan['bytes']
                if measured > allowed:
                    kb['plans'].clear()
                    kb['store'] = False
                    return measured
                kb['plans'][ci] = plan
            kb['stored_bytes'] = measured
        return measured

    def vprod_columns(self, record_launch, bundle, s, field, phase, boundary):
        """Allocate columns and corner records, build any stored plans, then allocate aerosol.

        The shared aerosol buffer is resized for this bundle. Other bundles
        repartition on their next launch if needed (vprod_fit).
        """
        bundle.ksplit = None
        row = bundle_cost(self.context, s, bundle, phase)
        points = row['points']
        env_cap = aerosol_limit(s.W)
        others = self.__dict__.setdefault('_ksplit_held', {})
        others.pop(id(bundle), None)
        budget, free = self._visitor_budget(s, row, phase, env_cap, others)
        self.ksplit_aero = None

        kb = _column_storage(self.context.xp, s, row['pcum'], budget['cap'])
        kb.update(
            co=row['co'],
            chunks=budget['chunks'],
            pmax=budget['pmax'],
            resident=budget['resident'],
            store=budget['store'],
            plans={},
            stored_bytes=0,
            iteration=0,
            c0cp_dev=None,
        )
        _corner_storage(self.context.xp, kb, points)
        self._record_columns(
            record_launch,
            bundle,
            s,
            field,
            phase,
            boundary,
            kb,
            free,
            mode=2,
            verify=bool(self.context.ksplit_verify),
            chunk_count=len(kb['chunks']),
            **{key: value for key, value in budget.items() if key != 'chunks'},
        )
        if kb['store']:
            started = time.perf_counter()
            allowed = budget['store_allowed']
            measured = self._store_plans(kb, bundle, len(s.geo.h), len(s.geo.chi), allowed)
            self.context.sync()
            _log(
                'plans',
                phase,
                stored=bool(kb['store']),
                chunks=len(kb['chunks']),
                stored_bytes=int(measured),
                bytes_per_point=measured / max(points, 1),
                estimate_bytes=int(budget['store_bytes']),
                allowed_bytes=int(allowed),
                seconds=time.perf_counter() - started,
            )

        # Retained device records count per bundle. The aerosol buffer counts once per state.
        npts = kb['pmax']
        aero = self.ksplit_aero = self.context.xp.empty(max(npts, 1) * 4 * aero_w(s.W), 'f4')
        others[id(bundle)] = int(kb['stored_bytes']) + sum(
            int(kb[key].nbytes) for key in ('buf', 'c0cp_dev', 'c0cp_stage') if kb.get(key) is not None
        )
        hold = getattr(self, 'ksplit_hold', None)
        if hold is not None:
            hold(sum(others.values()) + int(aero.nbytes))
        _log('aero', phase, aero_points=npts, aero_bytes=int(aero.nbytes), auto=env_cap is None)
        bundle.ksplit = kb
        return kb

    def vprod_fit(self, kb, bundle, cap, phase, nh, nc):
        """Repartition if another bundle shrank the shared aerosol buffer."""
        if kb['pmax'] <= cap:
            return
        pc = kb['pcum']
        chunks = cell_chunks(pc, cap)
        old = len(kb['chunks'])
        kb.update(chunks=chunks, pmax=max(int(pc[b] - pc[a]) for a, b in chunks), cap_points=cap)
        # A different partition can increase the number of visitor descriptors.
        # The service reservation still covers only the original stored bytes.
        self._store_plans(kb, bundle, nh, nc, allowed=kb['stored_bytes'])
        _log(
            'repartition',
            phase,
            chunks_before=old,
            chunks=len(chunks),
            cap=int(cap),
            stored=bool(kb['store']),
            stored_bytes=int(kb['stored_bytes']),
        )

    def _split_entries(self, W, phase, boundary, variant, names, threads):
        """Bind the companion functions in the exact module selected for the split pass."""
        self.context.raw_kernel(W, 0, phase, boundary, variant=variant)
        spec = self.context.transport_spec(W, False, phase, boundary, variant=variant)
        key = spec.key()
        entries = []
        for name in names:
            nkey = key + (name,)
            if nkey not in self.context.raw:
                raw = compile_entry(self.context.xp, name, self.context.raw_options[key])
                self.context.attributes[f'{name}:{spec.attribute_name()}'] = dict(raw.attributes, block_size=threads)
                self.context.raw[nkey] = raw
            entries.append(self.context.raw[nkey])
        return entries

    def vprod_kernels(self, W, phase, boundary):
        return self._split_entries(W, phase, boundary, 'prod', ('sos_vprod_y', 'sos_vprod'), VPROD_THREADS)

    def ksplit_chunk(self, kb, c0, c1):
        """Cap a chunk to the aerosol buffer and point the header at its first point (kernel.cu SLIM_AERO)."""
        pc = kb['pcum']
        hi = int(np.searchsorted(pc, pc[c0] + kb['cap_points'], side='right')) - 1
        if hi <= c0:
            raise MemoryError(
                f'E_KSPLIT_MEMORY: cell {c0} has {int(pc[c0 + 1] - pc[c0])} points > aerosol chunk {kb["cap_points"]}; '
                'raise SOSFUSE2_KSPLIT_AERO_MB'
            )
        kb['hdr64'][2:3].fill(int(pc[c0]))
        return min(c1, hi)

    def ksplit_cells(self, launch, kind, raw, c0, c1):
        """Run one split kernel in budgeted cell ranges inside a fixed chunk."""
        a = c0
        while a < c1:
            b = self.context.budget.budget_end(kind, a, c1, launch.step, launch.cum)
            args = cell_arguments(launch, a, b)
            if launch.split_count is not None:
                launch.split_count.fill(0)
            grid = ((b - a) * launch.nsplit, launch.grid_y)
            seconds = self.context.budget.timed_launch(
                kind, raw, grid, launch.block, tuple(args.values()), launch.shared, b - a, launch.cum, a, b
            )
            launch.metrics.charge(seconds)
            a = b

    def slim_proj_kernel(self, W, boundary):
        return self._split_entries(W, 0, boundary, 'slim', ('sos_slim_proj',), SLIM_PROJ_THREADS)[0]

    def slim_rays(self, launch, boundary, c0, c1, ray_rads, cum, variant='slimray', ranges=None):
        """KSPLIT=3 warm consumer: the chunk's rays (queue head/limit in ray_sync, chunk-local ray index) with SLIM's per-ray
        code (SLIM_RAYS: warm ray split, ray launches), each warp publishing its ray's radiance to ray_rads[ray-co[c0]][4W].
        Grid ~ rays/4, launches split by rays under the launch budget."""
        xp = self.context.xp
        W, kind = launch.W, launch.kind
        raw = self.context.raw_kernel(W, 0, MOMENTS, boundary, ray_limit=True, variant=variant)
        base = cell_arguments(launch, c0, c1, slim_rays=True)
        co = launch.kb['co']
        nray = int(co[c1] - co[c0])
        ncel = c1 - c0
        sync = xp.zeros(ncel + 2, 'i4')
        shared = self.context.shared_bytes(W, MOMENTS, variant=variant)
        base.update(ray_rads=ray_rads, ray_sync=sync)
        args = tuple(base.values())
        cumc = None if cum is None else cum[int(co[c0] - co[0]) : int(co[c1] - co[0]) + 1]
        q0 = 0
        launches = []
        todo = list(ranges) if ranges is not None else None
        while q0 < nray:
            if todo is not None:  # G/L experiment: the G launch's ray ranges (post-launch budget check only)
                q0, q1 = todo.pop(0)
            else:
                q1 = (
                    self.context.budget.budget_end(kind + '_slimray', q0, nray, None, cumc, initial=nray) if cumc is not None else nray
                )
            sync[0:1].fill(q0)
            sync[ncel + 1 : ncel + 2].fill(q1)
            nb = max(1, -(-(q1 - q0) // (KSPLIT_BLOCK // 32)))
            identify = variant == 'slimray' and os.environ.get('SOSFUSE2_P2MIN_NVTX', '0') == '1'
            if identify:
                print(
                    'P2MIN_SLIMRAY '
                    + json.dumps(
                        dict(
                            kind=kind + '_' + variant,
                            boundary=int(boundary),
                            cells=[c0, c1],
                            rays=[q0, q1],
                            grid=[nb, 1],
                            block=[KSPLIT_BLOCK],
                            args=len(args),
                            shared=shared,
                        )
                    ),
                    flush=True,
                )
                xp.cuda.nvtx.RangePush('p2min_slimray')
            try:
                seconds = self.context.budget.timed_launch(
                    kind + '_' + variant,
                    raw,
                    (nb, 1),
                    (KSPLIT_BLOCK,),
                    args,
                    shared,
                    q1 - q0,
                    cumc if todo is None else None,
                    q0,
                    q1,
                )
            finally:
                if identify:
                    xp.cuda.nvtx.RangePop()
            launch.metrics.charge(seconds)
            launches.append((q0, q1, nb, seconds))
            q0 = q1
        return launches

    def slim_proj(self, launch, boundary, c0, c1, y, ray_rads):
        """KSPLIT=3 projection of chunk cells [c0, c1): grid (cells, moment tiles of SLIM_PROJ_MOMENTS), cell launches split
        under the launch budget."""
        kind, cum = launch.kind, launch.cum
        raw = self.slim_proj_kernel(launch.W, boundary)
        args = launch.args
        co = launch.kb['co']
        tiles = -(-(5 + self.context.K) // SLIM_PROJ_MOMENTS)
        a = c0
        launches = []
        while a < c1:
            b = self.context.budget.budget_end(kind + '_proj', a, c1, None, cum)
            pargs = slim_projection_arguments(args, a, b, co[c0], ray_rads, y, KSPLIT_BLOCK // 32)
            seconds = self.context.budget.timed_launch(
                kind + '_proj', raw, (b - a, tiles), (SLIM_PROJ_THREADS,), pargs, 0, b - a, cum, a, b
            )
            launch.metrics.charge(seconds)
            launches.append(((b - a) * tiles, seconds))
            a = b
        return launches
