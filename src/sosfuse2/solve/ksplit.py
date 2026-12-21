"""Coordinate split transport on the host, from recording columns to projection.

ksplit_budget chooses a policy before allocating buffers. ksplit_plan builds
visitor plans, and ksplit_execution consumes them one chunk at a time. The
Kernel inherits the launch methods here and supplies device state and timing.
"""

import json
import os
import sys
import time

import numpy as np

from ..backends.flags import MOMENTS
from ..atmosphere.components import allocate_column_records, column_record_bytes, column_record_chunk
from ..backends import vram_budget
from ..backends.vram_budget import aero_w, VPROD_STORE_BPP  # noqa: F401 (source_solver re-exports both names)
from .transport_program import compile_entry
from .ksplit_budget import (
    StateBudget,
    VisitorBudget,
    VPROD_VERIFY_STAGE,
    aerosol_limit,
    bundle_cost,
    cell_chunks,
    point_offsets,
    source_bytes,
)
from .transport_arguments import cell_arguments, slim_projection_arguments
from .ksplit_execution import VisitorPass, VPROD_SENTINEL, VPROD_THREADS, VPROD_VERIFY_WINDOW  # noqa: F401 (re-exports)
from .ksplit_tolerance import compare_chunks, compare_tol, log_summary
from .ksplit_plan import (  # noqa: F401 (re-exported: the visitor plan, ksplit_plan.py)
    KsplitPlanMixin,
    VPROD_VISITORS,
    VPROD_ORDER,
    VPROD_COUNT_BLOCKS,
    VPROD_COUNT_SHARED,
    VPROD_PLAN_SRC,
)

SLIM_PROJ_THREADS = 128  # two wavelength groups per moment
SLIM_PROJ_MOMENTS = 64  # includes the final flux row
KSPLIT_BLOCK = 128  # split kernels only (168 registers: 12 warps/SM at 128 vs 8 at 256)


def _available(xp, *, respect_limit=True):
    """Free device space plus memory the allocator can reuse."""
    pool = xp.get_default_memory_pool()
    free = int(xp.cuda.runtime.memGetInfo()[0]) + int(pool.free_bytes())
    if respect_limit and (limit := int(pool.get_limit())):
        free = min(free, limit - int(pool.used_bytes()))
    return free


def _emit_fallback(kernel, state, decision):
    emit = getattr(kernel, 'ksplit_emit', None)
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


class KsplitMixin(KsplitPlanMixin):
    """KSPLIT methods of source_solver.Kernel (see the module docstring)."""

    def ksplit_pointer_args(self, kb):
        """SINV_PARAM order. Resolve at launch time: aero can be resized by another bundle,
        while VERIFY and G/L allocate their buffers after the base argument list was built.
        The c0cp address is passed as a CUDA int2* (including mapped pinned host storage);
        its owning allocation remains in kb until the bundle is released. Zero means unused.
        """
        aero = getattr(self, 'ksplit_aero', None)
        return dict(
            slim_aero=aero if aero is not None else np.uint64(0),
            vp_records=kb.get('c0cp_ptr', np.uint64(0)),
            slim_dump=kb.get('dump', np.uint64(0)),
        )

    def ksplit_memory(self):
        """Usable free bytes, including cached pool blocks and respecting its limit."""
        return max(0, _available(self.xp))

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
            self.ksplit_mode = previous['effective']
            self.ksplit = bool(self.ksplit_mode)
            if not self.ksplit or getattr(self, '_ksplit_preflight_state', None) == id(s):
                return previous
        requested = self.ksplit_mode
        if not requested:
            s.ksplit_decision = dict(
                requested=0,
                effective=0,
                reason=getattr(self, '_ksplit_zero_reason', None),
                items=dict(peak={}, reserve={}),
            )
            return s.ksplit_decision
        flag = os.environ.get('SOSFUSE2_KSPLIT_FALLBACK', '1')
        if flag not in ('0', '1'):
            raise ValueError('E_KSPLIT_FALLBACK: expected 0 or 1')

        sizing = StateBudget(self, s, bundles)
        while True:
            live = self.ksplit_memory()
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
            self.ksplit_mode = 0
            self.ksplit = False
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

    def _record_columns(self, bundle, s, field, phase, boundary, kb, free, **details):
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
            self.launch(bundle, s, field, False, phase, boundary, _ksplit='record')
            self.sync()
        finally:
            bundle.ksplit = None  # publish only after all buffers and plans are ready
        _log('recorded', phase, seconds=time.perf_counter() - started)

    def ksplit_columns(self, bundle, s, field, phase, boundary):
        """Reuse this state's records, or size its columns and shared aerosol buffer."""
        kb = getattr(bundle, 'ksplit', None)
        if kb is not None and kb['state'] == id(s):
            return kb
        if self.ksplit_mode >= 2:
            return self.vprod_columns(bundle, s, field, phase, boundary)
        bundle.ksplit = None
        xp = self.xp
        W = s.W
        _, pcum = point_offsets(self, bundle)
        points = int(pcum[-1])
        cap_points = aerosol_limit(W) or vram_budget.aerosol_cap(1024, W)
        words = cap_points * 4 * aero_w(W)
        aero = self.__dict__.get('ksplit_aero')
        resize = aero is None or aero.size < words
        need = column_record_bytes(points) + (vram_budget.aerosol_bytes(cap_points, W) if resize else 0)
        free = _available(xp, respect_limit=False)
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
            free = _available(self.xp)
            room = self.ksplit_room() if getattr(self, 'ksplit_hold', None) is not None else None
            if room is not None:
                free = min(free, int(room) - sum(others.values()) - held)
            free += held  # release this allocation before building the plans
            if planned is not None and planned[0] == id(s):
                return dict(planned[1]), free

            budget = self.vprod_budget(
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
                records = self.vprod_c0cp(kb, base, npt)
                plan = self.vprod_build_plan(kb, ci, bundle, records, nh, nc)
                measured += plan['bytes']
                if measured > allowed:
                    kb['plans'].clear()
                    kb['store'] = False
                    return measured
                kb['plans'][ci] = plan
            kb['stored_bytes'] = measured
        return measured

    def vprod_columns(self, bundle, s, field, phase, boundary):
        """Allocate columns and corner records, build any stored plans, then allocate aerosol.

        The shared aerosol buffer is resized for this bundle. Other bundles
        repartition on their next launch if needed (vprod_fit).
        """
        bundle.ksplit = None
        row = bundle_cost(self, s, bundle, phase)
        points = row['points']
        env_cap = aerosol_limit(s.W)
        others = self.__dict__.setdefault('_ksplit_held', {})
        others.pop(id(bundle), None)
        budget, free = self._visitor_budget(s, row, phase, env_cap, others)
        self.ksplit_aero = None

        kb = _column_storage(self.xp, s, row['pcum'], budget['cap'])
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
        _corner_storage(self.xp, kb, points)
        self._record_columns(
            bundle,
            s,
            field,
            phase,
            boundary,
            kb,
            free,
            mode=2,
            verify=bool(self.ksplit_verify),
            chunk_count=len(kb['chunks']),
            **{key: value for key, value in budget.items() if key != 'chunks'},
        )
        if kb['store']:
            started = time.perf_counter()
            allowed = budget['store_allowed']
            measured = self._store_plans(kb, bundle, len(s.geo.h), len(s.geo.chi), allowed)
            self.sync()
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
        aero = self.ksplit_aero = self.xp.empty(max(npts, 1) * 4 * aero_w(s.W), 'f4')
        others[id(bundle)] = int(kb['stored_bytes']) + sum(
            int(kb[key].nbytes) for key in ('buf', 'c0cp_dev', 'c0cp_stage') if kb.get(key) is not None
        )
        hold = getattr(self, 'ksplit_hold', None)
        if hold is not None:
            hold(sum(others.values()) + int(aero.nbytes))
        _log('aero', phase, aero_points=npts, aero_bytes=int(aero.nbytes), auto=env_cap is None)
        bundle.ksplit = kb
        return kb

    def vprod_budget(self, co, pcum, points, W, fixed, free, field_bytes, env_cap, *, minimum=False, option=None):
        """Choose a whole-cell partition and the placement of its visitor records."""
        sizing = VisitorBudget(self, co, pcum, points, W, fixed, free, field_bytes, env_cap)
        return sizing.select(minimum=minimum, option=option)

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
        self.raw_kernel(W, 0, phase, boundary, variant=variant)
        spec = self.transport_spec(W, False, phase, boundary, variant=variant)
        key = spec.key()
        entries = []
        for name in names:
            nkey = key + (name,)
            if nkey not in self.raw:
                raw = compile_entry(self.xp, name, self.raw_options[key])
                self.attributes[f'{name}:{spec.attribute_name()}'] = dict(raw.attributes, block_size=threads)
                self.raw[nkey] = raw
            entries.append(self.raw[nkey])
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

    def budget_end(self, kind, a, n, step, cum, initial=None):
        """End of the next launch inside a fixed KSPLIT=2 chunk [a, n): the whole rest when its predicted time (predict_seconds,
        the next_chunk_end model) fits the profile target, else next_chunk_end. Without this, next_chunk_end's 1.5x growth limit
        restarts from the previous chunk's tail and splits every chunk into small underfilled launches."""
        if cum is not None and self.__dict__.get('_launch_obs', {}).get(kind) and (not step or n <= a + step):
            _, p, _ = self.device()
            target = p['launch_target_seconds'] or self.PREDICT_CAP * (p['launch_budget_seconds'] or 0) or float('inf')
            if self.predict_seconds(kind, cum[n] - cum[a]) <= min(
                target, self.PREDICT_CAP * (p['launch_budget_seconds'] or float('inf'))
            ):
                return n
        return self.next_chunk_end(kind, a, n, step, cum, initial)

    def ksplit_cells(self, launch, kind, raw, c0, c1):
        """Run one split kernel in budgeted cell ranges inside a fixed chunk."""
        a = c0
        while a < c1:
            b = self.budget_end(kind, a, c1, launch.step, launch.cum)
            args = cell_arguments(self, launch, a, b)
            if launch.split_count is not None:
                launch.split_count.fill(0)
            grid = ((b - a) * launch.nsplit, launch.grid_y)
            seconds = self.timed_launch(
                kind, raw, grid, launch.block, tuple(args.values()), launch.shared, b - a, launch.cum, a, b
            )
            launch.charge(seconds)
            a = b

    def slim_proj_kernel(self, W, boundary):
        return self._split_entries(W, 0, boundary, 'slim', ('sos_slim_proj',), SLIM_PROJ_THREADS)[0]

    def slim_rays(self, launch, boundary, c0, c1, ray_rads, cum, variant='slimray', ranges=None):
        """KSPLIT=3 warm consumer: the chunk's rays (queue head/limit in ray_sync, chunk-local ray index) with SLIM's per-ray
        code (SLIM_RAYS: warm ray split, ray launches), each warp publishing its ray's radiance to ray_rads[ray-co[c0]][4W].
        Grid ~ rays/4, launches split by rays under the launch budget."""
        xp = self.xp
        W, kind = launch.W, launch.kind
        raw = self.raw_kernel(W, 0, MOMENTS, boundary, ray_limit=True, variant=variant)
        base = cell_arguments(self, launch, c0, c1, slim_rays=True)
        co = launch.kb['co']
        nray = int(co[c1] - co[c0])
        ncel = c1 - c0
        sync = xp.zeros(ncel + 2, 'i4')
        shared = self.shared_bytes(W, MOMENTS, variant=variant)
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
                    self.budget_end(kind + '_slimray', q0, nray, None, cumc, initial=nray) if cumc is not None else nray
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
                seconds = self.timed_launch(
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
            launch.charge(seconds)
            launches.append((q0, q1, nb, seconds))
            q0 = q1
        return launches

    def wf_dump(self, path, tag, kb, args, W, boundary, span, ray_rads, slim_s, where):
        """Save one chunk's KSPLIT=3 slimray inputs and its ray radiances (ray_rads[(ray-r0)*4W + 4w+k]) so the
        streaming kernel can be run on real inputs and compared. Opt-in by SOSFUSE2_WF_DUMP=<dir>; production behaviour unchanged."""
        import pathlib

        xp = self.xp
        H = self.host
        c0, c1, r0, nray = span.start, span.stop, span.ray, span.rays
        base, npt = span.point, span.points
        d = pathlib.Path(path)
        d.mkdir(parents=True, exist_ok=True)
        xp.cuda.Device().synchronize()  # the slimray launches above are asynchronous on their stream
        # Keep the historical dump names independent of parameter positions in sos_fused.
        aliases = dict(first_arg='first', phase_arg='phase', boundary_arg='boundary_flag', aerosol_g='g')
        names = (
            'cells',
            'nh',
            'nc',
            'nq',
            'nsh',
            'nsx',
            'first_arg',
            'phase_arg',
            'boundary_arg',
            'cell_off',
            'starts',
            'targets',
            'dirs',
            'edge_off',
            'edges',
            'lower',
            'end_j',
            'end_f',
            'end_col',
            'hits',
            'gu',
            'h',
            'chi',
            'hr',
            'ha',
            'ext',
            'height',
            'aerosol_g',
            'mix',
            'albedo',
            'boundary',
            'st_ext',
            'st_sca',
            'st_chi',
            'st_density',
            'st_end_col',
        )
        out = {}
        for name in names:
            value = args[name]
            out[aliases.get(name, name)] = np.asarray(H(value) if hasattr(value, 'shape') else value)
        out['src_rows4'] = np.asarray(H(args['src'][:, :4, :]))  # only these source rows enter SLIM
        AW = aero_w(W)
        out['aero'] = np.asarray(
            H(self.ksplit_aero[: npt * 4 * AW])
        )  # chunk-local [point][corner][AW], slot = point-base
        out['records'] = np.asarray(H(column_record_chunk(kb['buf'], base, npt)))
        out['hdr64'] = np.asarray(H(kb['hdr64']))
        out['pcum'] = np.asarray(kb['pcum'])
        out['co'] = np.asarray(kb['co'])
        out['ray_rads'] = np.asarray(H(ray_rads[: nray * 4 * W])).reshape(nray, 4 * W)
        out['meta'] = np.array(
            json.dumps(
                dict(
                    where,
                    c0=int(c0),
                    c1=int(c1),
                    r0=int(r0),
                    nray=int(nray),
                    base=int(base),
                    npt=int(npt),
                    W=int(W),
                    AW=int(AW),
                    boundary=bool(boundary),
                    slim_gpu_seconds=float(slim_s),
                    K=int(self.K),
                    L=int(self.L),
                    aero_rows_per_point=4,
                    column_record_version=2,
                )
            )
        )
        np.savez(d / f'{tag}.npz', **out)
        raw = self.raw_kernel(W, 0, MOMENTS, boundary, ray_limit=True, variant='slimray')
        (d / 'slimray_kernel.cu').write_text(raw.code)
        (d / 'slimray_options.json').write_text(json.dumps(list(raw.options)))
        print(
            'KSPLIT '
            + json.dumps(
                dict(
                    event='wf_dump',
                    path=str(d / f'{tag}.npz'),
                    nray=int(nray),
                    npt=int(npt),
                    src_absmax=float(np.abs(out['src_rows4']).max()),
                    rays_absmax=float(np.abs(out['ray_rads']).max()),
                )
            ),
            flush=True,
        )

    def slim_proj(self, launch, boundary, c0, c1, y, ray_rads):
        """KSPLIT=3 projection of chunk cells [c0, c1): grid (cells, moment tiles of SLIM_PROJ_MOMENTS), cell launches split
        under the launch budget."""
        kind, cum = launch.kind, launch.cum
        raw = self.slim_proj_kernel(launch.W, boundary)
        args = launch.args
        co = launch.kb['co']
        tiles = -(-(5 + self.K) // SLIM_PROJ_MOMENTS)
        a = c0
        launches = []
        while a < c1:
            b = self.budget_end(kind + '_proj', a, c1, None, cum)
            pargs = slim_projection_arguments(args, a, b, co[c0], ray_rads, y, KSPLIT_BLOCK // 32)
            seconds = self.timed_launch(
                kind + '_proj', raw, (b - a, tiles), (SLIM_PROJ_THREADS,), pargs, 0, b - a, cum, a, b
            )
            launch.charge(seconds)
            launches.append(((b - a) * tiles, seconds))
            a = b
        return launches

    def vprod_launch(self, launch, bundle, boundary):
        """Use visitor plans for the producer and the mode-specific cell or ray consumer."""
        VisitorPass(self, launch, bundle, boundary).run(VPROD_VERIFY_WINDOW)

    def verify_result(self, event, result, where):
        info = dict(where, **log_summary(result))
        print('KSPLIT ' + json.dumps(dict(event=event, ok=result['pass_'], **info)), flush=True)
        if not result['pass_']:
            raise RuntimeError('E_KSPLIT_VERIFY: ' + event + ': ' + json.dumps(info))

    def vprod_verify(self, lo, hi, W, where, valid_points, pc, aw=None):
        """Aero scale: all valid point/corner records of one target cell x wavelength. aw = record row stride (aero_w(W); the
        pad lanes >= W are dropped before comparing).
        Windows/chunks contain whole target cells; stage pieces cannot change S_g.
        c0cp metadata, not observed writes, defines the consumed slots.
        """
        r, alpha = self._verify_tolerances
        wa, wb = where['window']
        base = where['base']
        p0, p1 = int(pc[wa]) - base, int(pc[wb]) - base
        aw = aw or aero_w(W)
        start, end = p0 * 4 * aw, p1 * 4 * aw
        actual = np.ascontiguousarray(self._vprod_snap[start - lo : end - lo].reshape(-1, 4, aw)[:, :, :W])
        ref = np.ascontiguousarray(self.host(self.ksplit_aero[start:end]).reshape(-1, 4, aw)[:, :, :W])

        # Metadata is generated only for each arithmetic piece, never for all
        # point/corner/wavelength slots in the window.
        def valid(i, j):
            return valid_points[p0 + np.arange(i, j) // (4 * W)]

        def groups(i, j):
            slots = np.arange(i, j)
            cells = np.searchsorted(pc, int(pc[wa]) + slots // (4 * W), side='right') - 1
            return cells * W + slots % W

        result = compare_tol(actual, ref, valid, groups, r, alpha, details=False, stage_size=VPROD_VERIFY_STAGE)
        info = dict(where, cells=wb - wa)
        if result.get('peak') is not None:
            point, corner, wave = result['peak']
            info.update(max_cell=int(np.searchsorted(pc, int(pc[wa]) + point, side='right') - 1), max_wavelength=wave)
        if result['first'] is not None:
            point, corner, wave = result['first']
            info.update(
                cell=int(np.searchsorted(pc, int(pc[wa]) + point, side='right') - 1),
                point=int(pc[wa]) + point,
                corner=corner,
                wavelength=wave,
            )
        self.verify_result('verify_aero', result, info)

    def slim2_verify_rays(self, rays, dump, n, W, where):
        """Ray x wavelength groups include all four components, independent of launch chunks."""
        a = self.host(rays[:n]).reshape(-1, W, 4)
        b = self.host(dump[:n]).reshape(-1, W, 4)
        groups = (np.arange(a.shape[0])[:, None, None] + where['first_ray']) * W + np.arange(W)[None, :, None]
        result = compare_tol(a, b, True, groups, *self._verify_tolerances)
        if result['first'] is not None:
            ray, wave, comp = result['first']
            where = dict(where, ray=where['first_ray'] + ray, wavelength=wave, component=comp)
        self.verify_result('verify_rays', result, where)

    def slim2_verify_proj(self, chunks, where):
        """Moment x wavelength (and separately flux x wavelength), across ALL chunk cells.
        Retain host projection snapshots until all chunks finish so S_g is global.
        """
        for name, ai, bi in (('moments', 2, 4), ('flux', 3, 5)):
            pieces = []
            for chunk in chunks:
                a, b = chunk[ai], chunk[bi]
                groups = np.arange(np.prod(b.shape[1:])).reshape((1, *b.shape[1:]))
                pieces.append((a, b, True, groups))
            result = compare_chunks(pieces, *self._verify_tolerances, details=False, stage_size=VPROD_VERIFY_STAGE)
            info = dict(where, quantity=name)
            if result['first'] is not None:
                index = result['first'][0]
                for chunk in chunks:
                    b = chunk[bi]
                    if index < b.size:
                        pos = np.unravel_index(index, b.shape)
                        info.update(
                            chunk_cells=[chunk[0], chunk[1]],
                            cell=chunk[0] + int(pos[0]),
                            slot=[int(x) for x in pos[1:]],
                        )
                        break
                    index -= b.size
            self.verify_result('verify_proj', result, info)
