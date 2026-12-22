"""Execute one visitor-based split transport pass.

Mode 2 contracts one visitor plan per cell span and runs the cell consumer.
Mode 3 uses the same producer, then integrates rays and projects their radiance
in phase zero. Optional verification replays whole cells through the general
kernels and restores the production aerosol values before the consumer runs.
"""

import json
import time

import numpy as np

from . import launch_budget
from ..backends.flags import MOMENTS
from ..backends.vram_budget import aero_w
from .ksplit import VPROD_THREADS, VPROD_SENTINEL, VPROD_VERIFY_WINDOW as VPROD_VERIFY_WINDOW
from .transport_arguments import CellSpan

def verification_windows(points, chunks, max_points):
    """Partition each chunk at cell boundaries. An oversized cell needs one window of its own."""
    windows = []
    for start, stop in chunks:
        spans = []
        while start < stop:
            limit = np.searchsorted(points, points[start] + max_points, side='right') - 1
            end = min(stop, max(start + 1, int(limit)))
            spans.append((start, end))
            start = end
        windows.append(spans)
    return windows


class _ChunkTiming:
    """Keep events and scalar counts until the final synchronization. Plans can be released sooner."""

    def __init__(self, xp, index, span):
        names = ('plan', 'basis', 'produce', 'produced', 'consume', 'rays', 'integrated', 'project', 'end')
        self.events = {name: xp.cuda.Event() for name in names}
        self.checks = []
        self.fields = dict(chunk=index, cells=[int(span.start), int(span.stop)], points=span.points)

    def mark(self, name):
        self.events[name].record()

    def summary(self, xp, phase, iteration, verify, split_rays):
        def ms(start, end):
            return float(xp.cuda.get_elapsed_time(self.events[start], self.events[end]))

        row = dict(
            event='vprod_chunk',
            phase=int(phase),
            iteration=iteration,
            **self.fields,
            plan_ms=ms('plan', 'basis'),
            y_ms=ms('basis', 'produce'),
            vprod_ms=ms('produce', 'produced'),
            slim_ms=ms('consume', 'end'),
        )
        if verify:
            row['prod_ms'] = sum(float(xp.cuda.get_elapsed_time(a, b)) for a, b in self.checks)
        if split_rays:
            # Exclude the verification ray dump and comparisons from the consumer time.
            row.update(cons_ms=ms('rays', 'integrated'), proj_ms=ms('project', 'end'))
            row['slim_ms'] = row['cons_ms'] + row['proj_ms']
        return row


class VisitorPass:
    """Own pass-wide buffers. Chunk-local records, plans and basis rows live in _run_chunk."""

    def __init__(self, split, launch, bundle, boundary):
        self.split, self.launch = split, launch
        self.bundle, self.boundary = bundle, boundary
        self.xp, self.kb = split.context.xp, launch.kb
        self.phase, self.width = launch.phase, launch.W
        self.nh, self.nc = int(launch.args['nh']), int(launch.args['nc'])
        self.aerosol = split.ksplit_aero
        self.words = 4 * aero_w(self.width)
        self.verify = split.context.ksplit_verify
        self.split_rays = split.context.ksplit_mode == 3 and self.phase == MOMENTS
        self.ray_work = None
        if self.split_rays and launch.cum is not None:
            self.ray_work = launch_budget.ray_work(bundle, split.context.xp, split.context.host, split.context.work_edges)
        self.raws = dict(launch.raws)
        self.basis_kernel, self.producer = split.vprod_kernels(self.width, self.phase, boundary)
        if profile := getattr(split.context.budget, 'profile_entry', None):
            self.basis_kernel = profile('sos_vprod_y', self.basis_kernel)
        split.vprod_fit(self.kb, bundle, self.aerosol.size // self.words, self.phase, self.nh, self.nc)
        self.points, self.offsets = self.kb['pcum'], self.kb['co']
        self.chunks = self.kb['chunks']
        self.kb['iteration'] += 1
        self.iteration = self.kb['iteration']
        self.used_max = self.pool_max = 0
        self.radiance = self.dump = None
        self.projection_checks = []

    def run(self, window_bytes):
        if self.verify:
            self._prepare_snapshot(window_bytes)
        timings = []
        try:
            for index, (start, stop) in enumerate(self.chunks):
                span = CellSpan.from_offsets(start, stop, self.offsets, self.points)
                timings.append(self._run_chunk(index, span))
            if self.projection_checks:
                self.split.slim2_verify_proj(
                    self.projection_checks, dict(phase=int(self.phase), iteration=self.iteration)
                )
        finally:
            self.kb.pop('dump', None)
        self._report(timings)

    def _prepare_snapshot(self, window_bytes):
        split = self.split
        transport = split.context.transport_settings
        split._verify_tolerances = transport.verify_rtol, transport.verify_atol
        self.windows = verification_windows(self.points, self.chunks, max(1, window_bytes // (4 * self.words)))
        largest = max((int(self.points[b] - self.points[a]) for spans in self.windows for a, b in spans), default=0)
        need = largest * self.words
        if getattr(split, '_vprod_snap', None) is None or split._vprod_snap.size < need:
            import cupyx

            split._vprod_snap = None
            split._vprod_snap = cupyx.empty_pinned((need,), dtype=np.float32)

    def _run_chunk(self, index, span):
        self.kb['hdr64'][2:3].fill(span.point)
        timing = _ChunkTiming(self.xp, index, span)
        if self.verify:
            self.aerosol[: span.points * self.words].view(self.xp.uint32).fill(VPROD_SENTINEL)
        wall = time.perf_counter()
        timing.mark('plan')
        records = self.split.visitor_plans.c0cp(self.kb, span.point, span.points)
        self._dump_plan_inputs(index, span, records)
        plan, stored = self.split.visitor_plans.plan(self.kb, index, self.bundle, records, self.nh, self.nc)
        timing.mark('basis')
        basis = self._basis(span)
        timing.mark('produce')
        timing.fields.update(
            plan_wall_s=time.perf_counter() - wall,
            stored=bool(stored),
            rays=plan['nray'],
            records=plan['nrec'],
            visitors=plan['nvis'],
            blocks=plan['nblk'],
        )
        free, total = self.xp.cuda.runtime.memGetInfo()
        self.used_max = max(self.used_max, int(total) - int(free))
        self.pool_max = max(self.pool_max, int(self.xp.get_default_memory_pool().total_bytes()))
        self._produce(plan, records, basis)
        timing.mark('produced')
        if self.verify:
            self._verify_producer(index, span, records, timing)
        timing.mark('consume')
        if self.split_rays:
            self._integrate_rays(index, span, basis, timing)
        else:
            self.split.ksplit_cells(self.launch, self.launch.kind + '_slim', self.raws['_slim'], span.start, span.stop)
            timing.mark('end')
        self.launch.metrics.finish_chunk(span.cells)
        return timing

    def _dump_plan_inputs(self, index, span, records):
        path = self.split.context.diagnostics.vprod_dump
        if path and self.phase == MOMENTS and self.iteration == 1 and index == 0:
            edges = self.bundle.arrays['edge_off'][span.ray : span.ray + span.rays + 1]
            np.savez(
                path,
                c0cp=self.split.context.host(records),
                eo=self.split.context.host(edges),
                base=span.point,
                r0=span.ray,
                nq=int(self.bundle.nq),
                nh=self.nh,
                nc=self.nc,
            )

    def _basis(self, span):
        basis = self.xp.empty((max(span.rays, 1), self.split.context.K), 'f4')
        if span.rays:
            a = self.launch.args
            warps = VPROD_THREADS // 32
            self.basis_kernel(
                (-(-span.rays // warps),),
                (VPROD_THREADS,),
                (np.int32(span.rays), a['dirs'].reshape(-1)[3 * span.ray :], a['aa'], a['bb'], a['dd'], basis),
            )
        return basis

    def _produce(self, plan, records, basis):
        launch, split = self.launch, self.split
        kind = launch.kind + '_vprod'
        a = launch.args
        blocks = plan['nblk']
        work = plan['bcum'] if launch.cum is not None else None
        start = 0
        while start < blocks:
            stop = split.context.budget.budget_end(kind, start, blocks, None, work, initial=blocks) if work is not None else blocks
            args = (
                plan['blk'][3 * start :],
                plan['vis_rbeg'],
                plan['vis_ray'],
                plan['slot'],
                records,
                basis,
                a['src_sh'],
                a['hr'],
                a['ha'],
                a['st_density'],
                a['nh'],
                a['nc'],
                self.aerosol,
            )
            seconds = split.context.budget.timed_launch(
                kind, self.producer, (stop - start,), (VPROD_THREADS,), args, 0, stop - start, work, start, stop
            )
            launch.metrics.charge(seconds)
            start = stop

    def _verify_producer(self, index, span, records, timing):
        split, launch = self.split, self.launch
        valid = np.asarray(split.context.host(records)).reshape(-1, 2)[:, 0] >= 0
        where = dict(
            phase=int(self.phase),
            iteration=self.iteration,
            chunk=index,
            base=span.point,
            points=span.points,
            cells=[span.start, span.stop],
        )
        for start, stop in self.windows[index]:
            lo = self.words * int(self.points[start] - span.point)
            hi = self.words * int(self.points[stop] - span.point)
            window = self.aerosol[lo:hi]
            saved = split._vprod_snap[: hi - lo]
            window.get(out=saved)
            window.view(self.xp.uint32).fill(VPROD_SENTINEL)
            begin, end = self.xp.cuda.Event(), self.xp.cuda.Event()
            begin.record()
            split.ksplit_cells(launch, launch.kind + '_prod', self.raws['_prod'], start, stop)
            end.record()
            timing.checks.append((begin, end))
            split.vprod_verify(lo, hi, self.width, dict(where, window=[int(start), int(stop)]), valid, self.points)
            window.set(saved)
        event = dict(event='verify', ok=True, words=span.points * self.words, windows=len(self.windows[index]), **where)
        print('KSPLIT ' + json.dumps(event), flush=True)

    def _project_reference(self, span):
        """Replay the cell consumer with SLIM_RAYDUMP before measuring the ray consumer."""
        launch = self.launch
        words = span.rays * 4 * self.width
        self.radiance[:words].view(self.xp.uint32).fill(VPROD_SENTINEL)
        self.dump[:words].view(self.xp.uint32).fill(VPROD_SENTINEL)
        launch.moments[span.start : span.stop].fill(np.nan)
        launch.flux[span.start : span.stop].fill(np.nan)
        self.kb['dump'] = self.dump
        self.kb['hdr64'][5:6].fill(span.ray)
        raw = self.split.context.raw_kernel(self.width, 0, self.phase, self.boundary, variant='slimdump')
        self.split.ksplit_cells(launch, launch.kind + '_slimdump', raw, span.start, span.stop)
        return launch.moments[span.start : span.stop].copy(), launch.flux[span.start : span.stop].copy()

    def _integrate_rays(self, index, span, basis, timing):
        split, launch = self.split, self.launch
        if self.radiance is None:
            rays = max(int(self.offsets[b] - self.offsets[a]) for a, b in self.chunks)
            self.radiance = self.xp.empty(max(rays, 1) * 4 * self.width, 'f4')
            if self.verify:
                self.dump = self.xp.empty_like(self.radiance)
        if self.verify:
            reference = self._project_reference(span)
        timing.mark('rays')
        previous = launch.metrics.report['gpu_seconds']
        split.slim_rays(launch, self.boundary, span.start, span.stop, self.radiance, self.ray_work)
        timing.mark('integrated')
        where = dict(phase=int(self.phase), iteration=self.iteration, chunk=index)
        path = split.context.diagnostics.wf_dump
        if path and self.iteration in (1, 2) and index == 0:
            tag = f'chunk0_it{self.iteration}_{id(split) & 0xFFFF:04x}'
            split.wf_dump(
                path,
                tag,
                self.kb,
                launch.args,
                self.width,
                self.boundary,
                span,
                self.radiance,
                launch.metrics.report['gpu_seconds'] - previous,
                dict(where, kind=launch.kind),
            )
        if self.verify:
            split.slim2_verify_rays(
                self.radiance, self.dump, span.rays * 4 * self.width, self.width, dict(where, first_ray=span.ray)
            )
        timing.mark('project')
        if self.verify:
            launch.moments[span.start : span.stop].fill(np.nan)
            launch.flux[span.start : span.stop].fill(np.nan)
        split.slim_proj(launch, self.boundary, span.start, span.stop, basis, self.radiance)
        timing.mark('end')
        if self.verify:
            actual = launch.moments[span.start : span.stop], launch.flux[span.start : span.stop]
            self.projection_checks.append((span.start, span.stop, *(split.context.host(x) for x in (*actual, *reference))))

    def _report(self, timings):
        if timings:
            timings[-1].events['end'].synchronize()
        totals = dict(
            plan_ms=0.0, y_ms=0.0, vprod_ms=0.0, slim_ms=0.0, cons_ms=0.0, proj_ms=0.0, prod_ms=0.0, plan_wall_s=0.0
        )
        for timing in timings:
            row = timing.summary(self.xp, self.phase, self.iteration, self.verify, self.split_rays)
            for key in totals:
                totals[key] += row.get(key, 0.0)
            print('KSPLIT ' + json.dumps(row), flush=True)
        kb = self.kb
        report = dict(
            event='vprod_launch',
            phase=int(self.phase),
            iteration=self.iteration,
            chunks=len(timings),
            verify=bool(self.verify),
            resident=kb['resident'],
            store=bool(kb['store']),
            stored_plans=len(kb['plans']),
            stored_bytes=int(kb['stored_bytes']),
            aero_bytes=int(self.aerosol.nbytes),
            device_used_bytes_sampled=self.used_max,
            pool_total_bytes_sampled=self.pool_max,
            **totals,
        )
        print('KSPLIT ' + json.dumps(report), flush=True)
