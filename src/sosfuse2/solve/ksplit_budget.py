"""Fit KSPLIT memory to whole cells, before allocating any device buffers.

backends.vram_budget supplies the byte counts. Here we choose a partition,
storage location and rebuild policy per bundle, then account for all bundles
of one state together. Waiting, fallback and allocations belong to ksplit.py.
"""

import itertools
import os

import numpy as np

from ..atmosphere.components import column_record_bytes
from ..backends import vram_budget
from ..backends.sh_layout import source_size

VPROD_VERIFY_STAGE = 16 << 20  # floats per comparison piece
# Prefer stored plans. Within each policy prefer device-resident corner records.
_POLICIES = ((True, 'device'), (True, 'host'), (False, 'device'), (False, 'host'))


def point_offsets(context, bundle):
    """Cumulative ray and sample counts at every cell boundary, including the end."""
    cells = bundle.arrays['cell_off']
    rays = np.asarray(context.host(cells), 'i8')
    edges = np.asarray(context.host(bundle.arrays['edge_off'][cells]), 'i8')
    return rays, (edges - rays) * bundle.nq


def source_bytes(state):
    return len(state.geo.h) * len(state.geo.chi) * source_size(state) * state.W * 4


def aerosol_limit(waves):
    text = os.environ.get('SOSFUSE2_KSPLIT_AERO_MB', '').strip()
    return vram_budget.aerosol_cap(text, waves) if text else None


def bundle_cost(context, state, bundle, phase):
    """Include the columns, phase outputs, split scratch and combined SH sidecar."""
    co, pcum = point_offsets(context, bundle)
    points = int(pcum[-1])
    copies = 2 if context.config().c3_fw15 else 1
    grid_cells = len(state.geo.h) * len(state.geo.chi)
    fixed = vram_budget.bundle_fixed_items(
        column_record_bytes(points),
        bundle.cells,
        phase,
        copies,
        grid_cells,
        context.K,
        state.W,
    )
    return dict(bundle=bundle, co=co, pcum=pcum, points=points, fixed=fixed)


def cell_chunks(points, cap):
    """Greedy contiguous spans of whole cells. Empty cells can share either neighbor's span."""
    chunks = []
    start = 0
    while start + 1 < len(points):
        end = int(np.searchsorted(points, points[start] + cap, side='right')) - 1
        if end <= start:
            count = int(points[start + 1] - points[start])
            raise MemoryError(f'E_KSPLIT_MEMORY: cell {start} has {count} points > shared aerosol chunk {cap}')
        chunks.append((start, end))
        start = end
    return chunks


def _grow(plan, upper, try_cap):
    """Probe larger point caps. Only keep partitions that fit the measured budget."""
    lower = plan['cap']
    while lower < upper:
        mid = (lower + upper + 1) // 2
        candidate = try_cap(mid)
        if candidate is None:
            upper = mid - 1
        else:
            lower = mid
            plan = candidate
    return plan


class VisitorBudget:
    """Size one bundle. Stored plans are built before the shared aerosol buffer exists.

    Rebuilt plans need their workspace during transport. Host-resident records
    need only a chunk-sized device staging area. Ray and point maxima can occur
    in different chunks, so both are measured on each trial partition.
    """

    def __init__(self, context, co, pcum, points, waves, fixed, free, field_bytes, env_cap):
        self.co = co
        self.pcum = pcum
        self.points = points
        self.waves = waves
        self.modes = context.K
        self.mode = getattr(context, 'ksplit_mode', 2)
        self.verify = context.ksplit_verify
        self.fixed = fixed
        self.reserve = vram_budget.ksplit_reserve(2, free, field_bytes).total()
        self.budget = free - self.reserve
        self.limit = env_cap
        self.largest_cell = int(np.diff(pcum).max()) if len(pcum) > 1 else 1

    def _plan(self, store, resident, cap):
        if cap < self.largest_cell:
            return None
        spans = cell_chunks(self.pcum, cap)
        pmax = max(int(self.pcum[b] - self.pcum[a]) for a, b in spans)
        rmax = max(int(self.co[b] - self.co[a]) for a, b in spans)
        cost = vram_budget.vprod_option(
            self.fixed,
            self.points,
            pmax,
            rmax,
            self.waves,
            self.modes,
            self.mode,
            store,
            resident,
            self.verify,
            VPROD_VERIFY_STAGE * 4,
        )
        return dict(
            **cost,
            chunks=spans,
            pmax=pmax,
            rmax=rmax,
            cap=cap,
            store=store,
            resident=resident,
            budget=int(self.budget),
            reserve=int(self.reserve),
            store_allowed=cost['store_bytes'],
        )

    def _minimum_cap(self, store):
        if self.limit is not None:
            return self.limit
        # For stored plans start at a target of 64 chunks. Cell boundaries may require more.
        if store:
            return max(self.largest_cell, -(-self.points // 64))
        return self.largest_cell

    def select(self, *, minimum=False, option=None):
        if option is not None:
            return self._plan(*option)
        if self.limit is not None and self.limit < self.largest_cell:
            if minimum:
                return dict(error='no whole cell fits the requested aerosol cap')
            return dict(
                error=f'cell with {self.largest_cell} points > aerosol chunk {self.limit} (SOSFUSE2_KSPLIT_AERO_MB)'
            )

        trials = []
        for store, resident in _POLICIES:
            plan = self._plan(store, resident, self._minimum_cap(store))
            trials.append(plan)
            if minimum or plan['peak'] > self.budget:
                continue
            if self.limit is None:
                plan = self._grow_bundle(plan)
            # Without a state-wide preflight, stored plans may use the remaining room.
            if store:
                plan['store_allowed'] = int(self.budget - (plan['peak'] - plan['store_bytes']))
            return plan
        if minimum:
            return dict(options=trials)
        peaks = [(p['store'], p['resident'], round(p['peak'] / 1e9, 2)) for p in trials]
        return dict(error=f'no option fits {self.budget / 1e9:.2f} GB (peaks {peaks})')

    def _grow_bundle(self, plan):
        def try_cap(cap):
            candidate = self._plan(plan['store'], plan['resident'], cap)
            return candidate if candidate['peak'] <= self.budget else None

        return _grow(plan, self.points, try_cap)


def vprod_budget(context, co, pcum, points, W, fixed, free, field_bytes, env_cap, *, minimum=False, option=None):
    """Choose a whole-cell partition and the placement of its visitor records."""
    sizing = VisitorBudget(context, co, pcum, points, W, fixed, free, field_bytes, env_cap)
    return sizing.select(minimum=minimum, option=option)

class StateBudget:
    """Both bundles keep records, but only one builds plans or runs at a time."""

    def __init__(self, context, state, bundles):
        self.context = context
        self.mode = context.ksplit_mode
        self.waves = state.W
        self.field_bytes = source_bytes(state)
        self.limit = aerosol_limit(state.W)
        self.rows = [bundle_cost(context, state, bundle, phase) for bundle, phase in bundles]

    def _bundle_plan(self, row, free, **options):
        return vprod_budget(
            self.context,
            row['co'],
            row['pcum'],
            row['points'],
            self.waves,
            row['fixed'].total(),
            free,
            self.field_bytes,
            self.limit,
            **options,
        )

    def _minimum(self, solo):
        if self.mode == 1:
            cap = self.limit or vram_budget.aerosol_cap(1024, self.waves)
            return vram_budget.split_peak_items(self.rows, cap, self.waves), []

        choices = []
        for row in self.rows:
            result = self._bundle_plan(row, solo, minimum=True)
            if result.get('error'):
                raise MemoryError('E_KSPLIT_MEMORY: ' + result['error'])
            choices.append(result['options'])
        combinations = [
            (combo, vram_budget.state_peak_items(self.rows, combo)) for combo in itertools.product(*choices)
        ]
        minimum = min((items for _, items in combinations), key=lambda items: items.total())
        return minimum, combinations

    def _grow_one(self, plans, index, live, budget):
        row = self.rows[index]
        plan = plans[index]

        def try_cap(cap):
            option = plan['store'], plan['resident'], cap
            candidate = self._bundle_plan(row, live, option=option)
            trial = plans.copy()
            trial[index] = candidate
            peak = vram_budget.state_peak_items(self.rows, trial)
            return candidate if peak.total() <= budget else None

        return _grow(plan, row['points'], try_cap)

    def evaluate(self, live, others):
        """Return a decision and optional plans, or None while other states are in the way."""
        # Other states' measured allocations count only toward what this state could fit alone.
        solo = live + others
        reserve = vram_budget.ksplit_reserve(self.mode, solo, self.field_bytes)
        budget = solo - reserve.total()
        live_budget = live - vram_budget.ksplit_reserve(self.mode, live, self.field_bytes).total()
        minimum, combinations = self._minimum(solo)
        peak = minimum.total()
        decision = dict(
            requested=self.mode,
            effective=self.mode,
            peak=int(peak),
            budget=int(budget),
            free=int(live),
            solo_free=int(solo),
            items=dict(peak=dict(minimum), reserve=dict(reserve)),
            points=sum(row['points'] for row in self.rows),
            reason='fits',
        )
        if peak > budget:
            decision.update(effective=0, reason='state_minimum_exceeds_solo_budget')
            return decision, None
        if peak > live_budget:
            return None
        if self.mode == 1:
            return decision, None

        # Preserve policy preference while sizing both bundles together. Each proposed
        # increase must fit beside the retained records and plans of the other bundle.
        plans = list(next(c for c, items in combinations if items.total() <= live_budget))
        if self.limit is None:
            for index in range(len(plans)):
                plans[index] = self._grow_one(plans, index, live, live_budget)
        planned = vram_budget.state_peak_items(self.rows, plans)
        decision['items']['planned_peak'] = dict(planned)
        decision['planned_peak'] = planned.total()
        return decision, plans
