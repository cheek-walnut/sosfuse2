"""Launch sizing under the time budget of the device profile.

A launch is one RawKernel call or one timed group of calls. The device profile (backends/device_profile.py) gives a
budget and a target in seconds per launch, and the functions here turn them into chunk boundaries over a cumulative
work array. The module-level helpers bound a chunk by static work rates before anything was measured.
LaunchBudgetMixin holds the Kernel methods: the profile and launch mode, the work proxies, the prediction from recent
launches (predict_seconds, next_chunk_end), the timed launch and the ranges of table work. The mixin reads self.xp
and self.host and calls self.budget_end (solve/ksplit.py). The prediction and the chunk boundaries are host
arithmetic and run without a device.
Run after editing: python -m pytest -q src/sosfuse2/tests/test_launch_split.py src/sosfuse2/tests/test_launch_helpers.py
"""

import math
import os
import time

import numpy as np


def _budget_seconds(profile):
    from .source_solver import Kernel  # read at call time, as before the split: source_solver imports this module

    return Kernel.PREDICT_CAP * (profile['launch_budget_seconds'] or 30.0)


def _work_seconds(profile):
    return min(profile['launch_target_seconds'] or float('inf'), _budget_seconds(profile))


TABLE_WORK_RATE = 1 << 29


FIRST_RAY_SPAN_CAP = 2_000_000


def _first_ray_spans(cell_off, cap=FIRST_RAY_SPAN_CAP):
    """Partition cells into contiguous spans of at most [cap] rays to bound ray_rads VRAM."""
    ncell = len(cell_off) - 1
    spans = []
    c0 = 0
    while c0 < ncell:
        target = int(cell_off[c0]) + cap
        c1 = int(np.searchsorted(cell_off, target, side='right')) - 1
        c1 = min(ncell, max(c0 + 1, c1))
        spans.append((c0, c1))
        c0 = c1
    return spans


def _bounded_end(work, a, end, cost, rate, profile, *, kernel=None, kind=None):
    """Limit even a cold probe by work. A single indivisible unit must fit the hard budget."""
    unit_rate = rate / max(1, cost)
    target = _work_seconds(profile)
    room = unit_rate * target
    span = work[end] - work[a]
    if span <= room:
        return end
    hard = unit_rate * _budget_seconds(profile)
    if work[a + 1] - work[a] > hard:
        raise RuntimeError(f'E_LAUNCH_BUDGET: work of unit {a} exceeds the pre-launch cap')
    # A measured fast kernel may use up to the static hard work limit only
    # when its conservative CUDA-event prediction still meets the split target.
    if kernel is not None:
        prediction = kernel.predict_seconds(kind, span)
        if prediction is not None and prediction <= target:
            room = hard
    if span <= room:
        return end
    return max(a + 1, int(np.searchsorted(work, work[a] + room, side='right')) - 1)


class LaunchBudgetMixin:
    """Launch sizing methods of source_solver.Kernel (see the module docstring)."""

    def launch_cells(self):
        text = os.environ.get('SOSFUSE2_LAUNCH_CELLS', '').strip()
        if not text:
            return 0
        if not text.isdigit():
            raise ValueError('E_LAUNCH_CELLS: SOSFUSE2_LAUNCH_CELLS must be a non-negative integer')
        return int(text)

    def device(self):
        """(name, profile, reason) from backends/configs/devices.json, read once per Kernel (device_profile.py)."""
        if getattr(self, '_device', None) is None:
            from ..backends.device_profile import select, cuda_device_name

            self._device = select(cuda_device_name(self.xp) if self.xp is not np else None)
            self.launch_log = dict(
                profile=self._device[0],
                reason=self._device[2],
                budget_seconds=self._device[1]['launch_budget_seconds'],
                target_seconds=self._device[1]['launch_target_seconds'],
                launches=0,
                gpu_seconds=0.0,
                max_seconds=0.0,
                by_kind={},
            )
        return self._device

    def launch_mode(self, ncell):
        """('single', ncell) | ('fixed', cells) | ('adaptive', None). SOSFUSE2_LAUNCH_CELLS keeps the old fixed split."""
        name, p, _ = self.device()
        fixed = p['launch_cells_fixed']
        if p.get('requires_split') and ncell > 1:
            # split profile: never a whole-grid launch; SOSFUSE2_LAUNCH_CELLS is only an upper bound under the predictive cap.
            if fixed:
                return 'fixed', min(fixed, ncell)
            if p['launch_target_seconds']:
                return 'adaptive', None
            raise RuntimeError(
                f'E_LAUNCH_BUDGET_CONFIG: the {name} profile requires split launches; set '
                'SOSFUSE2_LAUNCH_TARGET_SECONDS > 0 (or unset it) or SOSFUSE2_LAUNCH_CELLS. Not launched.'
            )
        if fixed is not None:
            return ('fixed', fixed) if 0 < fixed < ncell else ('single', ncell)
        if p['launch_target_seconds']:
            return 'adaptive', None
        return 'single', ncell

    def cell_work(self, bundle):
        """Host cumulative work proxy over cells (edges of the cell's rays), cached on the Bundle."""
        cum = getattr(bundle, 'cell_work_cum', None)
        if cum is None:
            co = bundle.arrays['cell_off']
            eo = bundle.arrays['edge_off']
            e = np.asarray(self.host(eo[co]), 'i8')
            cum = np.r_[0, np.cumsum(np.maximum(np.diff(e), 1))].astype('f8')
            bundle.cell_work_cum = cum
        return cum

    def ray_work(self, bundle):
        """Host cumulative work proxy over the bundle's rays (edges + 1 per ray), cached on the Bundle."""
        cum = getattr(bundle, 'ray_work_cum', None)
        if cum is None:
            co = self.host(bundle.arrays['cell_off'])
            r0, r1 = int(co[0]), int(co[-1])
            e = np.asarray(self.host(bundle.arrays['edge_off'][r0 : r1 + 1]), 'i8')
            cum = (e - e[0]).astype('f8') + np.arange(r1 - r0 + 1, dtype='f8')
            bundle.ray_work_cum = cum
        return cum

    PREDICT_MARGIN = 1.3  # predicted launch seconds are inflated by this before any comparison
    PREDICT_CAP = 0.8  # of launch_budget_seconds: a chunk predicted above it is halved, never launched
    PROBE_DIVISOR = 4  # first chunk of a kernel kind = initial size / 4 (nothing measured yet)

    def predict_seconds(self, kind, work):
        """Conservative launch time for [work] from this kind's recent (work, seconds): an affine fit
        t = L + r*w (L = per-launch latency floor, r = seconds per unit of work),
        times PREDICT_MARGIN. With chunks of one size only, L is taken as 0.8 of the fastest launch."""
        obs = self.__dict__.get('_launch_obs', {}).get(kind)
        if not obs:
            return None
        w = np.array([o[0] for o in obs], 'f8')
        t = np.array([o[1] for o in obs], 'f8')
        fit = None
        if len(obs) >= 2 and w.max() > 1.5 * w.min():
            (L, r), *_ = np.linalg.lstsq(np.vstack([np.ones_like(w), w]).T, t, rcond=None)
            if r > 0 and L >= 0:
                fit = (L, max(r, float(np.max((t - L) / w))))  # slope never below any single observation's
        if fit is None:
            L = 0.8 * float(t.min())
            fit = (L, float(np.max((t - L) / w)))
        return self.PREDICT_MARGIN * (fit[0] + fit[1] * float(work))

    def next_chunk_end(self, kind, c0, n, step, cum, initial=None):
        """Fixed: c0+step. Adaptive (cells, or rays for ray-range launches): the largest chunk whose predicted time
        (predict_seconds) fits the profile target, at most 1.5x the previous chunk; the first chunk of a kind is a
        probe (initial/PROBE_DIVISOR). Before returning, a chunk predicted above PREDICT_CAP of the budget is halved
        down to one unit; if even one unit is predicted above it, E_LAUNCH_BUDGET is raised before launching
        (the earlier size floor could exceed the 5 s budget). Blocks/rays are independent, so
        the split never changes the numbers."""
        if (
            cum is None
        ):  # no launch budget (cuda profile): fixed step, or the whole rest when the caller has none (KSPLIT=3 projection)
            return n if step is None else min(n, c0 + step)
        _, p, _ = self.device()
        initial = max(1, int(initial or p['launch_cells_initial'] or 1))
        obs = self.__dict__.setdefault('_launch_obs', {}).get(kind)
        if not obs:
            c1 = min(n, c0 + max(1, initial // self.PROBE_DIVISOR), c0 + step if step else n)
        else:
            last = obs[-1][2]
            hi = min(
                n, c0 + max(int(1.5 * last), last + 1), c0 + step if step else n
            )  # a fixed step is an upper bound here
            target = p['launch_target_seconds'] or self.PREDICT_CAP * (p['launch_budget_seconds'] or 0) or float('inf')
            lo, best = c0 + 1, c0 + 1
            while lo <= hi:  # largest c1 in (c0, hi] whose prediction fits the target (monotone in work)
                mid = (lo + hi) // 2
                if self.predict_seconds(kind, cum[mid] - cum[c0]) <= target:
                    best, lo = mid, mid + 1
                else:
                    hi = mid - 1
            c1 = best
        budget = p['launch_budget_seconds']
        if budget and obs:
            cap = self.PREDICT_CAP * budget
            while c1 > c0 + 1 and self.predict_seconds(kind, cum[c1] - cum[c0]) > cap:
                c1 = c0 + (c1 - c0) // 2
            predicted = self.predict_seconds(kind, cum[c1] - cum[c0])
            if predicted > cap:
                raise RuntimeError(
                    f'E_LAUNCH_BUDGET: predicted {predicted:.3f}s > {cap:.3f}s for one unit of {kind} '
                    f'(unit {c0}); not launched'
                )
        return c1

    def timed_launch(self, kind, raw, grid, block, args, shared, units, cum=None, c0=0, c1=None):
        """One RawKernel launch timed by CUDA events; post-launch budget check (detects, never preempts)."""
        xp = self.xp
        _, p, _ = self.device()
        if not p['launch_budget_seconds'] and cum is None:
            # No budget and nothing to adapt (mac profile, host test doubles): launch exactly as before.
            raw(grid, block, args, shared_mem=shared)
            self.launch_log['launches'] += 1
            return 0.0
        begin, end = xp.cuda.Event(), xp.cuda.Event()
        begin.record()
        raw(grid, block, args, shared_mem=shared)
        end.record()
        end.synchronize()
        seconds = float(xp.cuda.get_elapsed_time(begin, end) / 1000.0)
        if not math.isfinite(seconds) or seconds < 0:
            raise RuntimeError('E_LAUNCH_EVENT: invalid CUDA event duration')
        log = self.launch_log
        k = log['by_kind'].setdefault(kind, dict(launches=0, gpu_seconds=0.0, max_seconds=0.0, max_units=0))
        k['launches'] += 1
        k['gpu_seconds'] += seconds
        k['max_seconds'] = max(k['max_seconds'], seconds)
        k['max_units'] = max(k['max_units'], int(units))
        log['launches'] += 1
        log['gpu_seconds'] += seconds
        log['max_seconds'] = max(log['max_seconds'], seconds)
        if cum is not None and c1 is not None and c1 > c0:
            work = max(float(cum[c1] - cum[c0]), 1.0)
            predicted = self.predict_seconds(kind, work)
            obs = self.__dict__.setdefault('_launch_obs', {}).setdefault(kind, [])
            obs.append((work, seconds, int(c1 - c0)))
            del obs[:-12]
            print(
                f'LAUNCH_CHUNK {kind} {c0}:{c1} {seconds:.3f}s predicted='
                f'{"none" if predicted is None else format(predicted, ".3f")}',
                flush=True,
            )
        budget = p['launch_budget_seconds']
        if budget and seconds > budget:
            raise RuntimeError(
                f'E_LAUNCH_BUDGET: {seconds:.3f}s > {budget:.3f}s ({log["profile"]} profile); kind={kind} '
                f'units={c0}:{c0 + units}; no further launches issued; this launch already completed'
            )
        if p['launch_pause_ms']:
            time.sleep(p['launch_pause_ms'] / 1000.0)
        return seconds

    def table_ranges(self, name, a, end, work, *, max_span=None):
        # Count scalar quadrature/SH operations before the first observation,
        # including pages with just one very expensive owner.
        profile = self.device()[1]
        step = profile['launch_cells_fixed'] or max_span
        if max_span is not None:
            step = min(step, max_span)
        while a < end:
            limit = _bounded_end(work, a, end, 1, TABLE_WORK_RATE, profile)
            b = self.budget_end(name, a, limit, step, work)
            yield a, b
            a = b
