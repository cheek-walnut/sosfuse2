"""Launch sizing under the time budget of the device profile.

A launch is one RawKernel call or one timed group of calls. The device profile (backends/device_profile.py) gives a
budget and a target in seconds per launch, and the functions here turn them into chunk boundaries over a cumulative
work array. The module-level helpers bound a chunk by static work rates before anything was measured.
LaunchBudgetMixin holds the Kernel methods: the profile and launch mode, the work proxies, the prediction from recent
launches (predict_seconds, next_chunk_end), the cells that run side by side (side_by_side_end), the timed launch
and the ranges of table work. The mixin reads self.xp
and self.host. The prediction and the chunk boundaries are host
arithmetic and run without a device.
Run after editing: python -m pytest -q src/sosfuse2/tests/test_launch_split.py src/sosfuse2/tests/test_launch_helpers.py
"""

import math
import os
import time

import numpy as np


def _budget_seconds(profile):
    return LaunchBudgetMixin.PREDICT_CAP * (profile['launch_budget_seconds'] or 30.0)


def _work_seconds(profile):
    return min(profile['launch_target_seconds'] or float('inf'), _budget_seconds(profile))


TABLE_WORK_RATE = 1 << 29
# Homogeneous shells (LAYERED_AIR): samples per second assumed before a launch was measured. The device divides every
# stored segment at the shell boundaries, so one cell holds several times the samples of a tabulated profile and a
# launch lasts at least as long as its largest cell takes in one block. The *_RATE values bound the samples of a
# launch on the whole device, the *_BLOCK_RATE values the samples of one cell (E_LAUNCH_BUDGET before any launch).
# One block was measured at 3.9e5 (first order, 49 shells) and 7.3e5 (warm) samples per second; the block rates below
# are lower. First-order work counts a sample 1 + shells / 16 times (layer_first_work): its solar column visits
# every shell, so the first-order rates are in those units (about four per sample at 49 shells).
LAYER_FIRST_RATE = 1 << 26
LAYER_FIRST_BLOCK_RATE = 1 << 20
LAYER_WARM_RATE = 1 << 24
LAYER_WARM_BLOCK_RATE = 1 << 19
LAYER_CHUNK_RAYS = 1 << 16


# E_LAUNCH_BUDGET of layer_block_cap: the samples of one cell exceed the pre-launch cap. A RuntimeError, so callers that
# catch RuntimeError see it as before.
class CellBudgetError(RuntimeError):
    pass


def layer_block_cap(work, rate, profile, kind, query=False):
    """Refuse, before any launch, a cell whose samples alone exceed the launch budget in one block.

    In an observer query (phase 2) a cell is a group of sightlines: the final outputs and the convergence monitors of
    the iteration both launch phase 2, so the remedy names the work of the cell, not a setting of one caller."""
    largest = float(np.max(np.diff(work), initial=0.0))
    if largest > rate * _budget_seconds(profile):
        remedy = ('use fewer path nodes per sightline or fewer sightlines per cell' if query
                  else 'use fewer incoming directions or path nodes')
        raise CellBudgetError(f'E_LAUNCH_BUDGET: {largest:.3g} samples in one cell of {kind} exceed the pre-launch cap '
                              f'({rate * _budget_seconds(profile):.3g}); {remedy}')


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
        if not (text.isascii() and text.isdigit()):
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
        if self.config().layered:
            self.layer_work_key(bundle)
        cum = getattr(bundle, 'cell_work_cum', None)
        if cum is None:
            co = bundle.arrays['cell_off']
            eo = bundle.arrays['edge_off']
            e = np.asarray(self.host(eo[co]), 'i8')
            cum = np.r_[0, np.cumsum(np.maximum(np.diff(e), 1))].astype('f8')
            if self.config().layered:
                cum = cum + self.layer_pieces(bundle)[0][np.asarray(self.host(co), 'i8') - int(co[0])]
            bundle.cell_work_cum = cum
        return cum

    def ray_work(self, bundle):
        """Host cumulative work proxy over the bundle's rays (edges + 1 per ray), cached on the Bundle."""
        if self.config().layered:
            self.layer_work_key(bundle)
        cum = getattr(bundle, 'ray_work_cum', None)
        if cum is None:
            co = self.host(bundle.arrays['cell_off'])
            r0, r1 = int(co[0]), int(co[-1])
            e = np.asarray(self.host(bundle.arrays['edge_off'][r0 : r1 + 1]), 'i8')
            cum = (e - e[0]).astype('f8') + np.arange(r1 - r0 + 1, dtype='f8')
            if self.config().layered:
                cum = cum + self.layer_pieces(bundle)[0]
            bundle.ray_work_cum = cum
        return cum

    def layer_work_key(self, bundle):
        """Forget the work counts a bundle keeps (cell_work, ray_work, layer_pieces, layer_first_work and the
        samples of transport_launch._transport_geometry) when they were made for other shell boundaries or for a
        state without shells: the same packed rays cross another number of boundaries."""
        key = np.asarray(self.layer_edges_km, 'f8').tobytes()
        if getattr(bundle, '_layer_work_key', None) != key:
            for name in ('_layer_pieces', '_layer_first_work', 'cell_work_cum', 'ray_work_cum', '_fast_vprod_meta'):
                if getattr(bundle, name, None) is not None:
                    setattr(bundle, name, None)
            bundle._layer_work_key = key

    def layer_pieces(self, bundle):
        """Host cumulative counts over the bundle's rays (rays + 1 entries, cached on the Bundle for these
        boundaries) of the cuts the device adds for homogeneous shells: (shell boundary crossings, those plus the
        night-side solar grazing points of first order). FP64 from the host coordinates the upload kept (the FP32
        device copy of a direction along the solar axis has no component across it, which would hide every grazing
        cut), from the device arrays only when a bundle has none; LAYER_CHUNK_RAYS rays at a time, so a full grid
        never expands rays x boundaries at once. The device decides its own cuts in FP32; the counts size launches
        and do not address anything."""
        self.layer_work_key(bundle)
        cached = getattr(bundle, '_layer_pieces', None)
        if cached is None:
            xp, a = self.xp, bundle.arrays
            co = np.asarray(self.host(a['cell_off']), 'i8')
            r0, r1 = int(co[0]), int(co[-1])
            radii = 6371.0 + xp.asarray(self.layer_edges_km, dtype='f8')[None, :]
            cross = np.zeros(r1 - r0 + 1, 'i8')
            solar = np.zeros(r1 - r0 + 1, 'i8')
            host = getattr(bundle, 'host_coordinates', None)
            starts = None if host is None else np.asarray(host['starts'], 'f8')[:, :3]
            for lo in range(r0, r1, LAYER_CHUNK_RAYS):
                hi = min(r1, lo + LAYER_CHUNK_RAYS)
                cell = np.searchsorted(co, np.arange(lo, hi), side='right') - 1
                if host is None:
                    p = a['starts'][xp.asarray(cell)][:, :3].astype('f8')
                    d = a['dirs'][lo:hi].astype('f8')
                else:
                    p = xp.asarray(starts[cell])
                    d = xp.asarray(np.asarray(host['dirs'][lo:hi], 'f8'))
                end = a['edges'][a['edge_off'][lo + 1:hi + 1].astype('i8') - 1, 0:1].astype('f8')

                def inside(t):
                    return (t > 1e-6) & (t < end - 1e-6)

                pd = (p * d).sum(axis=1, keepdims=True)
                disc = pd * pd - (p * p).sum(axis=1, keepdims=True) + radii * radii
                root = xp.sqrt(xp.maximum(disc, 0))
                n = sum(((disc > 0) & inside(t)).sum(axis=1) for t in (-pd - root, -pd + root))
                # Grazing points of the solar ray: both roots without cancellation, as numpy_reference.split_layers.
                aa = (d[:, :2] * d[:, :2]).sum(axis=1, keepdims=True)
                bb = (p[:, :2] * d[:, :2]).sum(axis=1, keepdims=True)
                cc = (p[:, :2] * p[:, :2]).sum(axis=1, keepdims=True) - radii * radii
                disc = bb * bb - aa * cc
                q = -(bb + xp.copysign(xp.sqrt(xp.maximum(disc, 0)), bb))
                roots = (xp.where(q != 0, cc / xp.where(q != 0, q, 1), xp.inf),
                         xp.where(aa > 1e-20, q / xp.maximum(aa, 1e-30), xp.inf))
                m = sum(((disc > 0) & inside(t) & (p[:, 2:3] + t * d[:, 2:3] < 0)).sum(axis=1) for t in roots)
                cross[lo - r0 + 1:hi - r0 + 1] = self.host(n)
                solar[lo - r0 + 1:hi - r0 + 1] = self.host(n + m)
            cached = bundle._layer_pieces = np.cumsum(cross), np.cumsum(solar)
        return cached

    def layer_first_work(self, bundle):
        """(cumulative work per ray, per cell) of first order with homogeneous shells: samples (pieces x nodes, the
        pieces including the solar grazing cuts), each weighted by 1 + shells / 16 for its solar column, which visits
        every shell (LAYER_FIRST_RATE and LAYER_FIRST_BLOCK_RATE are in these units)."""
        self.layer_work_key(bundle)
        cached = getattr(bundle, '_layer_first_work', None)
        if cached is None:
            co = np.asarray(self.host(bundle.arrays['cell_off']), 'i8')
            r0, r1 = int(co[0]), int(co[-1])
            e = np.asarray(self.host(bundle.arrays['edge_off'][r0:r1 + 1]), 'i8')
            pieces = (e - e[0]) - np.arange(r1 - r0 + 1) + self.layer_pieces(bundle)[1]
            rays = pieces.astype('f8') * (int(bundle.nq) * (1 + (len(self.layer_edges_km) - 1) / 16))
            cached = bundle._layer_first_work = rays, rays[co - r0]
        return cached

    def layer_rays(self, bundle):
        """Widen the bundle's per-ray constants for homogeneous shells: [pd, shadow begin, shadow end] gain the
        tangent gap, the shell code and the first length of ray_bundle.layer_paths, computed from the FP64 host
        coordinates the upload kept (ray_bundle.upload_geometry), LAYER_CHUNK_RAYS rays at a time. Done once per
        bundle and set of boundaries; kernel.cu RayGeometry reads six floats per ray only under LAYERED_AIR, so
        transport_launch refuses a widened bundle for any other state."""
        from .ray_bundle import layer_paths

        key = np.asarray(self.layer_edges_km, 'f8').tobytes()
        xp, a = self.xp, bundle.arrays
        old = a['ray_geometry']
        if old.shape[1] == 6 and getattr(bundle, '_layer_rays', None) == key:
            return
        source = getattr(bundle, 'ray_source', None)
        if source is not None:  # a prefix of another bundle (ray_geometry prefix): one wide array serves both
            self.layer_rays(source)
            a['ray_geometry'] = source.arrays['ray_geometry'][:old.shape[0]]
            bundle._layer_rays = key
            return
        host = getattr(bundle, 'host_coordinates', None)
        if host is None:
            # FP32 starts and directions describe a line whose tangent height is off by a tenth of a metre.
            raise RuntimeError('E_LAYERS_BUNDLE: homogeneous shells need the FP64 host coordinates of the bundle')
        co = np.asarray(self.host(a['cell_off']), 'i8')
        r0, r1 = int(co[0]), int(co[-1])
        starts = np.asarray(host['starts'], 'f8')[:, :3]
        if len(starts) != len(co) - 1 or r1 > old.shape[0] or len(host['dirs']) != old.shape[0]:
            raise RuntimeError('E_LAYERS_BUNDLE: host coordinates do not match the ray constants of the bundle')
        wide = xp.zeros((old.shape[0], 6), 'f4')
        wide[:, :3] = old[:, :3]
        for lo in range(r0, r1, LAYER_CHUNK_RAYS):  # the rays of the bundle's cells, as layer_pieces
            hi = min(r1, lo + LAYER_CHUNK_RAYS)
            cell = np.searchsorted(co, np.arange(lo, hi), side='right') - 1
            wide[lo:hi, 3:] = xp.asarray(layer_paths(starts[cell], np.asarray(host['dirs'][lo:hi], 'f8'), self.layer_edges_km))
        a['ray_geometry'] = wide
        bundle._layer_rays = key
        for prefix in (ref() for ref in getattr(bundle, 'ray_prefixes', ())):
            if prefix is not None:  # its view of the narrow array would keep that array on the device
                prefix.arrays['ray_geometry'] = wide[:prefix.arrays['ray_geometry'].shape[0]]
                prefix._layer_rays = key
        del old
        if xp is not np:
            # Return the block of the narrow array to the device; the pool would keep it for an equal request only.
            xp.get_default_memory_pool().free_all_blocks()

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

    def multiprocessors(self):
        """Streaming multiprocessors of the CUDA device, read once (0 without a device)."""
        count = getattr(self, '_multiprocessors', None)
        if count is None:
            device = getattr(getattr(self.xp, 'cuda', None), 'Device', None)
            count = self._multiprocessors = int(device().attributes['MultiProcessorCount']) if device else 0
        return count

    def side_by_side_end(self, kind, c0, c1, n, step, cum, blocks, rate):
        """Extend the chunk [c0, c1) of a cell-range launch to the cells whose blocks run side by side.

        A cell is [blocks] thread blocks and a launch ends with its slowest block. While the launch holds no more
        blocks than the device has multiprocessors, every block has one of its own, and the launch lasts about as
        long as its largest cell alone, whatever the summed work (measured with 68 multiprocessors and homogeneous
        shells: 68 cells took about 1.1 times the slowest of them launched alone). predict_seconds is affine in the
        summed work: when one cell alone takes about the launch target (many incoming directions, homogeneous
        shells), it allows one cell per launch and leaves the rest of the device idle. So such a chunk is filled up
        to the multiprocessor count, which passes the launch target only about as far as its largest cell does.
        The time of the extended chunk is predicted from the recent launches that fit side by side (seconds per
        work of their largest cell, the slowest of them, times PREDICT_MARGIN); cells from the one that would pass
        PREDICT_CAP of the budget stay out, and the summed work stays under what [rate] (work per second assumed
        before any measurement) finishes within the pre-launch budget, the static limit of _bounded_end, which holds
        with the time budget switched off too. The affine prediction of the summed work (predict_seconds) must stay
        under the same cap as well: it is the only estimate while no launch of this size was measured, and it allows
        more cells once the launches that ran side by side have flattened its slope. Nothing is extended before the
        first launch of the kind was measured. Blocks are independent, so the split never changes the numbers."""
        obs = self.__dict__.get('_launch_obs', {}).get(kind)
        side = self.multiprocessors() // max(1, int(blocks))
        end = min(n, c0 + side, c0 + step if step else n)
        if not obs or end <= c1:
            return c1
        floors = [o[1] / o[3] for o in obs if o[2] <= side and o[3] > 0]
        if not floors:
            return c1
        _, p, _ = self.device()
        cap = self.PREDICT_CAP * (p['launch_budget_seconds'] or float('inf'))
        largest = np.maximum.accumulate(np.diff(np.asarray(cum[c0:end + 1], 'f8')))
        summed = np.asarray(cum[c0 + 1:end + 1], 'f8') - float(cum[c0])
        fits = (self.PREDICT_MARGIN * max(floors) * largest <= cap) & (summed <= rate * _budget_seconds(p))
        fits &= np.array([self.predict_seconds(kind, work) <= cap for work in summed])
        return max(c1, c0 + int(np.count_nonzero(fits)))  # every side grows along the chunk: fits is a prefix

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
            # (summed work, seconds, units, work of the largest unit: a launch of blocks lasts at least as long as it)
            obs.append((work, seconds, int(c1 - c0), float(np.max(np.diff(np.asarray(cum[c0:c1 + 1], 'f8'))))))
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
