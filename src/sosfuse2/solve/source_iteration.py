"""Fixed-point iteration of the atmospheric source field."""

from dataclasses import dataclass, replace
import math
import time

import numpy as np

from ..backends.flags import GROUND_FLUX, MOMENTS
from ..backends import numpy_reference, vram_trace
from ..backends.arithmetic import F
from ..backends.sh_layout import FastTransport, source_size
from ..foundation import spin2
from ..foundation.harmonics import eigen_by_sh
from ..foundation.timers import TIMERS, stage
from ..foundation import dependencies, paths, top
from .anderson import AndersonHistory


_SOURCE_METRICS = (paths.PKG / dependencies.METRICS_CUDA_SOURCE).read_text(encoding='utf-8')


def _device_source_metrics(xp, reduce, g, x, done):
    waves = len(done)
    rows = g.size // waves
    blocks = (rows + 4095) // 4096
    partials = xp.empty((blocks, 3, waves), 'u4')
    frozen = sum(1 << int(w) for w in np.flatnonzero(done))
    reduce((blocks,), (waves, 256 // waves), (g, x, np.int64(rows), np.uint32(frozen), partials))
    parts = xp.asnumpy(partials)
    magnitude, difference = parts[:, 1:].max(axis=0).view('f4')
    return int(parts[:, 0].sum()), difference / np.maximum(magnitude, np.float32(1e-30))


def _observer_change(before, after, axis):
    """Per-wavelength relative change across the requested observation axes."""
    return np.max(abs(after - before) / np.maximum(abs(after), 1e-30), axis=axis)


@dataclass(frozen=True)
class _Evaluation:
    """Observations and changes for one step. Never retain a full device field here."""

    before: np.ndarray
    after: np.ndarray
    observer_relative: np.ndarray
    source_relative: np.ndarray
    record_relative: np.ndarray | None
    apply_seconds: float
    observer_seconds: float

    def record(self, iteration, done, started):
        row = dict(
            evaluation=iteration,
            observer_relative=self.observer_relative.tolist(),
            source_relative=self.source_relative.tolist(),
            converged=done.tolist(),
            apply_seconds=self.apply_seconds,
            observer_seconds=self.observer_seconds,
            seconds=time.perf_counter() - started,
        )
        if self.record_relative is not None:
            row['record_observer_relative'] = self.record_relative.tolist()
        return row


@dataclass(frozen=True)
class _Scattering:
    """Coefficients for one solver's wavelengths, on the same device as the source."""

    tensor: object
    rayleigh_phase: object
    rayleigh_extinction: object
    aerosol_layers: tuple
    # Per layer: beta and alpha_e at the E modes, alpha_b at the B modes. None: aerosols depolarize.
    polarized: tuple | None = None

    @classmethod
    def from_state(cls, s, xp):
        # HG has one coefficient per mode. Mie phases are also wavelength-dependent.
        def layer(phase, scattering):
            eigen = s.af[:, None] if phase is None else eigen_by_sh(phase, s.kernel.L)
            return xp.asarray(eigen.astype('f4')), xp.asarray(scattering.astype('f4'))

        molecular = s.ext[0].astype('f4')
        layers = [layer(getattr(s, 'tropo', None), s.asca)]
        if getattr(s, 'strato', None) is not None:
            layers.append(layer(s.strato, s.strato['sca']))
        optics = getattr(s, 'aerosol_polarization', None)
        polarized = None if optics is None else tuple(
            tuple(xp.asarray(values[degree]) for values, degree in zip(
                planes, (spin2.E_DEGREE, spin2.E_DEGREE, spin2.B_DEGREE), strict=True))
            for planes in zip(optics['beta'], optics['alpha_e'], optics['alpha_b'], strict=True)
        )
        return cls(
            xp.asarray(F(3 / (8 * math.pi)) * molecular),
            xp.asarray(s.rf.astype('f4')),
            xp.asarray(molecular),
            tuple(layers),
            polarized,
        )

    def compose(self, moment, out):
        # Every row of the uninitialized output must be filled by a known plane.
        if self.polarized is not None:
            return self._compose_polarized(moment, out)
        cells, rows, waves = moment.shape
        expected = cells, 10 + (rows - 4) * len(self.aerosol_layers), waves
        if out.shape != expected:
            raise ValueError(f'E_SOURCE_SHAPE: expected {expected} for these moments, got {out.shape}')
        # NumPy can supply FP64 moments. Round after the product, keeping phase
        # and scattering separate to match the device's multiplication order.
        out[:, :4] = (moment[:, :4] * self.tensor).astype('f4', copy=False)
        out[:, 4:10] = (moment[:, 4:10] * self.rayleigh_phase[:, None] * self.rayleigh_extinction).astype(
            'f4', copy=False
        )
        modes = moment[:, 4:]
        start = 10
        for eigen, scattering in self.aerosol_layers:
            stop = start + modes.shape[1]
            out[:, start:stop] = (modes * eigen * scattering).astype('f4', copy=False)
            start = stop

    def _compose_polarized(self, moment, out):
        """The scalar planes, with E feeding their degrees 2 to 4, then the E and B rows of each layer."""
        layers = len(self.aerosol_layers)
        scalar = moment[:, : -spin2.MODE_COUNT]
        e, b = moment[:, -spin2.MODE_COUNT :][:, : spin2.E_COUNT], moment[:, -spin2.MODE_COUNT :][:, spin2.E_COUNT :]
        start = out.shape[1] - layers * spin2.MODE_COUNT
        replace(self, polarized=None).compose(scalar, out[:, :start])
        intensity = scalar[:, 4:][:, spin2.SCALAR_ROWS]
        modes = scalar.shape[1] - 4
        for layer, ((_, scattering), (beta, alpha_e, alpha_b)) in enumerate(zip(self.aerosol_layers, self.polarized)):
            plane = out[:, 10 + layer * modes :][:, spin2.SCALAR_ROWS]
            plane += (beta * e * scattering).astype('f4', copy=False)
            rows = out[:, start + layer * spin2.MODE_COUNT :][:, : spin2.MODE_COUNT]
            rows[:, : spin2.E_COUNT] = ((beta * intensity + alpha_e * e) * scattering).astype('f4', copy=False)
            rows[:, spin2.E_COUNT :] = (alpha_b * b * scattering).astype('f4', copy=False)


class Solver:
    def __init__(
        self, accepted, geometry, fixed_boxes=False, box_group=32, prepared=False, observer=None, box_evaluate=None,
        *, anderson_history=None, export_moment=None,
    ):
        from ..atmosphere.stratosphere import attach

        self.anderson_history = accepted.ctx.anderson_history if anderson_history is None else anderson_history
        self.export_moment = accepted.ctx.export_moment if export_moment is None else export_moment
        if not prepared:
            attach(accepted, accepted.ctx)
        self.s = accepted
        self.geometry = geometry
        self.kernel = accepted.kernel
        self.xp = self.kernel.xp
        self.first_moments = None
        self._scattering = None
        self.first_flux = None
        self.observer = observer
        self.box_evaluate = box_evaluate
        # Opt-in observer path: fixed captured rays that read the device source directly.
        self.fixed_boxes = fixed_boxes
        self.box_group = box_group
        self._box_rays = None
        self.monitor_sets = getattr(self.kernel, 'domain', top.Domain()).monitors()
        self.timings = dict(apply_seconds=[], gpu_kernel_seconds=[], setup_seconds=0.0)

    def initialize(self):
        if self.first_moments is not None:
            return
        tt = time.perf_counter()
        s = self.s
        xp = self.xp
        with stage('first_light_total'):
            with vram_trace.item('source.first_zero'):
                zero = xp.zeros((s.geo.ns, source_size(s), s.W), 'f4')
            first_moments, first_flux = self.geometry.evaluate(s, zero, first=True, phase=MOMENTS)
            self.kernel.sync()
        del zero
        if xp is not np:
            xp.get_default_memory_pool().free_all_blocks()
        bundles = []
        if xp is not np:
            from .ray_bundle import Bundle
            from .bundle_columns import prepare_bundle

            if self.geometry.bundle is None:
                if hasattr(self.geometry, 'prepare'):
                    self.geometry.prepare()
                else:
                    self.geometry.bundle = Bundle(
                        [self.geometry.cell(i) for i in range(s.geo.ns)], xp,
                        refraction=hasattr(s, 'solar_beams'), geometry_workers=s.ctx.preparation.geometry_workers,
                    )
            if self.geometry.ground_bundle is None:
                self.geometry.ground_bundle = Bundle(
                    [self.geometry.cell(i) for i in range(len(s.geo.chi))], xp,
                    refraction=hasattr(s, 'solar_beams'), geometry_workers=s.ctx.preparation.geometry_workers,
                )
            bundles = [(self.geometry.ground_bundle, GROUND_FLUX), (self.geometry.bundle, MOMENTS)]
            for bundle, _ in bundles:
                prepare_bundle(self.kernel, self.kernel.setup(s, bundle.nq), bundle)
                self.kernel.constants_device(s, bundle.nq)
        if xp is not np or not self.kernel.ksplit:
            self.timings['ksplit'] = self.kernel.split.ksplit_preflight(s, bundles)
        self.first_moments, self.first_flux = first_moments, first_flux
        self.timings['setup_seconds'] = time.perf_counter() - tt

    def apply(self, field):
        self.initialize()
        tt = time.perf_counter()
        s = self.s
        xp = self.xp
        with stage('apply_ground'):
            _, flux = self.geometry.evaluate(s, field, phase=GROUND_FLUX, ground_only=True)
        boundary = flux + self.first_flux[: len(s.geo.chi)]
        with stage('apply_warm'):
            moment, _ = self.geometry.evaluate(s, field, phase=MOMENTS, boundary=boundary)
        moment += self.first_moments
        if self.export_moment:
            self.last_moment = moment  # incident-radiance SH moments of this evaluation
        if self._scattering is None:
            with vram_trace.item('source.coefficients'):
                self._scattering = _Scattering.from_state(s, xp)
        with vram_trace.item('source.output'):
            out = xp.empty_like(field)
        with vram_trace.item('source.composition_scratch'):
            self._scattering.compose(moment, out)
        if xp is np:
            # Match the device's flush-to-zero behavior for subnormal FP32 sources.
            out[np.abs(out) < numpy_reference.TRACE_MIN] = 0
        self.kernel.sync()
        self.kernel.memory()
        self.timings['apply_seconds'].append(time.perf_counter() - tt)
        return out

    def boxes(self, field):
        with stage('observer'):
            full = np.zeros((self.s.geo.ns, field.shape[1], 2 * self.s.W), 'f4')
            full[..., ::2] = self.kernel.host(field)
            return self.s.boxes(full)[..., 0].reshape(-1, 7, self.s.W)

    def boxes_fixed(self, field):
        """Return (solar elevation, seven views, wavelength) as in boxes().

        The default domain uses 5 × 7 stopping boxes. The extended domain uses
        6 × 7 stopping boxes followed by 1 × 7 recorded for diagnostics. Rays are captured once from the accepted
        s.boxes, packed into one fixed Bundle, and every call launches phase 2 on
        the device field (no host round trip of the source), then replays the
        accepted reshape/quadrature/solar factor with the returned ray values."""
        from .bundle_queries import state_bundle, evaluate_query, capture, pair_packs, replay

        s = self.s
        dummy = np.empty(0, 'f4')
        with stage('observer_fixed'):
            curved = getattr(s, 'observer_refraction', False)
            if self._box_rays is None or self._box_rays[0][0].get('curved_view', False) != curved:
                raws = capture(s.boxes, dummy, first=False)
                self._box_rays = (raws, state_bundle(s, raws, self.box_group))
            raws, bundle = self._box_rays
            evaluate = self.box_evaluate or evaluate_query
            values = evaluate(s, raws, field, False, self.box_group, bundle)
            result = replay(s.boxes, dummy, packs=pair_packs(raws, values), first=False)
            return result[..., 0].reshape(-1, 7, s.W)

    def ground_sh_order(self):
        """Order of the ground convolution table in this state's device constants, which the first-light launches
        use; 0 without one. Only CUDA builds device constants; NumPy convolves the ground exactly."""
        constants = getattr(self.kernel, 'device_constants', {})
        used = any('ground_sh' in dc for (state, _), dc in constants.items() if state == id(self.s))
        return getattr(self.kernel, 'ground_sh_l', 0) if used else 0

    def _apply_vram_reserve(self, x):
        """Conservative device-memory reserve for warm transport and apply outputs."""
        s = self.s
        h = getattr(s.geo, 'h', None)
        chi = getattr(s.geo, 'chi', None)
        cells = len(h) * len(chi) if (h is not None and chi is not None) else s.geo.ns
        L = getattr(self.kernel, 'L', 32)
        K = getattr(self.kernel, 'K', (L + 1) * (L + 2) // 2)
        layout = FastTransport(L, s.W, role='angular')
        stride, nodes = layout.stride, layout.sh_nodes
        bundle = getattr(self.geometry, 'bundle', None)
        c = getattr(self.kernel, 'constants', {}).get((id(s), getattr(bundle, 'nq', 0)))
        if c is not None and h is not None and chi is not None:
            from ..backends.sh_layout import live_sh_cells as _live_sh_cells

            n_owners = len(_live_sh_cells(c, getattr(s, 'strato', None) is not None, len(h), len(chi), s.W))
        else:
            n_owners = cells
        table_bytes = 4 * nodes * (n_owners * nodes * stride + K + L + 1) + 8 * cells + 4 * n_owners
        src_rm_bytes = cells * 4 * stride * 4
        return table_bytes + src_rm_bytes + 3 * x.nbytes + (512 << 20)

    def _source_change(self, iteration, g, x, done):
        """Fail on a non-finite value of the evaluated source g, before converged wavelengths are frozen.

        On CUDA the same pass over g and x also measures the relative source change of each wavelength, with the
        converged ones frozen, and returns it. Other backends return None and the caller measures the change with
        _host_source_change after freezing. A new residual measure needs both: the kernel text _SOURCE_METRICS and
        the array expression in _host_source_change."""
        xp = self.xp
        ss = None
        # A NaN trace takes the kernel's linear path and propagates instead of vanishing: count and stop.
        if (
            getattr(self.kernel, 'backend', None) == 'cupy'
            and 0 < self.s.W <= 32
            and g.size
            and g.flags.c_contiguous
            and x.flags.c_contiguous
            and g.dtype == x.dtype == np.float32
        ):
            with vram_trace.item('source.residual_test'):
                if self._metrics_kernel is None:
                    self._metrics_kernel = xp.RawKernel(_SOURCE_METRICS, 'source_metrics')
                nonfinite, ss = _device_source_metrics(xp, self._metrics_kernel, g, x, done)
        else:
            nonfinite = int(xp.count_nonzero(~xp.isfinite(g)))
        if nonfinite:
            raise RuntimeError(f'E_NONFINITE_SOURCE: {nonfinite} values after evaluation {iteration}')
        return ss

    @staticmethod
    def _check_observer(iteration, values, when):
        """Fail on a non-finite stopping box value: such a box never meets the tolerance and the solve would run
        to E_NOT_CONVERGED with the cause lost. Recorded boxes do not stop the iteration and are not checked."""
        nonfinite = int(np.count_nonzero(~np.isfinite(values)))
        if nonfinite:
            raise RuntimeError(f'E_NONFINITE_OBSERVER: {nonfinite} values {when} evaluation {iteration}')

    def _host_source_change(self, g, x):
        """Relative source change of each wavelength; g already equals x where a wavelength has converged."""
        xp = self.xp
        with vram_trace.item('source.residual_test'):
            return self.kernel.host(xp.max(abs(g - x), axis=(0, 1)) / xp.maximum(xp.max(abs(g), axis=(0, 1)), 1e-30))

    def _evaluate_source(self, iteration, x, done, boxes):
        """Apply the operator once, checking all waves before restoring frozen ones."""
        count = len(self.monitor_sets['stop'])
        start = time.perf_counter()
        old = boxes(x)
        self._check_observer(iteration, old[:count], 'before')
        observer_seconds = time.perf_counter() - start

        start = time.perf_counter()
        evaluated = self.apply(x)
        apply_seconds = time.perf_counter() - start
        change = self._source_change(iteration, evaluated, x, done)
        if done.any():
            with vram_trace.item('source.masked'):
                evaluated = self.xp.where(self.xp.asarray(done)[None, None, :], x, evaluated)

        start = time.perf_counter()
        new = boxes(evaluated)
        self._check_observer(iteration, new[:count], 'after')
        observer_seconds += time.perf_counter() - start
        before, after = old[:count], new[:count]
        relative = _observer_change(before, after, axis=(0, 1))
        if change is None:
            change = self._host_source_change(evaluated, x)
        # Extra elevations are reported per elevation. Only stopping boxes
        # participate in convergence and the Anderson residual vector.
        recorded = None
        if self.monitor_sets['record']:
            recorded = _observer_change(old[count:], new[count:], axis=1)
        return evaluated, _Evaluation(before, after, relative, change, recorded, apply_seconds, observer_seconds)

    def _new_history(self):
        """The first mix can refine device placement."""
        history_storage = self.anderson_history
        self.timings['anderson_history'] = history_storage
        anderson = AndersonHistory(
            self.kernel, self.s.W, history_storage == 'host', getattr(self.s, 'strato', None) is not None
        )
        self.timings['anderson_ring'] = anderson.placement
        return anderson

    def solve(self, max_eval=16, tolerance=0.005):
        """Iterate with Anderson acceleration, allowing up to 16 evaluations at relative tolerance 0.005 by default.

        run_state passes its own evaluation limit (default 64) and resolved anderson_tol (default 0.001).
        Pass both arguments to reproduce that runner's stopping criteria in a direct call.

        Each pass evaluates the source, measures its change and the change of the observer boxes, records them and
        marks converged wavelengths; AndersonHistory then mixes the next iterate of the others.
        """
        s = self.s
        xp = self.xp
        anderson = self._new_history()
        with vram_trace.item('source.iterate'):
            x = xp.zeros((s.geo.ns, source_size(s), s.W), 'f4')
        done = np.zeros(s.W, bool)
        history = []
        self._metrics_kernel = None
        started = time.perf_counter()
        boxes = self.observer or (self.boxes_fixed if self.fixed_boxes else self.boxes)
        try:
            for iteration in range(1, max_eval + 1):
                trace = vram_trace.current.get()
                if trace is not None:
                    trace.iteration = iteration
                evaluation_start = time.perf_counter()
                evaluated, step = self._evaluate_source(iteration, x, done, boxes)
                if iteration >= 2:
                    done |= np.maximum(step.observer_relative, step.source_relative) <= tolerance
                row = step.record(iteration, done, started)
                history.append(row)
                print(
                    f'SOSFUSE EVAL {iteration} obs={max(step.observer_relative):.6g} '
                    f'source={max(step.source_relative):.6g} done={done.sum()}/{s.W}',
                    flush=True,
                )
                if done.all():
                    x = evaluated
                    del evaluated
                    row['evaluation_seconds'] = time.perf_counter() - evaluation_start
                    row['Anderson_seconds'] = 0.0
                    break

                # Release completed histories before allocating the next full source.
                for w in range(s.W):
                    if done[w]:
                        anderson.drop(w)
                anderson_start = time.perf_counter()
                x = anderson.candidate(iteration, x, evaluated, done, step.before, step.after, self._apply_vram_reserve)
                del evaluated
                self.timings['anderson_ring'] = anderson.placement
                self.kernel.sync()
                row['Anderson_seconds'] = time.perf_counter() - anderson_start
                TIMERS.add('anderson', row['Anderson_seconds'])
                row['evaluation_seconds'] = time.perf_counter() - evaluation_start
        finally:
            self.timings['anderson_ring'] = anderson.placement
            anderson.clear()
            if xp is not np:
                xp.get_default_memory_pool().free_all_blocks()
        self.kernel.sync()
        if not done.all():
            raise RuntimeError(f'E_NOT_CONVERGED: {done.sum()}/{s.W} within {tolerance}')
        self.timings['ground_sh_order'] = self.ground_sh_order()
        return x, dict(
            seconds=time.perf_counter() - started,
            evaluations=iteration,
            tolerance=tolerance,
            converged=done.tolist(),
            history=history,
            **(
                dict(monitor_sets=self.monitor_sets, convergence_path='extended-top-observer')
                if self.monitor_sets['record']
                else {}
            ),
        )
