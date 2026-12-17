"""Fixed-point iteration of the atmospheric source field."""

import math
import os
import time
import warnings

import numpy as np

from ..backends import numpy_reference
from sosfuse2.backends import vram_trace
from ..backends.arithmetic import F
from ..backends.sh_layout import source_size
from ..foundation.timers import TIMERS, stage
from ..foundation import top


def _use_gpu_history(host_history, on_device, deterministic, strato, order, waves, features, free):
    # Stage one wavelength's residual ring and FP32 mixing vectors. Preserve
    # the pre-existing stratospheric dispatch; new orders apply to clear transport.
    supported = (order in (16, 24, 32) and waves in (1, 15)) if not strato else (order, waves) == (24, 15)
    return host_history and on_device and supported and not deterministic and 32 * features + (32 << 20) < free


def _anderson_weights(products):
    """Solve the small regularized Gram system on the host before rounding the weights."""
    gram = np.array(products, dtype=np.float64, copy=True)
    gram[np.diag_indices_from(gram)] += max(float(np.trace(gram)) * 1e-10, 1e-30)
    weights = np.linalg.solve(gram, np.ones(len(gram)))
    weights /= weights.sum()
    if np.isfinite(weights).all() and np.max(np.abs(weights)) < 8:
        return weights.astype(np.float32)
    return None


def _history_row(xp, shape, dtype, pin):
    if pin:
        # The persistent worker solves several spectral groups. Own these large
        # pages directly so dropping the history releases them to the OS.
        cuda = xp.cuda
        try:
            nbytes = math.prod(shape) * np.dtype(dtype).itemsize
            pointer = cuda.PinnedMemoryPointer(cuda.PinnedMemory(nbytes), 0)
            return np.ndarray(shape, dtype=dtype, buffer=pointer)
        except (MemoryError, xp.cuda.runtime.CUDARuntimeError) as exc:
            if not isinstance(exc, MemoryError) and exc.status != 2:  # cudaErrorMemoryAllocation
                raise
            warnings.warn(f'Pinned Anderson allocation failed ({exc}), using pageable host memory', RuntimeWarning)
    return np.empty(shape, dtype=dtype)


_SOURCE_METRICS = r'''
extern "C" __global__ void source_metrics(const float *g, const float *x, long long rows,
                                          unsigned frozen, unsigned *partials) {
    __shared__ unsigned maxima[2][32];
    __shared__ unsigned invalid[32];
    const unsigned w = threadIdx.x;
    const unsigned waves = blockDim.x;
    if (threadIdx.y == 0) {
        maxima[0][w] = maxima[1][w] = invalid[w] = 0;
    }
    __syncthreads();
    unsigned bad = 0, magnitude = 0, difference = 0;
    const long long start = (long long)blockIdx.x * 4096;
    for (long long row = start + threadIdx.y; row < rows && row < start + 4096; row += blockDim.y) {
        const long long i = row * waves + w;
        const float current = g[i], old = x[i];
        bad += !isfinite(current);
        const float value = (frozen & (1u << w)) ? old : current;
        // Positive IEEE words have numeric order, with NaNs above infinity.
        magnitude = max(magnitude, __float_as_uint(fabsf(value)));
        difference = max(difference, __float_as_uint(fabsf(value - old)));
    }
    atomicAdd(&invalid[w], bad);
    atomicMax(&maxima[0][w], magnitude);
    atomicMax(&maxima[1][w], difference);
    __syncthreads();
    if (threadIdx.y == 0) {
        unsigned *out = partials + blockIdx.x * 3 * waves + w;
        out[0] = invalid[w];
        out[waves] = maxima[0][w];
        out[2 * waves] = maxima[1][w];
    }
}
'''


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


RING = 4  # sources and residuals kept per wavelength: the ring ledger and the ring sizes of _AndersonHistory.place


class _Ring:
    """Slot order and Gram matrix of one wavelength's residual ring. The arrays stay with _AndersonHistory."""

    def __init__(self):
        self.length = 0
        self.head = 0
        self.gram = np.empty((0, 0), 'f8')

    def push(self):
        """Take the slot of a new entry; a full ring gives up its oldest one.

        Returns the slot and the slots that stay, oldest first. The Gram matrix keeps their rows in that order."""
        if self.length < RING:
            slot = self.length
            kept = list(range(slot))
            self.length += 1
        else:
            slot = self.head
            self.head = (slot + 1) % RING
            self.gram = self.gram[1:, 1:]
            kept = [(slot + 1 + j) % RING for j in range(RING - 1)]
        return slot, kept

    def border(self, products, kept, square):
        """Append the new entry to the Gram matrix and return it.

        products holds the entry's inner product with the stored residuals, indexed by slot (unused while kept is
        empty); square is its inner product with itself."""
        m = len(kept)
        if m:
            col = products[kept]
            G = np.empty((m + 1, m + 1), dtype='f8')
            G[:m, :m] = self.gram
            G[:m, m] = col
            G[m, :m] = col
            G[m, m] = square
        else:
            G = np.array([[square]], dtype='f8')
        self.gram = G
        return G


class _AndersonHistory:
    """The last RING sources and residuals of each wavelength, and the next iterate mixed from them.

    SOSFUSE2_ANDERSON_HISTORY=device (host=False) keeps both as lists of backend arrays and forms the whole Gram
    matrix on the backend at every update. =host keeps a ring per wavelength whose FP64 Gram matrix grows by one
    row per update on the host. Its arrays are host memory, except that on non-deterministic CUDA solves place()
    may put the sources (or both sources and residuals) in free device memory on the first update, and selects
    pinned/device staging on each update. The three storages mix with different arithmetic, so each keeps
    its own expression.

    Device arrays must be released as early as the code below releases them: an update runs while the candidate
    iterate and the evaluated source are on the device, and one residual vector is as large as a wavelength of the
    source.
    """

    def __init__(self, kernel, waves, host, strato):
        self.kernel = kernel
        self.xp = kernel.xp
        self.waves = waves
        self.host = host
        self.strato = strato
        self.gs = [[] for _ in range(waves)]
        self.fs = [[] for _ in range(waves)]
        self.fs_mat = [None for _ in range(waves)] if host else None
        self.rings = [_Ring() for _ in range(waves)] if host else None
        self.tmp_buf = self.src_pin = self.mix_f4 = self.res_pin = None
        # Ring placement, decided at the first update of a CUDA solve and withdrawn if a device allocation fails.
        self.device_sources = False
        self.device_residuals = False
        # Decided again at every evaluation; a failed device product or mix turns gpu_math off for the rest of it.
        self.gpu_math = False
        self.pin = False

    @property
    def placement(self):
        """Where the history lives: 'host', 'device-sources' or 'device'."""
        if not self.host:
            return 'device' if self.xp is not np else 'host'
        return 'device' if self.device_residuals else 'device-sources' if self.device_sources else 'host'

    def drop(self, w):
        """Release the history of a converged wavelength."""
        self.gs[w] = []
        if self.host:
            self.fs_mat[w] = None
        else:
            self.fs[w] = []

    def clear(self):
        # Empty the per-wavelength lists themselves: a frame of a failed update may still refer to one of them.
        for rows in (*self.gs, *self.fs):
            rows.clear()
        self.gs.clear()
        self.fs.clear()
        if self.fs_mat is not None:
            self.fs_mat.clear()
        self.tmp_buf = self.src_pin = self.mix_f4 = self.res_pin = None

    def place(self, iteration, x, stop_new, reserve):
        """Decide where this evaluation's update stores and mixes; reserve(x) is the device memory to leave free."""
        xp = self.xp
        on_device = self.host and xp is not np
        features = x.shape[0] * x.shape[1] + stop_new[:, :, 0].size
        if iteration == 1 and on_device and not getattr(self.kernel, 'deterministic', False):
            # Keep Anderson rings in free device memory when warm transport retains headroom.
            free_during_apply = self.kernel.ksplit_memory() + 2 * x.nbytes
            room = free_during_apply - reserve(x)
            source_ring_bytes = RING * x.nbytes
            residual_ring_bytes = RING * self.waves * features * 4
            if room >= source_ring_bytes + residual_ring_bytes:
                self.device_sources = True
                self.device_residuals = True
            elif room >= source_ring_bytes:
                self.device_sources = True
        self.pin = 12 * x.nbytes <= (2 << 30)
        self.gpu_math = _use_gpu_history(
            self.host, on_device, getattr(self.kernel, 'deterministic', False), self.strato,
            getattr(self.kernel, 'L', None), self.waves, features, self.kernel.ksplit_memory() if on_device else 0,
        ) and (not self.strato or self.pin)

    def update(self, w, g, x, stop_new, stop_old, nxt):
        """Store wavelength w of the evaluated source g with its residual, and write the mixed iterate into nxt."""
        xp = self.xp
        gw = g[:, :, w]
        norm = xp.linalg.norm(gw, axis=1)
        scale = xp.maximum(norm, norm.max() * 1e-8)
        scale = xp.where(scale, scale, scale.dtype.type(1))
        with vram_trace.item('anderson.feature'):
            feature = ((gw - x[:, :, w]) / scale[:, None]).astype('f4', copy=False).ravel()
        obs = xp.asarray(
            ((stop_new[:, :, w] - stop_old[:, :, w]) / np.maximum(abs(stop_new[:, :, w]), 1e-20)).ravel()
            * math.sqrt(len(feature) / (stop_new.shape[0] * stop_new.shape[1])), dtype=xp.float32,
        )
        if self.host and self.device_sources and self.device_residuals:
            stored = self._store_in_device_ring(w, gw, feature, obs)
            if stored is not None:
                del feature, obs  # the ring row holds them; release both before the mix allocates
                self._mix_device_ring(w, nxt, *stored)
                return
        if self.host:
            self._update_ring(w, gw, feature, obs, nxt)
        else:
            self._update_lists(w, gw, feature, obs, nxt)

    def _store_in_device_ring(self, w, gw, feature, obs):
        """Write the entry into the device ring and return (slot, kept slots, rows stored before it).

        If the device has no room, move every wavelength's ring to the host before the ledger changes and return
        None; the caller then stores this entry the host way."""
        xp = self.xp
        ring = self.rings[w]
        count = ring.length
        try:
            if self.fs_mat[w] is None:
                with vram_trace.item('anderson.residual_history'):
                    self.fs_mat[w] = xp.empty((RING, len(feature) + len(obs)), dtype=xp.float32)
            if count < RING:
                with vram_trace.item('anderson.source_history'):
                    new_src = gw.copy()
            else:
                new_src = None
        except MemoryError as exc:
            warnings.warn(f'Anderson device ring fallback ({exc})', RuntimeWarning)
            self.device_sources = False
            self.device_residuals = False
            for wi in range(self.waves):
                if self.gs[wi] and not isinstance(self.gs[wi][0], np.ndarray):
                    self.gs[wi] = [self.kernel.host(arr) for arr in self.gs[wi]]
                if self.fs_mat[wi] is not None and not isinstance(self.fs_mat[wi], np.ndarray):
                    self.fs_mat[wi] = self.kernel.host(self.fs_mat[wi])
            return None
        if count < RING:
            self.gs[w].append(new_src)
        slot, kept = ring.push()
        if count == RING:
            xp.copyto(self.gs[w][slot], gw)
        res_view = self.fs_mat[w][slot]
        res_view[: len(feature)] = feature
        res_view[len(feature) :] = obs
        return slot, kept, count

    def _mix_device_ring(self, w, nxt, slot, kept, count):
        xp = self.xp
        res_view = self.fs_mat[w][slot]
        diag = float(self.kernel.host(xp.dot(res_view, res_view)))
        products = self.kernel.host(self.fs_mat[w][:count] @ res_view) if kept else None
        self._mix(w, self.rings[w].border(products, kept, diag), kept + [slot], nxt)

    def _update_ring(self, w, gw, feature, obs, nxt):
        """Host ring, or device sources with host residuals: stage the entry, extend the Gram matrix and mix."""
        xp = self.xp
        kernel = self.kernel
        ring = self.rings[w]
        with vram_trace.item('anderson.source_history'):
            source = gw.copy()
        with vram_trace.item('anderson.residual_history'):
            residual = xp.concatenate([feature, obs])
        diag = float(kernel.host(xp.dot(residual, residual)))
        nfeat = int(residual.size)
        count = ring.length
        if self.fs_mat[w] is None:
            self.fs_mat[w] = _history_row(xp, (RING, nfeat), 'f4', self.gpu_math and self.pin)
        if count < RING:
            if self.device_sources:
                self.gs[w].append(source)
            else:
                self.gs[w].append(_history_row(xp, source.shape, source.dtype, self.gpu_math and self.pin))
        slot, kept = ring.push()
        if count == RING and self.device_sources:
            xp.copyto(self.gs[w][slot], source)
        res_view = self.fs_mat[w][slot]
        if self.gpu_math:
            if not self.device_sources:
                pinned = isinstance(self.gs[w][slot].base, xp.cuda.PinnedMemoryPointer)
                source.get(out=self.gs[w][slot], blocking=not pinned)
            residual.get(out=res_view)
        elif xp is not np:
            if not self.device_sources and self.src_pin is None:
                self.src_pin = _history_row(xp, source.shape, np.float32, True)
            if self.res_pin is None or self.res_pin.size != nfeat:
                self.res_pin = _history_row(xp, (nfeat,), np.float32, True)
            if not self.device_sources:
                source.get(out=self.src_pin)
                np.copyto(self.gs[w][slot], self.src_pin)
            residual.get(out=self.res_pin)
            np.copyto(res_view, self.res_pin)
        else:
            np.copyto(self.gs[w][slot], kernel.host(source))
            np.copyto(res_view, kernel.host(residual))
        del source
        products = None
        if kept:
            previous = self.fs_mat[w][:count]
            if self.gpu_math:
                try:
                    products = kernel.host(xp.asarray(previous) @ residual)
                except MemoryError as exc:
                    warnings.warn(f'Anderson Gram fallback ({exc})', RuntimeWarning)
                    self.gpu_math = False
            if not self.gpu_math:
                products = previous @ res_view
        del residual
        self._mix(w, ring.border(products, kept, diag), kept + [slot], nxt)

    def _mix(self, w, gram, order, nxt):
        """Solve the weights of a ring's Gram matrix on the host and mix the sources in slot order `order`."""
        if len(order) < 2:
            return
        self.kernel.memory()
        try:
            ah = _anderson_weights(gram)
            if ah is not None:
                self._mix_sources(w, ah, order, nxt)
        except np.linalg.LinAlgError:
            pass

    def _mix_sources(self, w, ah, order, nxt):
        xp = self.xp
        gs = self.gs[w]
        if self.device_sources:
            mixed = xp.multiply(gs[order[0]], ah[0], dtype=xp.float32)
            for c_val, s_idx in zip(ah[1:], order[1:]):
                mixed += xp.multiply(gs[s_idx], c_val, dtype=xp.float32)
            nxt[:, :, w] = mixed
            return
        if self.gpu_math:
            mixed = None
            try:
                mixed = xp.multiply(xp.asarray(gs[order[0]]), ah[0], dtype=xp.float32)
                for c_val, s_idx in zip(ah[1:], order[1:]):
                    mixed += xp.multiply(xp.asarray(gs[s_idx]), c_val, dtype=xp.float32)
                nxt[:, :, w] = mixed
                return
            except MemoryError as exc:
                warnings.warn(f'Anderson mixing fallback ({exc})', RuntimeWarning)
                self.gpu_math = False
            finally:
                del mixed
        shape = nxt.shape[:2]
        if self.mix_f4 is None:
            self.mix_f4 = _history_row(xp, shape, np.float32, True) if xp is not np else np.empty(shape, 'f4')
        if self.tmp_buf is None:
            self.tmp_buf = np.empty(shape, 'f4')
        np.multiply(gs[order[0]], ah[0], out=self.mix_f4)
        for c_val, s_idx in zip(ah[1:], order[1:]):
            np.multiply(gs[s_idx], c_val, out=self.tmp_buf)
            self.mix_f4 += self.tmp_buf
        nxt[:, :, w] = xp.asarray(self.mix_f4)

    def _update_lists(self, w, gw, feature, obs, nxt):
        """Backend lists: append the entry, form the whole Gram matrix on the backend and mix there."""
        xp = self.xp
        gs, fs = self.gs[w], self.fs[w]
        with vram_trace.item('anderson.source_history'):
            source = gw.copy()
        with vram_trace.item('anderson.residual_history'):
            residual = xp.concatenate([feature, obs])
        gs.append(source)
        fs.append(residual)
        del source, residual
        if len(fs) > RING:
            gs.pop(0)
            fs.pop(0)
        if len(fs) > 1:
            with vram_trace.item('anderson.stack'):
                f = xp.stack(fs, 1)
            products = self.kernel.host(f.T @ f)
            self.kernel.memory()
            try:
                ah = _anderson_weights(products)
                if ah is not None:
                    nxt[:, :, w] = sum(c * q for c, q in zip(ah, gs))
            except np.linalg.LinAlgError:
                pass


class Solver:
    def __init__(
        self, accepted, geometry, fixed_boxes=False, box_group=32, prepared=False, observer=None, box_evaluate=None
    ):
        from ..atmosphere.stratosphere import attach

        if not prepared:
            attach(accepted, accepted.ctx)
        self.s = accepted
        self.geometry = geometry
        self.kernel = accepted.kernel
        self.xp = self.kernel.xp
        self.first_moments = None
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
            first_moments, first_flux = self.geometry.evaluate(s, zero, first=True, phase=0)
            self.kernel.sync()
        del zero
        if xp is not np:
            xp.get_default_memory_pool().free_all_blocks()
        bundles = []
        if xp is not np:
            if self.geometry.bundle is None:
                if hasattr(self.geometry, 'prepare'):
                    self.geometry.prepare()
                else:
                    from .ray_geometry import Bundle

                    self.geometry.bundle = Bundle([self.geometry.cell(i) for i in range(s.geo.ns)], xp,
                                                  refraction=hasattr(s, 'solar_beams'))
            if self.geometry.ground_bundle is None:
                from .ray_geometry import Bundle

                self.geometry.ground_bundle = Bundle([self.geometry.cell(i) for i in range(len(s.geo.chi))], xp,
                                                     refraction=hasattr(s, 'solar_beams'))
            bundles = [(self.geometry.ground_bundle, 1), (self.geometry.bundle, 0)]
            from .bundle_queries import prepare_bundle

            for bundle, _ in bundles:
                prepare_bundle(self.kernel, s, bundle)
                self.kernel.constants_device(s, bundle.nq)
        if xp is not np or not self.kernel.ksplit:
            self.timings['ksplit'] = self.kernel.ksplit_preflight(s, bundles)
        self.first_moments, self.first_flux = first_moments, first_flux
        self.timings['setup_seconds'] = time.perf_counter() - tt

    def apply(self, field):
        self.initialize()
        tt = time.perf_counter()
        s = self.s
        xp = self.xp
        with stage('apply_ground'):
            _, flux = self.geometry.evaluate(s, field, phase=1, ground_only=True)
        boundary = flux + self.first_flux[: len(s.geo.chi)]
        with stage('apply_warm'):
            moment, _ = self.geometry.evaluate(s, field, phase=0, boundary=boundary)
        moment += self.first_moments
        if os.environ.get('SOSFUSE2_EXPORT_MOMENT') == '1':
            self.last_moment = (
                moment  # Opt-in: incident-radiance SH moments of this evaluation
            )
        with vram_trace.item('source.output'):
            out = xp.empty_like(field)
        with vram_trace.item('source.composition_scratch'):
            out[:, :4] = (moment[:, :4] * xp.asarray(F(3 / (8 * math.pi)) * s.ext[0].astype('f4'))[None, None, :]).astype(
                'f4'
            )
            out[:, 4:10] = (
                moment[:, 4:10]
                * xp.asarray(s.rf.astype('f4'))[None, :, None]
                * xp.asarray(s.ext[0].astype('f4'))[None, None, :]
            ).astype('f4')
            if getattr(s, 'tropo', None) is not None:
                from ..atmosphere.tropo_mie import eigen_by_sh as tropo_eigen

                out[:, 10 : 10 + self.kernel.K] = (
                    moment[:, 4:]
                    * xp.asarray(tropo_eigen(s.tropo, self.kernel.L).astype('f4'))[None, :, :]
                    * xp.asarray(s.asca.astype('f4'))[None, None, :]
                ).astype('f4')
            else:
                out[:, 10 : 10 + self.kernel.K] = (
                    moment[:, 4:]
                    * xp.asarray(s.af.astype('f4'))[None, :, None]
                    * xp.asarray(s.asca.astype('f4'))[None, None, :]
                ).astype('f4')
            if getattr(s, 'strato', None) is not None:
                from ..atmosphere.stratosphere import eigen_by_sh

                out[:, 10 + self.kernel.K :] = (
                    moment[:, 4:]
                    * xp.asarray(eigen_by_sh(s.strato, self.kernel.L).astype('f4'))[None, :, :]
                    * xp.asarray(s.strato['sca'].astype('f4'))[None, None, :]
                ).astype('f4')
        if xp is np:
            out[np.abs(out) < numpy_reference.TRACE_MIN] = (
                0  # FP32 flush-to-zero of the device composition (no subnormal source on CUDA, numpy_reference.flush_to_zero)
            )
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
        from .bundle_queries import _bundle, _evaluate

        s = self.s
        kernel = self.kernel
        dummy = np.empty(0, 'f4')
        with stage('observer_fixed'):
            curved = getattr(s, 'observer_refraction', False)
            if self._box_rays is None or self._box_rays[0][0].get('curved_view', False) != curved:
                raws = []

                def record(raw, solver, _field, first=False):
                    raws.append(raw)
                    return np.zeros((len(raw['d']), solver.W, 2, 4), 'f8')

                kernel.transport = record
                try:
                    s.boxes(dummy, False)
                finally:
                    del kernel.transport
                self._box_rays = (raws, _bundle(s, raws, self.box_group))
            raws, bundle = self._box_rays
            values = (self.box_evaluate or _evaluate)(s, raws, field, False, self.box_group, bundle)
            index = iter(range(len(raws)))
            pack = s.geo.pack

            def token(p, d, n):
                i = next(index)
                if len(d) != len(raws[i]['d']) or not np.array_equal(d, raws[i]['d']):
                    raise RuntimeError('E_REPLAY_DRIFT: observer ray order changed')
                return i

            def fetch(i, solver, _field, first=False):
                if first:
                    raise RuntimeError('E_REPLAY_FLAG')
                out = np.zeros((len(values[i]), solver.W, 2, 4), 'f8')
                out[:, :, 0] = values[i]
                return out

            s.geo.pack = token
            kernel.transport = fetch
            try:
                result = s.boxes(dummy, False)
            finally:
                s.geo.pack = pack
                del kernel.transport
            if next(index, None) is not None:
                raise RuntimeError('E_REPLAY_COUNT')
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
        stride = 2 * ((s.W + 1) // 2)
        nodes = (10 * L + 2) // 3 + 3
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
        if (getattr(self.kernel, 'backend', None) == 'cupy' and 0 < self.s.W <= 32 and g.size
                and g.flags.c_contiguous and x.flags.c_contiguous and g.dtype == x.dtype == np.float32):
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

    def solve(self, max_eval=16, tolerance=0.005):
        """Iterate with Anderson acceleration, allowing up to 16 evaluations at relative tolerance 0.005 by default.

        run_state passes its own evaluation limit (default 64) and resolved anderson_tol (default 0.001).
        Pass both arguments to reproduce that runner's stopping criteria in a direct call.

        Each pass evaluates the source, measures its change and the change of the observer boxes, records them and
        marks converged wavelengths; _AndersonHistory then mixes the next iterate of the others.
        """
        s = self.s
        xp = self.xp
        history_storage = os.environ.get('SOSFUSE2_ANDERSON_HISTORY', 'device')
        if history_storage not in ('host', 'device'):
            raise ValueError('E_ANDERSON_HISTORY: expected device or host')
        self.timings['anderson_history'] = history_storage
        anderson = _AndersonHistory(self.kernel, s.W, history_storage == 'host', getattr(s, 'strato', None) is not None)
        # where the history rings actually live: 'host', or with SOSFUSE2_ANDERSON_HISTORY=host on CUDA 'device-sources'
        # or 'device' when the first evaluation found enough free device memory (kept per chunk)
        self.timings['anderson_ring'] = anderson.placement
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
                old = boxes(x)
                self._check_observer(iteration, old[: len(self.monitor_sets['stop'])], 'before')
                old_query_seconds = time.perf_counter() - evaluation_start
                apply_start = time.perf_counter()
                g = self.apply(x)
                apply_seconds = time.perf_counter() - apply_start
                ss = self._source_change(iteration, g, x, done)
                if done.any():
                    with vram_trace.item('source.masked'):
                        g = xp.where(xp.asarray(done)[None, None, :], x, g)
                query_start = time.perf_counter()
                new = boxes(g)
                self._check_observer(iteration, new[: len(self.monitor_sets['stop'])], 'after')
                query_seconds = old_query_seconds + time.perf_counter() - query_start
                stop_count = len(self.monitor_sets['stop'])
                stop_old, stop_new = old[:stop_count], new[:stop_count]
                rr = np.max(abs(stop_new - stop_old) / np.maximum(abs(stop_new), 1e-30), axis=(0, 1))
                if ss is None:
                    ss = self._host_source_change(g, x)
                if iteration >= 2:
                    done |= np.maximum(rr, ss) <= tolerance
                history.append(
                    dict(
                        evaluation=iteration,
                        observer_relative=rr.tolist(),
                        source_relative=ss.tolist(),
                        converged=done.tolist(),
                        apply_seconds=apply_seconds,
                        observer_seconds=query_seconds,
                        seconds=time.perf_counter() - started,
                    )
                )
                if self.monitor_sets['record']:
                    history[-1]['record_observer_relative'] = np.max(
                        abs(new[stop_count:] - old[stop_count:]) / np.maximum(abs(new[stop_count:]), 1e-30), axis=1
                    ).tolist()
                print(
                    f'SOSFUSE EVAL {iteration} obs={max(rr):.6g} source={max(ss):.6g} done={done.sum()}/{s.W}', flush=True
                )
                if done.all():
                    x = g
                    del g
                    history[-1]['evaluation_seconds'] = time.perf_counter() - evaluation_start
                    history[-1]['Anderson_seconds'] = 0.0
                    break
                for w in range(s.W):
                    if done[w]:
                        anderson.drop(w)
                anderson_start = time.perf_counter()
                with vram_trace.item('source.candidate'):
                    nxt = g.copy()  # the Anderson time is recorded below as stage 'anderson'
                anderson.place(iteration, x, stop_new, self._apply_vram_reserve)
                for w in range(s.W):
                    if not done[w]:
                        anderson.update(w, g, x, stop_new, stop_old, nxt)
                self.timings['anderson_ring'] = anderson.placement
                # nxt starts as a copy of g and the mixing loop only writes active wavelengths.
                x = nxt
                del g, nxt
                self.kernel.sync()
                history[-1]['Anderson_seconds'] = time.perf_counter() - anderson_start
                TIMERS.add('anderson', history[-1]['Anderson_seconds'])
                history[-1]['evaluation_seconds'] = time.perf_counter() - evaluation_start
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
            **(dict(monitor_sets=self.monitor_sets, convergence_path='extended-top-observer') if self.monitor_sets['record'] else {}),
        )
