"""Anderson acceleration with bounded per-wavelength history.

Solver owns the evaluated field and the convergence mask. AndersonHistory owns
the saved sources, residuals, Gram products and temporary mixing buffers.
"""

import math
import warnings

import numpy as np

from ..backends import vram_budget, vram_trace

RING = 4  # Maximum number of source and residual pairs per wavelength.


def _use_gpu_history(host_history, on_device, deterministic, strato, order, waves, features, free):
    # Stage one wavelength's residual ring and FP32 mixing vectors. Preserve
    # the pre-existing stratospheric dispatch; new orders apply to clear transport.
    supported = (order in (16, 24, 32) and waves in (1, 15)) if not strato else (order, waves) == (24, 15)
    return host_history and on_device and supported and not deterministic and 32 * features + (32 << 20) < free


def _anderson_weights(products):
    """Solve the small regularized Gram system on the host before rounding the weights."""
    gram = np.array(products, dtype=np.float64, copy=True)
    gram[np.diag_indices_from(gram)] += max(float(np.trace(gram)) * 1e-10, 1e-30)
    try:
        weights = np.linalg.solve(gram, np.ones(len(gram)))
    except np.linalg.LinAlgError:
        # With a singular history the caller keeps the unmixed fixed-point step.
        return None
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


class _Ring:
    """Slot order and Gram matrix of one wavelength's residual ring. The arrays stay with AndersonHistory."""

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


class AndersonHistory:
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
        if self.device_residuals:
            return 'device'
        return 'device-sources' if self.device_sources else 'host'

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
            free_during_apply = vram_budget.available_memory(self.kernel.xp) + 2 * x.nbytes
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
            self.host,
            on_device,
            getattr(self.kernel, 'deterministic', False),
            self.strato,
            getattr(self.kernel, 'L', None),
            self.waves,
            features,
            vram_budget.available_memory(self.kernel.xp) if on_device else 0,
        ) and (not self.strato or self.pin)

    def candidate(self, iteration, x, evaluated, done, before, after, reserve):
        """Copy the evaluated field and mix only the wavelengths still changing."""
        with vram_trace.item('source.candidate'):
            result = evaluated.copy()
        self.place(iteration, x, after, reserve)
        for w in range(self.waves):
            if not done[w]:
                self.update(w, evaluated, x, after, before, result)
        return result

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
            * math.sqrt(len(feature) / (stop_new.shape[0] * stop_new.shape[1])),
            dtype=xp.float32,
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

    def _copy_to_history(self, w, slot, source, residual):
        """Stage one host residual and, unless device-resident, its companion source."""
        xp = self.xp
        res_view = self.fs_mat[w][slot]
        if xp is np:
            np.copyto(self.gs[w][slot], self.kernel.host(source))
            np.copyto(res_view, self.kernel.host(residual))
            return
        if self.gpu_math:
            # The blocking residual read on the same stream completes an earlier
            # asynchronous source read into directly pinned ring storage.
            if not self.device_sources:
                target = self.gs[w][slot]
                pinned = isinstance(target.base, xp.cuda.PinnedMemoryPointer)
                source.get(out=target, blocking=not pinned)
            residual.get(out=res_view)
            return

        # Reuse one pinned transfer buffer for each kind of pageable host history.
        if not self.device_sources:
            if self.src_pin is None:
                self.src_pin = _history_row(xp, source.shape, np.float32, True)
            source.get(out=self.src_pin)
            np.copyto(self.gs[w][slot], self.src_pin)
        if self.res_pin is None or self.res_pin.size != residual.size:
            self.res_pin = _history_row(xp, residual.shape, np.float32, True)
        residual.get(out=self.res_pin)
        np.copyto(res_view, self.res_pin)

    def _ring_products(self, w, count, slot, residual):
        """Dot the current residual with the retained rows in storage order."""
        previous = self.fs_mat[w][:count]
        if self.gpu_math:
            try:
                return self.kernel.host(self.xp.asarray(previous) @ residual)
            except MemoryError as exc:
                warnings.warn(f'Anderson Gram fallback ({exc})', RuntimeWarning)
                self.gpu_math = False
        return previous @ self.fs_mat[w][slot]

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
        self._copy_to_history(w, slot, source, residual)
        del source
        products = self._ring_products(w, count, slot, residual) if kept else None
        del residual
        self._mix(w, ring.border(products, kept, diag), kept + [slot], nxt)

    def _mix(self, w, gram, order, nxt):
        """Solve the weights of a ring's Gram matrix on the host and mix the sources in slot order `order`."""
        if len(order) < 2:
            return
        self.kernel.memory()
        ah = _anderson_weights(gram)
        if ah is not None:
            self._mix_sources(w, ah, order, nxt)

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
            ah = _anderson_weights(products)
            if ah is not None:
                nxt[:, :, w] = sum(c * q for c, q in zip(ah, gs))
