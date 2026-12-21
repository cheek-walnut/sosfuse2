"""CPU-only KSPLIT comparison. Groups identify physical units, never staging pieces.

Call compare_tol with complete semantic groups, or compare_chunks with all pieces
of those groups. Missing/unwritten valid slots fail even when both sides agree.
"""

import os
from fractions import Fraction

import numpy as np


def tolerances(environ=None):
    env = os.environ if environ is None else environ
    values = []
    for name, default in (('RTOL', '1e-5'), ('ATOL', '1e-7')):
        key = 'SOSFUSE2_KSPLIT_VERIFY_' + name
        try:
            value = float(env.get(key, default))
        except (TypeError, ValueError):
            raise ValueError(f'E_KSPLIT_VERIFY: {key} must be finite and nonnegative') from None
        if not np.isfinite(value) or value < 0:
            raise ValueError(f'E_KSPLIT_VERIFY: {key} must be finite and nonnegative')
        values.append(value)
    return tuple(values)


# Arithmetic scratch is independent of the device transfer/window size. In
# particular, 16M device words must never become 16M float64 comparison records.
COMPARE_STAGE = 1 << 16


def _slice(value, shape, start, stop):
    """Slice a broadcast view without flattening/copying the complete domain.

    Lazy metadata providers receive flat [start, stop) offsets. They must be
    repeatable, since scales and comparisons traverse the same domain twice.
    """
    if callable(value):
        return np.asarray(value(start, stop))
    return np.broadcast_to(value, shape).flat[start:stop]


def _pieces(chunks, stage_size, *, reference_only=False):
    offset = 0
    for a, b, valid, groups in chunks:
        for start in range(0, b.size, stage_size):
            stop = min(start + stage_size, b.size)
            mask = _slice(valid, b.shape, start, stop).astype(bool, copy=False)
            indices = np.flatnonzero(mask)
            keys = _slice(groups, b.shape, start, stop)[mask]
            # Index first, then promote only this bounded piece.
            yield (
                None if reference_only else a.flat[start:stop][mask].astype('f8', copy=False),
                b.flat[start:stop][mask].astype('f8', copy=False),
                keys,
                indices + offset + start,
            )
        offset += b.size


def _reference_scales(chunks, stage_size):
    """One scale per group across every chunk, including groups with no finite references."""
    labels = None
    scale = np.empty(0)
    for _, b, keys, _ in _pieces(chunks, stage_size, reference_only=True):
        local, inv = np.unique(keys, return_inverse=True)
        if not len(local):
            continue
        local_scale = np.zeros(len(local))
        np.maximum.at(local_scale, inv, np.where(np.isfinite(b), np.abs(b), 0.0))
        merged = local if labels is None else np.union1d(labels, local)
        merged_scale = np.zeros(len(merged))
        if labels is not None:
            merged_scale[np.searchsorted(merged, labels)] = scale
        loc = np.searchsorted(merged, local)
        merged_scale[loc] = np.maximum(merged_scale[loc], local_scale)
        labels, scale = merged, merged_scale
    if labels is None:
        labels = np.array([], dtype=int)
    return labels, scale


def _ratio(delta, limit):
    # Zero error has zero cost even when the bound (or reference) is zero.
    return np.divide(delta, limit, out=np.where(delta == 0, 0.0, np.inf), where=limit > 0)


def _overflow_metrics(actual, reference, scale, r, alpha):
    """Resolve ties and ordering when both |a-b| and the bound overflow float64."""
    a, b, s = (Fraction(float(x)) for x in (actual, reference, scale))
    delta = abs(a - b)
    bound = Fraction(float(r)) * abs(b) + Fraction(float(alpha)) * s
    return delta > bound, float(delta / bound), float(delta / abs(b)), float(delta / s)


class _Comparison:
    """Reduce bounded pieces in input order. Only group sums and scalar diagnostics persist."""

    def __init__(self, labels, scale, r, alpha):
        self.labels = labels
        self.scale = scale
        self.r, self.alpha = r, alpha
        self.delta_sq = np.zeros(len(labels))
        self.reference_sq = np.zeros(len(labels))
        self.peak = self.first = self.failure = None
        self.emax = self.max_abs = self.max_rel = 0.0
        self.violations = 0

    def add(self, actual, reference, keys, indices):
        if not len(reference):
            return
        groups = np.searchsorted(self.labels, keys)
        scale = self.scale[groups]
        finite = np.isfinite(actual) & np.isfinite(reference)
        with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
            delta = np.where(finite, np.abs(actual - reference), np.inf)
            magnitude = np.abs(reference)
            bound = self.r * magnitude + self.alpha * scale
            bad = (~finite) | (delta > bound)
            error = _ratio(delta, bound)
            relative = _ratio(delta, magnitude)
            error[~finite] = relative[~finite] = np.inf
            norm_delta = _ratio(delta, scale)
            norm_ref = np.divide(reference, scale, out=np.zeros_like(reference), where=scale > 0)
            for i in np.flatnonzero(finite & np.isinf(delta) & np.isinf(bound)):
                bad[i], error[i], relative[i], norm_delta[i] = _overflow_metrics(
                    actual[i], reference[i], scale[i], self.r, self.alpha
                )
            # add.at preserves input accumulation order across staging boundaries.
            np.add.at(self.delta_sq, groups, norm_delta**2)
            np.add.at(self.reference_sq, groups, norm_ref**2)

        peak = int(error.argmax())
        if self.peak is None or error[peak] > self.emax:
            self.peak = int(indices[peak])
            self.emax = float(error[peak])
        self.max_abs = max(self.max_abs, float(delta.max()))
        self.max_rel = max(self.max_rel, float(relative.max()))
        self.violations += int(bad.sum())
        if self.first is None and bad.any():
            i = int(np.flatnonzero(bad)[0])
            self.first = int(indices[i])
            self.failure = (int(groups[i]), float(actual[i]), float(reference[i]))

    def result(self, details):
        with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
            l2 = np.sqrt(_ratio(self.delta_sq, self.reference_sq))

        def group(i):
            return dict(scale=float(self.scale[i]), rel_l2=float(l2[i]))

        failure_group = None
        if self.failure is not None:
            i, actual, reference = self.failure
            failure_group = dict(key=str(self.labels[i]), **group(i), actual=actual, reference=reference)
        return dict(
            pass_=not self.violations,
            E_inf=self.emax,
            violations=self.violations,
            max_abs=self.max_abs,
            max_rel=self.max_rel,
            groups={str(k): group(i) for i, k in enumerate(self.labels)} if details else {},
            first=None if self.first is None else [self.first],
            rtol=float(self.r),
            atol=float(self.alpha),
            peak=None if self.peak is None else [self.peak],
            failure_group=failure_group,
            scale_min=float(self.scale.min()) if len(self.scale) else 0.0,
            scale_max=float(self.scale.max()) if len(self.scale) else 0.0,
        )


def _compare(chunks, r, alpha, details, stage_size):
    if not all(np.isfinite(x) and x >= 0 for x in (r, alpha)):
        raise ValueError('E_KSPLIT_VERIFY: tolerances must be finite and nonnegative')
    if stage_size <= 0:
        raise ValueError('E_KSPLIT_VERIFY: stage_size must be positive')
    stage_size = min(stage_size, COMPARE_STAGE)
    chunks = [(np.asarray(a), np.asarray(b), mask, keys) for a, b, mask, keys in chunks]
    for a, b, _, _ in chunks:
        if a.shape != b.shape:
            return dict(
                pass_=False,
                E_inf=float('inf'),
                violations=1,
                max_abs=float('inf'),
                max_rel=float('inf'),
                groups={},
                first=None,
                rtol=float(r),
                atol=float(alpha),
                reason=f'shape {a.shape} vs {b.shape}',
            )

    labels, scale = _reference_scales(chunks, stage_size)
    comparison = _Comparison(labels, scale, r, alpha)
    for piece in _pieces(chunks, stage_size):
        comparison.add(*piece)
    return comparison.result(details)


def compare_tol(actual, reference, valid, groups, r=1e-5, alpha=1e-7, *, details=True, stage_size=COMPARE_STAGE):
    """Elementwise |a-b| <= r*|b| + alpha*max_group|b|; L2 is diagnostic.

    valid/groups broadcast to the exact array shape, or lazily provide flat
    slices. Groups are complete semantic domains, independent of stage_size.
    Nonfinite valid slots fail; zero error/zero bound gives E=0, otherwise inf.
    """
    out = _compare([(actual, reference, valid, groups)], r, alpha, details, stage_size)
    for key in ('first', 'peak'):
        if out.get(key) is not None:
            out[key] = [int(i) for i in np.unravel_index(out[key][0], np.shape(reference))]
    return out


def compare_chunks(chunks, r=1e-5, alpha=1e-7, *, details=True, stage_size=COMPARE_STAGE):
    """Compare retained pieces using global scales, without concatenating them.

    First/peak are flat indices in concatenated input order. Input arrays remain
    views; only fixed-size arithmetic scratch and per-group statistics are added.
    """
    return _compare(chunks, r, alpha, details, stage_size)


def log_summary(result):
    """Bounded diagnostics: never serialize the per-group table on a hot path."""
    out = {k: v for k, v in result.items() if k not in ('groups', 'failure_group', 'first')}
    if not result['pass_']:
        out.update(first=result['first'], failure_group=result.get('failure_group'))
    return out
