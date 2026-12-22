"""Anderson history of Solver.solve: the ring ledger, and on a stand-in device the ring placements and the
allocation failures that only a CUDA solve otherwise reaches. See device_double.py for what the stand-in leaves out.

Run with python -m pytest -q src/sosfuse2/tests/test_anderson_history.py
"""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from sosfuse2.foundation.top import Domain
from sosfuse2.solve.anderson import RING, _Ring
from sosfuse2.solve.source_iteration import Solver
from sosfuse2.tests.device_double import Array, Device

NS, SIZE = 2, 335  # source_size for L=24 without a stratosphere


def test_ring_order_and_gram_match_a_direct_computation():
    rng = np.random.default_rng(3)
    ring, rows, entered = _Ring(), np.zeros((RING, 9)), []
    for step in range(2 * RING + 3):  # the ring wraps twice
        residual = rng.integers(-9, 10, size=9).astype('f8')  # small integers: a misplaced row changes the matrix
        count = ring.length
        slot, kept = ring.push()
        rows[slot] = residual
        entered = (entered + [slot])[-RING:]
        assert kept + [slot] == entered  # oldest first, the new entry last
        gram = ring.border(rows[:count] @ residual if kept else None, kept, residual @ residual)
        np.testing.assert_allclose(gram, rows[entered] @ rows[entered].T, rtol=1e-3, atol=0.5)
        assert ring.length == min(step + 1, RING)


def problem(waves):
    rng = np.random.default_rng(7)
    shape = (NS, SIZE, waves)
    forcing = rng.uniform(0.1, 1, shape).astype('f4')
    contraction = rng.uniform(0.1, 0.75, shape).astype('f4')
    contraction[:, :, 0] = 0  # the first wavelength converges early and leaves the history
    return forcing, contraction


class HostKernel:
    xp = np
    L = 24
    domain = Domain(200)
    host = staticmethod(lambda value: value)
    sync = memory = staticmethod(lambda: None)


class DeviceKernel:
    L = 24
    domain = Domain(200)
    deterministic = False
    sync = memory = staticmethod(lambda: None)

    def __init__(self, xp):
        self.xp = xp

    def host(self, value):
        return value.get() if isinstance(value, Array) else np.asarray(value)


def solve(kernel, waves, storage, monkeypatch, *, free=None):
    """Solve x = forcing + contraction * x. free(reserve, source ring, residual ring) sets the free device bytes."""
    monkeypatch.setenv('SOSFUSE2_ANDERSON_HISTORY', storage)
    forcing, contraction = problem(waves)
    solver = Solver(SimpleNamespace(W=waves, geo=SimpleNamespace(ns=NS), kernel=kernel), None, prepared=True)
    if kernel.xp is np:
        solver.apply = lambda x: forcing + contraction * x
        solver.observer = lambda x: np.broadcast_to(x[0, 0], (7, 7, waves)).copy()
    else:
        on_device = kernel.xp.wrap(forcing), kernel.xp.wrap(contraction)
        solver.apply = lambda x: on_device[0] + on_device[1] * x
        solver.observer = lambda x: np.broadcast_to(x[0, 0].get(), (7, 7, waves)).copy()
        x = np.zeros((NS, SIZE, waves), 'f4')
        features = NS * SIZE + 6 * 7  # six stopping rows of seven views
        # place() sees room = free + 2 * x.nbytes - reserve
        room = free(solver._apply_vram_reserve(x) - 2 * x.nbytes, RING * x.nbytes, RING * waves * features * 4)
        monkeypatch.setattr('sosfuse2.backends.vram_budget.available_memory', lambda xp: room)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        field, stats = solver.solve(max_eval=24, tolerance=1e-5)
    assert stats['evaluations'] > RING + 2  # the rings wrapped
    assert stats['history'][1]['converged'][0] and not all(stats['history'][1]['converged'])
    host = field.get() if isinstance(field, Array) else field
    np.testing.assert_allclose(host, forcing / (1 - contraction), rtol=1e-3, atol=0)
    return host, solver.timings['anderson_ring'], [str(w.message) for w in caught]


PLACEMENTS = dict(
    # name: (wavelengths, free device bytes, ring placement, an operation only this path performs)
    rings=(15, lambda reserve, sources, residuals: reserve + sources + residuals, 'device', 'copyto'),
    sources=(15, lambda reserve, sources, residuals: reserve + sources, 'device-sources', 'copyto'),
    staged=(15, lambda reserve, sources, residuals: 100 << 20, 'host', 'matmul'),  # products and mixing on the device
    pinned=(3, lambda reserve, sources, residuals: 100 << 20, 'host', 'pinned'),  # three wavelengths are not staged
)


@pytest.mark.parametrize('name', PLACEMENTS)
def test_host_history_on_a_device_matches_numpy(name, monkeypatch):
    waves, free, placement, operation = PLACEMENTS[name]
    reference, ring, _ = solve(HostKernel(), waves, 'host', monkeypatch)
    assert ring == 'host'
    device = Device()
    field, ring, warned = solve(DeviceKernel(device), waves, 'host', monkeypatch, free=free)
    assert ring == placement and not warned
    assert device.calls[operation]
    assert (device.calls['matmul'] > 0) == (name != 'pinned')  # device products: device residuals or staged rows
    np.testing.assert_allclose(field, reference, rtol=1e-3, atol=0)


FAILURES = dict(
    # name: (free device bytes, failing operation, warning, ring placement afterwards)
    ring=(
        lambda reserve, sources, residuals: reserve + sources + residuals,
        ('copy', (NS, SIZE), 40),
        'Anderson device ring fallback',
        'host',
    ),
    gram=(lambda reserve, sources, residuals: 100 << 20, ('matmul', None, 9), 'Anderson Gram fallback', 'host'),
    mix=(lambda reserve, sources, residuals: 100 << 20, ('multiply', None, 11), 'Anderson mixing fallback', 'host'),
)


@pytest.mark.parametrize('name', FAILURES)
def test_device_allocation_failure_continues_on_the_host(name, monkeypatch):
    free, fail, message, placement = FAILURES[name]
    reference, _, _ = solve(HostKernel(), 15, 'host', monkeypatch)
    device = Device(fail)
    field, ring, warned = solve(DeviceKernel(device), 15, 'host', monkeypatch, free=free)
    assert len(warned) == 1 and warned[0].startswith(message)
    assert ring == placement
    assert device.calls['matmul'] > 9  # the device products resume: after the ring moved, or at the next evaluation
    np.testing.assert_allclose(field, reference, rtol=1e-3, atol=0)


def test_nonfinite_source_of_a_converged_wavelength_is_reported(monkeypatch):
    monkeypatch.setenv('SOSFUSE2_ANDERSON_HISTORY', 'device')
    forcing, contraction = problem(3)
    solver = Solver(SimpleNamespace(W=3, geo=SimpleNamespace(ns=NS), kernel=HostKernel()), None, prepared=True)
    calls = []

    def apply(x):
        calls.append(1)
        out = forcing + contraction * x
        if len(calls) == 4:  # wavelength 0 converged at the second evaluation and is frozen from then on
            out[0, 0, 0] = np.nan
        return out

    solver.apply = apply
    solver.observer = lambda x: np.broadcast_to(x[0, 0], (7, 7, 3)).copy()
    with pytest.raises(RuntimeError, match='E_NONFINITE_SOURCE: 1 values after evaluation 4'):
        solver.solve(max_eval=24, tolerance=1e-5)


def test_nonfinite_observer_box_is_reported(monkeypatch):
    """A non-finite stopping box with a finite source stops at once instead of running to E_NOT_CONVERGED."""
    monkeypatch.setenv('SOSFUSE2_ANDERSON_HISTORY', 'device')
    forcing, contraction = problem(3)
    solver = Solver(SimpleNamespace(W=3, geo=SimpleNamespace(ns=NS), kernel=HostKernel()), None, prepared=True)
    calls = []
    boxes = []

    def apply(x):
        calls.append(1)
        return forcing + contraction * x

    def observer(x):
        boxes.append(1)
        out = np.broadcast_to(x[0, 0], (7, 7, 3)).copy()
        if len(boxes) >= 2:  # from the boxes of the first evaluated source on
            out[2, 3, 1] = np.nan
        return out

    solver.apply = apply
    solver.observer = observer
    with pytest.raises(RuntimeError, match='E_NONFINITE_OBSERVER: 1 values after evaluation 1'):
        solver.solve(max_eval=24, tolerance=1e-5)
    assert len(calls) == 1


def _monitored_solver(observer, calls):
    forcing, contraction = problem(3)

    def apply(x):
        calls.append(1)
        return forcing + contraction * x

    solver = Solver(SimpleNamespace(W=3, geo=SimpleNamespace(ns=NS), kernel=HostKernel()), None, prepared=True)
    solver.apply = apply
    solver.observer = observer
    return solver


def test_nonfinite_stopping_box_before_the_first_evaluation_is_reported(monkeypatch):
    """An infinite stopping box of the initial source stops before the first evaluation."""
    monkeypatch.setenv('SOSFUSE2_ANDERSON_HISTORY', 'device')
    calls = []

    def observer(x):
        out = np.broadcast_to(x[0, 0], (7, 7, 3)).copy()
        out[0, 0, 2] = np.inf
        return out

    with pytest.raises(RuntimeError, match='E_NONFINITE_OBSERVER: 1 values before evaluation 1'):
        _monitored_solver(observer, calls).solve(max_eval=24, tolerance=1e-5)
    assert calls == []


def test_nonfinite_record_box_does_not_stop_the_iteration(monkeypatch):
    """The recorded box of the extended top (the last row, -18 deg) is a diagnostic: a NaN there neither stops the
    solve nor keeps it from converging, and the record keeps the NaN."""
    monkeypatch.setenv('SOSFUSE2_ANDERSON_HISTORY', 'device')
    calls = []

    def observer(x):
        out = np.broadcast_to(x[0, 0], (7, 7, 3)).copy()
        out[6, 4, 1] = np.nan
        return out

    solver = _monitored_solver(observer, calls)
    assert len(solver.monitor_sets['stop']) == 6 and solver.monitor_sets['record'] == [-18]
    with np.errstate(invalid='ignore'):
        _, stats = solver.solve(max_eval=24, tolerance=1e-5)
    assert all(stats['converged']) and len(calls) < 24
    assert np.isnan(stats['history'][-1]['record_observer_relative'][0][1])  # [record row][wavelength]


def test_atomic_json_nulls_only_nonfinite_record_diagnostics(tmp_path, monkeypatch):
    """Non-finite values in source_solve.history[].record_observer_relative become null on a save copy only;
    the in-memory solve record stays untouched and any other non-finite field is still refused."""
    import json
    from sosfuse2.jobs.run_storage import atomic_json

    monkeypatch.setenv('SOSFUSE2_ANDERSON_HISTORY', 'device')
    calls = []

    def observer(x):
        out = np.broadcast_to(x[0, 0], (7, 7, 3)).copy()
        out[6, 4, 1] = np.nan
        return out

    solver = _monitored_solver(observer, calls)
    with np.errstate(invalid='ignore'):
        _, stats = solver.solve(max_eval=24, tolerance=1e-5)

    for key, payload in (('single', dict(source_solve=stats)), ('chunks', dict(source_solve=[stats]))):
        path = tmp_path / f'{key}.json'
        atomic_json(path, payload)
        loaded = json.loads(path.read_text())
        saved = loaded['source_solve'] if key == 'single' else loaded['source_solve'][0]
        row = saved['history'][-1]['record_observer_relative'][0]
        assert row[1] is None and np.isfinite(row[0]) and np.isfinite(row[2])
        assert np.isnan(stats['history'][-1]['record_observer_relative'][0][1])

    bad_obs = dict(source_solve=dict(history=[dict(observer_relative=[0.0, float('nan')])]))
    with pytest.raises(ValueError):
        atomic_json(tmp_path / 'bad_obs.json', bad_obs)
    with pytest.raises(ValueError):
        atomic_json(tmp_path / 'bad_top.json', dict(value=float('inf')))
