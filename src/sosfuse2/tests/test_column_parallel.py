"""Cold parallel column builds agree with serial builds to rtol 1e-3 on the CPU.
Kinds: bundle_columns.end_columns (strato and density), host_cache.endpoint_columns (endpoint02 build).

Real rays: the first 404,496 rays (the ground bundle) of the full-grid packed geometry cache; `old` and the
usstd76 density optics come from the production solver constructor (plan_queue.probe -> create_configured).
The production function bundle_columns.end_columns runs with the column cache off.
The test asserts that the parallel path really ran (its PHASE event), not a serial fallback; a second test injects a
worker exception and compares the fallback result with a fresh serial build at the same tolerance.

Run: python -B -m pytest -q --pyargs sosfuse2.tests.test_column_parallel
"""

from sosfuse2.backends.transport_settings import Device, Diagnostics, Mlx, Transport
from sosfuse2.solve import endpoint_cells
from sosfuse2.solve import ray_bundle
from sosfuse2.solve.bundle_columns import end_columns
import contextlib
import io
import json
from sosfuse2.atmosphere.column_settings import ColumnSettings
from sosfuse2.precompute.preparation_settings import Preparation
import tempfile
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from sosfuse2.precompute import column_parallel
from sosfuse2.jobs import plan_queue, plan_survey
from sosfuse2.tests import test_plan_queue as tp

from sosfuse2.checks.numerical_checks import assert_equivalent


def flaky_segments(segments, p, d, n):
    """The accepted segments, except a worker fails on the bundle's short last chunk (404,496 = 197 x 2048 + 1040):
    the other tasks complete and write their rows first, so the serial rerun starts from a partly written array."""
    if len(d) < 2048:
        raise RuntimeError('E_TEST_WORKER_FAILURE')
    return segments(p, d, n)


@unittest.skipIf(tp.DATA is None, 'packed full-grid geometry cache not found (set SOSFUSE2_TEST_DATA_ROOT)')
class ColumnParallelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sosfuse2.jobs import run_state as rv
        from sosfuse2.solve.source_solver import Kernel
        from sosfuse2.atmosphere.stratosphere import profile_config

        options = plan_queue.parser().parse_args(['--states', str(tp.LUT2), '--geometry-cache', '.', '--out', 'x'])
        options.reduced = False
        state = rv.effective_state(
            next(s for s in rv.read_states(tp.LUT2) if s['id'] == 'B22s5_tau0p01_aod0p15'), options
        )
        with tempfile.TemporaryDirectory() as tmp:
            # These ray bundles are the recorded nr20/nphi64 geometry, not the new V14 default.
            options.settings_json = Path(tmp) / 'settings.json'
            options.settings_json.write_text(json.dumps(dict(nr=20, h_refine='none', nphi=64)))
            from sosfuse2.solve.solver_settings import SolverSettings
            cls.p = plan_survey.probe(
                state, rv.settings_for(options), tp.DATA['geometry_cache'], Path(tmp), SolverSettings()
            )
        host, _ = endpoint_cells.PackedCache(tp.DATA['geometry_cache'] / tp.geometry_signature() / 'packed', workers=None).open()
        cls.rays = rays = 404496
        co = np.asarray(host['cell_off'])
        cls.cells = cells = int(np.searchsorted(co, rays))
        off = co[: cells + 1].copy()
        off[-1] = rays
        cls.arrays = dict(
            cell_off=off,
            starts=np.asarray(host['starts'][:cells]),
            dirs=np.asarray(host['dirs'][:rays]),
            end_col=np.asarray(host['end_col'][:rays]),
        )
        cls.c = dict(strato_old=cls.p.old, strato_profile=profile_config(state), density_optics=cls.p.s.density_optics)
        cls.kernel = Kernel(
            backend='numpy', transport=Transport(),
            device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
        )

    def run_kind(self, kind, workers):
        """(array, column_parallel events) of one cold build through the production method."""
        from sosfuse2.precompute import host_cache

        bundle = ray_bundle.Bundle.__new__(ray_bundle.Bundle)
        bundle.arrays = self.arrays
        bundle.rays = self.rays
        bundle.cells = self.cells
        text = io.StringIO()
        self.p.old.columns = ColumnSettings(main_method='gl24')
        self.p.scope.preparation = Preparation(column_workers=workers)
        self.c.update(columns=self.p.old.columns, preparation=self.p.scope.preparation)
        with contextlib.redirect_stdout(text):
            if kind == 'strato':
                value = end_columns(self.kernel, bundle, self.c, 'strato')
            elif kind == 'density':
                value = end_columns(self.kernel, bundle, self.c, 'density')
            else:  # host-cache endpoint02 build only (no cache file is read or written)
                with (
                    tempfile.TemporaryDirectory() as tmp,
                    mock.patch.object(host_cache, 'cached', lambda folder, key, build, compressed=False: build()),
                ):
                    value = host_cache.endpoint_columns(
                        self.p.s, self.arrays, self.c['density_optics'], Path(tmp), tp.geometry_signature()
                    )
        events = [json.loads(line) for line in text.getvalue().splitlines() if '"column_parallel"' in line]
        return np.asarray(value), events

    def test_parallel_matches_serial(self):
        self.assertGreaterEqual(self.rays, column_parallel.MIN_RAYS)
        for kind in ('strato', 'density', 'endpoint'):
            a, events = self.run_kind(kind, 1)
            self.assertEqual(events, [], kind)
            b, events = self.run_kind(kind, 3)
            self.assertEqual([e['result'] for e in events], ['parallel'], kind)
            assert_equivalent(b, a, rtol=1e-3)
            self.assertTrue(np.isfinite(a).all())

    def test_worker_failure_falls_back_to_serial(self):
        freeze = column_parallel.freeze
        flaky = lambda namespace, names: freeze(
            SimpleNamespace(
                 **(vars(namespace) | dict(geometry_segments=partial(flaky_segments, namespace.geometry_segments)))
            ),
            names,
        )
        for kind in ('strato', 'density', 'endpoint'):
            a, _ = self.run_kind(kind, 1)
            with mock.patch.object(column_parallel, 'freeze', flaky):
                b, events = self.run_kind(kind, 3)
            self.assertEqual(
                [(e['result'], e['reason']) for e in events], [('fallback', 'E_TEST_WORKER_FAILURE')], kind
            )
            assert_equivalent(b, a, rtol=1e-3)


def spawn_columns(tmp_path, monkeypatch, *, two_layer=False, drift=False):
    from sosfuse2.atmosphere import density
    from sosfuse2.solve.ray_geometry import normal_state
    from sosfuse2.tests.test_solver_promotion import context_solver

    state = normal_state()
    if two_layer:
        state['troposphere_profile'] = {'status': 'enabled', 'model': 'two_layer'}
    _, ctx, _ = context_solver(tmp_path, state=state)
    old = ctx.b.sh.old
    optics = density.build(state)
    starts = np.array([[0.0, 0.0, old.R + 0.1]])
    mu = np.linspace(-0.2, 1.0, 12)
    dirs = np.column_stack([np.sqrt(1 - mu * mu), np.zeros(len(mu)), mu])
    p = np.broadcast_to(starts, dirs.shape)
    base = old.total_columns(p, dirs, 24)
    serial = density.correct_columns(p, dirs, base, old, optics, 24)
    out = base.copy()
    old.columns = ColumnSettings(main_method='gl24')
    monkeypatch.setattr(column_parallel, 'MIN_RAYS', 1)
    monkeypatch.setattr(column_parallel, 'CHUNK', 4)
    monkeypatch.setattr(column_parallel, 'TASK_CHUNKS', 1)
    if drift:
        monkeypatch.setattr(
            column_parallel, 'SOURCE_HASHES', dict(column_parallel.SOURCE_HASHES, **{'rays/shell_segments.py': 'drift'})
        )
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        success = column_parallel.parallel_columns(
            out, 'density', starts, np.array([0, len(dirs)]), dirs, old, optics, count=2
        )
    if not success:
        out[:] = density.correct_columns(p, dirs, out, old, optics, 24)
    events = [json.loads(line) for line in log.getvalue().splitlines() if '"column_parallel"' in line]
    np.testing.assert_allclose(out, serial, rtol=1e-3, atol=0)
    return success, events


def test_column_spawn_default_and_two_layer(tmp_path, monkeypatch):
    for two_layer in (False, True):
        success, events = spawn_columns(tmp_path / str(two_layer), monkeypatch, two_layer=two_layer)
        assert success and [(e['result'], e['reason']) for e in events] == [('parallel', None)]


def test_worker_source_drift_keeps_parent_reason_and_serial_result(tmp_path, monkeypatch):
    success, events = spawn_columns(tmp_path, monkeypatch, drift=True)
    assert not success
    assert [(e['result'], e['reason']) for e in events] == [('fallback', 'E_COLUMN_WORKER_SOURCE_DRIFT')]


def irregular_cells():
    # Two empty cells, a cell spanning two batches and a final partial batch.
    starts = np.array([[0., 0., 6371. + h] for h in [0.2, 0.5, 7., 22., 50.]])
    offsets = np.array([0, 0, 3, 12, 12, 17])
    mu = np.linspace(-0.15, 0.7, offsets[-1])
    dirs = np.column_stack((np.sqrt(1 - mu * mu), np.zeros_like(mu), mu))
    return starts, offsets, dirs


@pytest.mark.parametrize('kind', ['strato', 'density'])
def test_partial_worker_then_serial_retry_keeps_global_cell_ownership(kind, tmp_path, monkeypatch):
    """A task starts inside a cell, spans chunks and writes before a sibling task fails."""
    from sosfuse2.atmosphere import density, stratosphere
    from sosfuse2.solve.ray_geometry import normal_state
    from sosfuse2.tests.test_solver_promotion import context_solver

    state = normal_state()
    _, context, _ = context_solver(tmp_path, state=state)
    old = context.b.sh.old
    starts, offsets, dirs = irregular_cells()
    origins = np.repeat(starts, np.diff(offsets), axis=0)
    if kind == 'density':
        parameter = density.build(state)
        out = old.total_columns(origins, dirs, 24).astype('f4')
        expected = density.correct_columns(origins, dirs, out, old, parameter, 24)
    else:
        parameter = stratosphere.profile_config(state)
        out = np.full(len(dirs), np.nan, 'f4')
        expected = stratosphere.columns(origins, dirs, old, parameter, 24).astype('f4')

    def partial_build(result, method, points, offsets, directions, engine, profile, count):
        names = ['geometry_segments', 'probe', 'columns']
        frozen = column_parallel.freeze(engine, names)
        column_parallel._init(frozen, method, points, offsets, profile, column_parallel.SOURCE_HASHES)
        selected = slice(2, 15)
        base = result[selected].copy() if method == 'density' else None
        lo, parts = column_parallel._run((2, directions[selected], base))
        assert lo == 2 and [len(values) for values in parts] == [4, 4, 4, 1]
        result[selected] = np.concatenate(parts)
        np.testing.assert_array_equal(result[selected], expected[selected])
        return False

    monkeypatch.setattr(column_parallel, '_WORKER', {})
    monkeypatch.setattr(column_parallel, 'CHUNK', 4)
    monkeypatch.setattr(column_parallel, 'parallel_columns', partial_build)
    coordinates = dict(starts=starts, cell_off=offsets, dirs=dirs)
    assert column_parallel.fill_columns(out, kind, coordinates, old, parameter, 2) is out
    np.testing.assert_array_equal(out, expected)


def test_strato_table_threads_keep_irregular_cell_ownership(monkeypatch):
    from sosfuse2.atmosphere import column_sidecars, stratosphere
    from sosfuse2.rays import shell_segments

    monkeypatch.setattr(column_parallel, 'MIN_RAYS', 1)
    monkeypatch.setattr(column_parallel, 'TASK_CHUNKS', 1)
    monkeypatch.setattr(column_parallel, 'CHUNK', 4)
    old = SimpleNamespace(probe=shell_segments, columns=ColumnSettings(), table_cache=None)
    starts, offsets, dirs = irregular_cells()
    profile = stratosphere.profile_config({})
    serial = np.zeros(len(dirs), 'f4')
    parallel = np.full_like(serial, np.nan)
    column_sidecars.fill(serial, 'strato', starts, offsets, dirs, old, profile)
    column_parallel.parallel_columns(parallel, 'strato', starts, offsets, dirs, old, profile, count=3)
    np.testing.assert_array_equal(parallel, serial)


if __name__ == '__main__':
    unittest.main(verbosity=2)
