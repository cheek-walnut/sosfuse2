"""Host-only checks of the launch split (device profile, adaptive chunks, budget); no CUDA, no engine.

Run with python -B -m pytest -q --pyargs sosfuse2.tests.test_launch_split
"""

from sosfuse2.foundation import paths
import os
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import pytest
from sosfuse2.backends import device_profile
from sosfuse2.solve.launch_budget import LaunchBudget


class FakeXP:
    """Events whose elapsed time is scripted per launch (milliseconds)."""

    def __init__(self, seconds):
        self.seconds = list(seconds)
        self.cuda = SimpleNamespace(
            Event=lambda: SimpleNamespace(record=lambda: None, synchronize=lambda: None),
            get_elapsed_time=lambda a, b: 1000.0 * self.seconds.pop(0),
        )


def kernel(profile_env, seconds=()):
    with mock.patch.dict(os.environ, profile_env, clear=False):
        k = LaunchBudget(FakeXP(seconds))
        k._device = device_profile.select(None)
        k.launch_log = dict(
            profile=k._device[0],
            reason='test',
            budget_seconds=k._device[1]['launch_budget_seconds'],
            target_seconds=k._device[1]['launch_target_seconds'],
            launches=0,
            gpu_seconds=0.0,
            max_seconds=0.0,
            by_kind={},
        )
    return k


ENV_KEYS = (
    'SOSFUSE2_DEVICE_PROFILE',
    'SOSFUSE2_LAUNCH_CELLS',
    'SOSFUSE2_LAUNCH_BUDGET_SECONDS',
    'SOSFUSE2_LAUNCH_TARGET_SECONDS',
    'SOSFUSE2_LAUNCH_PAUSE_MS',
)


class LaunchSplit(unittest.TestCase):
    def setUp(self):
        self.saved = {k: os.environ.pop(k) for k in ENV_KEYS if k in os.environ}

    def tearDown(self):
        for k in ENV_KEYS:
            os.environ.pop(k, None)
        os.environ.update(self.saved)

    def test_profile_selection(self):
        self.assertEqual(device_profile.select('NVIDIA GeForce RTX 3080')[0], 'split')
        self.assertEqual(device_profile.select('NVIDIA GeForce RTX 4090')[0], 'cuda')
        self.assertEqual(device_profile.select(None)[0], 'mac')
        with mock.patch.dict(os.environ, {'SOSFUSE2_DEVICE_PROFILE': 'split'}):
            name, p, _ = device_profile.select('NVIDIA GeForce RTX 4090')
            self.assertEqual((name, p['launch_budget_seconds']), ('split', 30.0))
        with mock.patch.dict(os.environ, {'SOSFUSE2_DEVICE_PROFILE': 'nope'}):
            with self.assertRaises(ValueError):
                device_profile.select(None)
        with mock.patch.dict(os.environ, {'SOSFUSE2_LAUNCH_CELLS': '408'}):
            self.assertEqual(device_profile.select('NVIDIA GeForce RTX 3080')[1]['launch_cells_fixed'], 408)

    def test_unknown_profile_names_are_rejected(self):
        for name in ('retired-profile', 'no-such-profile'):
            with self.subTest(name=name), mock.patch.dict(os.environ, {'SOSFUSE2_DEVICE_PROFILE': name}):
                with self.assertRaisesRegex(ValueError, 'E_DEVICE_PROFILE: unknown'):
                    device_profile.select()

    def test_modes(self):
        k = kernel({'SOSFUSE2_DEVICE_PROFILE': 'split'})
        self.assertEqual(k.launch_mode(1500), ('adaptive', None))
        k = kernel({'SOSFUSE2_DEVICE_PROFILE': 'cuda'})
        self.assertEqual(k.launch_mode(1500), ('single', 1500))
        k = kernel({'SOSFUSE2_DEVICE_PROFILE': 'cuda', 'SOSFUSE2_LAUNCH_CELLS': '408'})
        self.assertEqual(k.launch_mode(1500), ('fixed', 408))
        self.assertEqual(k.launch_mode(300), ('single', 300))

    def run_chunks(self, k, seconds_of, n=1500, per=10.0):
        cum = np.r_[0, np.cumsum(np.full(n, per))]
        c0, sizes = 0, []
        while c0 < n:
            c1 = k.next_chunk_end('kind', c0, n, None, cum)
            self.assertGreater(c1, c0)
            k.xp.seconds.append(seconds_of(c1 - c0))
            k.timed_launch('kind', lambda *a, **kw: None, (c1 - c0,), (256,), (), 0, c1 - c0, cum, c0, c1)
            sizes.append(c1 - c0)
            c0 = c1
        return sizes

    def test_adaptive_chunks_cover_grid_probe_first_and_bounded_growth(self):
        k = kernel({'SOSFUSE2_DEVICE_PROFILE': 'split'})
        sizes = self.run_chunks(k, lambda u: 0.02 * u)
        self.assertEqual(sum(sizes), 1500)
        self.assertEqual(sizes[0], k.device()[1]['launch_cells_initial'] // LaunchBudget.PROBE_DIVISOR)
        for a, b in zip(sizes, sizes[1:-1]):
            self.assertLessEqual(b, max(int(1.5 * a), a + 1))
        self.assertLessEqual(k.launch_log['max_seconds'], k.device()[1]['launch_target_seconds'] * 1.5)

    def test_latency_floor_does_not_collapse_chunks(self):
        # t = 0.8 s + 0.01 s/cell (measured: one cell ~0.8 s): chunks must grow past a few cells, not stay at 1.
        k = kernel({'SOSFUSE2_DEVICE_PROFILE': 'split'})
        sizes = self.run_chunks(k, lambda u: 0.8 + 0.01 * u)
        self.assertGreater(max(sizes), 20)
        self.assertLess(len(sizes), 150)
        self.assertLessEqual(k.launch_log['max_seconds'], 4.0)

    def test_heavy_cells_fill_the_multiprocessors(self):
        # One block per cell, 68 multiprocessors: a launch of up to 68 cells lasts as long as its largest cell, here
        # 1.5 to 2.2 s against the 2.5 s target. The affine prediction alone allows one cell per launch.
        work = 10.0 + 4.7 * (np.arange(1500) % 63) / 62
        cum = np.r_[0, np.cumsum(work)]
        sizes = {}
        for side in (0, 68):
            k = kernel({'SOSFUSE2_DEVICE_PROFILE': 'split'})
            k._multiprocessors = side
            c0, sizes[side] = 0, []
            while c0 < 1500:
                c1 = k.next_chunk_end('kind', c0, 1500, None, cum)
                c1 = k.side_by_side_end('kind', c0, c1, 1500, None, cum, 1, 1e9)
                k.xp.seconds.append(0.15 * max(work[c0:c1].max(), work[c0:c1].sum() / 68))
                k.timed_launch('kind', lambda *a, **kw: None, (c1 - c0,), (128,), (), 0, c1 - c0, cum, c0, c1)
                sizes[side].append(c1 - c0)
                c0 = c1
            self.assertLessEqual(k.launch_log['max_seconds'], 2.21)
        self.assertGreater(len(sizes[0]), 700)
        self.assertLess(len(sizes[68]), 30)
        self.assertEqual(sizes[68][0], sizes[0][0])  # nothing is extended before a launch was measured
        self.assertEqual(max(sizes[68]), 68)
        # Two blocks per cell halve the cells of a launch; a fixed step, the static work limit and a predicted time
        # above the cap keep cells out; without a launch of the kind that fitted side by side the chunk stays.
        self.assertEqual(k.side_by_side_end('kind', 0, 1, 1500, None, cum, 2, 1e9), 1)
        k._launch_obs['kind'] = [(12.0, 1.8, 1, 12.0)]
        self.assertEqual(k.side_by_side_end('kind', 0, 1, 1500, None, cum, 2, 1e9), 34)
        self.assertEqual(k.side_by_side_end('kind', 0, 1, 1500, 20, cum, 1, 1e9), 20)
        self.assertEqual(k.side_by_side_end('kind', 0, 1, 1500, None, cum, 1, (float(cum[5]) + 1.0) / 24.0), 5)
        self.assertEqual(k.side_by_side_end('other', 0, 1, 1500, None, cum, 1, 1e9), 1)
        k._launch_obs['kind'] = [(100.0, 150.0, 10, 10.0)]  # 15 s per unit of the largest cell: 1.3 x 15 x 10 > 24 s
        self.assertEqual(k.side_by_side_end('kind', 0, 1, 1500, None, cum, 1, 1e9), 1)
        # The affine prediction of the summed work holds the extension as well: after one cell of 1e7 took 1.8 s,
        # 68 cells are predicted at 33.7 s, above the 24 s cap and the 30 s budget, so fewer cells join. With the
        # time budget off the static work limit of the pre-launch budget still stands.
        heavy = np.arange(1501) * 1e7
        k._launch_obs['kind'] = [(1e7, 1.8, 1, 1e7)]
        self.assertAlmostEqual(k.predict_seconds('kind', heavy[68]), 33.696)
        end = k.side_by_side_end('kind', 0, 1, 1500, None, heavy, 1, 1 << 26)
        self.assertEqual(end, 47)
        self.assertLessEqual(k.predict_seconds('kind', heavy[end]), 24.0)
        k._device[1]['launch_budget_seconds'] = None
        self.assertEqual(k.side_by_side_end('kind', 0, 1, 1500, None, 10 * heavy, 1, 1 << 26), 16)  # 16e8 <= 24 x 2**26

    def test_slow_measurement_halves_before_launch(self):
        k = kernel({'SOSFUSE2_DEVICE_PROFILE': 'split'}, seconds=[1.0, 4.5])
        cum = np.r_[0, np.cumsum(np.full(1500, 10.0))]
        c1 = k.next_chunk_end('kind', 0, 1500, None, cum)
        k.timed_launch('kind', lambda *a, **kw: None, (c1,), (256,), (), 0, c1, cum, 0, c1)
        c2 = k.next_chunk_end('kind', c1, 1500, None, cum)
        k.timed_launch('kind', lambda *a, **kw: None, (c2 - c1,), (256,), (), 0, c2 - c1, cum, c1, c2)
        c3 = k.next_chunk_end('kind', c2, 1500, None, cum)
        self.assertLess(c3 - c2, c2 - c1)
        self.assertLessEqual(k.predict_seconds('kind', cum[c3] - cum[c2]), 0.8 * 5.0)

    def test_one_unit_predicted_over_cap_stops_before_launch(self):
        k = kernel(
            {'SOSFUSE2_DEVICE_PROFILE': 'split', 'SOSFUSE2_LAUNCH_BUDGET_SECONDS': '5'}, seconds=[4.9]
        )  # 5 s test launch budget
        cum = np.r_[0, np.cumsum(np.full(100, 10.0))]
        c1 = k.next_chunk_end('kind', 0, 100, None, cum)
        k.timed_launch('kind', lambda *a, **kw: None, (c1,), (256,), (), 0, c1, cum, 0, c1)
        with self.assertRaises(RuntimeError) as e:
            k.next_chunk_end('kind', c1, 100, None, cum)
        self.assertIn('not launched', str(e.exception))

    def test_first_light_split_rule(self):
        c2 = (
            'GROUND_PHASE_BATCH,LANE_ATTEN,LANE_GROUND,LM_LUT,PHASE1_TRACE3,PHASE2_NOBARRIER,POINT_NOINLINE,'
            'RAY_CONST_SHARED,SH_AUX,SH_AUX_PAIR,SPECIALIZE,TRANSPORT_WAVE_LANES'
        ).split(',')
        split = device_profile.select('NVIDIA GeForce RTX 3080')
        cuda = device_profile.select('NVIDIA GeForce RTX 4090')
        err = device_profile.first_light_split_error
        self.assertIsNone(err(c2, False, *split[:2]))  # retired names select default split transport
        self.assertIn('E_LAUNCH_BUDGET_CONFIG', err(['EXP_SECTION_CLOCKS'], False, *split[:2]))
        self.assertIsNone(err(c2 + ['ACC_GLOBAL', 'FL_RAYSPLIT'], False, *split[:2]))
        self.assertIsNone(err(c2, False, *cuda[:2]))  # cuda launches whole grids
        for name in ('C3', 'C3_nostrato'):
            import json

            flags = json.loads((paths.CONFIGS / f'{name}.json').read_text())['kernel_flags']
            self.assertIsNone(err(flags, name == 'C3', *split[:2]))

    def test_split_never_launches_whole_grid(self):
        k = kernel({'SOSFUSE2_DEVICE_PROFILE': 'split', 'SOSFUSE2_LAUNCH_TARGET_SECONDS': '0'})
        with self.assertRaises(RuntimeError) as e:
            k.launch_mode(1500)
        self.assertIn('E_LAUNCH_BUDGET_CONFIG', str(e.exception))
        self.assertEqual(k.launch_mode(1), ('single', 1))
        k = kernel({'SOSFUSE2_DEVICE_PROFILE': 'split', 'SOSFUSE2_LAUNCH_CELLS': '408'})
        self.assertEqual(k.launch_mode(1500), ('fixed', 408))
        self.assertEqual(k.launch_mode(300), ('fixed', 300))

    def test_fixed_step_is_only_an_upper_bound_on_split(self):
        k = kernel({'SOSFUSE2_DEVICE_PROFILE': 'split', 'SOSFUSE2_LAUNCH_CELLS': '408'})
        cum = np.r_[0, np.cumsum(np.full(1500, 10.0))]
        c0, sizes = 0, []
        while c0 < 1500:
            c1 = k.next_chunk_end('kind', c0, 1500, 408, cum)
            k.xp.seconds.append(0.79 + 0.0134 * (c1 - c0))  # fixed and per-cell costs
            k.timed_launch('kind', lambda *a, **kw: None, (c1 - c0,), (256,), (), 0, c1 - c0, cum, c0, c1)
            sizes.append(c1 - c0)
            c0 = c1
        self.assertEqual(sizes[0], k.device()[1]['launch_cells_initial'] // LaunchBudget.PROBE_DIVISOR)
        self.assertLessEqual(max(sizes), 408)
        self.assertLessEqual(k.launch_log['max_seconds'], 4.0)

    def test_budget_raises_after_the_launch(self):
        k = kernel({'SOSFUSE2_DEVICE_PROFILE': 'split', 'SOSFUSE2_LAUNCH_BUDGET_SECONDS': '5'}, seconds=[5.2])
        calls = []
        with self.assertRaises(RuntimeError) as e:
            k.timed_launch('kind', lambda *a, **kw: calls.append(a), (1,), (256,), (), 0, 1)
        self.assertIn('E_LAUNCH_BUDGET', str(e.exception))
        self.assertEqual(len(calls), 1)

    def test_no_budget_launches_without_events(self):
        k = kernel({'SOSFUSE2_DEVICE_PROFILE': 'mac'}, seconds=[])
        calls = []
        self.assertEqual(k.timed_launch('kind', lambda *a, **kw: calls.append(a), (1,), (256,), (), 0, 1), 0.0)
        self.assertEqual(len(calls), 1)


def test_launch_cells_non_ascii_digit_is_coded(monkeypatch):
    """str.isdigit() accepts superscript digits that int() refuses: they are E_LAUNCH_CELLS like any other bad value."""
    import pytest

    monkeypatch.setenv('SOSFUSE2_LAUNCH_CELLS', '\u00b2')
    with pytest.raises(ValueError, match='^E_LAUNCH_CELLS'):
        device_profile.select()


def test_layered_ray_split_caps_each_launch():
    from sosfuse2.solve.launch_budget import layer_block_cap, LAYER_FIRST_BLOCK_RATE
    from sosfuse2.solve.ray_launch import _layer_ray_end

    profile = dict(launch_budget_seconds=1, launch_target_seconds=1)
    rays = np.array([0, 700_000, 1_400_000], dtype='f8')
    with pytest.raises(RuntimeError, match='E_LAUNCH_BUDGET.*incoming directions or path nodes$'):
        layer_block_cap(np.array([0, 1_400_000]), LAYER_FIRST_BLOCK_RATE, profile, 'first order')
    # A cell of an observer query is a group of sightlines.
    with pytest.raises(RuntimeError, match='E_LAUNCH_BUDGET.*fewer path nodes per sightline or fewer sightlines per '
                                           'cell$'):
        layer_block_cap(np.array([0, 1_400_000]), LAYER_FIRST_BLOCK_RATE, profile, 'first order', query=True)
    layer_block_cap(rays, LAYER_FIRST_BLOCK_RATE, profile, 'first order')
    assert _layer_ray_end(rays, np.array([0, 2]), 0, 2, profile) == 1
    assert _layer_ray_end(rays, np.array([0, 1, 2]), 0, 2, profile) == 2


def test_layered_caps_of_observer_queries(monkeypatch):
    """Both layered caps of the kernel selection give phase 2 (final observer outputs and the convergence monitors)
    the remedy of a query cell and keep the remedy of the source iteration for the other phases."""
    from sosfuse2.solve import transport_launch

    profile = dict(launch_budget_seconds=1, launch_target_seconds=1)
    work = np.array([0.0, 4e7])  # far above both block caps
    kernel = SimpleNamespace(
        backend='cupy', L=4, K=1, raw_kernel=lambda *a, **k: None,
        xp=np, host=np.asarray, layer_edges_km=None, budget=SimpleNamespace(device=lambda: ('test', profile)),
        config=lambda W=None: SimpleNamespace(layered=True, split_first=False, split_warm=False),
    )
    monkeypatch.setattr(transport_launch.launch_budget, 'layer_first_work', lambda bundle, xp, host, edges: (work, work))
    monkeypatch.setattr(transport_launch, 'FastTransport',
                        SimpleNamespace(select=lambda *a, **k: SimpleNamespace(role='warm', hg=False)))
    monkeypatch.setattr(transport_launch, '_transport_geometry',
                        lambda k, b: (np.array([0, 1]), np.array([0, 40_000_000])))
    for first, kind in ((True, 'first order'), (False, 'a warm pass')):
        source = 'fewer incoming directions or path nodes'
        for phase, remedy in ((0, source), (1, source), (2, 'fewer path nodes per sightline or fewer sightlines per cell')):
            from sosfuse2.tests.test_fast_transport import _test_launch
            launch = _test_launch(first=first, phase=phase, has_boundary=False, record=None,
                                     ks=False, mode='fixed', step=1, W=1, ncell=1, fast=None, ground_sh_l=0,
                                     args={}, xp=np, moments=np.zeros(1, 'f4'))
            with pytest.raises(RuntimeError, match=f'^E_LAUNCH_BUDGET: .* of {kind} exceed .*; use {remedy}$'):
                transport_launch._select_transport_kernels(kernel, launch, None)


if __name__ == '__main__':
    unittest.main(verbosity=2)


