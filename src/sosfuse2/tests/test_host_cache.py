#!/usr/bin/env python3
"""Host-cache regressions (run with pytest or unittest)."""

import contextlib
import copy
import fcntl
import time
import warnings
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if __name__ == '__main__':
    sys.dont_write_bytecode = True
import numpy as np
from sosfuse2.checks.numerical_checks import assert_equivalent
from sosfuse2.precompute import host_cache as hc


def concurrent_writer(folder):
    def build():
        with (Path(folder) / 'builds').open('a') as f:
            f.write('build\n')
        return dict(columns=np.arange(6000, dtype='f4').reshape(-1, 2))

    got = hc.cached(folder, dict(test='concurrent'), build)
    assert np.array_equal(got['columns'], np.arange(6000, dtype='f4').reshape(-1, 2))


class CacheTests(unittest.TestCase):
    def test_atomic_four_workers_and_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            ctx = mp.get_context('spawn')
            workers = [ctx.Process(target=concurrent_writer, args=(folder,)) for _ in range(4)]
            for w in workers:
                w.start()
            for w in workers:
                w.join(60)
                self.assertEqual(w.exitcode, 0)
            self.assertEqual((Path(folder) / 'builds').read_text(), 'build\n')
            file = next(Path(folder).glob('*.hcache'))
            original = file.read_bytes()
            for corrupt in (original[:-1], original[:-1] + bytes([original[-1] ^ 1])):
                file.write_bytes(corrupt)
                with self.assertWarnsRegex(RuntimeWarning, 'E_HOST_CACHE_CORRUPT'):
                    concurrent_writer(folder)
                self.assertEqual(file.read_bytes(), original)
            self.assertFalse(list(Path(folder).glob('*.tmp')))

    def test_keys_and_failure_do_not_reuse(self):
        with tempfile.TemporaryDirectory() as folder:
            key = dict(
                common='one',
                asset_sha256='a',
                density_profile='usstd76',
                ozone_profile='usstd76',
                rayleigh_column='keep',
                mask=3,
                lengths=[1, 2],
            )
            hc.cached(folder, key, lambda: dict(a=np.array([1.0])))
            for name in key:
                changed = dict(key)
                changed[name] = 'changed'
                got = hc.cached(folder, changed, lambda: dict(a=np.array([2.0])))
                self.assertEqual(got['a'][0], 2.0)

            def fail():
                raise RuntimeError('E_TEST_BUILD')

            with self.assertRaisesRegex(RuntimeError, 'E_TEST_BUILD'):
                hc.cached(folder, dict(fail=True), fail)
            self.assertFalse(list(Path(folder).glob('*.tmp')))

    def test_reduced_accepted_bytes_and_height_reuse(self):
        from types import SimpleNamespace
        from sosfuse2.jobs import run_state as runner
        from sosfuse2.solve.ray_geometry import normal_state

        cfg = runner.settings_for(SimpleNamespace(reduced=True, settings_json=None))
        with tempfile.TemporaryDirectory() as folder, patch.object(hc, 'ROOT', Path(folder) / 'cache'):
            state = normal_state()
            state['density'] = dict(density_profile='usstd76', ozone_profile='usstd76', rayleigh_column='usstd')
            # A -> B -> A: the third case shares the first case's scale height with other optics, so its host
            # aerosol column must come from the cache (ground_parallel.aerosol is not called) and stay within tolerance.
            cases = [(1.2, 0.15, 15), (3.0, 0.02, 15), (1.2, 0.4, 15), (1.0, 0.0, 1)]
            from sosfuse2.precompute import ground_parallel

            def no_aerosol(*_):
                raise AssertionError('E_TEST_AEROSOL_RECOMPUTED')

            for i, (height, aod, W) in enumerate(cases):
                current = copy.deepcopy(state)
                current['parameters'].update(scale_height_km=height, aod550=aod, ssa=0.92 + 0.03 * (i == 2))
                if aod == 0:
                    current['parameters']['albedo'] = 0.0
                wl = [550.0] if W == 1 else 360 + (np.arange(15) + 0.5) * 470 / 15
                with patch.dict(os.environ, SOSFUSE2_HOST_CACHE='0'):
                    a, _ = runner.create_configured(Path(folder) / f'off{i}', cfg, wl, 'numpy', current)
                with (
                    patch.dict(os.environ, SOSFUSE2_HOST_CACHE='1'),
                    patch.object(ground_parallel, 'aerosol', no_aerosol) if i == 2 else contextlib.nullcontext(),
                ):
                    b, _ = runner.create_configured(Path(folder) / 'reused', cfg, wl, 'numpy', current)
                for name, value in vars(a).items():
                    if isinstance(value, np.ndarray):
                        assert_equivalent(getattr(b, name), value, rtol=1e-3)
                assert_equivalent(b.geo.sun.col, a.geo.sun.col, rtol=1e-3)
            # Default profiles still require one real prepare_ground after the skipped constructors.
            state.pop('density')
            with patch.dict(os.environ, SOSFUSE2_HOST_CACHE='0'):
                a, _ = runner.create_configured(Path(folder) / 'default_off', cfg, [550.0], 'numpy', state)
            with patch.dict(os.environ, SOSFUSE2_HOST_CACHE='1'):
                b, _ = runner.create_configured(Path(folder) / 'default_on', cfg, [550.0], 'numpy', state)
            for name in ('gm', 'goff', 'gdir', 'gval'):
                assert_equivalent(getattr(b, name), getattr(a, name), rtol=1e-3)

    def test_query_capture_cache_bytes(self):
        """Cached query packs match a fresh _capture: field order, dtype, shape, values (rtol=1e-3), nq; second call is a hit."""
        from types import SimpleNamespace
        from sosfuse2.jobs import run_state as runner
        from sosfuse2.outputs import radiance_table
        from sosfuse2.jobs import pipeline_execution as pe
        from sosfuse2.solve.ray_geometry import normal_state

        cfg = runner.settings_for(SimpleNamespace(reduced=True, settings_json=None))
        wl, hs, el, az = radiance_table.axes(True)
        ee, aa = np.meshgrid(el, az, indexing='ij')
        dummy = np.empty(0, 'f4')
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, SOSFUSE2_HOST_CACHE='1'):
            states = [normal_state(), normal_state()]
            states[1]['parameters'].update(scale_height_km=3.0, aod550=0.02)
            fresh = None
            for i, state in enumerate(states):
                s, _ = runner.create_configured(
                    Path(folder) / f'p{i}', cfg, wl, 'numpy', state, geometry_cache=Path(folder) / 'geo'
                )
                if fresh is None:
                    fresh = [radiance_table._capture(s, hs[j], ee, aa, dummy) for j in range(len(hs))]
                with (
                    patch.object(radiance_table, '_capture', side_effect=AssertionError('E_TEST_RECAPTURE'))
                    if i
                    else contextlib.nullcontext()
                ):
                    got = pe.captured_queries(s, hs, list(range(len(hs))), ee, aa, dummy)
                self.assertEqual([len(r) for r in got], [len(r) for r in fresh])
                for raws_a, raws_b in zip(fresh, got):
                    for x, y in zip(raws_a, raws_b):
                        self.assertEqual(list(x), list(y))
                        self.assertEqual((type(x['nq']), x['nq']), (type(y['nq']), y['nq']))
                        for k in x:
                            if k == 'nq':
                                continue
                            assert_equivalent(y[k], x[k], rtol=1e-3)
            self.assertEqual(len(list((Path(folder) / 'geo').rglob('query_cache/*.hcache'))), 1)

    def test_mode_bytes_and_hit(self):
        with tempfile.TemporaryDirectory() as d:
            key = {'test': 'mode'}
            arrays = {'a': np.array([1.0, 2.0])}
            hc.cached(d, key, lambda: arrays)
            path = next(Path(d).glob('*.hcache'))
            before = path.read_bytes()
            self.assertEqual(path.stat().st_mode & 0o777, 0o644)
            hc.cached(d, key, lambda: self.fail('unexpected build'))
            self.assertEqual(before, path.read_bytes())

    def test_unwritable(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'file'
            path.touch()
            with (
                self.assertWarnsRegex(RuntimeWarning, 'E_HOST_CACHE_UNWRITABLE'),
                self.assertRaises(hc.CacheUnavailable),
            ):
                hc.cached(path / 'child', {}, lambda: self.fail('unexpected build'))

    def test_read_permission(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / (hc.digest({}) + '.hcache')
            path.touch()
            original = Path.open

            def denied(p, *a, **k):
                if p == path:
                    raise PermissionError('injected read denial')
                return original(p, *a, **k)

            with patch.object(Path, 'open', denied), warnings.catch_warnings(record=True) as ws:
                with self.assertRaises(hc.CacheUnavailable):
                    hc.cached(d, {}, lambda: self.fail('unexpected build'))
            self.assertEqual(len(ws), 1)
            self.assertIn('E_HOST_CACHE_PERMISSION', str(ws[0].message))
            self.assertEqual(path.read_bytes(), b'')

    def test_cleanup_and_stale(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            old = folder / 'old.tmp'
            young = folder / 'young.tmp'
            busy = folder / 'busy.tmp'
            for p in (old, young, busy):
                p.write_bytes(b'tmp')
            for p in (old, busy):
                os.utime(p, (time.time() - 3601,) * 2)
            stale = folder / ('a' * 64 + '.hcache')
            stale.write_bytes(b'old-cache')
            os.utime(stale, (time.time() - 7200, time.time() - 7200))
            with busy.open('rb') as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                with self.assertWarnsRegex(RuntimeWarning, 'HOST_CACHE_STALE n=1 bytes=9'):
                    hc.cached(folder, {}, lambda: {'a': np.array([1.0])})
            self.assertFalse(old.exists())
            self.assertTrue(young.exists())
            self.assertTrue(busy.exists())
            self.assertEqual(stale.read_bytes(), b'old-cache')

    def test_root_and_unwritable_fallback_bytes(self):
        from types import SimpleNamespace
        from sosfuse2.jobs import run_state as runner
        from sosfuse2.solve.ray_geometry import normal_state

        host_cache = hc
        cfg = runner.settings_for(SimpleNamespace(reduced=True, settings_json=None))
        state = copy.deepcopy(normal_state())
        state['density'] = dict(density_profile='usstd76', ozone_profile='usstd76', rayleigh_column='usstd')
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            cache = folder / 'custom-cache'
            blocked = folder / 'blocked'
            blocked.touch()
            with patch.object(host_cache, 'ROOT', folder / 'unused'), patch.dict(os.environ, SOSFUSE2_HOST_CACHE='1'):
                normal, _ = runner.create_configured(
                    folder / 'normal', cfg, [550.0], 'numpy', state, geometry_cache=cache
                )
                # sun, ground, and the ground aerosol column of this scale height
                self.assertEqual(len(list(cache.glob('endpoints_*/host_cache/*.hcache'))), 3)
                self.assertFalse((folder / 'unused').exists())
                with self.assertWarnsRegex(RuntimeWarning, 'E_HOST_CACHE_UNWRITABLE'):
                    fallback, _ = runner.create_configured(
                        folder / 'fallback', cfg, [550.0], 'numpy', state, geometry_cache=blocked
                    )
            with patch.dict(os.environ, SOSFUSE2_HOST_CACHE='0'):
                old, _ = runner.create_configured(folder / 'off', cfg, [550.0], 'numpy', state)
            for obj in (normal, fallback):
                for name, value in vars(old).items():
                    if isinstance(value, np.ndarray):
                        assert_equivalent(getattr(obj, name), value, rtol=1e-3)
                assert_equivalent(obj.geo.sun.col, old.geo.sun.col, rtol=1e-3)


def test_housekeeping_does_not_warn_for_fresh_other_key(tmp_path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        hc.cached(tmp_path, dict(key=1), lambda: {'a': np.array([1.0])})
        hc.cached(tmp_path, dict(key=2), lambda: {'a': np.array([2.0])})
    assert not any('HOST_CACHE_STALE' in str(w.message) for w in caught)


def test_housekeeping_counts_only_old_files_of_other_keys(tmp_path):
    hc.cached(tmp_path, dict(key=1), lambda: {'a': np.array([1.0])})
    (entry,) = tmp_path.glob('*.hcache')
    entry.write_bytes(b'damaged')
    os.utime(entry, (time.time() - 7200,) * 2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        arrays = hc.cached(tmp_path, dict(key=1), lambda: {'a': np.array([1.0])})  # rebuilt over its own damaged entry
    messages = [str(w.message) for w in caught]
    assert any('E_HOST_CACHE_CORRUPT' in m for m in messages)
    assert not any('HOST_CACHE_STALE' in m for m in messages)  # an entry of the same key is not another generation
    np.testing.assert_array_equal(arrays['a'], [1.0])


if __name__ == '__main__':
    unittest.main(verbosity=2)
