"""Host-only checks of the CuPy memory-pool cap and the admission field reserve (device_profile.pool_limit_bytes,
reserved_field_bytes); no CUDA, no engine.

Run: python -B -m sosfuse2.tests.test_pool_limit
"""

import os
import unittest
from unittest import mock

from sosfuse2.backends import device_profile
from sosfuse2.foundation import paths
from sosfuse2.jobs.pipeline_execution import ResidentService, _admission_reservation, _payload_bytes

GIB = 1024**3


def cap(free, value=None):
    env = {k: v for k, v in os.environ.items() if k != 'SOSFUSE2_POOL_LIMIT_GIB'}
    if value is not None:
        env['SOSFUSE2_POOL_LIMIT_GIB'] = value
    with mock.patch.dict(os.environ, env, clear=True):
        return device_profile.pool_limit_bytes(free)


class PoolLimit(unittest.TestCase):
    def test_default_is_free_minus_one_gib(self):
        # 47 GB free on a 48 GB card: no fixed 20 GiB term any more.
        self.assertEqual(cap(47_000_000_000), 47_000_000_000 - GIB)
        self.assertEqual(cap(9_500_000_000), 9_500_000_000 - GIB)
        self.assertEqual(cap(47_000_000_000, '  '), 47_000_000_000 - GIB)  # blank means unset

    def test_environment_lowers_the_cap(self):
        self.assertEqual(cap(47_000_000_000, '20'), 20 * GIB)  # the 1.3.4 cap on this card
        self.assertEqual(cap(47_000_000_000, '30.5'), int(30.5 * GIB))

    def test_environment_never_exceeds_free_minus_one_gib(self):
        self.assertEqual(cap(9_500_000_000, '20'), 9_500_000_000 - GIB)
        self.assertEqual(cap(47_000_000_000, '1000'), 47_000_000_000 - GIB)
        self.assertEqual(cap(47_000_000_000, '1e300'), 47_000_000_000 - GIB)  # no OverflowError

    def test_invalid_environment_is_refused(self):
        for value in ('0', '-1', 'abc', 'inf', 'nan', 'off', '1e-10'):  # 1e-10 GiB rounds to 0 bytes = no limit
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'E_DEVICE_PROFILE'):
                cap(47_000_000_000, value)

    def test_field_reserve(self):
        def reserved(field, value=None):
            env = {k: v for k, v in os.environ.items() if k != 'SOSFUSE2_FIELD_RESERVE'}
            if value is not None:
                env['SOSFUSE2_FIELD_RESERVE'] = value
            with mock.patch.dict(os.environ, env, clear=True):
                return device_profile.reserved_field_bytes(field)

        for field in (1_790_000_000, 3_426_000_000_034_260):  # default: the 1.3.x integer arithmetic exactly
            self.assertEqual(reserved(field), 30 * field)
            self.assertEqual(reserved(field, ' '), 30 * field)
        self.assertEqual(reserved(1_790_000_000, '10'), 17_900_000_000)
        self.assertEqual(reserved(1_000, '12.5'), 12_500)
        for value in ('0', '-1', 'abc', 'inf', 'nan', 'off', '1e300'):  # 1e300 x field overflows to inf
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'E_DEVICE_PROFILE'):
                reserved(1_790_000_000, value)
        source = (paths.PKG / 'jobs/pipeline_execution.py').read_text(encoding='utf-8')
        self.assertNotIn('30 * field_bytes', source)
        self.assertIn('reserved_field_bytes(field_bytes, requested)', source)
        self.assertIn('admission_items(', source)
        self.assertIn('reserved_field_bytes(field_bytes)', (paths.PKG / 'backends/vram_budget.py').read_text(encoding='utf-8'))

    def test_field_reserve_bounds(self):
        for raw, expected in [
            ({}, (30, None)),
            ({'SOSFUSE2_FIELD_RESERVE_MIN': '  '}, (30, None)),
            ({'SOSFUSE2_FIELD_RESERVE': '12.5', 'SOSFUSE2_FIELD_RESERVE_MIN': ' 1.5 '}, (12.5, 1.5)),
        ]:
            with self.subTest(raw=raw), mock.patch.dict(os.environ, raw, clear=True):
                self.assertEqual(device_profile.field_reserve_factors(), expected)
        for value in ('0', '-1', 'abc', 'inf', 'nan', '18.01'):
            env = {'SOSFUSE2_FIELD_RESERVE': '18', 'SOSFUSE2_FIELD_RESERVE_MIN': value}
            with (
                self.subTest(value=value),
                mock.patch.dict(os.environ, env, clear=True),
                self.assertRaisesRegex(ValueError, 'E_DEVICE_PROFILE: .*SOSFUSE2_FIELD_RESERVE_MIN'),
            ):
                device_profile.field_reserve_factors()

    def test_fixed_admission(self):
        # Payload 100 + 18 fields at 8 bytes = 244. A lone state can defer the KSPLIT floor to preflight.
        self.assertEqual(_admission_reservation(100, 8, 18, None, 244, 30, alone=True), (244, {}))
        with self.assertRaisesRegex(RuntimeError, '^E_PERSISTENT_VRAM_ADMISSION$'):
            _admission_reservation(100, 8, 18, None, 243, 0, alone=True)

    def test_lone_state_uses_largest_reserve_in_bytes(self):
        for room, factor, base, reason in [
            (300, 18, 244, 'requested_fits'),
            (244, 18, 244, 'requested_fits'),
            (243, 17.875, 243, 'reduced_to_fit'),
            (110, 1.25, 110, 'reduced_to_fit'),
        ]:
            with self.subTest(room=room):
                required, fields = _admission_reservation(100, 8, 18, 1.25, room, 30, alone=True)
                self.assertEqual(required, base)
                self.assertEqual(
                    fields['field_reserve'],
                    {
                        'requested': 18,
                        'minimum': 1.25,
                        'effective': factor,
                        'reason': reason,
                        'available_bytes': room,
                        'payload_bytes': 100,
                        'field_bytes': 8,
                        'ksplit_floor_bytes': 30,
                        'reserved_bytes': base + 30,
                    },
                )
        for room in (109, 99):
            with self.subTest(room=room), self.assertRaisesRegex(RuntimeError, 'E_PERSISTENT_VRAM_ADMISSION: minimum'):
                _admission_reservation(100, 8, 18, 1.25, room, 30, alone=True)
        with self.assertRaisesRegex(RuntimeError, 'E_PERSISTENT_VRAM_ADMISSION'):
            _admission_reservation(100, 8, 18, 18, 243, 0, alone=True)

    def test_another_resident_keeps_full_reserve_and_ksplit_floor(self):
        for room in (110, 244, 273):
            with self.subTest(room=room):
                self.assertEqual(_admission_reservation(100, 8, 18, 1, room, 30, alone=False), (244, None))
        base, fields = _admission_reservation(100, 8, 18, 1, 274, 30, alone=False)
        self.assertEqual(base, 244)
        self.assertEqual(fields['field_reserve']['reserved_bytes'], 274)

    def test_payload_bytes_leave_out_prepared_directions_on_the_device(self):
        import numpy as np
        from types import SimpleNamespace

        dirs = np.zeros((5, 3))
        prepared = SimpleNamespace(arrays=dict(dirs=dirs, ray_geometry=np.zeros((5, 3), dtype='f4')))
        plain = SimpleNamespace(arrays=dict(dirs=np.zeros((2, 3))))
        payload = dict(bundle=prepared, ground_bundle=plain)
        total = 5 * 3 * 8 + 5 * 3 * 4 + 2 * 3 * 8
        self.assertEqual(_payload_bytes(payload, 'numpy'), total)
        # A prepared bundle keeps its directions as three device floats per ray, already counted in ray_geometry.
        self.assertEqual(_payload_bytes(payload, 'cupy'), total - (dirs.nbytes - 4 * dirs.size))

    def test_ksplit_callbacks_use_the_room_other_states_leave_and_do_not_keep_the_kernel(self):
        import gc
        import weakref
        from types import SimpleNamespace

        gib = 1024**3
        pool = SimpleNamespace(total_bytes=lambda: 3 * gib, used_bytes=lambda: 700)
        xp = SimpleNamespace(
            get_default_memory_pool=lambda: pool,
            cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (5 * gib, 10 * gib))),
        )
        events = []
        service = ResidentService('unused', 'cupy', 'unused.lock', 2, None)
        service.emit = lambda name, phase, **data: events.append((name, phase, data))
        service.xp, service.pool_limit = xp, 6 * gib
        self.assertEqual(service.capacity(), 6 * gib)  # the limit, below free + pool - 1 GiB = 7 GiB
        service.pool_limit = 9 * gib
        self.assertEqual(service.capacity(), 7 * gib)

        class Kernel:
            ksplit = True
            split = SimpleNamespace(ksplit_planned_bytes=40)

        kernel = Kernel()
        service.reservations = dict(A=100)
        service.ksplit_hooks(kernel, 'A', 100, 30, True)
        self.assertIsNone(kernel.split.ksplit_room())  # alone: size from free memory
        self.assertFalse(kernel.split.ksplit_wait())  # alone: nobody to wait for
        service.reservations['B'] = 500
        self.assertEqual(kernel.split.ksplit_room(), 7 * gib - 500 - 100)
        kernel.split.ksplit_hold(10)
        self.assertEqual(service.reservations['A'], 100 + 40)  # the larger of held, floor and planned bytes
        kernel.split.ksplit_hold(90)
        self.assertEqual(service.reservations['A'], 100 + 90)
        service.ksplit_waiting.add('B')
        self.assertFalse(kernel.split.ksplit_wait())  # every other state waits too
        service.allocations = dict(B=200)
        service.account('A')
        self.assertEqual(service.allocations['A'], 500)
        self.assertEqual(kernel.split.ksplit_other_bytes(), 200)
        self.assertEqual([phase for _, phase, _ in events], ['ksplit_reserved', 'ksplit_reserved'])
        dead = weakref.ref(kernel)
        collecting = gc.isenabled()
        gc.disable()
        try:
            del kernel
            self.assertIsNone(dead())  # freed by reference count: its device buffers do not wait for the collector
        finally:
            if collecting:
                gc.enable()

    def test_no_fixed_cap_left_in_the_package(self):
        root = paths.PKG
        modules = paths.production_files()
        left = [p.relative_to(root).as_posix() for p in modules if '20 * 1024**3' in p.read_text(encoding='utf-8')]
        self.assertEqual(left, [])
        users = sorted(p.relative_to(root).as_posix() for p in modules if 'set_limit(size=' in p.read_text(encoding='utf-8'))
        for name in users:
            with self.subTest(file=name):
                self.assertIn('pool_limit_bytes', (root / name).read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
