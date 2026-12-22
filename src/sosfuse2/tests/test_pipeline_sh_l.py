"""GPU promotion and the persistent payload keep the solver's SH order (they rebuilt Kernel at L32).

No CUDA: source_solver.Kernel is replaced by a recorder, so this runs without a GPU."""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from sosfuse2.backends.transport_settings import Device, Diagnostics, Mlx, Transport
from sosfuse2.solve import source_solver
from sosfuse2.foundation.top import Domain
from sosfuse2.jobs import pipeline_payload as transfer


class Recorder:
    def __init__(self, threads, height, g, backend, block_size, L, domain, transport, device, mlx, diagnostics, **kwargs):
        self.height, self.g, self.block_size, self.L = height, g, block_size, L
        self.flags = transport.flags
        self.domain = domain
        self.transport_settings, self.device_settings = transport, device
        self.mlx, self.diagnostics = mlx, diagnostics
        self.xp = np
        self.raw = {}
        self.attributes = {}
        self.constants = {}

    def sync(self):
        pass


@pytest.mark.parametrize('L', (16, 24, 32))
def test_promote_and_payload_keep_L(L):
    old = SimpleNamespace(height=1.2, g=0.8, block_size=256, L=L, constants={}, domain=Domain(),
                          transport_settings=Transport(flags=('STRATO',)), device_settings=Device(),
                          mlx=Mlx(), diagnostics=Diagnostics())
    s = SimpleNamespace(kernel=old, W=15, ext=0, rf=0, af=0, asca=0, geo=SimpleNamespace(ns=1, h=0, chi=0))
    geometry_instance = SimpleNamespace(s=None, bundle=None, ground_bundle=None)
    with mock.patch.object(source_solver, 'Kernel', Recorder), mock.patch.object(transfer, 'promote_bundle', lambda b, xp: b):
        transfer.promote_solver(s, geometry_instance, 'cupy', 256, 2)
        assert s.kernel.L == L
        payload = transfer.device_payload(s, geometry_instance)
        assert payload['L'] == L
        assert payload['transport'] == old.transport_settings and 'flags' not in payload
        restored = payload['solver']
        transfer.restore_geometry(payload, transfer.kernel_from_payload(payload, 'cupy', threads=2, device=Device()))
        assert restored.kernel.L == L
