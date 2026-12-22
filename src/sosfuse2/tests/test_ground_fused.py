"""CPU syntax and scratch-allocation checks for both first-light ground paths.

Radiance parity and timing require the A0/A3/B GPU benchmark; these checks do
not emulate warp execution or claim GPU numerical coverage.
"""

from sosfuse2.backends.transport_settings import Device, Diagnostics, Mlx, Transport
from sosfuse2.foundation import paths
import json
import subprocess

import pytest

HERE = paths.PKG  # the package directory (kernel, configs, assets)
from sosfuse2.checks import testkit
from sosfuse2.solve.source_solver import Kernel
from sosfuse2.backends.sh_layout import kernel_source, workspace
from sosfuse2.tests.cuda_host import STUB, defines


@pytest.mark.parametrize('L,W', [(16, 1), (16, 15), (32, 1), (32, 15)])
def test_first_ground_syntax_and_scratch(tmp_path, L, W):
    testkit.require_tool('clang++')
    flags = json.loads((HERE / 'backends/configs/C3.json').read_text())['kernel_flags']
    flags += ['STRATO', 'PROFILE']
    stub = tmp_path / 'stub.h'
    stub.write_text(STUB)
    code = tmp_path / 'kernel.cpp'
    code.write_text(kernel_source(L))
    assert workspace(L) >= 162  # Y rows must hold the phase/LUT-index scratch.
    for raysplit in (False, True):
        selected = flags + ([] if raysplit else ['EXP_SECTION_CLOCKS'])
        fused = Kernel(
            transport=Transport(flags=tuple(selected)), L=L, block_size=256,
            device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
        )
        plain = Kernel(
            transport=Transport(flags=('STRATO',)), L=L, block_size=fused.bs(first=True),
            device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
        )
        # Instrumented queries use the ground scratch in the Y rows, as do
        # boundary queries. Uninstrumented wide queries share the batched first-light layout.
        assert fused.shared_bytes(W, 2, first=True) == plain.shared_bytes(W, 2, first=True, boundary=not raysplit)
        if W == 15:
            assert plain.shared_bytes(W, 2, first=True) == plain.shared_bytes(W, 0, first=True, ray_limit=True)
        for phase in (0, 2):
            for mie in (False, True):
                options = defines(W, selected + (['TROPO_MIE'] if mie else []), (1, phase, 0))
                result = subprocess.run(
                    ['clang++', '-std=c++17', '-fsyntax-only', '-x', 'c++', '-include', str(stub), *options, str(code)],
                    capture_output=True,
                    text=True,
                )
                assert result.returncode == 0, result.stderr
