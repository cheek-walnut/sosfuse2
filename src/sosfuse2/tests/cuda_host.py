"""Compile CUDA arithmetic with clang++ using the syntax or host-warp headers.

Barriers, votes and lane exchange make intermediate values observable.
Device scheduling, fast intrinsics and performance require a CUDA run.
"""

import ctypes
import subprocess
import sys
from pathlib import Path

import numpy as np

from sosfuse2.checks import testkit
from sosfuse2.foundation import paths

WARP_COMPILE_TIMEOUT = 120
STUB = Path(__file__).with_name('cuda_stub.h').read_text(encoding='utf-8')


def defines(W, flags, spec=(1, 2, 1)):
    """Preprocessor options shared by syntax and CPU execution tests."""
    options = [f'-DFW={W}', *(f'-D{flag}' for flag in sorted(set(flags)))]
    if spec is not None:
        first, phase, boundary = spec
        options.extend((f'-DK_FIRST={first}', f'-DK_PHASE={phase}', f'-DK_BOUNDARY={boundary}'))
    return options


def header_text(name):
    """A header from backends/kernel/common for a test which includes the C++ library: glibc's int64_t is long."""
    return paths.bundle_cuda(f'backends/kernel/common/{name}').replace('typedef long long int64_t;', '')


def _shared_flags(*, scalar=False):
    if sys.platform == 'darwin':
        return ['-dynamiclib']
    # glibc's C++ <math.h> defines int64_t as long. Scalar drivers can use
    # only C headers and keep NVRTC's long long typedef. Warp drivers need std::thread.
    return ['-shared', '-fPIC', *(['-nostdinc++'] if scalar else [])]


def compile_scalar_library(folder, name, *flags):
    """Load a single-lane test library compiled against this checkout's exact kernel text."""
    compiler = testkit.require_tool('clang++')
    testkit.write_kernel(folder)
    source = Path(__file__).with_name(name + '.cpp')
    library = folder / (name + ('.dylib' if sys.platform == 'darwin' else '.so'))
    cmd = [
        compiler, '-std=c++17', '-O2', '-ffp-contract=off', *_shared_flags(scalar=True), *flags,
        '-I', str(folder), str(source), '-lm', '-o', str(library),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, f'{name}: {result.stderr}'
    return ctypes.CDLL(str(library))


def build_phase_lut(native, coefficients):
    """Build all nodes in strato_order.cpp using the kernel's own bin count."""
    native.build_phase_lut.argtypes = [ctypes.c_void_p]
    native.build_phase_lut.restype = None
    rows, waves = coefficients.shape
    lut = np.empty((rows + native.phase_bins() + 1, waves), 'f4')
    lut[:rows] = coefficients
    native.build_phase_lut(lut.ctypes.data)
    return lut


def compile_warp_library(compiler, folder, name, library, *flags):
    """Load one specialization in a process which can time out if lanes diverge."""
    source = Path(__file__).with_name(name + '.cpp')
    cmd = [
        compiler, '-std=c++17', '-O2', '-ffp-contract=off', '-pthread', '-fvisibility=hidden',
        *_shared_flags(), *flags,
        '-I', str(folder), str(source), '-o', str(library),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=WARP_COMPILE_TIMEOUT)
    assert result.returncode == 0, f'{library.name}: {result.stderr}'
    return ctypes.CDLL(str(library))


def bind_launch(library):
    """Bind the common entry point of drivers using cuda_launch.h."""
    execute = library.execute
    execute.argtypes = [ctypes.c_char_p, *([ctypes.c_int] * 4), ctypes.POINTER(ctypes.c_void_p)]
    execute.restype = ctypes.c_int
    return execute


def _address(value):
    # The host uses uint64(0) for an absent optional pointer. The C++ shim
    # dereferences scalar arguments and forwards array addresses unchanged.
    if value.ndim == 0 and value.dtype == np.uint64:
        assert int(value) == 0
        return None
    assert value.flags.c_contiguous
    return value.ctypes.data


def launch(execute, name, grid, block, args):
    """Pass pointers and scalar values to the kernel's own signature."""
    assert len(grid) in (1, 2)
    # Keep scalar storage alive until the host block returns.
    values = [np.asarray(arg) for arg in args]
    addresses = (ctypes.c_void_p * len(values))(*map(_address, values))
    rows = grid[1] if len(grid) > 1 else 1
    result = execute(name.encode(), block[0], grid[0], rows, len(values), addresses)
    assert result != 1, f'{name} parameter count'
    assert result != 2, f'{name} write beyond the host shared-memory budget'
    assert result == 0, f'unknown entry {name}'


def compile_host_driver(tmp_path, name, *flags):
    """Compile a C++ test driver against the CUDA host stubs."""
    compiler = testkit.require_tool('clang++')
    binary = tmp_path / name
    source = Path(__file__).with_name(name + '.cpp')
    subprocess.run(
        [compiler, '-std=c++17', '-O2', '-ffp-contract=off', '-pthread', *flags,
         '-I', str(tmp_path), str(source), '-o', str(binary)],
        check=True, timeout=90,
    )
    return binary


def run_host_driver(tmp_path, name, *flags):
    """Keep thread failures and timeouts outside the test process."""
    binary = compile_host_driver(tmp_path, name, *flags)
    subprocess.run([str(binary)], check=True, timeout=30)


def run_host_kernel(tmp_path, name, kernel, options, *defines, shared_block=False):
    """Build one production specialization with the CUDA host stubs."""
    code = testkit.write_kernel(tmp_path)
    if shared_block:
        # The test launches one block at a time. Static storage is shared by
        # the host threads. Extern arrays still have their definitions in C++.
        code.write_text(code.read_text().replace('extern __shared__ ', 'extern '))
    run_host_driver(tmp_path, name, f'-DSH_L={kernel.L}', *(o for o in options if o.startswith('-D')), *defines)
