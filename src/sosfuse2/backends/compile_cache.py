"""Shared NVRTC disk cache; no solver state or numerical data are shared."""

import hashlib
import json
import os
from pathlib import Path
from ..foundation import dependencies, paths, run_file
from .transport_settings import Device, Transport


# A solve adds these from the state. They stay out of the folder name, so that a single run,
# the queue and precompile share one folder.
AUTOMATIC_FLAGS = ('STRATO', 'TROPO_MIE', 'AEROSOL_2L', 'LAYERED_AIR', 'AEROSOL_POL')


def cache_key(gpu_name, compiler, block_size, *, transport: Transport):
    # Kernel sources only: CuPy keys every entry by the exact source text, NVRTC options, architecture and
    # compiler, so host-side Python edits need not orphan a deployment's compiled kernels.
    sources = {
        name: hashlib.sha256((paths.PKG / name).read_bytes()).hexdigest()
        for name in dependencies.AUXILIARY_CUDA_SOURCES
    }
    sources['kernel.cu'] = hashlib.sha256(paths.kernel_bytes()).hexdigest()
    identity = dict(
        deterministic=transport.deterministic,
        sources=sources,
        gpu_name=gpu_name,
        compiler=compiler,
        flags=[name for name in transport.flags if name not in AUTOMATIC_FLAGS],
        block_size=int(block_size),
        automatic_flags=list(AUTOMATIC_FLAGS),
        note='CuPy also keys each entry by exact source/options/architecture/compiler',
    )
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]


def configure(root, backend='cupy', block_size=None, *, honor_env=True, device=None, transport=None):
    """SOSFUSE2_COMPILE_CACHE=<dir> replaces the per-run root with a deployment-level one: a new
    work root then reuses the NVRTC binaries of earlier runs with the same sources, flags and toolchain.
    With honor_env=False the caller has already resolved the root."""
    if backend != 'cupy':
        return None
    if (honor_env and device is None) or transport is None or not block_size:
        # Python callers may give only a cache root.
        environ = dict(os.environ)
        given = run_file.execution(environ).values
        if honor_env and device is None:
            device = Device.resolve(given, environ)
        if transport is None:
            transport = Transport.resolve(given, environ)
        if not block_size:
            block_size = given.get('block_size', 128)
    if honor_env and device is not None:
        root = device.compile_cache or root
    import cupy

    props = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.runtime.getDevice())
    name = props['name']
    name = name.decode() if isinstance(name, bytes) else str(name)
    compiler = dict(
        cupy=cupy.__version__,
        nvrtc=cupy.cuda.nvrtc.getVersion(),
        runtime=cupy.cuda.runtime.runtimeGetVersion(),
        driver=cupy.cuda.runtime.driverGetVersion(),
    )
    path = Path(root) / cache_key(name, compiler, block_size, transport=transport)
    path.mkdir(parents=True, exist_ok=True)
    os.environ['CUPY_CACHE_DIR'] = str(path.resolve())
    # CuPy 13 reads the variable at each compile, CuPy 14 only once, when it is imported.
    compiler_module = cupy.cuda.compiler
    if hasattr(compiler_module, '_set_kernel_cache_backend'):
        compiler_module._set_kernel_cache_backend(compiler_module._DiskKernelCacheBackend(str(path.resolve())))
    print('COMPILE_CACHE ' + json.dumps(dict(path=str(path.resolve()), gpu=name, compiler=compiler)), flush=True)
    return path


def default_root(work_root):
    """Shared NVRTC cache beside the work root."""
    return Path(work_root).parent / 'nvrtc_cache_shared'
