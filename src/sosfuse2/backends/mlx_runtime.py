"""Compile and dispatch the Metal kernels shared by cell and observer transport."""

from collections import OrderedDict
from functools import lru_cache

import mlx.core as mx
import numpy as np

from . import mlx_warm_kernels as msl
from .arithmetic import norm_constants


class DeviceCache:
    """LRU for device buffers, bounded by entry count or total byte cost."""

    def __init__(self, *, max_entries=None, max_bytes=None):
        self._entries = OrderedDict()
        self._bytes = 0
        self.max_entries = max_entries
        self.max_bytes = max_bytes

    def get(self, key):
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return entry[0]

    def put(self, key, value, *, nbytes=0):
        if self.max_bytes is not None and nbytes > self.max_bytes:
            return
        previous = self._entries.pop(key, None)
        if previous is not None:
            self._bytes -= previous[1]
        self._entries[key] = (value, nbytes)
        self._bytes += nbytes
        while (self.max_entries is not None and len(self._entries) > self.max_entries) or (
            self.max_bytes is not None and self._bytes > self.max_bytes
        ):
            _, (_, cost) = self._entries.popitem(last=False)
            self._bytes -= cost


def device(x, dtype='f4'):
    """Convert host data to an MLX array."""
    return mx.array(np.ascontiguousarray(x, dtype))


@lru_cache(maxsize=1)
def _flushes_subnormals():
    probe = mx.fast.metal_kernel(
        name='sos_warm_ftz', input_names=['x'], output_names=['out'], source='out[0]=x[0]*0.5f; out[1]=x[1]*4.f;'
    )
    values = np.asarray([0x00800000, 0x00400000], 'u4').view('f4')
    (output,) = probe(
        inputs=[device(values)],
        grid=(1, 1, 1),
        threadgroup=(1, 1, 1),
        output_shapes=[(2,)],
        output_dtypes=[mx.float32],
    )
    return not np.any(np.asarray(output).view('u4'))


def _norms_ml_header(L):
    aa, bb, dd = norm_constants(L)
    entries = []
    for m in range(L + 1):
        for degree in range(m, L + 1):
            k = degree * (degree + 1) // 2 + m
            if degree == m:
                x, y = np.float32(dd[m]), np.float32(0.0)
            elif degree == m + 1:
                x, y = np.float32(np.sqrt(np.float32(2 * m + 3))), np.float32(0.0)
            else:
                x, y = np.float32(aa[k]), np.float32(bb[k])
            entries.append(f'float2({float(x):.9e}f,{float(y):.9e}f)')
    return f'constant float2 NORMS_ML[{len(entries)}] = {{\n' + ',\n'.join(entries) + '\n};\n'


def compile_kernel(name, signature, extra_header=''):
    inputs, outputs, body = signature
    header = msl.HEADER.replace('NATIVE_FTZ', str(_flushes_subnormals()).lower())
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs.split(),
        output_names=outputs.split(),
        source=body,
        header=header + extra_header,
    )


@lru_cache(maxsize=None)
def _kernel(name, const_L=None):
    kname = 'sos_warm_' + name
    header = ''
    if const_L is not None:
        header = _norms_ml_header(const_L)
        kname = f'{kname}_L{const_L}'
    return compile_kernel(kname, msl.KERNELS[name], header)


def launch(name, inputs, templates, grid, group, outputs):
    """Launch a compiled Metal kernel with the given output layout."""
    const_L = templates['L'] if name == 'vp_vprod_f4_w64' else None
    return _kernel(name, const_L)(
        inputs=inputs,
        template=list(templates.items()),
        grid=grid,
        threadgroup=group,
        output_shapes=[shape for shape, _ in outputs],
        output_dtypes=[dtype for _, dtype in outputs],
    )
