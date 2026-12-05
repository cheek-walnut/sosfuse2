"""A stand-in for CuPy arrays on NumPy, for host tests of code that otherwise only runs on a CUDA device.

Device arrays are not NumPy arrays, and an operation that mixes a host array into one raises TypeError, as CuPy
does. Device.fail = (operation, shape or None, n) makes the n-th matching operation raise MemoryError, and
Device.calls counts the operations by name.

It covers the calls of Solver.solve and its Anderson history only. Copies are synchronous, the arithmetic is
NumPy's and there is no memory pool, so it says nothing about stream order, device rounding or device memory.
"""

from collections import Counter

import numpy as np


def _host(value, name):
    if isinstance(value, Array):
        return value.a
    if isinstance(value, np.ndarray) and value.ndim:
        raise TypeError(f'{name}: a host array of shape {value.shape} in a device operation')
    return value


class Device:
    """The xp namespace; one instance per test, so that counts and the failure point start fresh."""

    float32 = np.float32

    def __init__(self, fail=None):
        self.calls = Counter()
        self.matches = 0
        self.fail = fail
        self.cuda = _Cuda(self)
        self.linalg = _Linalg(self)

    def note(self, name, shape=None):
        self.calls[name] += 1
        if self.fail and self.fail[0] == name and self.fail[1] in (None, shape):
            self.matches += 1
            if self.matches == self.fail[2]:
                raise MemoryError(f'device double: {name} #{self.matches}')

    def wrap(self, a):
        return Array(self, np.asarray(a))

    def get_default_memory_pool(self):
        return self

    def free_all_blocks(self):
        self.note('free_all_blocks')

    def zeros(self, shape, dtype='f8'):
        self.note('zeros', tuple(shape))
        return self.wrap(np.zeros(shape, dtype))

    empty = zeros

    def asarray(self, value, dtype=None):
        if isinstance(value, Array):
            return value if dtype is None or value.dtype == dtype else value.astype(dtype)
        self.note('asarray', np.shape(value))
        return self.wrap(np.array(value, dtype=dtype))

    def isfinite(self, a):
        return self.wrap(np.isfinite(a.a))

    def count_nonzero(self, a):
        return int(np.count_nonzero(a.a))

    def where(self, condition, a, b):
        return self.wrap(np.where(_host(condition, 'where'), _host(a, 'where'), _host(b, 'where')))

    def max(self, a, axis=None):
        return self.wrap(np.max(a.a, axis=axis))

    def maximum(self, a, b):
        return self.wrap(np.maximum(_host(a, 'maximum'), _host(b, 'maximum')))

    def concatenate(self, parts):
        self.note('concatenate')
        return self.wrap(np.concatenate([_host(p, 'concatenate') for p in parts]))

    def stack(self, parts, axis=0):
        self.note('stack')
        return self.wrap(np.stack([_host(p, 'stack') for p in parts], axis))

    def dot(self, a, b):
        return self.wrap(np.dot(_host(a, 'dot'), _host(b, 'dot')))

    def multiply(self, a, b, dtype=None):
        self.note('multiply', np.shape(a))
        return self.wrap(np.multiply(_host(a, 'multiply'), _host(b, 'multiply'), dtype=dtype))

    def copyto(self, target, source):
        self.note('copyto', target.shape)
        if not isinstance(target, Array):
            raise TypeError('copyto: the target is a host array')
        np.copyto(target.a, _host(source, 'copyto'))


class _Linalg:
    def __init__(self, device):
        self.device = device

    def norm(self, a, axis=None):
        return self.device.wrap(np.linalg.norm(a.a, axis=axis))


class _PinnedMemoryPointer(bytearray):
    def __new__(cls, memory, offset):
        return super().__new__(cls, memory)

    def __init__(self, memory, offset):
        super().__init__(memory)


class _Cuda:
    PinnedMemoryPointer = _PinnedMemoryPointer

    class runtime:
        class CUDARuntimeError(Exception):
            status = 0

    def __init__(self, device):
        self.device = device

    def PinnedMemory(self, nbytes):
        self.device.note('pinned')
        return nbytes


class Array:
    __array_ufunc__ = None  # NumPy scalars defer to the reflected operators below

    def __init__(self, device, a):
        self.device, self.a = device, a

    shape = property(lambda self: self.a.shape)
    size = property(lambda self: self.a.size)
    nbytes = property(lambda self: self.a.nbytes)
    dtype = property(lambda self: self.a.dtype)
    flags = property(lambda self: self.a.flags)
    T = property(lambda self: self.device.wrap(self.a.T))
    base = None

    def __len__(self):
        return len(self.a)

    def __float__(self):
        return float(self.a)

    def __getitem__(self, key):
        return self.device.wrap(self.a[key])

    def __setitem__(self, key, value):
        self.a[key] = _host(value, 'setitem')

    def _binary(name, function):
        def operator(self, other):
            self.device.note(name, self.shape)
            return self.device.wrap(function(self.a, _host(other, name)))

        return operator

    __add__ = _binary('add', np.add)
    __radd__ = _binary('add', lambda a, b: np.add(b, a))
    __sub__ = _binary('sub', np.subtract)
    __mul__ = _binary('mul', np.multiply)
    __rmul__ = _binary('mul', lambda a, b: np.multiply(b, a))
    __truediv__ = _binary('div', np.divide)
    __matmul__ = _binary('matmul', np.matmul)
    del _binary

    def __iadd__(self, other):
        self.a += _host(other, 'iadd')
        return self

    def __abs__(self):
        return self.device.wrap(np.abs(self.a))

    def __invert__(self):
        return self.device.wrap(~self.a)

    def copy(self):
        self.device.note('copy', self.shape)
        return self.device.wrap(self.a.copy())

    def astype(self, dtype, copy=True):
        return self.device.wrap(self.a.astype(dtype, copy=copy))

    def ravel(self):
        return self.device.wrap(self.a.ravel())

    def max(self):
        return self.device.wrap(self.a.max())

    def get(self, out=None, blocking=True):
        self.device.note('get')
        if out is None:
            return self.a.copy()
        if isinstance(out, Array):
            raise TypeError('get: out is a device array')
        np.copyto(out, self.a)
        return out
