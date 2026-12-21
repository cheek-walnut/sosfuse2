"""FP32 primitives used verbatim by kernel.cu (no implicit FMA).

Coordinates use two FP32 words. Only the NumPy emulation of the hardware
FP32 FMA uses an FP64 temporary; the CUDA coordinate path has no FP64 ALU.
SH is evaluated once per ray in FP64 then rounded, as in the accepted solver.
"""

import contextlib
import ctypes
import ctypes.util
from functools import cache
import math
import platform

import numpy as np

from ..foundation.harmonics import count

F = np.float32
R = F(6371)


# FLT_MIN, same as kernel.cu TRACE_MIN: subnormal (or NaN) traces are excluded from the log-space moments.
TRACE_MIN = np.float32(np.finfo(np.float32).tiny)


# The CUDA build flushes subnormal FP32 inputs and results to zero. With
# gradual underflow, subnormal terms can push the corner trace above FLT_MIN
# and select a different interpolation branch. Mirror the device arithmetic
# per thread using C99 fenv (AArch64 FPCR.FZ or x86-64 MXCSR FTZ and DAZ).
class _FenvDarwinArm64(ctypes.Structure):
    _fields_ = [('fpsr', ctypes.c_uint64), ('fpcr', ctypes.c_uint64)]


class _FenvLinuxArm64(ctypes.Structure):
    _fields_ = [('fpcr', ctypes.c_uint32), ('fpsr', ctypes.c_uint32)]


class _FenvLinuxX86_64(ctypes.Structure):
    _fields_ = [('x87', ctypes.c_uint8 * 28), ('mxcsr', ctypes.c_uint32)]


@cache
def _ftz_platform():
    system, machine = platform.system(), platform.machine().lower()
    if system == 'Darwin' and machine in ('arm64', 'aarch64'):
        T, bits = _FenvDarwinArm64, ('fpcr', 1 << 24)
    elif system == 'Linux' and machine in ('arm64', 'aarch64'):
        T, bits = _FenvLinuxArm64, ('fpcr', 1 << 24)
    elif system == 'Linux' and machine in ('x86_64', 'amd64'):
        T, bits = _FenvLinuxX86_64, ('mxcsr', 0x8040)
    else:
        raise RuntimeError(f'E_FTZ_UNSUPPORTED: no FP32 flush-to-zero mode for {system} {machine}')
    name = ctypes.util.find_library('m') or ctypes.util.find_library('c')
    lib = ctypes.CDLL(name)
    return lib, T, bits


@contextlib.contextmanager
def flush_to_zero():
    """CPU FP32 flush-to-zero (subnormal inputs and results are 0) for the block, as the -ftz=true device code computes it."""
    lib, T, (field, bit) = _ftz_platform()
    old, new = T(), T()
    if lib.fegetenv(ctypes.byref(old)) != 0:
        raise RuntimeError('E_FTZ_FENV: fegetenv failed')
    ctypes.memmove(ctypes.byref(new), ctypes.byref(old), ctypes.sizeof(T))
    setattr(new, field, getattr(new, field) | bit)
    if lib.fesetenv(ctypes.byref(new)) != 0:
        raise RuntimeError('E_FTZ_FENV: fesetenv failed')
    try:
        # normal input -> subnormal result (output flush) and subnormal input -> normal result (input flush), scalar and SIMD
        if (
            TRACE_MIN * np.float32(0.5) != 0
            or (np.full(64, TRACE_MIN, 'f4') * np.float32(0.5))[0] != 0
            or (np.full(64, 5.877472e-39, 'f4') * np.float32(4))[0] != 0
        ):
            raise RuntimeError('E_FTZ_INACTIVE: subnormal FP32 values survived the flush-to-zero mode')
        yield
    finally:
        if lib.fesetenv(ctypes.byref(old)) != 0:
            raise RuntimeError('E_FTZ_FENV: restoring the previous floating-point environment failed')


def ftz_value(a):
    """Flush each component and their sum at the solar boundary, preserving NaN."""
    high, low = (np.where(np.abs(x) < TRACE_MIN, F(0), x) for x in a)
    v = high + low
    return np.where(np.abs(v) < TRACE_MIN, F(0), v)


def split(x):
    x = np.asarray(x, dtype=np.float64)
    hi = x.astype('f4')
    return hi, (x - hi.astype('f8')).astype('f4')


def add(a, b):
    s = a[0] + b[0]
    v = s - a[0]
    e = ((a[0] - (s - v)) + (b[0] - v)) + (a[1] + b[1])
    h = s + e
    return h, e - (h - s)


def neg(a):
    return -a[0], -a[1]


def sub(a, b):
    return add(a, neg(b))


def mul(a, b):
    p = a[0] * b[0]
    # Correctly rounded fmaf(a.hi,b.hi,-p), including its one rounding.
    e = (a[0].astype('f8') * b[0].astype('f8') - p.astype('f8')).astype('f4')
    e = (e + a[0] * b[1]) + a[1] * b[0]
    h = p + e
    return h, e - (h - p)


def root(a):
    h = np.sqrt(np.maximum(a[0], F(0)))
    hh = mul((h, np.zeros_like(h)), (h, np.zeros_like(h)))
    e = sub(a, hh)
    lo = (e[0] + e[1]) / np.maximum(F(2) * h, F(1e-30))
    return add((h, np.zeros_like(h)), (lo, np.zeros_like(lo)))


def divide(a, b):
    h = a[0] / b[0]
    e = sub(a, mul((h, np.zeros_like(h)), b))
    lo = (e[0] + e[1]) / b[0]
    return add((h, np.zeros_like(h)), (lo, np.zeros_like(lo)))


def quotient(a, b):
    return rounded(divide(a, b))


def rounded(a):
    return a[0] + a[1]


def norm_constants(L=32):
    aa = np.zeros(count(L), 'f8')
    bb = np.zeros_like(aa)
    dd = np.zeros(33, 'f8')
    for m in range(1, L + 1):
        dd[m] = -math.sqrt((2.0 * m + 1) / (2 * m))
    for degree in range(1, L + 1):
        for m in range(degree):
            k = degree * (degree + 1) // 2 + m
            denominator = degree * degree - m * m
            aa[k] = math.sqrt((4.0 * degree * degree - 1) / denominator)
            if degree > m + 1:
                numerator = (2.0 * degree + 1) * ((degree - 1.0) ** 2 - m * m)
                bb[k] = math.sqrt(numerator / ((2.0 * degree - 3) * denominator))
    return aa, bb, dd


def basis(mu, L=32):
    """Source SH at cos(phi)=1; destination SH reuses it with cos(m phi)."""
    mu = np.clip(np.asarray(mu, 'f8'), -1, 1)
    st = np.sqrt(np.maximum(0.0, 1 - mu * mu))
    return polar_basis(mu, st, L, 'f4')


def polar_basis(mu, st, L, dtype):
    """Evaluate a triangular SH table from cos(theta) and signed sin(theta).

    The Metal interpolation table samples just outside [0, pi] at the
    poles. Keep the sign of sin(theta) and take differences before rounding.
    """
    aa, bb, dd = norm_constants(L)
    out = np.empty((len(mu), count(L)), dtype)
    diag = np.full_like(mu, 1 / math.sqrt(4 * math.pi))
    for m in range(L + 1):
        if m:
            diag = (diag * dd[m]) * st
        mult = math.sqrt(2.0) if m else 1.0
        z0 = diag
        out[:, m * (m + 1) // 2 + m] = mult * z0
        if m < L:
            z1 = (math.sqrt(2.0 * m + 3) * mu) * z0
            out[:, (m + 1) * (m + 2) // 2 + m] = mult * z1
            for degree in range(m + 2, L + 1):
                k = degree * (degree + 1) // 2 + m
                z2 = (aa[k] * mu) * z1 - bb[k] * z0
                out[:, k] = mult * z2
                z0, z1 = z1, z2
    return out


def cosine(cp):
    cp = np.clip(cp, F(-1), F(1)).astype('f4')
    out = np.empty((len(cp), 33), 'f4')
    out[:, 0] = F(1)
    out[:, 1] = cp
    for m in range(2, 33):
        out[:, m] = (F(2) * cp) * out[:, m - 1] - out[:, m - 2]
    return out


def projection_cosines(directions):
    """Return cos(m phi) in the fixed destination frame for each unit direction."""
    st = np.sqrt(np.maximum(0.0, 1 - directions[:, 2] ** 2))
    cp = np.where(st > 1e-12, directions[:, 0] / np.maximum(st, 1e-30), 1.0)
    return cosine(cp.astype('f4'))


def warp_sum(x):
    """Mirror the shfl_down tree. The input has shape [ray, 33, ...]."""
    lanes = x[:, :32].copy()
    lanes[:, 0] += x[:, 32]
    # Only the lower half of each step feeds the next step. Its two
    # input slices are disjoint, so no per-step snapshot is required.
    for stride in (16, 8, 4, 2, 1):
        lanes[:, :stride] += lanes[:, stride : 2 * stride]
    return lanes[:, 0]


def kahan(total, correction, value):
    y = value - correction
    t = total + y
    return t, (t - total) - y
