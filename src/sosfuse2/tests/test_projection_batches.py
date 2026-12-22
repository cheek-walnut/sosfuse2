"""Projection checks for tails, empty cells, offsets and every output slot.

The CPU and GPU drivers compile the same CUDA sections. The independent oracle
sums per-ray contributions in NumPy FP64, without production batch boundaries.
"""

import subprocess
import unittest

import numpy as np
import pytest

from sosfuse2.backends.transport_settings import Device, Diagnostics, Mlx, Transport
from sosfuse2.backends.arithmetic import basis, cosine, norm_constants
from sosfuse2.backends.sh_layout import FastTransport, count
from sosfuse2.checks.reference_checks import repeat_arrays
from sosfuse2.foundation import paths
from sosfuse2.solve.source_solver import Kernel
from sosfuse2.tests.cuda_host import compile_host_driver

try:
    import cupy as cp
except ImportError:
    cp = None


def projection_program(L, W):
    """Compile complete sections. Nine slim parts exercise empty and uneven partitions."""
    count(L)
    header = f'''#define SH_L {L}
#define FW {W}
#define K_FIRST 1
#define K_PHASE 0
#define FAST_VPROD_ON
#define FAST_THREADS 128
#define SH_ANGLE_BINS 64
'''
    root = paths.PKG / 'backends/kernel'
    parts = ('configuration', 'profiles', 'samples', 'projection')
    common = ''.join((root / f'{name}.cu').read_text(encoding='utf-8') for name in parts)
    split = '#define SPLIT_ACTIVE\n#undef SPLIT_S\n#define SPLIT_S 9\n'
    chunk = (root / 'chunk_projection.cu').read_text(encoding='utf-8')
    return header + common + split + chunk + '\nstatic_assert(SP_PARTS == 9, "test partition");\n'


def projection_inputs(L, W, *, boundary=False):
    rng = np.random.default_rng(744)
    lengths = np.array([0, 1, 8, 0, 13, 69, 0] if boundary else [0, 1, 7, 8, 9, 31, 32, 33, 279, 288, 297], dtype='i8')
    base = 5
    offsets = np.r_[base, base + np.cumsum(lengths)].astype('i8')
    n = offsets[-1]
    dirs = rng.normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    dirs[base] = [0, 0, 1]  # pole branch
    weights = rng.uniform(0.01, 1, n).astype('f4')
    targets = np.broadcast_to(np.eye(3), (len(lengths), 3, 3)).copy()

    if boundary:
        # Rotate a subset of target frames so the local normal is not always global z.
        targets[1::2] = targets[1::2][:, [2, 0, 1]]
        light = rng.uniform(.1, 1., (n + 1, W)).astype('f4')
        cell = np.repeat(np.arange(len(lengths)), lengths)
        local = np.einsum('ri,rij->rj', dirs[base:], targets[cell])
        tensor = np.column_stack((1 - local**2, -local[:, 0] * local[:, 2]))
        incident = .75 * light[base:-1] + .25 * light[base + 1:]
        incident[np.arange(base, n) % 7 == 0] = 0.
        radiance = .5 * incident[:, :, None] * tensor[:, None, :]
        source = light
    else:
        source = radiance = rng.uniform(0, 1, (n - base, W, 4)).astype('f4')
    y = basis(dirs[base:, 2], L)
    expected = projection_oracle(L, offsets, targets, dirs, weights, radiance, y)
    arrays = offsets, targets.astype('f4'), dirs.astype('f4'), weights
    coefficients = tuple(row.astype('f4') for row in norm_constants(L))
    return arrays, coefficients, source, y, expected


def projection_oracle(L, offsets, targets, dirs, weights, radiance, y):
    lengths = np.diff(offsets)
    K, W, base = count(L), radiance.shape[1], offsets[0]
    st = np.sqrt(np.maximum(0, 1 - dirs[base:, 2] ** 2))
    az = np.ones_like(st)
    np.divide(dirs[base:, 0], st, out=az, where=st > 1e-12)
    cd = cosine(az.astype('f4'))
    orders = np.array([m for degree in range(L + 1) for m in range(degree + 1)])
    tr = (radiance[:, :, 0] + radiance[:, :, 1]) + radiance[:, :, 2]
    weighted = tr * weights[base:, None]
    terms = np.concatenate(
        ((radiance * weights[base:, None, None]).transpose(0, 2, 1), weighted[:, None, :] * (y * cd[:, orders])[:, :, None]),
        axis=1,
    )
    normals = np.repeat(targets[:, :, 2], lengths, axis=0)
    up = np.einsum('ri,ri->r', dirs[base:], normals).astype('f4')
    flux_terms = tr * (weights[base:] * np.maximum(0, up))[:, None]
    want_m = np.zeros((len(lengths), 4 + K, W))
    want_f = np.zeros((len(lengths), W))
    for c, (a, b) in enumerate(zip(offsets[:-1] - base, offsets[1:] - base)):
        want_m[c] = terms[a:b].sum(axis=0, dtype='f8')
        want_f[c] = flux_terms[a:b].sum(axis=0, dtype='f8') * (0.2 / np.pi)
    return want_m, want_f


def compare_projection(name, actual, expected):
    # Near-zero moments use the scale of the largest entry in their array.
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-3 * np.abs(want).max(), err_msg=name)


def host_projection(tmp_path, L, W):
    """Run each projection with real barriers between its shared-memory stages."""
    (tmp_path / 'projections.cu').write_text(projection_program(L, W), encoding='utf-8')
    binary = compile_host_driver(tmp_path, 'projection_host')
    arrays, coeff, radiance, y, expected = projection_inputs(L, W)
    payload = b''.join(a.tobytes() for a in (*arrays, *coeff, radiance, y))
    cells = len(arrays[0]) - 1
    raw = subprocess.check_output([str(binary), str(cells)], input=payload, timeout=90)
    names = ('fl_project', 'sh_project', 'sos_slim_proj')
    results = np.frombuffer(raw, 'f4').reshape(len(names), -1)
    moments, flux = expected
    for name, values in zip(names, results, strict=True):
        m, f = np.split(values, [moments.size])
        compare_projection(name, (m.reshape(moments.shape), f.reshape(flux.shape)), expected)
    return results


@pytest.mark.parametrize('L,W', [(16, 1), (32, 15)])
def test_projection_batches_on_host(tmp_path, L, W):
    host_projection(tmp_path, L, W)


@pytest.mark.parametrize('L,W,flags,first,phase', [
    (16, 1, (), True, 0),                     # first light, last ray projects its cell
    (24, 15, ('WARM_RAYSPLIT',), False, 0),   # warm queue, 15 wavelengths
    (16, 1, (), False, 0),                    # sorted whole cells
    (32, 15, ('STRATO',), False, 0),          # two parts per cell, moments and flux
    (16, 15, (), False, 1),                   # split cells, flux only
])
def test_cell_projection_on_host(tmp_path, L, W, flags, first, phase):
    """Exercise Transport::run through publication using a known boundary-only source."""
    kernel = Kernel(
        L=L, block_size=32, transport=Transport(flags=tuple(flags)),
        device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
    )
    cfg = kernel.config(W)
    layout = FastTransport.select(L, cfg, first, phase, boundary=True)
    source, options = kernel.transport_program(layout, cfg.defines, (), first, phase, True)
    (tmp_path / 'kernel.cu').write_text(source)
    budget = kernel.shared_bytes(W, phase, first, boundary=True)
    binary = compile_host_driver(tmp_path, 'projection_cell', f'-DHOST_BYTES={budget}',
                                 *(o for o in options if o.startswith('-D')))
    arrays, coeff, light, _, (moments, flux) = projection_inputs(L, W, boundary=True)
    payload = b''.join(a.tobytes() for a in (*arrays, *coeff, light))
    cells = len(arrays[0]) - 1
    raw = subprocess.check_output([str(binary), str(cells)], input=payload, timeout=30)
    actual = np.frombuffer(raw, 'f4')
    if phase == 0:
        compare_projection('cell moments', (actual[:-flux.size].reshape(moments.shape),), (moments,))
    else:
        assert actual.size == flux.size
    compare_projection('cell flux', (actual[-flux.size:].reshape(flux.shape),), (flux,))


def check_projection_batches(L, W, deterministic):
    K = count(L)
    code = projection_program(L, W)
    module = cp.RawModule(
        code=code, options=('--std=c++17', '--fmad=false', f'-DSOSFUSE2_DETERMINISTIC={deterministic}')
    )
    arrays, coefficients, radiance, y, expected = projection_inputs(L, W)
    want_m, want_f = expected
    cells = len(arrays[0]) - 1
    base, n = arrays[0][0], arrays[0][-1]
    dev = [cp.asarray(x) for x in arrays]
    rr = cp.asarray(radiance)
    yy = cp.asarray(y)
    coeff = tuple(cp.asarray(x) for x in coefficients)
    edge = cp.arange(n + 1, dtype='uint32')
    for name, block, grid, args in (
        (
            'fl_project',
            256,
            (cells,),
            (np.int32(cells), np.int64(base), *dev, *coeff, rr, np.float32(0.2)),
        ),
        (
            'sh_project',
            256,
            (((K + 127) // 128 + 1) * cells,),
            (np.int32(cells), np.int64(base), *dev, *coeff, rr, np.float32(0.2)),
        ),
        (
            'sos_slim_proj',
            128,
            (cells, (5 + K + 63) // 64),
            (np.int32(cells), np.int32(4), np.int64(base), *dev, edge, yy, rr, np.float32(0.2)),
        ),
    ):
        kernel = module.get_function(name)
        outputs = []
        for _ in range(2):
            out = cp.full(want_m.shape, cp.nan, dtype='f4')
            flux = cp.full(want_f.shape, cp.nan, dtype='f4')
            kernel(grid, (block,), args + (out, flux))
            actual = (cp.asnumpy(out), cp.asnumpy(flux))
            compare_projection(name, actual, expected)
            outputs.append(actual)
        for a, b in zip(*outputs):
            if deterministic:
                assert a.tobytes() == b.tobytes(), name
            else:
                result = repeat_arrays(a, b)
                assert result['pass_'], (name, result)


@unittest.skipIf(cp is None, 'CuPy/GPU required')
class ProjectionBatches(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            if not cp.is_available():
                raise unittest.SkipTest('No CUDA device available')
        except cp.cuda.runtime.CUDARuntimeError as exc:
            if exc.status in (35, 100):
                raise unittest.SkipTest(f'CUDA device unavailable ({exc.status})') from exc
            raise

    def test_projection_batches(self):
        for L, W in ((16, 1), (16, 15), (24, 15), (32, 1), (32, 15)):
            for deterministic in (0, 1):
                with self.subTest(L=L, W=W, deterministic=deterministic):
                    check_projection_batches(L, W, deterministic)


if __name__ == '__main__':
    unittest.main()
