"""Exercise the opt-in layered CUDA entry and solve_layers on CPU threads."""

from functools import cache
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sosfuse2.checks import testkit
from sosfuse2.foundation import paths
from sosfuse2.rays.shell_segments import R
from sosfuse2.solve import layered_rayleigh as layers
from sosfuse2.solve.layered_observer import _sun_transmission
from sosfuse2.tests import cuda_host


def test_ray_batches(monkeypatch):
    # Four nodes per launch. Empty rays consume no budget. A six-node
    # ray raises the budget for the whole run and stays intact.
    monkeypatch.setattr(layers, '_TARGET_EVALUATIONS', 32)
    assert layers._ray_batches([0, 1, 4, 4, 5, 8], 2, 4) == [(0, 3), (3, 5)]
    assert layers._ray_batches([0, 2, 6, 12, 12, 13], 2, 4) == [(0, 2), (2, 4), (4, 5)]
    with pytest.raises(ValueError, match='E_LAYERED_LAUNCH'):
        layers._ray_batches([0, 41], 2, 4)
    with pytest.raises(ValueError, match='E_LAYERED_INDEX'):
        layers._ray_batches([0, 1, 2], 2**30, 1)


def test_oversized_device_indices():
    heights = np.array([0.0, 20.0])
    with pytest.raises(ValueError, match='E_LAYERED_INDEX'):
        layers.solve_layers(heights, [0.1], heights, [0.0, 180.0], nphi=2**30)
    # The tangent path needs more subdivisions than a device offset
    # can represent. Reject it before expanding the quadrature arrays.
    with pytest.raises(ValueError, match='E_LAYERED_INDEX'):
        layers._samples(0.0, 1.0, heights, np.array([1e10]), heights, R, np.ones(1), np.ones(1))


def _overhead(samples, offsets, mu, weights, nphi):
    """FP64 direct order for one shell with the Sun overhead, integrated analytically in azimuth."""
    sin_angle, cos_angle, height_index, weight = samples.T.astype('f8')
    radius = R + 20 * height_index
    q = np.column_stack([sin_angle * radius, np.zeros_like(radius), cos_angle * radius])
    transmission = _sun_transmission(q, np.array([R, R + 20]), np.array([0.1 / 20]))
    chord = transmission * weight
    beam = np.array([chord[a:b].sum() for a, b in zip(offsets[:-1], offsets[1:], strict=True)])
    phase = 3 / (8 * np.pi)
    mix = (1 - 0.03) / (1 + 0.03 / 2)
    mu2 = mu.astype('f8') ** 2
    a = mix * 0.5 * mu2 + (1 - mix) / 3
    b = mix * 0.5 + (1 - mix) / 3
    horizontal = (mu2 * a + b) / 2
    tensor = np.column_stack([horizontal, horizontal, (1 - mu2) * a, np.zeros_like(a)])
    return tensor * (beam * phase**2 * weights * nphi)[:, None]


class _Rows(np.ndarray):
    def get(self):
        result = self.copy()
        self.fill(np.nan)  # detect unwritten rows on the following order
        return result


def _device(raw_kernel):
    return SimpleNamespace(
        RawKernel=raw_kernel,
        cuda=SimpleNamespace(
            get_current_stream=lambda: SimpleNamespace(synchronize=lambda: None),
            runtime=SimpleNamespace(CUDARuntimeError=RuntimeError),
            driver=SimpleNamespace(CUDADriverError=OSError),
        ),
        asarray=np.asarray,
        zeros=np.zeros,
        empty=lambda shape, dtype: np.full(shape, np.nan, dtype).view(_Rows),
    )


def test_layered_order_errors_include_the_launch_context(monkeypatch):
    def fail(grid, block, args):
        raise OSError('driver failure')

    inputs = ([0.0, 20.0], [0.1], [0.0, 20.0], [0.0, 180.0])
    monkeypatch.setitem(sys.modules, 'cupy', _device(lambda *a, **kw: fail))
    with pytest.raises(RuntimeError, match=r'E_LAYERED_CUDA: scatter order 1, rays \[0, ') as caught:
        layers.solve_layers(*inputs, nmu=4)
    assert isinstance(caught.value.__cause__, OSError)
    # An unwritten output is still NaN and must be caught before trace reduction.
    monkeypatch.setitem(sys.modules, 'cupy', _device(lambda *a, **kw: lambda *args: None))
    with pytest.raises(ArithmeticError, match='E_LAYERED_NONFINITE: .*order 1'):
        layers.solve_layers(*inputs, nmu=4)


def _check_host(folder):
    launches = []
    direct = []

    @cache
    def raw_kernel(source, name, options):
        assert name == 'layered_transport' and options == layers.LAYERED_OPTIONS
        (folder / 'layered_rayleigh.cu').write_text(source, encoding='utf-8')
        library = cuda_host.compile_warp_library(
            testkit.require_tool('clang++'), folder, 'layered_host', folder / 'layered.so'
        )
        execute = cuda_host.bind_launch(library)

        def run(grid, block, args):
            lo, first, samples, offsets, mu, weights, _, nphi = args[:8]
            hi = int(lo) + grid[0]
            assert block == ((32,) if nphi <= 32 else (64,))
            launches.append((int(first), int(lo), hi))
            cuda_host.launch(execute, name, grid, block, args)
            if first:
                expected = _overhead(samples, offsets, mu, weights, int(nphi))
                rows = args[-1][lo:hi]
                np.testing.assert_allclose(rows[:, 0], expected[lo:hi], rtol=1e-5, atol=2e-10)
                np.testing.assert_array_equal(rows[:, 1], 0.0)  # Sun below the solid Earth
                direct.append(rows.copy())

        return run

    sys.modules['cupy'] = _device(raw_kernel)
    results = []
    for nphi in (5, 65):
        launches.clear()
        direct.clear()
        # One warp with idle lanes, then two warps with a second azimuth
        # in lane zero. The second run also splits the ray domain.
        layers._TARGET_EVALUATIONS = 100_000_000 if nphi == 5 else 2 * nphi * 12
        total, report = layers.solve_layers(
            [0.0, 20.0],
            [0.1],
            [0.0, 20.0],
            [0.0, 180.0],
            nmu=4,
            nphi=nphi,
            path_order=2,
            max_orders=2,
            tolerance=1e-9,
        )
        assert not report['converged'] and len(report['iterations']) == 2
        count = report['launches_per_order']
        assert (count > 1) == (nphi == 65)
        assert len(launches) == 2 * count
        assert launches[:count] == [(1, lo, hi) for _, lo, hi in launches[count:]]
        assert all(first == 0 for first, _, _ in launches[count:])
        first_trace = np.concatenate(direct)[..., :3].sum(dtype='f8')
        assert total[..., :3].sum() > first_trace > 0
        results.append(total)
    # Both polar axes have azimuth symmetry, including the diffuse order.
    np.testing.assert_allclose(results[0], results[1], rtol=1e-5, atol=2e-9)


def test_layered_launches(tmp_path):
    testkit.require_tool('clang++')
    result = subprocess.run(
        paths.module_command('tests.test_layered_transport', tmp_path),
        env=paths.child_env(),
        capture_output=True,
        text=True,
        timeout=cuda_host.WARP_COMPILE_TIMEOUT + 60,
    )
    assert result.returncode == 0, f'layered host exit {result.returncode}\n{result.stdout}{result.stderr}'


if __name__ == '__main__':
    _check_host(Path(sys.argv[1]))
