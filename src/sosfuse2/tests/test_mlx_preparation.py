"""Metal source inventory, host column packing and device-cache boundaries."""

import numpy as np
from sosfuse2.atmosphere.column_settings import ColumnSettings
import pytest

from sosfuse2.backends import mlx_boundary, mlx_query_kernel, mlx_warm_kernels
from sosfuse2.foundation import dependencies, top


def test_metal_signatures_cover_installed_sources():
    bodies = {'header', 'query_helpers', *mlx_warm_kernels.SIGNATURES}
    bodies.update('query_' + name for name in mlx_query_kernel.SIGNATURES)
    assert {f'backends/metal/{name}.metal' for name in bodies} == set(dependencies.METAL_SOURCES)
    for registry in (mlx_warm_kernels.KERNELS, mlx_query_kernel.KERNELS):
        for name, (inputs, outputs, code) in registry.items():
            args = inputs.split() + outputs.split()
            assert len(set(args)) == len(args), name
            assert code.strip(), name


def _vertical(height):
    return dict(
        p=np.array([[6371.0 + height, 0, 0]] * 2),
        d=np.array([[-1.0, 0, 0], [1.0, 0, 0]]),
        edges=np.array([[0, height], [0, 1]]),
        hits_ground=np.array([True, False]),
        end_index=np.array([7, 8]),
        end_fraction=np.array([0.125, 0.75]),
        end_columns=np.array([[9, 11, 12, 13, 14], [2, 3, 4, 5, 6]], 'f4'),
    )


@pytest.mark.parametrize('upper_air, air_height', [('vacuum', 80), ('us76_neff', 90)])
@pytest.mark.parametrize('mask', [1, 3])
def test_boundary_profile_support_and_order(monkeypatch, upper_air, air_height, mask):
    """Constant densities give exact vertical columns, including the O4 support."""
    columns = ColumnSettings(main_method='exact')
    domain = top.resolve(dict(top_km=100, upper_air=upper_air))
    optics = dict(table=np.tile([2., 3., 4.], (domain.n, 1)), air_surface=2., mask=mask)
    c = dict(columns=columns, domain=domain, density_optics=optics)
    g = _vertical(90.0)
    data, indices = mlx_boundary._boundary_all([g, g], [np.array([], 'i4'), np.array([1, 0])], c)
    expected = np.array([
        [2, 3, 4, 5, 6, 0.75, 0],
        [2 * air_height, 11, (3 * 80 if mask & 2 else 12), 4 * 80, 80, 0.125, 0],
    ], 'f4')
    np.testing.assert_array_equal(indices, np.array([-1, 7], 'i4'), strict=True)
    np.testing.assert_array_equal(data, expected, strict=True)


@pytest.mark.parametrize('reason', ['gl24', 'ascending', 'unaligned'])
def test_boundary_fallback_keeps_selection_and_stratosphere(monkeypatch, reason):
    columns = ColumnSettings(main_method='gl24' if reason == 'gl24' else 'exact')
    domain = top.resolve(dict(top_km=90, upper_air='vacuum'), step=3 if reason == 'unaligned' else 0.5)
    c = dict(columns=columns, domain=domain, strato_ext=np.ones(1), strato_profile=dict(center=22, sigma=3, norm=1))
    g = _vertical(40.0)
    if reason == 'ascending':
        g['d'][0, 0] = 1.0

    def reference(cell, constants, strat):
        assert cell is g and constants is c and strat
        return g['end_columns'] * 2, np.array([42., 7.])

    monkeypatch.setattr(mlx_boundary.ref, 'boundary_end_columns', reference)
    data, indices = mlx_boundary._boundary_all([g], [np.array([0])], c)
    np.testing.assert_array_equal(data, [[18, 22, 24, 26, 28, 0.125, 42]])
    np.testing.assert_array_equal(indices, [7])


def test_cache_replacement_eviction_and_oversize():
    pytest.importorskip('mlx.core')
    from sosfuse2.backends.mlx_runtime import DeviceCache

    cache = DeviceCache(max_entries=2, max_bytes=6)
    cache.put('a', 1, nbytes=3)
    cache.put('b', 2, nbytes=3)
    cache.put('b', 3, nbytes=1)
    assert cache.get('a') == 1
    cache.put('c', 4, nbytes=2)
    assert cache.get('b') is None
    cache.put('d', 5, nbytes=7)
    assert cache.get('d') is None and cache.get('a') == 1
    cache.put('e', 6, nbytes=3)
    assert cache.get('c') is None and cache.get('a') == 1
    cache.put('f', 7, nbytes=6)
    assert cache.get('e') is None and cache.get('a') is None and cache.get('f') == 7
