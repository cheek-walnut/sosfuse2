"""Host FP32 checks of the source-cell indices written and read by direct transport."""

import ctypes

import numpy as np

from sosfuse2.backends.sh_layout import FastTransport, kernel_source
from sosfuse2.solve.configuration import refined_chi
from sosfuse2.rays.shell_segments import grids
from sosfuse2.tests.cuda_host import compile_scalar_library, defines


def test_direct_uses_shared_cell_selection():
    source = kernel_source(24, combine=True)
    for name in ('vp_c0cp_chunk', 'point_slim'):
        body = source.split(f' {name}(', 1)[1].split('\n}', 1)[0]
        assert 'path_cell(' in body, name


def test_direct_cells_on_chi_boundaries(tmp_path):
    layout = FastTransport(24, 15, 'direct', strato=True)
    run = compile_scalar_library(
        tmp_path, 'direct_cells',
        *defines(15, ('SH_L=24', 'SH_COMBINE', 'STRATO'), (0, 0, 0)),
        *layout.defines(),
    ).direct_cells
    floats = np.ctypeslib.ndpointer(dtype='f4', flags='C_CONTIGUOUS')
    run.argtypes = [floats, floats, ctypes.c_int, np.ctypeslib.ndpointer(dtype='i4', flags='C_CONTIGUOUS')]
    run.restype = None

    chi = refined_chi(grids(1)[1], 0.5, [[88, 104.5], [104, 104.25]]).astype('f4')
    rng = np.random.default_rng(4100)
    knots = np.repeat(np.arange(1, len(chi) - 1), 9)
    ulps = np.tile(np.arange(-4, 5), len(chi) - 2)
    angle = chi[knots] + ulps * np.spacing(chi[knots])
    phi = rng.uniform(-np.pi, np.pi, len(angle))
    radius = rng.uniform(6371., 6451., len(angle))
    rho = radius * np.sin(angle)
    points = np.column_stack((rho * np.cos(phi), rho * np.sin(phi), radius * np.cos(angle), radius - 6371., radius))
    witness = [4100.9838867, 2.4605908, 4887.3637695, 9., 6380.]
    points = np.vstack((witness, points)).astype('f4')
    cells = np.empty((len(points), 2), dtype='i4')
    for p, result in zip(points, cells, strict=True):
        run(p, chi, len(chi), result)
    np.testing.assert_array_equal(cells[:, 0], cells[:, 1])
    assert cells[0, 0] == 4
    np.testing.assert_array_equal(cells[1:, 0][ulps == -4], knots[ulps == -4] - 1)
    np.testing.assert_array_equal(cells[1:, 0][ulps == 4], knots[ulps == 4])
