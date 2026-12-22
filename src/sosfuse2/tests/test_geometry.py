"""D1 host serialization/partition checks; not CUDA execution or emulation."""

import os
import numpy as np
from sosfuse2.rays.shell_segments import R
from sosfuse2.solve.solver_settings import SolverSettings
from sosfuse2.solve.ray_geometry import create, ResidentGeometry
from sosfuse2.solve.endpoint_cells import TransientGeometry
from sosfuse2.solve.ray_bundle import Bundle
from sosfuse2.solve.bundle_queries import subset

from sosfuse2.checks.numerical_checks import within_tol


class ArrayDevice:
    """Exercise the host's exact array transfers without allocating a GPU."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def asnumpy(value):
        return np.asarray(value)


def checks(output):
    s, scope, _ = create(output / 'prepare', settings=SolverSettings.from_environment(os.environ))
    direct = TransientGeometry(s, scope)
    groups = [direct.cell(i) for i in range(s.geo.ns)]
    s.kernel.xp = ArrayDevice()
    s.kernel.sync = lambda: None
    resident = ResidentGeometry(s, scope, output / 'cache')
    resident.prepare()
    a = resident.bundle.arrays
    # The device copy is the FP32 transport form: origins [x, y, z, height, radius] and edges [t, signed
    # length]. The original FP64 coordinates stay on the host for column reconstruction.
    host = resident.bundle.host_coordinates
    okay = True
    bad = []
    ray = 0
    for cell, g in enumerate(groups):
        n = len(g['d'])
        radius = np.linalg.norm(g['p'][0])
        lo = int(a['cell_off'][cell])
        hi = int(a['cell_off'][cell + 1])
        cell_ok = (
            lo == ray
            and hi - lo == n
            and within_tol(host['starts'][cell], g['p'][0].astype(host['starts'].dtype))
            and within_tol(a['starts'][cell][:3], g['p'][0].astype(a['starts'].dtype))
            and within_tol(a['starts'][cell][3:], np.array([radius - R, radius], a['starts'].dtype))
            and within_tol(a['targets'][cell], g['target'][0].astype(a['targets'].dtype))
        )
        for name, source in (
            ('dirs', 'd'),
            ('weights', 'weight'),
            ('end_j', 'end_index'),
            ('end_f', 'end_fraction'),
            ('end_col', 'end_columns'),
            ('hits', 'hits_ground'),
        ):
            cell_ok &= within_tol(a[name][lo:hi], g[source].astype(a[name].dtype))
        for local in range(n):
            row = lo + local
            begin = int(a['edge_off'][row])
            end = int(a['edge_off'][row + 1])
            knots = a['edges'][begin:end]
            original = g['edges'][local]
            expected = [original[0]]
            for v in original[1:]:
                if v != expected[-1]:
                    expected.append(v)
            expected = np.asarray(expected)
            cell_ok &= within_tol(knots[:, 0], expected.astype(knots.dtype))
            cell_ok &= within_tol(abs(knots[:, 1]), np.append(np.diff(expected), 0).astype(knots.dtype))
        if not cell_ok:
            bad.append(cell)
        okay &= cell_ok
        ray += n
    boundary = int(a['cell_off'][len(s.geo.chi)])
    counts = (1, boundary - 1, boundary, boundary + 1, ray)
    for count in counts:
        prefix = resident.prefix(count)
        okay &= (
            prefix.rays == count and int(prefix.arrays['cell_off'][-1]) == count and len(prefix.arrays['dirs']) == count
        )
    # A positive 2e-9 gap must survive: skipping it may not move its neighbor's
    # quadrature endpoint. Exactly repeated knots, in contrast, are disposable.
    tiny = subset(groups[0], slice(0, 1))
    tiny['edges'] = np.array([[0.0, 1.0, 1.0 + 2e-9, 2.0, 2.0]], 'f8')
    tiny['lower'] = np.ones((1, 4), bool)
    packed = Bundle([tiny], np)
    gap_ok = within_tol(packed.arrays['edges'], np.array([0.0, 1.0, 1.0 + 2e-9, 2.0]))
    gap_ok = bool(gap_ok and packed.arrays['edges'][2] > packed.arrays['edges'][1])
    okay &= gap_ok
    return dict(
        pass_=bool(okay),
        bad_cells=bad,
        cells=len(groups),
        rays=ray,
        compact_bytes=resident.bundle.bytes,
        prefix_counts=list(counts),
        subthreshold_interval_preserved=bool(gap_ok),
        scope='host cache roundtrip/global CSR assembly/prefix boundary checks using array transfer shim; no CUDA claim',
    )


def test_checks(tmp_path):
    assert checks(tmp_path)['pass_']
