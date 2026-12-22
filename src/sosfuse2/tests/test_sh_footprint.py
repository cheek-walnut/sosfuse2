"""Sparse corner pairs in the angular SH query."""

import subprocess

import numpy as np
import pytest

from sosfuse2.backends.transport_settings import Device, Transport
from sosfuse2.solve.solver_settings import SolverSettings
from sosfuse2.backends.sh_layout import FastTransport, source_size
from sosfuse2.checks.testkit import require_tool
from sosfuse2.foundation import paths
from sosfuse2.solve.ray_bundle import Bundle
from sosfuse2.tests.solver_fixture import serial as serial, small_solver
from sosfuse2.tests.cuda_host import STUB


def test_footprint_corner_masks(tmp_path):
    warm = (paths.PKG / 'backends/kernel/fast_warm.cu').read_text()
    start = warm.index('#ifdef SH_ANGLE_BINS\nconstexpr int SH_NODES')
    footprint = warm[start : warm.index('#endif // SH_ANGLE_BINS', start) + len('#endif // SH_ANGLE_BINS')]
    preamble = '''
#define FAST_VPROD_ON
#define SH_ANGLE_BINS 8
#define SH_SPLINE_TAPS 4
#define FAST_WAVE_STRIDE 16
#define K_PHASE 2
struct SlimPoint { int cell[4]; };
float clip(float x, float lo, float hi) { return min(hi, max(lo, x)); }
bool outside_support(float h, bool) { return h > 80.f; }
'''
    check = '''
// The last cubic read uses the fourth theta row, fourth phi tap and last wavelength.
constexpr int last_read = (3 * SH_NODES + 3) * FAST_WAVE_STRIDE + (FAST_WAVE_STRIDE - 1);
static_assert(sizeof(sh_zero_stencil) / sizeof(float) == last_read + 1,
              "zero stencil must cover exactly the cubic read span");

int main() {
    const SlimPoint pt{{3, 0, 2, 1}};
    const ShSpline theta(7.5f), phi(6.25f);
    const int offset = (theta.knot * SH_NODES + phi.knot) * FAST_WAVE_STRIDE;
    const float4 th{theta.w[0], theta.w[1], theta.w[2], theta.w[3]};
    float tables[4][SH_NODES * SH_NODES * FAST_WAVE_STRIDE];
    for (auto &table : tables)
        for (float &value : table) value = 1.f;
    for (int mask = 0; mask < 16; ++mask) {
        const float *cells[4] = {};
        for (int c = 0; c < 4; ++c)
            if (mask & (1 << c))
                cells[pt.cell[c]] = tables[c];
        ShFootprint fp;
        sh_footprint(fp, pt, 1.f, cells, theta.knot, 6.25f);
        const float4 pw{fp.phi_w[0], fp.phi_w[1], fp.phi_w[2], fp.phi_w[3]};
        for (int c = 0; c < 4; ++c) {
            if (cells[pt.cell[c]]) {
                if (fp.row[c] != tables[c] + offset) return 1;
            } else if (cells[pt.cell[c ^ 1]]) {
                if (fp.row[c] != sh_zero_stencil) return 2;
                for (int w = 0; w < FAST_WAVE_STRIDE; ++w)
                    if (sh_spline_row(fp.row[c], w, th, pw) != 0.f) return 3;
            } else if (fp.row[c]) return 4;
        }
        for (int w = 0; w < FAST_WAVE_STRIDE; ++w) {
            float values[4] = {};
            sh_corners(fp, th, w, values);
            for (int c = 0; c < 4; ++c)
                if (fabsf(values[c] - (cells[pt.cell[c]] ? 1.f : 0.f)) > 1e-6f) return 6;
        }
        sh_footprint(fp, pt, 81.f, cells, theta.knot, 6.25f);
        for (const float *row : fp.row)
            if (row) return 5;
    }
}
'''
    binary = tmp_path / 'footprint'
    subprocess.run([require_tool('clang++'), '-std=c++17', '-x', 'c++', '-', '-o', str(binary)],
                   input=STUB + preamble + footprint + check, text=True, check=True)
    subprocess.run([binary], check=True)


def test_cuda_sparse_angular_parity(tmp_path, monkeypatch):
    cp = pytest.importorskip('cupy', reason='CuPy is unavailable')
    if not cp.is_available():
        pytest.skip('CUDA device is unavailable')
    settings = SolverSettings(device=Device(profile='cuda'), transport=Transport(ksplit=0))
    s, _ = small_solver(tmp_path, T=80, backend='cupy', wavelengths=np.linspace(450., 650., 15), settings=settings)
    k = s.kernel
    assert k.stage1_flags() == ('FMAD', 'FASTMATH')

    # The radial ray stays between two chi columns. Alternate nonzero monopoles
    # across heights so both orientations of a partial pair are sampled.
    rows, cols = np.indices((len(s.geo.h), len(s.geo.chi)))
    keep = ((rows + cols) % 2 == 0).ravel()
    field = np.zeros((s.geo.ns, source_size(s), s.W), 'f4')
    field[keep, 10, :] = np.linspace(.5, 1.5, s.W, dtype='f4')
    src = cp.asarray(field)
    layout = FastTransport(k.L, s.W, 'angular')

    def query(n, table_query):
        rays = np.tile([1., 0., 0.], (n, 1))
        raw = s.geo.pack(np.array([6371.1, 0., 0.]), rays, layout.BATCH)
        return cp.asnumpy(k.launch(Bundle([raw], cp), s, src, phase=2, table_query=table_query)[2])

    reference = query(1, False)
    assert 'first0_phase2_W15_direct' in k.budget.launch_log['by_kind']
    assert np.isfinite(reference).all() and reference.max() > 0
    mark = k.fast.query_owners

    def sparse_owners(*args):
        used = mark(*args)
        assert (used & keep).any() and (used & ~keep).any()
        return used & keep

    monkeypatch.setattr(k.fast, 'query_owners', sparse_owners)
    actual = query(layout.sh_nodes ** 2, True)
    assert 'first0_phase2_W15_angular' in k.budget.launch_log['by_kind']
    np.testing.assert_allclose(actual, np.broadcast_to(reference, actual.shape), rtol=1e-3, atol=0)
