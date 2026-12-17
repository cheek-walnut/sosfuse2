import numpy as np
import pytest

from sosfuse2.rays.shell_segments import R
from sosfuse2.solve.layered_observer import _sun_transmission, query


def test_vertical_observer_and_black_ground():
    edges = np.array([0., 1., 5., 20.])
    tau = np.array([.1, .03, .002])
    field = np.zeros((2, 2, 4))
    field[..., :3] = 1.
    first, diffuse = query(edges, tau, [0., 20.], [0., 180.], field, 0., [0., 180.], 0.)
    mix = (1 - .03) / (1 + .03/2)
    phase = mix * 3/(8*np.pi) + (1-mix)/(4*np.pi)
    np.testing.assert_allclose(first, [phase * tau.sum() * np.exp(-tau.sum()), 0.], rtol=1e-12)
    np.testing.assert_allclose(diffuse, [-2*np.expm1(-tau.sum()), 0.], rtol=1e-12)


def test_solar_half_chord_and_earth_shadow():
    edges = np.array([0., 1., 5., 20.])
    beta = np.array([.021, .013, .002])
    q = np.array([[R, 0., 0.], [R-.001, 0., -20.], [0., 0., R+20.]])
    half_chord = np.sqrt(edges * (2*R + edges))
    expected = np.exp(-(np.diff(half_chord) @ beta))
    np.testing.assert_allclose(_sun_transmission(q, R+edges, beta), [expected, 0., 1.], rtol=1e-13)


def test_ground_horizon_keeps_its_path():
    """A horizontal view from the ground is not a ground hit: p @ d rounds slightly negative there."""
    edges = np.array([0., 1.])
    tau = np.array([.02])
    field = np.zeros((2, 2, 4))
    first, _ = query(edges, tau, [0., 1.], [0., 180.], field, 31., [89.999, 90., 90.001], 180.)
    # Below the horizon the path ends at the ground. |p| of a ground-level observer can round just above the ground
    # radius on some CPUs, which leaves a path of about 1e-8 km and a radiance near 1e-9 of the horizontal one.
    assert first[1] > 0 and abs(first[2]) <= 1e-6 * first[1]
    np.testing.assert_allclose(first[1], first[0], rtol=1e-3)


def test_ground_below_horizon_terminates_at_every_sza():
    """From the ground, any view below horizontal ends at the ground; horizontal keeps its path,
    and an elevated observer looking slightly below horizontal still traverses the atmosphere."""
    edges = np.array([0., 1., 5., 20.])
    tau = np.array([.1, .03, .002])
    field = np.zeros((2, 2, 4))
    field[..., :3] = 0.5
    for sza in (31., 67.):
        first, multiple = query(edges, tau, [0., 20.], [0., 180.], field, sza, [89.999, 90., 90.0000001, 90.001], 180.)
        assert first[1] > 0 and multiple[1] > 0
        np.testing.assert_allclose(first[1], first[0], rtol=1e-3)
        np.testing.assert_allclose(multiple[1], multiple[0], rtol=1e-3)
        np.testing.assert_array_equal(first[2:], 0.0)
        np.testing.assert_array_equal(multiple[2:], 0.0)
        single = query(edges, tau, [0., 20.], [0., 180.], field, np.float32(sza), np.float32([90.]), np.float32(180.))
        np.testing.assert_allclose(single[0], first[1:2], rtol=1e-3)
    elevated_first, elevated_multiple = query(edges, tau, [0., 20.], [0., 180.], field, 67., 90.5, 180., observer_km=10.)
    assert elevated_first > 0 and elevated_multiple > 0


def test_thick_shell_single_scattering():
    """tau = 100 in one shell seen straight down from its top with the Sun overhead: the single-scattering integral is
    (1 - exp(-2 tau)) / 2 times the phase function; a single 12-node segment misses it by about 3 %."""
    edges = np.array([0., 10.])
    tau = np.array([100.])
    field = np.zeros((2, 2, 4))
    first, _ = query(edges, tau, [0., 10.], [0., 180.], field, 0., 180., 0., observer_km=10.)
    mix = (1 - .03) / (1 + .03/2)
    phase = mix * 3/(8*np.pi) + (1-mix)/(4*np.pi)
    np.testing.assert_allclose(first, phase * -np.expm1(-2*tau[0]) / 2, rtol=1e-6)


def test_single_precision_axes_are_refused():
    from sosfuse2.solve.layered_rayleigh import solve_layers
    with pytest.raises(ValueError, match='E_LAYERED_FP32'):
        solve_layers([0., 64., 64. + 2.**-20], [0., 1.], [0., 64. + 2.**-20], [0., 90., 180.], nmu=np.int64(8))


def test_default_path_does_not_import_the_layered_solver():
    """Failure injection: with both layered modules unimportable, every command module still imports and the package
    identity (which lists their files) is computed; no production module outside the pair imports them."""
    import ast
    import subprocess
    import sys
    from pathlib import Path

    import sosfuse2
    from sosfuse2.__main__ import COMMANDS

    pkg = Path(sosfuse2.__file__).parent
    pair = {'layered_rayleigh', 'layered_observer'}
    for path in pkg.rglob('*.py'):
        if 'tests' in path.relative_to(pkg).parts or path.stem in pair:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or '', *(a.name for a in node.names)] if isinstance(node, ast.ImportFrom) else [])
            assert not any(n.rpartition('.')[2] in pair for n in names), path
    code = ('import sys\n'
            "for m in ('sosfuse2.solve.layered_rayleigh', 'sosfuse2.solve.layered_observer'): sys.modules[m] = None\n"
            'import importlib\n'
            f'for m in {sorted(COMMANDS.values())!r}: importlib.import_module(m)\n'
            'from sosfuse2.foundation.content_identity import package_hashes\n'
            "assert any(k.endswith('layered_rayleigh.cu') for k in package_hashes())\n")
    subprocess.run([sys.executable, '-B', '-c', code], check=True, cwd=pkg.parent.parent)


def test_twilight_splits_keep_the_low_order_rule_exact():
    """Near the horizon at SZA 96 the lit part of a sightline ends at the Earth's shadow; the observer splits there and
    at solar tangents, so 12 nodes per piece match 48 nodes. Without those splits the two differ by about 1e-4."""
    edges = np.r_[np.arange(0, 25, 1.), np.arange(25, 50, 2.5), np.arange(50, 121, 5.)]
    tau = np.diff(edges) * np.exp(-(edges[:-1] + edges[1:]) / 16.)
    tau *= .2215 / tau.sum()
    field = np.zeros((2, 2, 4))
    vza = np.array([86., 87., 88., 89.])
    low, _ = query(edges, tau, [0., 120.], [0., 180.], field, 96., vza, 0.)
    high, _ = query(edges, tau, [0., 120.], [0., 180.], field, 96., vza, 0., path_order=48)
    np.testing.assert_allclose(low, high, rtol=1e-8)


MIX = (1 - .03) / (1 + .03/2)


def _sun_frame(position):
    """Global frame with the Sun along +z: local ex toward the Sun along the horizontal, ez up, ey = ez x ex."""
    up = position / np.linalg.norm(position)
    ex = np.array([0., 0., 1.]) - up[2] * up
    ex /= np.linalg.norm(ex)
    return ex, np.cross(up, ex), up


def _tensor(frame, xx, yy, zz, xz):
    ex, ey, ez = frame
    return (xx * np.outer(ex, ex) + yy * np.outer(ey, ey) + zz * np.outer(ez, ez)
            + xz * (np.outer(ex, ez) + np.outer(ez, ex)))


def test_source_projects_the_xz_term():
    """_source against an FP64 contraction in a global frame, for a constant field with an xz component: the
    unpolarised source is mix (tr M - d.M.d) + (1 - mix) 2/3 tr M."""
    from sosfuse2.solve.layered_observer import _source

    rng = np.random.default_rng(2)
    xx, yy, zz, xz = 1.3, 0.7, 0.4, -0.35
    field = np.tile([xx, yy, zz, xz], (2, 2, 1)).astype(float)
    for _ in range(200):
        u, d = rng.normal(size=(2, 3))
        q = (R + rng.uniform(0, 80)) * u / np.linalg.norm(u)
        d /= np.linalg.norm(d)
        got = _source(field, np.array([0., 80.]), np.array([0., np.pi]), q[None], d, MIX, R)[0]
        M = _tensor(_sun_frame(q), xx, yy, zz, xz)
        want = MIX * (np.trace(M) - d @ M @ d) + (1 - MIX) * 2 / 3 * np.trace(M)
        np.testing.assert_allclose(got, want, rtol=1e-12)


LAYERED_DRIVER = r'''
#include <cstdio>
#include "%s"
// Each input line: mode 0 (scattered) or 1 (direct) calls ray() for one ray with one sample on a constant field;
// mode 2 calls sunlight() for one point.
int main() {
    int mode;
    float radius, mix;
    if (scanf("%%f %%f", &radius, &mix) != 2) return 1;
    while (scanf("%%d", &mode) == 1) {
        if (mode == 2) {
            int shells; float h, mu, edge[8], jump[8];
            if (scanf("%%d %%f %%f", &shells, &h, &mu) != 3 || shells > 7) return 1;
            for (int i = 0; i <= shells; ++i) if (scanf("%%f", &edge[i]) != 1) return 1;
            for (int i = 0; i < shells; ++i) if (scanf("%%f", &jump[i]) != 1) return 1;
            printf("%%.9g\n", sunlight(radius, h, mu, edge, jump, shells));
            continue;
        }
        float mu, w, top, az[2], cs[2];
        Quad sample, packed;
        if (scanf("%%f %%f %%f %%f %%f %%f %%f %%f %%f %%f %%f %%f %%f %%f %%f", &mu, &w, &top, &az[0], &az[1],
                  &cs[0], &cs[1], &sample.x, &sample.y, &sample.z, &sample.w,
                  &packed.x, &packed.y, &packed.z, &packed.w) != 15) return 1;
        const int off[2] = {0, 1};
        const float heights[2] = {0.f, top}, chi[2] = {0.f, 3.14159265f}, edge[2] = {0.f, top}, jump[1] = {0.f};
        const Quad field[4] = {packed, packed, packed, packed};
        const Quad q = ray(mode == 1, 0, 0, 0, &sample, off, &mu, &w, az, cs, heights, chi, 2, field, edge, jump, 1,
                           radius, mix);
        printf("%%.9g %%.9g %%.9g %%.9g\n", q.x, q.y, q.z, q.w);
    }
    return 0;
}
'''


@pytest.fixture(scope='module')
def layered_host(tmp_path_factory):
    """layered_rayleigh.cu compiled for the host (its non-CUDA branch) with a line-oriented driver."""
    import subprocess
    from pathlib import Path

    from sosfuse2.checks import testkit
    from sosfuse2.solve import layered_rayleigh

    compiler = testkit.require_tool('clang++')
    folder = tmp_path_factory.mktemp('layered_host')
    source = Path(layered_rayleigh.__file__).with_suffix('.cu')
    (folder / 'driver.cpp').write_text(LAYERED_DRIVER % source)
    subprocess.run([compiler, '-std=c++17', '-O1', '-ffp-contract=off', '-o', str(folder / 'driver'),
                    str(folder / 'driver.cpp')], check=True, capture_output=True, text=True)

    def run(lines):
        out = subprocess.run([str(folder / 'driver')], input=f'{R:.9g} {MIX:.9g}\n' + '\n'.join(lines) + '\n',
                             capture_output=True, text=True, check=True).stdout
        return np.array([[float(x) for x in line.split()] for line in out.splitlines()])
    return run


def test_layered_kernel_ray_rotations_on_the_host(layered_host):
    """ray() of layered_rayleigh.cu (FP32, host build) against an FP64 evaluation in a global frame: the tensor at the
    sample is built in its own solar frame (with an xz term), scattered with the depolarised dipole, projected on the
    two transverse axes of the ray and returned in the node frame; the direct beam uses the solar direction."""
    rng = np.random.default_rng(4)
    top = 100.
    xx, yy, zz, xz = 0.45, 0.3, 0.25, -0.12
    packed = (xx / (xx + yy + zz), yy / (xx + yy + zz), xz / (xx + yy + zz), np.log(xx + yy + zz))
    lines, want = [], []
    while len(lines) < 400:
        mode = len(lines) % 2
        h0, chi, phi = rng.uniform(0, 60), rng.uniform(0, np.pi), rng.uniform(0, np.pi)
        mu, dist, weight = rng.uniform(-1, 1), rng.uniform(1, 400), rng.uniform(.2, 1)
        st = np.sqrt(1 - mu * mu)
        node = np.array([0., 0., R + h0])
        n = np.array([st * np.cos(phi), st * np.sin(phi), mu])
        at = node + dist * n
        r = np.linalg.norm(at)
        if not 1e-3 < (r - R) / top < .999:
            continue
        sun = np.array([np.sin(chi), 0., np.cos(chi)])
        reach = at @ sun
        if mode and reach < 0 and abs(r * r - reach * reach - R * R) < 1e-3 * R * R:
            continue  # too close to the Earth's shadow for a single-precision verdict
        e_t = np.array([mu * np.cos(phi), mu * np.sin(phi), -st])
        e_p = np.array([-np.sin(phi), np.cos(phi), 0.])
        if mode:
            lit = reach >= 0 or r * r - reach * reach > R * R
            unpolarised = .5 * (np.eye(3) - np.outer(sun, sun))
            M = weight * lit * 3 / (8 * np.pi) * (MIX * unpolarised + (1 - MIX) / 3 * np.eye(3))
        else:
            # The sample's solar frame: ex toward the Sun along its horizontal.
            up = at / r
            ex = sun - (sun @ up) * up
            ex /= np.linalg.norm(ex)
            J = _tensor((ex, np.cross(up, ex), up), xx, yy, zz, xz)
            M = weight * (MIX * J + (1 - MIX) * np.trace(J) / 3 * np.eye(3))
        a, b, c = e_t @ M @ e_t, e_p @ M @ e_p, e_t @ M @ e_p
        T = 3 / (8 * np.pi) * (a * np.outer(e_t, e_t) + b * np.outer(e_p, e_p)
                               + c * (np.outer(e_t, e_p) + np.outer(e_p, e_t)))
        want.append([T[0, 0], T[1, 1], T[2, 2], T[0, 2]])
        sample = (dist * st / r, (R + h0 + dist * mu) / r, (r - R) / top, weight)
        values = (mu, 1., top, np.cos(phi), np.sin(phi), np.sin(chi), np.cos(chi), *sample, *packed)
        lines.append(f'{mode} ' + ' '.join(f'{v:.9g}' for v in values))
    got = layered_host(lines)
    want = np.array(want)
    assert np.abs(want[:, 3]).max() > 1e-3  # the xz component is exercised
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-5 * np.abs(want).max())


def test_layered_kernel_sunlight_matches_the_observer_chords(layered_host):
    """sunlight() of the kernel (telescoping ball lengths, FP32) against layered_observer._sun_transmission (FP64)."""
    rng = np.random.default_rng(5)
    edges = np.array([0., 1., 5., 20., 60.])
    beta = np.array([.021, .013, .002, 2e-4])
    jump = beta - np.r_[beta[1:], 0.]
    lines, points = [], []
    while len(lines) < 300:
        h, mu = rng.uniform(0, 60), rng.uniform(-.3, 1)
        r = R + h
        if mu < 0 and abs((r * mu) ** 2 - h * (2 * R + h)) < 1e-2 * h * (2 * R + h):
            continue  # grazing the ground: single precision may fall on either side
        points.append([r * np.sqrt(1 - mu * mu), 0., r * mu])
        lines.append(f'2 {len(beta)} {h:.9g} {mu:.9g} ' + ' '.join(f'{v:.9g}' for v in (*edges, *jump)))
    got = layered_host(lines)[:, 0]
    want = _sun_transmission(np.array(points), R + edges, beta)
    assert 0 < (want == 0).sum() < len(want)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-6)
