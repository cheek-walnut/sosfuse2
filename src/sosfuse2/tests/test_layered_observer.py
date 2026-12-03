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
