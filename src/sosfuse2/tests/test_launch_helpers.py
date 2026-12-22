"""Host-only checks of the array and sizing helpers behind the CUDA launch: SH sidecar layouts, spline bases, ray spans
and the budget seconds, and the field list of the launch record. No CUDA and no engine.

Run with python -m pytest -q src/sosfuse2/tests/test_launch_helpers.py
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sosfuse2.backends.arithmetic import basis
from sosfuse2.backends.sh_layout import count, padded
from sosfuse2.solve import launch_budget, sh_sidecar, source_solver


def test_sidecars_place_each_coefficient_and_zero_the_padding():
    L, cells, waves = 16, 3, 5
    K, KPAD = count(L), padded(L)
    src = np.random.default_rng(7).normal(size=(cells, 10 + K + 2, waves)).astype('f4')
    modes = np.transpose(src[:, 10 : 10 + K, :], (0, 2, 1))  # [cell, wave, mode]

    plain = sh_sidecar.sh_aux(src, L=L)
    assert plain.shape == (cells, waves, KPAD) and plain.dtype == np.float32
    np.testing.assert_allclose(plain[:, :, :K], modes, rtol=1e-6, atol=0)
    assert not plain[:, :, K:].any()

    pair = sh_sidecar.sh_aux_pair(src, L=L)
    assert pair.shape == (cells, (waves + 1) // 2, KPAD, 2)
    for w in range(waves):
        np.testing.assert_allclose(pair[:, w // 2, :K, w % 2], modes[:, w], rtol=1e-6, atol=0)
    assert not pair[:, :, K:].any() and not pair[:, -1, :, 1].any()  # waves is odd: the last second lane is padding

    layout = SimpleNamespace(L=L, stride=8)
    by_wave = sh_sidecar.sh_aux_waves(src, layout)
    assert by_wave.shape == (cells, K, layout.stride)
    np.testing.assert_allclose(by_wave[:, :, :waves], src[:, 10 : 10 + K, :], rtol=1e-6, atol=0)
    assert not by_wave[:, :, waves:].any()
    assert source_solver.sh_aux is sh_sidecar.sh_aux and source_solver.sh_aux_waves is sh_sidecar.sh_aux_waves


def test_short_source_cannot_broadcast_one_mode_across_the_plane():
    layout = SimpleNamespace(L=16, stride=16)
    source = np.ones((3, 11, 15), 'f4')
    for build in (sh_sidecar.sh_aux, sh_sidecar.sh_aux_pair):
        with pytest.raises(ValueError, match='^E_SH_AUX_SOURCE:'):
            build(source, L=layout.L)
    with pytest.raises(ValueError, match='^E_SH_AUX_SOURCE:'):
        sh_sidecar.sh_aux_waves(source, layout)


@pytest.mark.parametrize('L', [16, 24, 32])
def test_mode_indices_match_degree_slices_and_cuda_order(L):
    from sosfuse2.foundation.harmonics import degree_slices, mode_indices

    degrees, orders = mode_indices(L)
    assert len(degrees) == len(orders) == count(L)
    for degree, indices in enumerate(degree_slices(L)):
        assert (degrees[indices] == degree).all()
        np.testing.assert_array_equal(orders[indices], np.arange(degree + 1))


def test_spline_coefficients_interpolate_the_basis_at_the_knots():
    layout = SimpleNamespace(L=16, bins=32)
    angles = np.arange(layout.bins + 1) * (np.pi / layout.bins)
    polar = basis(np.cos(angles), layout.L)
    azimuth = np.cos(angles[:, None] * np.arange(layout.L + 1))
    # Row i of each table belongs to knot i - 1; a spline value at knot i is the weighted sum of knots i - 1, i, i + 1.
    for build, centre in ((sh_sidecar.sh_spline_basis, 4.0), (sh_sidecar.sh_quad_spline_basis, 6.0)):
        tables = build(layout)
        for table, expected in zip(tables, (polar, azimuth)):
            assert table.shape == (layout.bins + 3, expected.shape[1]) and table.dtype == np.float32
            at_knots = (table[:-2] + centre * table[1:-1] + table[2:]) / (centre + 2.0)
            np.testing.assert_allclose(at_knots, expected, rtol=1e-4, atol=1e-5)


def test_first_ray_spans_cover_the_cells_and_respect_the_cap():
    cell_off = np.array([10, 13, 13, 20, 60, 61, 64])  # rays per cell: 3, 0, 7, 40, 1, 3
    spans = launch_budget._first_ray_spans(cell_off, cap=10)
    assert spans[0][0] == 0 and spans[-1][1] == len(cell_off) - 1
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:])) and all(b > a for a, b in spans)
    for a, b in spans:
        assert cell_off[b] - cell_off[a] <= 10 or b == a + 1  # only a single cell may exceed the cap
    assert launch_budget._first_ray_spans(cell_off, cap=1000) == [(0, len(cell_off) - 1)]


def test_budget_and_work_seconds_follow_the_device_profile():
    cap = launch_budget.LaunchBudget.PREDICT_CAP
    profile = dict(launch_budget_seconds=10.0, launch_target_seconds=1.5)
    np.testing.assert_allclose(launch_budget._budget_seconds(profile), cap * 10.0, rtol=1e-12)
    np.testing.assert_allclose(launch_budget._work_seconds(profile), 1.5, rtol=1e-12)
    unlimited = dict(launch_budget_seconds=None, launch_target_seconds=None)
    np.testing.assert_allclose(launch_budget._budget_seconds(unlimited), cap * 30.0, rtol=1e-12)
    np.testing.assert_allclose(launch_budget._work_seconds(unlimited), cap * 30.0, rtol=1e-12)
    np.testing.assert_allclose(
        launch_budget._work_seconds(dict(launch_budget_seconds=1.0, launch_target_seconds=5.0)), cap * 1.0, rtol=1e-12
    )


def test_launch_fields_list_what_the_solve_package_assigns_and_reads():
    """_TransportLaunch.__slots__ against the source text of the solve package.

    Only the name `launch` is followed, and `self` inside the methods of the class. A record passed under another
    name is not seen, and nothing here shows that a field is assigned before it is read."""
    from sosfuse2.solve.transport_launch import _TransportLaunch

    assigned, read = set(), set()
    for path in sorted(Path(source_solver.__file__).parent.glob('*.py')):
        for node in ast.parse(path.read_text(encoding='utf-8')).body:
            own = isinstance(node, ast.ClassDef) and node.name == '_TransportLaunch'
            members = node.body if isinstance(node, ast.ClassDef) else [node]
            for function in (m for m in members if isinstance(m, ast.FunctionDef)):
                record = 'self' if own else 'launch'
                for sub in ast.walk(function):
                    if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == record:
                        (assigned if isinstance(sub.ctx, ast.Store) else read).add(sub.attr)
                    # hasattr(launch, 'name') and getattr(launch, 'name', default)
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Name)
                        and sub.func.id in ('hasattr', 'getattr')
                        and len(sub.args) >= 2
                        and isinstance(sub.args[0], ast.Name)
                        and sub.args[0].id == record
                    ):
                        assert isinstance(sub.args[1], ast.Constant), (
                            f'{path.name}: launch field looked up by a computed name'
                        )
                        read.add(sub.args[1].value)
    fields = set(_TransportLaunch.__slots__)
    assert len(fields) == len(_TransportLaunch.__slots__)
    assert assigned == fields, sorted(assigned ^ fields)
    methods = {name for name, member in vars(_TransportLaunch).items() if callable(member)}
    assert not fields & methods
    assert read <= fields | methods, sorted(read - fields - methods)
    launch = _TransportLaunch(first=False, phase=0, has_boundary=False)
    assert not hasattr(launch, 'ray_rads')
    with pytest.raises(AttributeError):
        launch.ray_radiances = None


def test_launch_budget_zero_is_off_in_every_spelling(monkeypatch):
    from sosfuse2.backends import device_profile

    monkeypatch.setenv('SOSFUSE2_DEVICE_PROFILE', 'split')
    for text in ('0', '0.0', '0e0', 'off'):
        monkeypatch.setenv('SOSFUSE2_LAUNCH_BUDGET_SECONDS', text)
        assert device_profile.select()[1]['launch_budget_seconds'] is None
