"""The execution key mlx without the mlx package stops with E_MLX_UNAVAILABLE instead of an import traceback."""

import builtins

import pytest

from sosfuse2.solve.solver_settings import SolverSettings
from sosfuse2.backends import mlx_backend
from sosfuse2.backends.transport_settings import Mlx


def test_missing_mlx_is_an_explicit_error(monkeypatch):
    real_import = builtins.__import__

    def without_mlx(name, *args, **kwargs):
        if name == 'mlx' or name.startswith('mlx.'):
            raise ImportError(f'No module named {name!r}')
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', without_mlx)
    with pytest.raises(RuntimeError, match='E_MLX_UNAVAILABLE'):
        mlx_backend.require_mlx()


def test_mlx_switch():
    assert not Mlx().enabled
    for value, expected in ((' 1 ', True), ('', False), ('0', False)):
        assert SolverSettings.from_environment({'SOSFUSE2_MLX': value}).mlx.enabled is expected
    with pytest.raises(ValueError, match='E_MLX: SOSFUSE2_MLX'):
        SolverSettings.from_environment({'SOSFUSE2_MLX': 'yes'}).mlx


def test_settings_argument_wins_over_environment(monkeypatch):
    monkeypatch.setenv('SOSFUSE2_MLX', '1')
    assert not Mlx(enabled=False).enabled
    assert mlx_backend.query([], [], None, mlx=Mlx(enabled=False)) is None
