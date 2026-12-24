"""Small full-domain solvers and serial execution for numerical tests."""

from sosfuse2.solve import endpoint_cells
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from sosfuse2.atmosphere import density, tropo_profile
from sosfuse2.foundation import run_file, top
from sosfuse2.solve import configuration, engine, ray_geometry, source_solver


POOL_VARIABLES = tuple(run_file.VARIABLES[name] for name in run_file.POOLS)


def prepared(a, environ=None, **values):
    """Options of a run_state mode as run_options.prepare leaves them, without its file and path steps."""
    from sosfuse2.solve.solver_settings import SolverSettings

    environ = dict(environ or {})
    a.execution = run_file.execution(environ, options=values)
    a.solver = SolverSettings.resolve(a.execution.values, environ)
    return a


def state(step=.5):
    result = copy.deepcopy(ray_geometry.normal_state())
    result['density'] = dict(density.DEFAULTS, profile_step_km=step)
    return result


def config(tmp_path, raw=None, reduced=False):
    p = tmp_path / 'settings.json'
    p.write_text(json.dumps(raw or {}))
    return configuration.settings_for(SimpleNamespace(settings_json=p, reduced=reduced))


@pytest.fixture(autouse=True)
def serial(monkeypatch):
    for name in ('SUN', 'GROUND', 'COLUMN', 'GEOMETRY'):
        monkeypatch.setenv(f'SOSFUSE2_{name}_WORKERS', '1')
    monkeypatch.setenv('SOSFUSE2_HOST_CACHE', '0')
    monkeypatch.setenv('SOSFUSE2_COLUMN_METHOD', 'exact')
    monkeypatch.setenv('OMP_NUM_THREADS', '1')


def small_solver(path, T=120, upper_air='vacuum', backend='numpy', step=.5, wavelengths=None, L=16,
                 directions=(1, 2), two_layer=False, *, settings):
    """Small full-domain fixture; no production reduced-grid setting is overridden.

    `directions` is the (zenith, azimuth) count of each cell's incoming rays. The default serves fixed apply
    evaluations. Solver.solve on the 200 km fixture of test_option_combinations does not converge with it (the relative
    change stays near 0.35), and does with (2, 4)."""
    d = top.resolve(dict(top_km=T, upper_air=upper_air) if T > 80 else {}, step)

    def grid(mode, h, ch, nmu, nphi, path_n):
        return np.array([0., .1, 8., 40., 80.] + ([d.top_km] if T > 80 else [])), np.deg2rad([0., 85., 95., 105., 180.]), *directions, 12

    inputs = state(step)
    if wavelengths is not None:
        inputs['stratosphere'] = dict(status='enabled')
        inputs['parameters']['stratosphere_tau550'] = .01
    if two_layer:
        inputs['troposphere_profile'] = dict(status='enabled', model='two_layer')
    s, ctx, _ = engine.create(
        inputs, path, 'full', 1, domain=d, grid=grid, settings=settings, prepare_ground=False,
        aerosol=tropo_profile.engine_hooks(inputs),
        kernel_factory=lambda *a: source_solver.Kernel(
            1, a[1], a[2], backend, L=L, domain=d, transport=settings.transport,
            device=settings.device, mlx=settings.mlx, diagnostics=settings.diagnostics,
        ),
    )
    if wavelengths is not None:
        s = ctx.Solver(s.geo, s.kernel, wavelengths, 1, .03)
        s.active[1::2] = 0
    s.levels, s.af = s.levels[:s.kernel.K], s.af[:s.kernel.K]
    s.fuse_state = inputs
    density.attach(s, ctx, defer_ground=wavelengths is not None)
    if wavelengths is not None:
        from sosfuse2.atmosphere import stratosphere

        stratosphere.attach(s, ctx)
    s.geo.pack = lambda p, rays, n: endpoint_cells.pack(p, rays, n, s, ctx, ground=False)
    return s, ctx


def polarize(s, *, strato=True):
    """Give a small solver the Mie troposphere and aerosols that keep linear polarization."""
    from sosfuse2.atmosphere import aerosol_polarization, tropo_mie

    if not strato:
        s.fuse_state['stratosphere'] = dict(status='disabled')
        del s.strato
    s.fuse_state['troposphere_phase'] = dict(status='enabled', model='mie', optics_table='default')
    tropo_mie.attach(s)
    aerosol_polarization.attach(s, dict(polarization_model='preserving'))
