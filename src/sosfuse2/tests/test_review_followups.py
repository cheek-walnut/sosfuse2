"""Focused checks for source, launch, and maintenance boundaries."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest


def tool(path):
    file = Path(__file__).resolve().parents[3] / path
    if not file.is_file():
        pytest.skip('tool requires a source checkout')
    spec = importlib.util.spec_from_file_location('test_tool_module', file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fits_missing_end_is_rejected(tmp_path):
    reader = tool('tools/nightsky/build_airglow_asset.py')
    path = tmp_path / 'bad.fits'
    path.write_bytes(b' ' * 2880)
    with pytest.raises(ValueError, match='E_FITS_HEADER'):
        reader.read_table(path)


def test_density_attach_failure_can_be_retried(monkeypatch):
    from sosfuse2.atmosphere import density

    old = NS(total_columns=lambda *a: None)
    sun = NS(col=np.array([1.0]), h=[])
    s = NS(ext=np.array([[2.0], [0.], [5.0]]), fuse_state={}, geo=NS(sun=sun, h=np.array([0.])), hr=np.array([3.]))
    calls = []
    def prepare_ground():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError('E_TEST: failed')
    s.prepare_ground = prepare_ground
    scope = NS(b=NS(sh=NS(old=old)), prepare_cached_profile=lambda *args: False)
    monkeypatch.setattr(density, 'build', lambda *a: dict(scale=2., mask=0))
    from sosfuse2.atmosphere.column_settings import ColumnSettings
    old.columns = ColumnSettings(sun_method='exact')
    original = old.total_columns
    with pytest.raises(RuntimeError, match='E_TEST'):
        density.attach(s, scope)
    assert s.ext[0, 0] == 2 and s.ext[2, 0] == 5 and s.geo.sun.col[0] == 1 and old.total_columns is original
    density.attach(s, scope)
    assert s.ext[0, 0] == 4 and s.geo.sun.col[0] == 1 and old.total_columns is original


def test_density_attach_failure_restores_absorption_slot(monkeypatch):
    from sosfuse2.atmosphere import density

    old = NS(total_columns=lambda *a: None)
    sun = NS(col=np.array([1.0]), h=[])
    s = NS(ext=np.array([[2.0], [0.], [5.0]]), fuse_state={}, wl=[500.0], geo=NS(sun=sun, h=np.array([0.])),
           hr=np.array([3.]))
    def prepare_ground():
        raise RuntimeError('E_TEST: failed')
    s.prepare_ground = prepare_ground
    scope = NS(b=NS(sh=NS(old=old)), prepare_cached_profile=lambda *args: False)
    monkeypatch.setattr(density, 'build', lambda *a: dict(scale=2., mask=0, absorption_wavelength_nm=500.0))
    from sosfuse2.atmosphere.column_settings import ColumnSettings
    old.columns = ColumnSettings(sun_method='exact')
    with pytest.raises(RuntimeError, match='E_TEST'):
        density.attach(s, scope)
    assert s.ext[0, 0] == 2 and s.ext[2, 0] == 5

def test_refracted_timing_covers_direct_and_curved(monkeypatch):
    from sosfuse2.solve import refracted_transport as rt, source_solver

    class Event:
        def record(self): pass
        def synchronize(self): pass
    cuda = NS(Event=Event, get_elapsed_time=lambda a, b: 250.)
    kernel = NS(xp=NS(cuda=cuda), metrics={'launches': 0, 'query_launches': 0}, cuda_events=[],
                setup=lambda *a: {}, constants_device=lambda *a: {}, memory=lambda: None, launch=lambda *a, **kw: (None, None, None))
    monkeypatch.setattr(rt, 'view_rays', lambda *a, **kw: 'curved')
    monkeypatch.setattr(rt, 'direct_rays', lambda *a: ('direct', None, None))
    monkeypatch.setattr(rt, 'release_fields', lambda *a: None)
    bundle = NS(curved_view=True, nq=1, rays=1, host_coordinates={}, arrays={'ray_geometry': None})
    assert source_solver.launch_refracted(kernel, kernel.launch, bundle, NS(), None, True, 2, None, timed=True)[2] == 'curved'
    bundle.curved_view = False
    assert source_solver.launch_refracted(kernel, kernel.launch, bundle, NS(), None, True, 0, None, timed=True)[0] == 'direct'
    assert kernel.cuda_events == [0.25, 0.25]


def test_cuda_compare_repeat_uses_tighter_tolerance(tmp_path, monkeypatch):
    module = tool('tools/cuda_compare.py')
    seen = []
    def compare(a, b, rtol=1e-3):
        seen.append((a.name, b.name, rtol))
        return dict(radiance_pass=True, product_pass=True)
    monkeypatch.setattr(module, 'compare', compare)
    for index, name in enumerate(('a', 'b')):
        folder = tmp_path / name
        folder.mkdir()
        record = {key: 'same' for key in ('inputs', 'wheel', 'cupy', 'libraries', 'runtime', 'numpy', 'python', 'state')}
        record.update(model=name, pilot=False, arms={arm: dict(profile='same', resolved=('00' if index == 0 else '11')) for arm in module.ARMS})
        (folder / 'device.json').write_text(json.dumps(record))
    assert module.judge(tmp_path / 'a', tmp_path / 'b', tmp_path / 'out.json')
    assert all(tol == (1e-5 if (a, b) == ('default', 'repeat') else 1e-3) for a, b, tol in seen)


def test_refracted_rays_request_event_timing_without_budget():
    from sosfuse2.solve import refracted_transport as rt

    seen = []
    kernel = NS(metrics={}, budget=NS(timed_launch=lambda *a, **kw: seen.append(kw) or .5))
    rays = object.__new__(rt.Rays)
    vars(rays).update(context=kernel, lanes=1, mode=0, view=None, geometry={}, medium={}, crossings=None, raw=None)
    assert rays.launch(0, 2, np.empty((2, 1, 4))) == .5
    assert seen[0]['cum'] == (0, 2)


def test_cuda_compare_applies_repeat_tolerance(tmp_path, monkeypatch):
    module = tool('tools/cuda_compare.py')
    axes = dict(solar_elevation_deg=np.array([0.]), view_elevation_deg=np.array([45.]),
                relative_azimuth_deg=np.array([0.]), wavelength_nm=np.array([550.]))
    monkeypatch.setattr(module, 'table_axes', lambda archive: axes)
    monkeypatch.setattr(module.spectral, 'table_weights', lambda *a: (np.ones((1, 3)),))
    for name, value in (('reference', 1.), ('trial', 1.00005)):
        folder = tmp_path / name
        folder.mkdir()
        np.savez(folder / 'table.npz', radiance=np.full((1, 1, 1, 1), value))
        (folder / 'meta.json').write_text(json.dumps(dict(settings=dict(spectral={}))))
    assert module.compare(tmp_path / 'reference', tmp_path / 'trial')['radiance_pass']
    assert not module.compare(tmp_path / 'reference', tmp_path / 'trial', rtol=1e-5)['radiance_pass']


def test_no_budget_refracted_launch_still_measures_time():
    from sosfuse2.backends.transport_settings import Device
    from sosfuse2.solve.launch_budget import LaunchBudget
    from sosfuse2.solve.refracted_transport import Rays

    class Event:
        def record(self): pass
        def synchronize(self): pass
    cuda = NS(Event=Event, get_elapsed_time=lambda a, b: 250.)
    profile = dict(launch_budget_seconds=None, launch_pause_ms=0)
    budget = LaunchBudget(NS(cuda=cuda), Device())
    budget.device_profile = lambda: ('test', profile, None)
    budget.launch_log = dict(launches=0, by_kind={}, gpu_seconds=0., max_seconds=0.)
    kernel = NS(budget=budget, _refracted_windows={})
    seconds = budget.timed_launch('refracted_rays', lambda *a, **kw: None, (1,), (1,), (), 0, 1, cum=(0, 1))
    rays = NS(target=1., limit=2048, context=kernel, kind='test')
    Rays.grow(rays, seconds)
    assert seconds == .25 and rays.limit == 4096
