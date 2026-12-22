"""Compare one setting at a time with the readers used by the solver."""

import os
from operator import attrgetter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sosfuse2.atmosphere import density, slant_columns
from sosfuse2.backends import device_profile, flags, mlx_backend, vram_trace
from sosfuse2.backends.transport_settings import Transport
from sosfuse2.foundation.host_limits import default_workers
from sosfuse2.precompute import column_cache, column_parallel, ground_parallel, host_cache, sun_parallel
from sosfuse2.solve import geometry_workers, ground_sh, ksplit_budget, ksplit_tolerance, source_iteration
from sosfuse2.solve.kernel_context import KernelContext
from sosfuse2.solve.solver_settings import SolverSettings


def arithmetic(name):
    # A missing override follows the profile in both directions.
    value = flags.stage1_override(name, os.environ.get('SOSFUSE2_' + name, ''))
    transport = Transport(**{name.lower(): value})
    off = name in flags.stage1_flags({}, transport)
    on = name in flags.stage1_flags({'stage1_defaults': [name]}, transport)
    return off if off == on else None


def split_mode():
    mode, reason = flags.ksplit_request('numpy', flags.resolve_config(), 16)
    return None if reason == 'numpy' else int(mode)


def aerosol_mb():
    points = ksplit_budget.aerosol_limit(15, os.environ.get('SOSFUSE2_KSPLIT_AERO_MB', '').strip())
    return None if points is None else os.environ['SOSFUSE2_KSPLIT_AERO_MB'].strip()


def fallback():
    # Read inline in SplitExecutor.ksplit_preflight, after the unsplit return.
    value = os.environ.get('SOSFUSE2_KSPLIT_FALLBACK', '1')
    if value not in ('0', '1'):
        raise ValueError('E_KSPLIT_FALLBACK: expected 0 or 1')
    return value == '1'


def history():
    state = SimpleNamespace(kernel=SimpleNamespace(xp=np), W=1)
    solver = source_iteration.Solver(state, None, prepared=True)
    solver._new_history()
    return solver.timings['anderson_history']


def profile():
    name, _, reason = device_profile.select()
    return name if reason == 'env SOSFUSE2_DEVICE_PROFILE' else None


def seconds(key):
    value = device_profile.select()[1][key]
    if 'SOSFUSE2_' + key.upper() not in os.environ:
        return None
    return value or 0.0


def reserve(name, default):
    factor = device_profile.parse_reserve(name, os.environ.get(name, ''))
    return default if factor is None else factor


def pool_limit():
    gib = 1024**3
    limit = device_profile.pool_limit_bytes(9 * gib)
    return None if limit == 8 * gib else limit / gib


# Name, field, ordinary input, unusual input, old reader. For inline reads the
# tuple gives the old results for absent, empty, whitespace, ordinary and unusual.
CASES = [
    ('COLUMN_METHOD', 'columns.main_method', ' gl24 ', 'gl', slant_columns.method),
    ('SUN_METHOD', 'columns.sun_method', ' exact ', 'gl24', density.sun_method),
    ('STRATO_HOST_NOPREFIX', 'columns.strato_walk', '1', ' 1 ',
     ('native', 'segments', 'segments', 'nodes', 'segments')),
    ('STRATO_HOST_COMPONENT_RADIUS', 'columns.strato_component_radius', '0', ' 0 ', (True, True, True, False, True)),
    ('COLUMN_WORKERS', 'preparation.column_workers', ' 4 ', '0', column_parallel.workers),
    ('SUN_WORKERS', 'preparation.sun_workers', ' 4 ', 'bad', sun_parallel.workers),
    ('GROUND_WORKERS', 'preparation.ground_workers', ' 4 ', '-1', ground_parallel.workers),
    ('GEOMETRY_WORKERS', 'preparation.geometry_workers', ' 4 ', 'bad', geometry_workers.workers),
    ('HOST_CACHE', 'preparation.host_cache', '0', ' 0 ', host_cache.enabled),
    ('COLUMN_CACHE', 'preparation.column_cache', ' cache ', 'off', (None, '', '  ', ' cache ', 'off')),
    ('COLUMN_TABLE_CACHE', 'preparation.table_cache', ' tables ', 'off', (None, None, '  ', ' tables ', 'off')),
    ('COLUMN_CACHE_JOB', 'preparation.job_root', ' job ', 'off', column_cache.job_root),
    ('STRATO_ATTACH_CACHE', 'preparation.attach_cache', ' dir ', 'off', (None, None, None, Path('dir'), Path('off'))),
    ('KERNEL_FLAGS', 'transport.flags', ' STRATO,, WARM_RAYSPLIT ', 'bad',
     lambda: flags.resolve_config(flags.default_flags()).flags),
    ('GROUND_SH_L', 'transport.ground_sh', ' 24 ', '1', ground_sh.configured_order),
    ('DETERMINISTIC', 'transport.deterministic', '1', ' 1 ', flags.deterministic),
    ('FMAD', 'transport.fmad', ' 1 ', 'bad', lambda: arithmetic('FMAD')),
    ('FASTMATH', 'transport.fastmath', ' 0 ', 'bad', lambda: arithmetic('FASTMATH')),
    ('KSPLIT', 'transport.ksplit', ' 0 ', '4', split_mode),
    ('KSPLIT_FALLBACK', 'transport.ksplit_fallback', '0', ' 1 ', fallback),
    ('KSPLIT_AERO_MB', 'transport.ksplit_aero_mb', ' 1.5 ', 'bad', aerosol_mb),
    ('FL_PROJECT', 'transport.fl_project', ' 1 ', 'bad', (False, False, False, True, False)),
    ('KSPLIT_VERIFY', 'transport.verify', ' 1 ', 'bad', lambda: KernelContext().ksplit_verify),
    ('KSPLIT_VERIFY_RTOL', 'transport.verify_rtol', ' 0 ', 'nan', lambda: ksplit_tolerance.tolerances(os.environ)[0]),
    ('KSPLIT_VERIFY_ATOL', 'transport.verify_atol', ' 0.25 ', '-1', lambda: ksplit_tolerance.tolerances(os.environ)[1]),
    ('DEVICE_PROFILE', 'device.profile', ' split ', 'bad', profile),
    ('LAUNCH_BUDGET_SECONDS', 'device.budget', ' 10 ', 'inf', lambda: seconds('launch_budget_seconds')),
    ('LAUNCH_TARGET_SECONDS', 'device.target', ' 2 ', '-1', lambda: seconds('launch_target_seconds')),
    ('LAUNCH_PAUSE_MS', 'device.pause', ' 0.5 ', 'off', lambda: device_profile.select()[1]['launch_pause_ms']),
    ('LAUNCH_CELLS', 'device.cells', ' 0 ', '²', lambda: device_profile.select()[1]['launch_cells_fixed']),
    ('POOL_LIMIT_GIB', 'device.pool_limit', ' 1.5 ', 'nan', pool_limit),
    ('FIELD_RESERVE', 'device.field_reserve', ' 2.5 ', '0', lambda: reserve('SOSFUSE2_FIELD_RESERVE', 30)),
    ('FIELD_RESERVE_MIN', 'device.field_reserve_min', ' 1 ', '-1', lambda: reserve('SOSFUSE2_FIELD_RESERVE_MIN', None)),
    ('COMPILE_CACHE', 'device.compile_cache', ' dir ', 'off', (None, None, None, Path('dir'), Path('off'))),
    ('VRAM_TRACE', 'device.vram_trace', '1', ' 1 ', lambda: vram_trace.enabled('cupy')),
    ('MLX', 'mlx.enabled', ' 1 ', 'yes', mlx_backend.enabled),
    ('MLX_TILE_SAMPLES', 'mlx.tile_samples', ' 16 ', '0', mlx_backend.tile_samples),
    ('MLX_EVAL_SHADOW', 'mlx.eval_shadow', ' 1 ', 'bad', (False, False, False, True, False)),
    ('MLX_QUERY_SHADOW', 'mlx.query_shadow', ' 1 ', 'bad', (False, False, False, True, False)),
    ('SECTION_CLOCKS_DIR', 'diagnostics.section_clocks', ' dir ', 'off', (None, None, None, Path('dir'), Path('off'))),
    ('P2MIN_NVTX', 'diagnostics.nvtx', '1', ' 1 ', (False, False, False, True, False)),
    ('VPROD_DUMP', 'diagnostics.vprod_dump', ' dir ', 'off', (None, None, None, 'dir', 'off')),
    ('WF_DUMP', 'diagnostics.wf_dump', ' dir ', 'off', (None, None, '  ', ' dir ', 'off')),
    ('EXPORT_MOMENT', 'diagnostics.export_moment', '1', ' 1 ', (False, False, False, True, False)),
    ('ANDERSON_HISTORY', 'anderson_history', 'host', ' host ', history),
]


def env_name(name):
    return name if name == 'STRATO_ATTACH_CACHE' else 'SOSFUSE2_' + name


@pytest.mark.parametrize('name,field,ordinary,unusual,reader', CASES, ids=[row[0] for row in CASES])
@pytest.mark.parametrize('case', range(5), ids=['absent', 'empty', 'spaces', 'ordinary', 'unusual'])
def test_readers(monkeypatch, name, field, ordinary, unusual, reader, case):
    for row in CASES:
        monkeypatch.delenv(env_name(row[0]), raising=False)
    value = (None, '', '  ', ordinary, unusual)[case]
    key = env_name(name)
    environ = {} if value is None else {key: value}
    try:
        with monkeypatch.context() as legacy:
            if value is not None:
                legacy.setenv(key, value)
            expected = reader() if callable(reader) else reader[case]
    except (ValueError, OverflowError) as old:
        with pytest.raises(type(old)) as new:
            SolverSettings.from_environment(environ)
        assert str(new.value) == str(old)
        return
    # The old readers already applied the machine or profile default.
    if name.endswith('_WORKERS') and case < 3:
        assert expected == default_workers()
        expected = None
    if name == 'LAUNCH_PAUSE_MS' and value is None:
        assert expected == device_profile.profiles()['mac']['launch_pause_ms']
        expected = None
    actual = attrgetter(field)(SolverSettings.from_environment(environ))
    assert type(actual) is type(expected)
    assert actual == expected


def test_defaults_and_rig(monkeypatch):
    monkeypatch.setenv('SOSFUSE2_COLUMN_METHOD', 'bad')
    assert SolverSettings.from_environment({}) == SolverSettings()
    for threads in ('', '4,2'):
        assert SolverSettings.from_environment({'OMP_NUM_THREADS': threads}) == SolverSettings()
    rig = {'SOSFUSE2_FIELD_RESERVE_MIN': ' 1 ', 'SOSFUSE2_VRAM_TRACE': '', 'SOSFUSE2_UNKNOWN': 'bad'}
    settings = SolverSettings.from_environment(rig)
    assert settings.device.field_reserve_min == 1
    assert not settings.device.vram_trace


@pytest.mark.parametrize('value', ['0', '0.0', ' NONE ', 'off'])
def test_disabled_launch_limits(value):
    settings = SolverSettings.from_environment({
        'SOSFUSE2_LAUNCH_BUDGET_SECONDS': value,
        'SOSFUSE2_LAUNCH_TARGET_SECONDS': value,
    })
    assert settings.device.budget == settings.device.target == 0.0


def test_table_cache_fallback():
    environ = {'SOSFUSE2_COLUMN_CACHE': ' cache ', 'SOSFUSE2_COLUMN_TABLE_CACHE': ''}
    assert SolverSettings.from_environment(environ).preparation.table_cache == ' cache '


def test_retired_flag_warns():
    with pytest.warns(UserWarning, match='W_KERNEL_FLAG_RETIRED'):
        settings = SolverSettings.from_environment({'SOSFUSE2_KERNEL_FLAGS': 'STRATO,GCACHE'})
    assert settings.transport.flags == ('STRATO',)
