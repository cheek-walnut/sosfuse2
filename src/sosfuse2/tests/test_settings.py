"""Check five inputs per setting against explicit results."""

from operator import attrgetter
from pathlib import Path

import pytest

from sosfuse2.foundation import run_file
from sosfuse2.solve.solver_settings import SolverSettings


REFUSED = object()  # the error code of the key, naming the variable
RTOL_ERROR = ValueError('E_KSPLIT_VERIFY: SOSFUSE2_KSPLIT_VERIFY_RTOL must be finite and nonnegative')
ATOL_ERROR = ValueError('E_KSPLIT_VERIFY: SOSFUSE2_KSPLIT_VERIFY_ATOL must be finite and nonnegative')
CASES = [
    ('COLUMN_METHOD', 'columns.main_method', ' gl24 ', 'gl', ('table-v1', REFUSED, REFUSED, 'gl24', REFUSED)),
    ('SUN_METHOD', 'columns.sun_method', ' exact ', 'gl24', ('gl', 'gl', 'gl', 'exact', REFUSED)),
    ('STRATO_HOST_NOPREFIX', 'columns.strato_walk', '1', ' 1 ',
     ('native', 'segments', 'segments', 'nodes', 'segments')),
    ('STRATO_HOST_COMPONENT_RADIUS', 'columns.strato_component_radius', '0', ' 0 ', (True, True, True, False, True)),
    ('COLUMN_WORKERS', 'preparation.column_workers', ' 4 ', '0',
     (None, None, None, 4, REFUSED)),
    ('SUN_WORKERS', 'preparation.sun_workers', ' 4 ', 'bad',
     (None, None, None, 4, REFUSED)),
    ('GROUND_WORKERS', 'preparation.ground_workers', ' 4 ', '-1',
     (None, None, None, 4, REFUSED)),
    ('GEOMETRY_WORKERS', 'preparation.geometry_workers', ' 4 ', 'bad',
     (None, None, None, 4, REFUSED)),
    ('HOST_CACHE', 'preparation.host_cache', '0', ' 0 ', (True, True, True, False, False)),
    ('COLUMN_CACHE', 'preparation.column_cache', ' cache ', 'off', (None, None, '  ', ' cache ', 'off')),
    ('COLUMN_TABLE_CACHE', 'preparation.table_cache', ' tables ', 'off', (None, None, '  ', ' tables ', 'off')),
    ('COLUMN_CACHE_JOB', 'preparation.job_root', ' job ', 'off', (None, None, None, Path('job'), Path('off'))),
    ('STRATO_ATTACH_CACHE', 'preparation.attach_cache', ' dir ', 'off', (None, None, None, Path('dir'), Path('off'))),
    ('KERNEL_FLAGS', 'transport.flags', ' STRATO,, WARM_RAYSPLIT ', 'bad',
     ((), (), (), ('STRATO', 'WARM_RAYSPLIT'), REFUSED)),
    ('GROUND_SH_L', 'transport.ground_sh', ' 24 ', '1', (0, REFUSED, REFUSED, 24, REFUSED)),
    ('DETERMINISTIC', 'transport.deterministic', ' 1 ', 'true',
     (False, REFUSED, REFUSED, True, REFUSED)),
    ('FMAD', 'transport.fmad', ' 1 ', 'bad',
     (None, None, None, True, REFUSED)),
    ('FASTMATH', 'transport.fastmath', ' 0 ', 'bad',
     (None, None, None, False, REFUSED)),
    ('KSPLIT', 'transport.ksplit', ' 0 ', '4',
     (None, None, None, 0, REFUSED)),
    ('KSPLIT_FALLBACK', 'transport.ksplit_fallback', ' 0 ', 'no',
     (True, REFUSED, REFUSED, False, REFUSED)),
    ('KSPLIT_AERO_MB', 'transport.ksplit_aero_mb', ' 1.5 ', 'bad',
     (None, None, None, 1.5, REFUSED)),
    ('FL_PROJECT', 'transport.fl_project', ' 1 ', 'bad', (False, False, False, True, False)),
    ('KSPLIT_VERIFY', 'transport.verify', ' 1 ', 'bad', (False, False, False, True, False)),
    ('KSPLIT_VERIFY_RTOL', 'transport.verify_rtol', ' 0 ', 'nan', (1e-5, RTOL_ERROR, RTOL_ERROR, 0.0, RTOL_ERROR)),
    ('KSPLIT_VERIFY_ATOL', 'transport.verify_atol', ' 0.25 ', '-1', (1e-7, ATOL_ERROR, ATOL_ERROR, 0.25, ATOL_ERROR)),
    ('DEVICE_PROFILE', 'device.profile', ' split ', 'bad',
     (None, None, None, 'split', REFUSED)),
    ('LAUNCH_BUDGET_SECONDS', 'device.budget_seconds', ' 10 ', 'inf',
     (None, 0.0, 0.0, 10.0, REFUSED)),
    ('LAUNCH_TARGET_SECONDS', 'device.target_seconds', ' 2 ', '-1',
     (None, 0.0, 0.0, 2.0, REFUSED)),
    ('LAUNCH_PAUSE_MS', 'device.pause_ms', ' 0.5 ', 'off',
     (None, REFUSED,
      REFUSED, 0.5,
      REFUSED)),
    ('LAUNCH_CELLS', 'device.cells', ' 0 ', '²',
     (None, None, None, 0, REFUSED)),
    ('POOL_LIMIT_GIB', 'device.pool_limit_gib', ' 1.5 ', 'nan',
     (None, None, None, 1.5, REFUSED)),
    ('FIELD_RESERVE', 'device.field_reserve', ' 2.5 ', '0',
     (30, 30, 30, 2.5, REFUSED)),
    ('FIELD_RESERVE_MIN', 'device.field_reserve_min', ' 1 ', '-1',
     (None, None, None, 1.0, REFUSED)),
    ('COMPILE_CACHE', 'device.compile_cache', ' dir ', 'off', (None, None, None, Path('dir'), Path('off'))),
    ('VRAM_TRACE', 'device.vram_trace', '1', ' 1 ', (False, False, False, True, False)),
    ('MLX', 'mlx.enabled', ' 1 ', 'yes', (False, False, False, True, REFUSED)),
    ('MLX_TILE_SAMPLES', 'mlx.tile_samples', ' 16 ', '0',
     (1 << 20, 1 << 20, 1 << 20, 16, REFUSED)),
    ('MLX_EVAL_SHADOW', 'mlx.eval_shadow', ' 1 ', 'bad', (False, False, False, True, False)),
    ('MLX_QUERY_SHADOW', 'mlx.query_shadow', ' 1 ', 'bad', (False, False, False, True, False)),
    ('SECTION_CLOCKS_DIR', 'diagnostics.section_clocks', ' dir ', 'off', (None, None, None, Path('dir'), Path('off'))),
    ('P2MIN_NVTX', 'diagnostics.nvtx', '1', ' 1 ', (False, False, False, True, False)),
    ('VPROD_DUMP', 'diagnostics.vprod_dump', ' dir ', 'off', (None, None, None, 'dir', 'off')),
    ('WF_DUMP', 'diagnostics.wf_dump', ' dir ', 'off', (None, None, '  ', ' dir ', 'off')),
    ('EXPORT_MOMENT', 'diagnostics.export_moment', '1', ' 1 ', (False, False, False, True, False)),
    ('ANDERSON_HISTORY', 'anderson_history', ' host ', 'cpu', ('device', REFUSED, REFUSED, 'host', REFUSED)),
    ('BLOCK_SIZE', 'block_size', ' 256 ', '64', (None, None, None, 256, REFUSED)),
    ('RSS_GB', 'rss_gb', ' 12 ', '0', (None, None, None, 12.0, REFUSED)),
]


def env_name(name):
    return name if name == 'STRATO_ATTACH_CACHE' else 'SOSFUSE2_' + name


@pytest.mark.parametrize('name,field,ordinary,unusual,reader', CASES, ids=[row[0] for row in CASES])
@pytest.mark.parametrize('case', range(5), ids=['absent', 'empty', 'spaces', 'ordinary', 'unusual'])
def test_readers(name, field, ordinary, unusual, reader, case):
    value = (None, '', '  ', ordinary, unusual)[case]
    key = env_name(name)
    environ = {} if value is None else {key: value}
    expected = reader[case]
    if expected is REFUSED:
        code = next(k.code for n, k in run_file.EXECUTION.items() if run_file.VARIABLES[n] == key)
        with pytest.raises(ValueError, match=f'^{code}: ' + ('un' if name in ('DEVICE_PROFILE', 'KERNEL_FLAGS') else key)):
            SolverSettings.from_environment(environ)
        return
    if isinstance(expected, Exception):
        with pytest.raises(type(expected)) as new:
            SolverSettings.from_environment(environ)
        assert str(new.value) == str(expected)
        return
    actual = attrgetter(field)(SolverSettings.from_environment(environ))
    if name.endswith('_WORKERS') and case < 3:
        from sosfuse2.foundation.host_limits import default_workers
        from sosfuse2.precompute.column_parallel import workers

        assert workers(actual) == default_workers()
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
    assert settings.device.budget_seconds == settings.device.target_seconds == 0.0


def test_table_cache_fallback():
    environ = {'SOSFUSE2_COLUMN_CACHE': ' cache ', 'SOSFUSE2_COLUMN_TABLE_CACHE': ''}
    assert SolverSettings.from_environment(environ).preparation.table_cache == ' cache '


def test_retired_flag_warns():
    with pytest.warns(UserWarning, match='W_KERNEL_FLAG_RETIRED'):
        settings = SolverSettings.from_environment({'SOSFUSE2_KERNEL_FLAGS': 'STRATO,GCACHE'})
    assert settings.transport.flags == ('STRATO',)


@pytest.mark.parametrize('kernel', [dict(flags=['STRATO']), dict(ground_sh=dict(order=16))])
def test_kernel_settings_mismatch(tmp_path, kernel):
    from sosfuse2.solve.build import create_configured

    with pytest.raises(ValueError, match='E_KERNEL_FLAGS'):
        create_configured(tmp_path, dict(kernel=kernel), [550.], 'numpy', {}, settings=SolverSettings())
