"""CPU seams for role resolution and the retained production sidecar ABI."""

from sosfuse2.foundation import paths
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from sosfuse2.checks import testkit
from sosfuse2.solve.source_solver import Kernel
from sosfuse2.backends.flags import MOMENTS, QUERY, resolve_config, stage1_flags
from sosfuse2.solve.solver_settings import SolverSettings
from sosfuse2.foundation import run_file
from sosfuse2.backends.transport_settings import Device, Diagnostics, Mlx, Transport


def test_stage1_overrides_are_independent_and_in_compiler_order():
    profile = {'stage1_defaults': ['FASTMATH']}
    assert stage1_flags(profile, Transport(fmad=True)) == ('FMAD', 'FASTMATH')
    assert stage1_flags(profile, Transport(fmad=True, fastmath=False)) == ('FMAD',)
    with pytest.raises(ValueError, match='E_DEVICE_PROFILE: unknown stage1_defaults .*UNKNOWN'):
        stage1_flags({'stage1_defaults': ['FASTMATH', 'UNKNOWN']}, Transport())


def test_section_clocks_force_unsplit_and_preserve_production():
    flags = json.loads(paths.CONFIGS.joinpath('C3.json').read_text())['kernel_flags']
    assert resolve_config(flags).flags == tuple(sorted(flags))
    k = Kernel(
        L=16, transport=Transport(flags=tuple(flags + ['EXP_SECTION_CLOCKS', 'WARM_RAYSPLIT']), ksplit=3),
        device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
    )
    assert k.ksplit_mode == 0
    assert 'EXP_SECTION_CLOCKS' in k.flags
    assert not {'FL_RAYSPLIT', 'WARM_RAYSPLIT'} & set(k.flags)
    assert resolve_config(flags, role='lut', W=1).flags == ('STRATO',)


@pytest.mark.parametrize('instrumented', [False, True])
def test_paired_sidecar_occupies_exactly_one_argument(tmp_path, instrumented):
    from sosfuse2.tests.test_section_clocks_adversarial import A, launch_fixture, run_launch

    flags = A + ('SH_AUX_PAIR',) + (('EXP_SECTION_CLOCKS',) if instrumented else ())
    fixture = launch_fixture(
        transport=Transport(flags=flags, ksplit=0), device=Device(profile='mac'),
        diagnostics=Diagnostics(section_clocks=tmp_path),
    )
    run_launch(fixture, tmp_path)
    args = fixture[2].calls[0][2]
    assert len(args) == 54 + (1 if instrumented else 3)  # clock buffer or split reduction
    assert int(args[48]) == 0 and int(args[49]) == 0  # absent density: NULL and analytic mask
    assert float(args[50]) == 1.0  # analytic air surface normalization
    if instrumented:
        assert args[47].shape == (5, 8, 576, 2)
        np.testing.assert_array_equal(args[47][:, :, :561, 0], fixture[-1][:, 10:, ::2].transpose(0, 2, 1))
    else:
        assert args[47].shape == (5, 561, 16)
        np.testing.assert_array_equal(args[47][:, :, :15], fixture[-1][:, 10:])
        assert not args[47][:, :, -1].any()


@pytest.fixture
def scheduled_jobs(monkeypatch):
    """Run the parent process and record all jobs sent to a spawned pool."""
    from sosfuse2.jobs import precompile
    from unittest.mock import MagicMock

    jobs = []
    pool = MagicMock()
    def record(worker, items):
        assert worker is precompile.one
        jobs.extend(items)
        return []

    pool.return_value.__enter__.return_value.map.side_effect = record
    monkeypatch.setattr(precompile, 'ProcessPoolExecutor', pool)
    return jobs


def test_precompile_resolves_one_settings_snapshot():
    from sosfuse2.jobs import precompile
    from sosfuse2.solve.configuration import validate_settings

    raw = {'spectral_mode': 'legacy', 'solar_refraction': False, 'L': 24}
    snapshot = raw.copy()
    cfg = validate_settings(raw, reduced=False, settings=SolverSettings())
    assert raw == snapshot and 'solar_refraction' not in cfg and 'spectral' not in cfg

    args = SimpleNamespace(settings_json='grid.json', run_file=run_file.RunFile(settings=raw), L=None, W=1, profile_step_km=None)
    # spectral_mode makes the full width explicit even without a wavelength list.
    with pytest.raises(ValueError, match='E_PRECOMPILE_CONFLICT: W'):
        precompile.resolve_inputs(args, SolverSettings())


def test_instrumented_precompile_does_not_schedule_split_kernels(tmp_path, monkeypatch, scheduled_jobs):
    from sosfuse2.jobs import precompile

    flags = json.loads(paths.CONFIGS.joinpath('C3.json').read_text())['kernel_flags']
    monkeypatch.setenv('SOSFUSE2_KERNEL_FLAGS', ','.join(flags + ['EXP_SECTION_CLOCKS']))
    monkeypatch.setenv('SOSFUSE2_KSPLIT', '3')
    monkeypatch.setattr('sys.argv', ['precompile', '--cache', str(tmp_path), '--ray-limit', 'on'])
    jobs = scheduled_jobs
    precompile.main()
    assert len(jobs) == len(precompile.SPECS) + 1  # unsplit specializations and LUT only
    assert jobs[-1].name == 'strato_lut_build'
    assert all(not {'FL_RAYSPLIT', 'WARM_RAYSPLIT'} & set(job.settings.transport.flags) for job in jobs)


def test_polarized_precompile_schedules_the_general_transport(tmp_path, monkeypatch, scheduled_jobs):
    from sosfuse2.jobs import precompile

    monkeypatch.setenv('SOSFUSE2_KERNEL_FLAGS', 'AEROSOL_POL,TROPO_MIE')
    monkeypatch.delenv('SOSFUSE2_KSPLIT', raising=False)
    monkeypatch.setattr('sys.argv', ['precompile', '--cache', str(tmp_path), '--ray-limit', 'on', '--L', '16'])
    precompile.main()
    assert [job.name for job in scheduled_jobs] == [*precompile.SPECS, 'strato_lut_build', 'fl_project']
    monkeypatch.setenv('SOSFUSE2_KSPLIT', '3')
    for width in ('1', '15'):
        monkeypatch.setattr('sys.argv', ['precompile', '--cache', str(tmp_path), '--W', width])
        with pytest.raises(ValueError, match='E_POL_BACKEND'):
            precompile.main()

    monkeypatch.delenv('SOSFUSE2_KERNEL_FLAGS')
    monkeypatch.delenv('SOSFUSE2_KSPLIT')
    path = tmp_path / 'run.json'
    path.write_text('{"run_file": 1, "state": {"polarization_model": "preserving"}}')
    monkeypatch.setattr('sys.argv', ['precompile', '--cache', str(tmp_path), '--settings-json', str(path)])
    scheduled_jobs.clear()
    precompile.main()
    assert scheduled_jobs and all('AEROSOL_POL' in job.settings.transport.flags for job in scheduled_jobs)

    file = run_file.RunFile(settings={'polarization_model': 'preserving'})
    args = SimpleNamespace(settings_json='grid.json', run_file=file, L=None, W=None, profile_step_km=None)
    with pytest.raises(ValueError, match='E_SETTINGS_KEYS'):
        precompile.resolve_inputs(args, SolverSettings())


def test_retired_sigma_invocation_and_fw1_preprocess():
    import subprocess
    import pytest
    from sosfuse2.backends.flags import RETIRED_FLAGS

    flags = json.loads(paths.CONFIGS.joinpath('C3.json').read_text())['kernel_flags']
    sigma = [f for f in flags if f not in ('REG_LEAN', 'TRANSPORT_RS2', 'SH_COMBINE', 'CELL_SPLIT2')]
    assert resolve_config(sigma + ['STRATO'], W=1) == resolve_config(['STRATO'], W=1)
    legacy = tuple(sorted(RETIRED_FLAGS - {'REG_LEAN', 'TRANSPORT_RS2', 'SH_COMBINE', 'CELL_SPLIT2'}))
    with pytest.warns(UserWarning, match='W_KERNEL_FLAG_RETIRED'):
        old_call = resolve_config(legacy + ('STRATO',), W=1)
    empty_call = resolve_config(('STRATO',), W=1)
    assert old_call == empty_call and not empty_call.c3_fw15
    source = paths.kernel_bytes().decode('utf-8')
    testkit.require_tool('clang')
    for role in ('transport', 'lut'):
        cfg = resolve_config(('STRATO',), role=role, W=1)
        cmd = ['clang', '-E', '-P', '-x', 'c++', '-DFW=1', '-DK_FIRST=0', '-DK_PHASE=0', '-DK_BOUNDARY=0']
        out = subprocess.run(
            cmd + ['-D' + f for f in cfg.defines] + ['-'], input=source, capture_output=True, text=True
        )
        assert out.returncode == 0, out.stderr
    with pytest.raises(ValueError, match='E_KERNEL_FLAG'):
        resolve_config(('REG_LEAN_TYPO',))


def test_transport_programs_reuse_only_matching_source_text():
    from sosfuse2.solve.transport_program import TransportProgram

    kernel = Kernel(
        L=16, transport=Transport(flags=('STRATO',)),
        device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
    )

    def inputs(waves, **switches):
        return TransportProgram.select(kernel.compile_target(), waves, **switches).inputs()

    first, first_options = inputs(15, first=True)
    single, single_options = inputs(1)
    combined, warm_options = inputs(15)
    split, split_options = inputs(15, variant='slim')
    assert first is single and first_options != single_options
    assert combined is split and warm_options != split_options
    assert '#define SH_COMBINE\n' not in first
    assert combined == first.replace('#define SH_L 16\n', '#define SH_L 16\n#define SH_COMBINE\n', 1)


def test_compile_settings_are_fixed_for_a_pass():
    """Late changes to a solver must not mix different options, keys and diagnostics."""
    kernel = Kernel(
        L=16, transport=Transport(flags=('STRATO',)),
        device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
    )
    kernel.stage1_flags = lambda: ()
    initial = kernel.transport_spec(15)
    key, label = initial.key(), initial.attribute_name()
    kernel.transport_settings = Transport(flags=())
    kernel.deterministic = True
    changed = kernel.transport_spec(15)

    assert initial.key() == key != changed.key()
    assert initial.attribute_name() == label != changed.attribute_name()
    old_code, old_options = initial.inputs()
    new_code, new_options = changed.inputs()
    assert '#define SH_COMBINE\n' in old_code and '#define SH_COMBINE\n' not in new_code
    assert '-DSOSFUSE2_DETERMINISTIC=0' in old_options
    assert '-DSOSFUSE2_DETERMINISTIC=1' in new_options


def test_sinv_reserved_argument_removed():
    k = Kernel(transport=Transport(), device=Device(), mlx=Mlx(), diagnostics=Diagnostics())
    from sosfuse2.solve.transport_arguments import ksplit_pointer_args
    assert len(ksplit_pointer_args({}, k.split.ksplit_aero)) == 3


def test_physical_scope_and_default_ksplit():
    from sosfuse2.backends.flags import ksplit_setting

    assert ksplit_setting('cupy', ('STRATO',), 16, transport=Transport()) == '3'
    assert ksplit_setting('cupy', (), 16, transport=Transport()) == '0'
    assert ksplit_setting('cupy', ('STRATO',), 24, transport=Transport()) == '0'
    assert not resolve_config(('STRATO',), W=1).ksplit_supported
    assert not resolve_config(()).ground_sh_supported
    assert not resolve_config(('STRATO', 'TROPO_MIE')).ground_sh_supported
    assert not resolve_config(('STRATO', 'EXP_SECTION_CLOCKS')).ground_sh_supported
    assert resolve_config(('STRATO',)).ground_sh_supported


@pytest.mark.parametrize('waves, planes, parts, mode', [(1, 2, 1, 0), (15, 1, 2, 3)])
def test_installed_transport_layout(tmp_path, monkeypatch, waves, planes, parts, mode):
    from sosfuse2.asset_tools.strato_states import build
    from sosfuse2.atmosphere.density import LEGACY
    from sosfuse2.jobs import pipeline_payload as transfer, run_state
    from sosfuse2.solve.ray_bundle import Bundle
    from sosfuse2.solve.endpoint_cells import TransientGeometry
    from sosfuse2.tests.test_solver_promotion import prepare

    for key in ('KSPLIT', 'KSPLIT_VERIFY', 'GROUND_SH_L', 'DEVICE_PROFILE', 'KERNEL_FLAGS'):
        monkeypatch.delenv('SOSFUSE2_' + key, raising=False)
    state = build()['states'][1]
    state['density'] = dict(LEGACY)
    cfg = run_state.settings_for(SimpleNamespace(reduced=True, settings_json=None))
    cfg.update(L=16, wavelengths=waves, wavelengths_nm=np.linspace(450, 650, waves).tolist())
    s, scope = prepare(tmp_path, monkeypatch, state, cfg)
    geometry = TransientGeometry(s, scope)
    bundle = Bundle([geometry.cell(i) for i in range(3)])
    transfer.prepare_bundle(s.kernel, s.kernel.setup(s, bundle.nq), bundle)
    payload = transfer.device_payload(s, SimpleNamespace(bundle=bundle, ground_bundle=bundle))

    # Select the service's CuPy defaults while allocating and inspecting its launch arguments on the CPU.
    monkeypatch.setitem(sys.modules, 'cupy', np)
    monkeypatch.setattr(np, 'cuda', SimpleNamespace(runtime=SimpleNamespace(getDeviceCount=lambda: 1)), raising=False)
    promote = transfer.promote_bundle
    device = SimpleNamespace(asarray=np.asarray)
    monkeypatch.setattr(transfer, 'promote_bundle', lambda bundle, xp: promote(bundle, device))
    restored = payload['solver']
    service_kernel = transfer.kernel_from_payload(payload, 'cupy', threads=2, device=Device(cells=2))
    geometry = transfer.restore_geometry(payload, service_kernel)
    k = restored.kernel
    raw = Mock()
    k.raw_kernel = Mock(return_value=raw)
    monkeypatch.setattr('sosfuse2.solve.transport_constants.strato_lut_device', lambda ctx, coeff, W: np.zeros((33 + 16384 + 1) * W, 'f4'))
    field = np.zeros((s.geo.ns, 10 + 2 * k.K, waves), 'f4')
    k.launch(geometry.bundle, restored, field, phase=2)

    assert raw.call_count == 2
    for call, cells in zip(raw.call_args_list, (2, 1)):
        grid, _, args = call.args
        # L16 has 153 coefficients padded to 160, with two floats per wavelength pair.
        expected_bytes = planes * s.geo.ns * ((waves + 1) // 2) * 160 * 8
        assert (k.config().W, k.ksplit_mode, args[47].nbytes, grid[0]) == (waves, mode, expected_bytes, cells * parts)
        order = args[-1] if waves == 1 else args[-4]
        np.testing.assert_array_equal(np.sort(order), np.arange(cells * parts))
    assert k.raw_kernel.call_args.args[0] == k._W == waves
    assert k.ksplit == bool(mode)
    if waves == 1:
        assert k.split.ksplit_preflight(restored, []) == dict(requested=0, effective=0, reason='fw1', items=dict(peak={}, reserve={}))
        k.launch(geometry.bundle, restored, field, phase=1)


@pytest.mark.parametrize(
    ('backend', 'flags', 'L', 'W', 'env', 'expected'),
    [
        ('cupy', ('STRATO',), 16, 15, '', ('3', None)),
        ('cupy', ('STRATO',), 24, 15, '', ('0', 'sh_order_gt_16')),
        ('cupy', ('STRATO',), 16, 1, '', ('0', 'fw1')),
        ('cupy', ('STRATO', 'EXP_SECTION_CLOCKS'), 16, 15, '3', ('0', 'instrumented')),
        ('cupy', (), 16, 15, '', ('0', 'no_strato')),
        ('cupy', ('STRATO', 'WARM_RAYSPLIT'), 16, 15, '', ('0', 'warm_raysplit')),
        ('cupy', ('STRATO',), 16, 15, '0', ('0', 'explicit_zero')),
        ('cupy', ('STRATO',), 24, 15, '1', ('1', None)),
        ('cupy', ('STRATO',), 16, 1, '3', ('3', None)),
        ('numpy', ('STRATO',), 16, 1, '', ('0', 'numpy')),
    ],
)
def test_ksplit_request_reason(backend, flags, L, W, env, expected):
    from sosfuse2.backends.flags import ksplit_request as _ksplit_request

    transport = SolverSettings.from_environment({'SOSFUSE2_KSPLIT': env}).transport
    assert _ksplit_request(backend, resolve_config(flags, W=W), L, transport) == expected


@pytest.mark.parametrize('value', ['4', '-1', '1.0', 'on'])
def test_ksplit_accepts_only_zero_to_three(value):
    with pytest.raises(ValueError, match='E_KSPLIT_FLAGS: SOSFUSE2_KSPLIT must be 0, 1, 2 or 3'):
        SolverSettings.from_environment({'SOSFUSE2_KSPLIT': value}).transport


@pytest.mark.parametrize('flags', [('STRATO',), ('STRATO', 'EXP_SECTION_CLOCKS')])
def test_invalid_ksplit_rejected_by_planning_and_transport(flags):
    from sosfuse2.backends.flags import ksplit_setting

    environ = {'SOSFUSE2_KSPLIT': 'auto'}
    with pytest.raises(ValueError, match='E_KSPLIT_FLAGS'):
        ksplit_setting('cupy', flags, 16, transport=SolverSettings.from_environment(environ).transport)
    environ['SOSFUSE2_KERNEL_FLAGS'] = ','.join(flags)
    with pytest.raises(ValueError, match='E_KSPLIT_FLAGS'):
        Kernel(
            backend='numpy', L=16, transport=SolverSettings.from_environment(environ).transport,
            device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
        )


def test_ksplit_zero_records_reason_without_fallback(capsys, recwarn):
    from sosfuse2.jobs.pipeline_payload import install_constants
    from sosfuse2.solve.source_iteration import Solver

    kernel = Kernel(
        backend='numpy', L=16, transport=Transport(),
        device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
    )
    kernel.split.ksplit_emit = lambda _: pytest.fail('unexpected fallback')
    state = SimpleNamespace(kernel=kernel, W=1, geo=SimpleNamespace(ns=1))
    install_constants(kernel, state, {1: dict(W=1)})

    def first_light(s, _field, **_):
        assert kernel.setup(s, 1) == dict(W=1)
        return np.empty(0), np.empty(0)

    solver = Solver(state, SimpleNamespace(evaluate=first_light), prepared=True, anderson_history='device', export_moment=False)
    solver.initialize()
    decision = solver.timings['ksplit']
    assert decision == state.ksplit_decision == dict(requested=0, effective=0, reason='numpy', items=dict(peak={}, reserve={}))
    assert kernel.split.ksplit_preflight(state, []) == decision
    assert capsys.readouterr() == ('', '')
    assert not recwarn


def test_retired_names_do_not_change_cache_or_toolkey():
    import pytest
    from sosfuse2.backends.compile_cache import cache_key
    from sosfuse2.checks.reference_checks import toolkey

    plain = cache_key('synthetic', {'nvrtc': [12, 8]}, 256, transport=Transport())
    with pytest.warns(UserWarning, match='W_KERNEL_FLAG_RETIRED'):
        settings = SolverSettings.from_environment({'SOSFUSE2_KERNEL_FLAGS': 'REG_LEAN,SH_COMBINE,SPECIALIZE,PROFILE'}).transport
        assert cache_key('synthetic', {'nvrtc': [12, 8]}, 256, transport=settings) == plain
    meta = dict(device={}, config=dict(flags=['STRATO'], stage1=[], async_=False, L=16, block=256))
    plain = toolkey(meta)
    meta['config']['flags'] += ['REG_LEAN', 'SH_COMBINE', 'PROFILE']
    with pytest.warns(UserWarning, match='W_KERNEL_FLAG_RETIRED'):
        assert toolkey(meta) == plain


def test_precompile_covers_fixed_splits_and_the_ground_order(tmp_path, monkeypatch, scheduled_jobs):
    from sosfuse2.backends import device_profile
    from sosfuse2.jobs import precompile
    from sosfuse2.solve import source_solver

    for name in ('SOSFUSE2_KERNEL_FLAGS', 'SOSFUSE2_GROUND_SH_L', 'SOSFUSE2_FL_PROJECT', 'SOSFUSE2_LAUNCH_CELLS'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('SOSFUSE2_DEVICE_PROFILE', 'cuda')
    monkeypatch.setenv('SOSFUSE2_LAUNCH_TARGET_SECONDS', '0')
    monkeypatch.setattr(device_profile, 'smi_device_name', lambda visible: None)
    monkeypatch.setattr('sys.argv', ['precompile', '--cache', str(tmp_path)])

    precompile.main()
    names = [job.name for job in scheduled_jobs]
    assert 'fl_project' not in names and not any(n[0] == 'ground_sh' for n in names)
    monkeypatch.setenv('SOSFUSE2_LAUNCH_CELLS', '16')
    monkeypatch.setenv('SOSFUSE2_GROUND_SH_L', '24')
    scheduled_jobs.clear()
    precompile.main()
    names = [job.name for job in scheduled_jobs]
    assert 'fl_project' in names and ('ground_sh', True) in names

    calls = []

    class Kernel:
        ground_sh_l = 24

        def __init__(self, *args, **kwargs):
            pass

        def raw_kernel(self, *args, **kwargs):
            calls.append(('raw', args, kwargs))

        def fl_project_kernel(self, *args, **kwargs):
            calls.append(('project', args, kwargs))

    monkeypatch.setattr(source_solver, 'Kernel', Kernel)
    monkeypatch.setattr('sosfuse2.backends.compile_cache.configure', lambda *args, **kwargs: None)
    precompile.one(next(job for job in scheduled_jobs if job.name == ('ground_sh', True)))
    assert calls == [
        ('raw', (15, 1, 0, 0), dict(ground_sh_l=24)),
        ('raw', (15, 1, 2, 0), dict(ground_sh_l=24)),
        ('raw', (15, 1, 0, 0), dict(ray_limit=True, ground_sh_l=24)),
        ('project', (15, 0), dict(ground_sh_l=24)),
    ]


@pytest.mark.parametrize('flags, options, mode', [
    ('', ['--no-strato'], '3'), ('WARM_RAYSPLIT', [], '1'), ('', ['--L', '24'], '3'), ('', ['--W', '1', '--L', '24'], '2'),
])
def test_precompile_refuses_an_unsupported_split_mode_before_compiling(tmp_path, monkeypatch, flags, options, mode):
    from sosfuse2.jobs import precompile

    monkeypatch.setenv('SOSFUSE2_KERNEL_FLAGS', flags)
    monkeypatch.setenv('SOSFUSE2_KSPLIT', mode)
    monkeypatch.setattr('sys.argv', ['precompile', '--cache', str(tmp_path), '--ray-limit', 'off', *options])
    monkeypatch.setattr(precompile, 'ProcessPoolExecutor', lambda **kwargs: pytest.fail('started the compilers'))
    with pytest.raises(ValueError, match='^E_KSPLIT_FLAGS'):
        precompile.main()


def test_precompile_covers_warm_ray_ranges(tmp_path, monkeypatch, scheduled_jobs):
    from sosfuse2.jobs import precompile

    monkeypatch.delenv('SOSFUSE2_KSPLIT', raising=False)
    monkeypatch.setenv('SOSFUSE2_KERNEL_FLAGS', 'WARM_RAYSPLIT')
    monkeypatch.setattr('sys.argv', ['precompile', '--cache', str(tmp_path), '--ray-limit', 'on'])
    precompile.main()
    assert {('warm_rays', 0), ('warm_rays', 1)} <= {job.name for job in scheduled_jobs}


@pytest.mark.parametrize('flags,W,rays,expected', [
    (('STRATO',), 15, True, [MOMENTS, QUERY]),
    (('STRATO',), 15, False, [QUERY]),
    ((), 1, True, [MOMENTS]),
    (('STRATO', 'TROPO_MIE'), 15, True, []),
])
def test_precompile_lists_table_programs(flags, W, rays, expected):
    from sosfuse2.jobs.precompile import compile_specs

    def phases(transport):
        names = compile_specs(resolve_config(flags, W=W), 16, rays, transport)
        return [name[1] for name in names if name[0] == 'hg_table']

    assert phases(Transport(flags=flags)) == expected
    assert phases(Transport(flags=flags, deterministic=True)) == []
    if 'STRATO' in flags:
        assert phases(Transport(flags=flags, ground_sh=16)) == []
