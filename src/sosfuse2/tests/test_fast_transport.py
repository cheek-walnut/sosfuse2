"""Host checks for CUDA variant selection, launch envelopes, layout and angular interpolation."""

from copy import copy
from dataclasses import replace
from types import SimpleNamespace
import subprocess

import numpy as np
import pytest

from sosfuse2.backends.transport_settings import Device, Diagnostics, Mlx, Transport
from sosfuse2.backends import vram_budget as budget
from sosfuse2.backends.arithmetic import basis
from sosfuse2.backends.flags import KSPLIT_VARIANTS, QUERY, resolve_config
from sosfuse2.backends.sh_layout import FastTransport, count, kernel_source
from sosfuse2.checks import testkit
from sosfuse2.solve import fast_transport, launch_budget, sh_sidecar, transport_launch
from sosfuse2.solve.source_solver import Kernel
from sosfuse2.solve.anderson import _use_gpu_history
from sosfuse2.tests.cuda_host import run_host_driver, run_host_kernel
from sosfuse2.tests.cuda_host import STUB


@pytest.mark.parametrize('order', [16, 24, 32])
@pytest.mark.parametrize('width', [1, 15])
def test_compiled_layout(order, width):
    compiler = testkit.require_tool('clang++')
    k = Kernel(L=order, block_size=256, transport=Transport(), device=Device(), mlx=Mlx(), diagnostics=Diagnostics())
    cfg = k.config(width)
    warm = FastTransport.select(order, cfg, False, 0)
    first = replace(FastTransport.select(order, cfg, True, 0, False, True), hg_table=True)
    field = np.arange(3 * (10 + k.K) * width, dtype='f4').reshape(3, 10 + k.K, width)
    packed = sh_sidecar.sh_aux_waves(field, warm)
    np.testing.assert_array_equal(packed[:, :, :width], field[:, 10:])
    assert not packed[:, :, width:].any()
    common = STUB + kernel_source(order)
    for spec in (first, warm, replace(warm, role='angular'), replace(warm, role='direct'),
                 replace(warm, role='direct', stage_plane=False)):
        first_light = spec == first
        options = k.transport_options(spec, cfg.defines, (), first_light, 0, False)
        assert ('-DFAST_FIRST' in options) == first_light
        checks = [f'FAST_WAVE_STRIDE == {packed.shape[-1]}', f'K == {k.K}',
                  f'TransportPolicy::compact_warm == {int(not first_light)}']
        if spec.role == 'first':
            size = k.shared_bytes(width, 0, True, ray_limit=True)
            checks += [f'HG_NODES == {spec.hg_nodes}',
                       f'{size} == 8*FW+16+8*(FAST_BATCH*sizeof(FirstPoint)+(FAST_BATCH+1)*(NCOMP+1)*4+(32+RAY_CONST_F+12)*4)']
        if spec.role == 'warm':
            size = k.shared_bytes(width, 0)
            checks += [f'{size} == 8*FW+12*4+8*((YPAD+4*FW+66+(SH_L==32 ? 4*FW : 0)+RAY_CONST_F)*4'
                       '+FAST_BATCH*sizeof(WarmPoint))+16+512']
        if spec.role == 'angular':
            checks.append(f'SH_NODES == {spec.sh_nodes}')
        if spec.role in ('direct', 'angular'):
            checks += [f'SP_THREADS == {spec.THREADS}', f'SP_MOMENTS == {spec.PROJ_MOMENTS}']
        if spec.role == 'direct':
            checks += [f'VP_STAGE_PLANE*K*FAST_WAVE_STRIDE*sizeof(float) == {spec.direct_shared}',
                       f'VP_VISITOR_TILE == {spec.visitor_tile}']
        check = '\n'.join(f'static_assert({c});' for c in checks)
        result = subprocess.run([compiler, *options[:1], '-fsyntax-only', '-x', 'c++',
                                 *(o for o in options if o.startswith('-D')), '-'],
                                input=common + '\n' + check, text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
    assert warm.defines() in k.kernel_key((), width, width, False, 0, False)
    assert first.defines() in k.transport_spec(width, True, ray_limit=True, hg_table=True).key()
    with pytest.raises(ValueError, match='E_HG_TABLE'):
        k.transport_spec(width, False, hg_table=True)


def test_strato_compiled_layout():
    compiler = testkit.require_tool('clang++')
    for order in (16, 24, 32):
        k = Kernel(
            L=order, block_size=256, transport=Transport(flags=('STRATO',)),
            device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
        )
        cfg = k.config(15)
        warm = FastTransport.select(order, cfg, False, 0)
        first = replace(FastTransport.select(order, cfg, True, 0, False, True), hg_table=True)
        assert warm.role == 'warm' and warm.strato
        assert first.role == 'first' and first.strato and first.hg
        for spec in (first, warm, replace(warm, role='angular'), replace(warm, role='direct'),
                     replace(warm, role='direct', stage_plane=False)):
            first_light = spec == first
            options = k.transport_options(spec, cfg.defines, (), first_light, 0, not first_light)
            assert ('-DFAST_FIRST' in options) == first_light
            checks = [f'K == {k.K}',
                      f'TransportPolicy::compact_warm == {int(not first_light)}', 'TransportPolicy::strato == 1']
            if spec.role == 'first':
                size = k.shared_bytes(15, 0, True, ray_limit=True)
                checks += [f'HG_NODES == {spec.hg_nodes}',
                           f'{size} == 8*FW+16+8*(FAST_BATCH*sizeof(FirstPoint)+(FAST_BATCH+1)*(NCOMP+2)*4+(168+RAY_CONST_F+12)*4)']
            if spec.role == 'warm':
                size = k.shared_bytes(15, 0)
                checks += ['TransportPolicy::combined_sh == 1',
                           f'{size} == 8*FW+12*4+8*((YPAD+4*FW+66+(SH_L==32 ? 4*FW : 0)+RAY_CONST_F)*4'
                           '+FAST_BATCH*sizeof(WarmPoint))+16+512']
            check = '\n'.join(f'static_assert({c});' for c in checks)
            src = STUB + kernel_source(order, combine=not first_light)
            result = subprocess.run([compiler, *options[:1], '-fsyntax-only', '-x', 'c++',
                                     *(o for o in options if o.startswith('-D')), '-'],
                                    input=src + '\n' + check, text=True, capture_output=True)
            assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('strato', [False, True])
def test_query_kernel_variants(strato):
    compiler = testkit.require_tool('clang++')
    k = Kernel(
        L=24, transport=Transport(flags=('STRATO',) if strato else ()),
        device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
    )
    cfg = k.config(15)
    first = FastTransport.select(k.L, cfg, True, 2)
    for spec in (first, replace(first, hg_table=True), replace(first, role='angular'), replace(first, role='direct'),
                 replace(first, role='direct', stage_plane=False)):
        is_first = spec.role == 'first'
        options = k.transport_options(spec, cfg.defines, (), is_first, 2, False)
        source = STUB + kernel_source(k.L, combine=strato and not is_first)
        subprocess.run([compiler, options[0], '-fsyntax-only', '-x', 'c++',
                        *(o for o in options if o.startswith('-D')), '-'], input=source, text=True, check=True)


@pytest.mark.parametrize('hg_table', [False, True])
@pytest.mark.parametrize('width,strato', [(1, False), (15, True)])
def test_first_ray_matches_constant_air_solution(tmp_path, width, strato, hg_table):
    """Direct or tabulated ground light, odd tails, two segments and more nodes than lanes."""
    kernel = Kernel(
        L=16, transport=Transport(flags=('STRATO',) if strato else ()),
        device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
    )
    cfg = kernel.config(width)
    layout = replace(FastTransport.select(kernel.L, cfg, True, 0, ray_limit=True), hg_table=hg_table)
    options = kernel.transport_options(layout, cfg.defines, (), True, 0, False)
    run_host_kernel(tmp_path, 'first_ray', kernel, options, '-DLAUNCH_RAY_LIMIT', shared_block=True)


def test_first_ray_query_waits_before_reusing_frame(tmp_path):
    """Run two directions on one warp and check the barrier between trace calls."""
    from sosfuse2.solve.transport_program import CompileTarget, TransportProgram

    spec = TransportProgram.select(CompileTarget(16, ()), 15, first=True, phase=QUERY)
    assert spec.layout.role == 'first'
    source, options = spec.inputs()
    call = 'trace_ray(block_cell, ray, 0);'
    assert source.count(call) == 1
    source = source.replace(call, 'checked_query_ray(*this, block_cell, ray);')
    (tmp_path / 'kernel.cu').write_text(source.replace('extern __shared__ ', 'extern '))
    run_host_driver(tmp_path, 'first_query', *(opt for opt in options if opt.startswith('-D')))


@pytest.mark.parametrize('role,width,phase,taps', [
    ('direct', 1, 0, 4),
    ('direct', 15, 2, 4),  # untransposed source, one inactive aerosol row
    ('angular', 15, 0, 3),
    ('angular', 15, 2, 4),
])
def test_warm_ray_matches_radial_solution(tmp_path, role, width, phase, taps):
    kernel = Kernel(
        L=16, transport=Transport(flags=('STRATO',) if width == 15 else ()),
        device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
    )
    cfg = kernel.config(width)
    layout = FastTransport(kernel.L, width, role, strato=cfg.strato, sh_taps=taps)
    options = kernel.transport_options(layout, cfg.defines, (), False, phase, True)
    if cfg.c3_fw15:
        options += ('-DSH_COMBINE',)
    run_host_kernel(tmp_path, 'warm_ray', kernel, options, shared_block=True)


@pytest.mark.parametrize('width,flags,first,phase,variant', [
    (15, ('STRATO',), True, 0, None),  # paired first light
    (1, (), True, 2, None),  # general query
    (1, ('STRATO', 'EXP_SECTION_CLOCKS'), True, 0, None),  # separate fused ground scratch
    (15, ('STRATO',), False, 0, None),  # fast warm, order 32
    (1, ('STRATO',), False, 0, None),  # shared moment sums
    (15, ('STRATO', 'WARM_RAYSPLIT'), False, 0, None),
    (15, ('STRATO',), False, 0, 'record'),
    (15, ('STRATO',), False, 0, 'slimray'),
    (1, ('AEROSOL_POL', 'STRATO', 'TROPO_MIE'), False, 0, None),  # shared moment sums with E and B rows
    (15, ('AEROSOL_POL', 'STRATO', 'TROPO_MIE'), True, 0, None),
])
def test_dynamic_shared_layout(tmp_path, width, flags, first, phase, variant):
    kernel = Kernel(
        L=32, block_size=256, transport=Transport(flags=tuple(flags)),
        device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
    )
    cfg = kernel.config(width)
    limit = (first and phase == 0 and cfg.split_first) or variant == 'slimray'
    layout = FastTransport.select(kernel.L, cfg, first, phase, ray_limit=limit, split=bool(variant))
    flags = (*cfg.defines, *KSPLIT_VARIANTS.get(variant, ()))
    options = kernel.transport_options(layout, flags, (), first, phase, False)
    if cfg.c3_fw15 and not first:
        options += ('-DSH_COMBINE',)
    if limit:
        options += ('-DLAUNCH_RAY_LIMIT',)
    budget = kernel.shared_bytes(width, phase, first, variant, ray_limit=limit)
    warps = kernel.bs(first, variant) // 32
    run_host_kernel(tmp_path, 'shared_layout', kernel, options, f'-DHOST_BYTES={budget}', f'-DHOST_WARPS={warps}')


def test_slim_device_approximations_require_fastmath():
    compiler = testkit.require_tool('clang++')
    k = Kernel(
        L=24, block_size=256, transport=Transport(flags=('STRATO',)),
        device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
    )
    cfg = k.config(15)
    layout = replace(FastTransport.select(24, cfg, False, 0), role='angular')
    for stage1 in ((), ('FASTMATH',)):
        options = k.transport_options(layout, cfg.defines, stage1, False, 0, True)
        source = subprocess.run(
            [compiler, '-E', '-P', '-x', 'c++', '-D__CUDA_ARCH__=860',
             *(o for o in options if o.startswith('-D')), '-'],
            input=kernel_source(24, combine=True), text=True, capture_output=True, check=True,
        ).stdout
        assert 'sos_fast_slim(' in source
        for intrinsic in ('ex2.approx.ftz.f32', '__log2f('):
            assert (intrinsic in source) == ('FASTMATH' in stage1), intrinsic


def test_role_and_ground_exclusions():
    cfg_clk = resolve_config(('EXP_SECTION_CLOCKS',))
    assert FastTransport.select(32, cfg_clk, False, 0).role == 'none'
    assert FastTransport.select(32, cfg_clk, True, 0, ray_limit=True).role == 'none'
    cfg_st = resolve_config(('STRATO',), W=15)
    assert FastTransport.select(24, cfg_st, False, 0).role == 'warm'
    assert FastTransport.select(24, cfg_st, False, 1).role == 'warm'
    assert FastTransport.select(24, cfg_st, False, 2).role == 'none'
    assert FastTransport.select(24, cfg_st, False, 0, split=True).role == 'none'
    assert FastTransport.select(24, cfg_st, True, 0, ray_limit=True).role == 'first'
    assert FastTransport.select(24, cfg_st, True, 0, ray_limit=True, ground_sh_l=24).role == 'none'
    assert FastTransport.select(24, resolve_config(('STRATO',), W=1), False, 0).role == 'none'
    cfg = resolve_config(())
    for phase in (0, 1, 2):
        assert FastTransport.select(16, cfg, False, phase).role == 'warm'
    assert FastTransport.select(32, cfg, False, 0, split=True).role == 'none'
    assert FastTransport.select(32, resolve_config(['WARM_RAYSPLIT']), False, 0).role == 'none'
    for phase, boundary, ray_limit in ((1, False, True), (2, False, True), (0, True, True), (0, False, False)):
        assert FastTransport.select(32, cfg, True, phase, boundary, ray_limit).role == 'none'
    mie = FastTransport.select(32, resolve_config(['TROPO_MIE']), True, 0, ray_limit=True)
    assert mie.role == 'first' and not mie.hg
    first = FastTransport.select(32, cfg, True, 0, ray_limit=True)
    assert FastTransport.select(32, cfg, True, 2) == first
    assert FastTransport.select(32, cfg, True, 2, boundary=True).role == 'none'
    assert FastTransport.select(24, cfg_st, True, 2).hg
    assert first.hg and fast_transport._hg_fits(first, np.array([0, 512]), 1 << 30, 2.5)
    for counts, free, seconds in (([0], 1 << 30, 2.5), ([513], 1 << 30, 2.5),
                                  ([512], 128, 2.5), ([512], 1 << 30, 1e-8)):
        assert not fast_transport._hg_fits(first, np.array(counts), free, seconds)
    with pytest.raises(ValueError, match='E_WAVELENGTHS'):
        resolve_config((), W=7)


def test_independent_buffer_maxima_and_probe_limits():
    co = np.array([0, 5000, 5001])
    pc = np.array([0, 1, 5001])
    def peak(p, r):
        return budget.transport_scratch(p, r, 64, count(24), 15, True, False)
    def chunks(free, resident=0, seconds=2.5, hard=None):
        return budget.transport_chunks(co, pc, 64, count(24), 15, True, False, 1, seconds, free, resident,
                                       budget=hard)
    headroom = 64 << 20
    independent = max(peak(1, 5000), peak(5000, 1))
    assert chunks(headroom + independent) is None
    free = headroom + peak(5000, 5000)
    assert chunks(free)[0] == [(0, 1), (1, 2)]
    assert chunks(free, 1) is None
    with pytest.raises(RuntimeError, match='E_LAUNCH_BUDGET'):
        chunks(free, seconds=.001)
    assert chunks(free, seconds=.001, hard=1)[0] == [(0, 1), (1, 2)]
    assert budget.transport_scratch(1 << 29, 1, 64, 153, 1, True, False) is None
    assert budget.transport_scratch(1, 1 << 31, 64, 153, 1, False, False) is None
    for cells in (64, budget.COUNT_SHARED_BYTES // 4 + 1):
        n = 40000
        cost = budget.transport_scratch(n // 4, 0, cells, 153, 15, True, False)
        _, nb = budget.count_segments(n, budget.PLAN_COUNT_BLOCKS)
        sort = 12 * nb * cells if 4 * cells <= budget.COUNT_SHARED_BYTES else 24 * n
        assert cost >= 8 * n + sort + budget.aerosol_bytes(n // 4, 15)


@pytest.mark.parametrize('order', [16, 24, 32])
@pytest.mark.parametrize('taps', [3, 4])
def test_spline_poles_seams_and_modes(order, taps):
    layout = FastTransport(order, 15, 'angular', sh_taps=taps)
    polar, azimuth = Kernel(
        L=order, transport=Transport(),
        device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
    ).fast.sh_table_basis(layout)
    n = layout.bins
    # Include both adjacent FP32 values at every quadratic stencil switch.
    half = np.arange(n, dtype='f4') + np.float32(.5)
    axis = np.unique(np.r_[np.linspace(0, n, n*64 + 1), np.nextafter(half, np.float32(-np.inf)),
                           np.nextafter(half, np.float32(np.inf))])
    if taps == 3:
        knot = np.minimum((axis.astype('f4') + np.float32(.5)).astype(int), n)
        t = axis - knot
        weights = np.stack((.5*(.5-t)**2, .75-t*t, .5*(.5+t)**2), axis=1)
        polar_limit, azimuth_limit = .0057, .0088
    else:
        knot = np.minimum(axis.astype(int), n - 1)
        t = axis - knot
        weights = np.stack(((1-t)**3, 3*t**3-6*t**2+4, -3*t**3+3*t**2+3*t+1, t**3), axis=1)/6
        polar_limit, azimuth_limit = .0017, .0026

    def sample(coeff):
        return np.einsum('ij,ijk->ik', weights, coeff[knot[:, None] + np.arange(taps)])

    direct = basis(np.cos(axis*np.pi/n), order)
    exact_phi = np.cos(np.outer(axis*np.pi/n, np.arange(order + 1)))
    sampled_polar, sampled_phi = sample(polar), sample(azimuth)
    # Normalize each polar mode by its envelope so its zeros remain well conditioned.
    assert np.max(abs(sampled_polar - direct) / abs(direct).max(axis=0)) < polar_limit
    assert np.max(abs(sampled_phi - exact_phi)) < azimuth_limit
    knots = axis == np.floor(axis)
    np.testing.assert_allclose(sampled_polar[knots], direct[knots], atol=3e-7, rtol=1e-6)
    np.testing.assert_allclose(sampled_phi[knots], exact_phi[knots], atol=3e-7, rtol=1e-6)
    m = np.concatenate([np.arange(l + 1) for l in range(order + 1)])
    sign = np.where(m % 2, -1, 1)
    np.testing.assert_allclose(polar[0], sign * polar[2], atol=1e-6)
    np.testing.assert_allclose(polar[-1], sign * polar[-3], atol=1e-6)
    np.testing.assert_allclose(azimuth[[0, -1]], azimuth[[2, -3]], atol=1e-6)


def _test_launch(*, first=False, phase=0, has_boundary=False, table_query=False, **fields):
    """Populate only the stages needed by the layout under test."""
    from dataclasses import fields as stage_fields
    from sosfuse2.solve.launch_state import LaunchPlan

    values = dict.fromkeys(f.name for f in stage_fields(LaunchPlan))
    values.update(first=first, phase=phase, has_boundary=has_boundary, table_query=table_query, **fields)
    return SimpleNamespace(**values)


def test_angular_launch_order_and_basis_cache(monkeypatch):
    from sosfuse2.tests.test_review_fixes import FakeRaw

    class Raw(FakeRaw):
        kernel = SimpleNamespace(ptr=1)

        @property
        def attributes(self):
            regs = 33 if '-DSH_SPLINE_TAPS=3' in self.options else 44
            return dict(shared_size_bytes=0, max_threads_per_block=256, num_regs=regs, local_size_bytes=0)

    k = Kernel(L=24, transport=Transport(), device=Device(), mlx=Mlx(), diagnostics=Diagnostics())
    props = dict(sharedMemPerBlock=1 << 16, regsPerBlock=65536, maxThreadsPerMultiProcessor=1536,
                 multiProcessorCount=1)
    cuda = SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0, getDeviceProperties=lambda _: props),
                           driver=SimpleNamespace(occupancyMaxActiveBlocksPerMultiprocessor=lambda *_: 1))
    k.xp = SimpleNamespace(RawKernel=Raw, cuda=cuda, asarray=np.asarray)
    monkeypatch.setattr(budget, 'available_memory', lambda xp: 1 << 30)
    monkeypatch.setattr(transport_launch, '_transport_limits', lambda *args: ([], []))
    k.fast.source_is_zero = lambda src: False
    k.budget.device_profile = lambda: ('test', dict(launch_target_seconds=2.5, launch_budget_seconds=30), '')
    bundle = SimpleNamespace(nq=24, _fast_vprod_meta=(np.array([0, 10000]), np.array([0, 1000000])))
    launch = _test_launch(executor=k.fast, ks=False, mode='fixed', W=15, table_query=True, nr=10000, flux_only=False,
                             src=np.ones((1, 4, 15), 'f4'), c=dict(h=[0], chi=[0]))
    bases = {}
    programs = []
    for phase, taps in ((1, 4), (0, 3), (2, 4)):
        launch.phase = phase
        launch.fast = transport_launch._prepare_fast_transport(k, launch, bundle, phase, True)
        assert launch.fast.angular
        launch.fast = transport_launch._select_transport_kernels(k, launch, bundle).fast
        layout = launch.fast.layout
        raw = launch.fast.kernels['sos_fast_slim']
        assert f'-DSH_SPLINE_TAPS={taps}' in raw.options
        programs.append(raw)
        actual = k.fast.sh_table_basis(layout)
        expected = (sh_sidecar.sh_quad_spline_basis if taps == 3 else sh_sidecar.sh_spline_basis)(layout)
        for device, host in zip(actual, expected):
            np.testing.assert_array_equal(device, host)
        assert bases.setdefault(taps, actual) is actual
    assert len(set(programs)) == 3
    attrs = [v['num_regs'] for key, v in k.attributes.items() if key.startswith('sos_fast_slim:')]
    assert sorted(attrs) == [33, 44, 44]


def test_runtime_choices(monkeypatch):
    k = Kernel(L=32, transport=Transport(), device=Device(), mlx=Mlx(), diagnostics=Diagnostics())
    k.backend = 'cupy'
    k.budget.device_profile = lambda: ('test', dict(launch_target_seconds=2.5, launch_budget_seconds=30), '')
    monkeypatch.setattr(budget, 'available_memory', lambda xp: 1 << 30)
    bins = FastTransport(32, 15, 'angular', sh_taps=3).bins
    co, pc = np.arange(5, dtype='i8') * bins, np.arange(5, dtype='i8') * 5000
    bundle = SimpleNamespace(_fast_vprod_meta=(co, pc), nq=24)
    launch = _test_launch(executor=k.fast, c=dict(h=np.arange(2), chi=np.arange(2)), W=15, nr=int(co[-1]), mode='fixed',
                             table_query=False, step=1, flux_only=False, xp=np, src=np.ones((4, 4, 15), 'f4'))
    for w in (1, 15):
        assert transport_launch._use_fast_vprod(k, False, 0, w, False)
        assert transport_launch._use_fast_vprod(k, False, 2, w, False) == (w == 15)
        assert not transport_launch._use_fast_vprod(k, True, 0, w, False)
        assert not transport_launch._use_fast_vprod(k, False, 0, w, True)
    assert not transport_launch._prepare_fast_transport(k, launch, bundle, 2, True).angular
    assert not transport_launch._prepare_fast_transport(k, launch, bundle, 2, False)
    single = SimpleNamespace(_fast_vprod_meta=(np.array([0, 1]), np.array([0, 48])), nq=bundle.nq)
    one_ray = copy(launch)
    one_ray.nr = 1
    assert not transport_launch._prepare_fast_transport(k, one_ray, single, 2, True).angular
    single.nq = bundle.nq = 6
    assert not transport_launch._prepare_fast_transport(k, one_ray, single, 2, True)
    assert not transport_launch._prepare_fast_transport(k, launch, bundle, 2, True)
    plan = transport_launch._prepare_fast_transport(k, launch, bundle, 0, True)
    assert plan.angular and not plan.zero_volume
    nodes = bins + 3
    assert plan.resident_bytes == 4 * nodes * (4 * nodes * 16 + k.K + k.L + 1) + 4 * (8 + 4 + 4 * 16 * 4)
    # The loaded functions' actual local allocation is charged against the same live memory.
    launch.ks, launch.fast = False, plan
    k.fast.fast_vprod_kernels = lambda *args: {'local_reserve_bytes': 1}
    launch.fast = transport_launch._select_transport_kernels(k, launch, bundle).fast
    assert launch.fast.chunks == [(i, i + 1) for i in range(4)]
    k.fast.fast_vprod_kernels = lambda *args: {'local_reserve_bytes': 1 << 31}
    with pytest.raises(fast_transport.FastResourceError, match='workspace'):
        launch.fast = transport_launch._select_transport_kernels(k, launch, bundle).fast
    launch.nr = 1
    assert not transport_launch._prepare_fast_transport(k, launch, bundle, 0, True).angular
    # Same number of quadrature points, one fewer angular ray than the table threshold.
    sparse_co = co.copy()
    sparse_co[-1] -= 1
    sparse = SimpleNamespace(_fast_vprod_meta=(sparse_co, pc))
    launch.nr = int(sparse_co[-1])
    assert not transport_launch._prepare_fast_transport(k, launch, sparse, 0, True).angular
    launch.src[:] = 0
    plan = transport_launch._prepare_fast_transport(k, launch, sparse, 0, True)
    assert plan.zero_volume
    assert plan.resident_bytes == 0
    launch.src[:] = 1
    launch.nr = int(co[-1])
    cheap = SimpleNamespace(_fast_vprod_meta=(co, np.arange(5, dtype='i8')))
    assert not transport_launch._prepare_fast_transport(k, launch, cheap, 0, True).angular
    launch.src[:] = 0
    assert transport_launch._prepare_fast_transport(k, launch, bundle, 0, True).zero_volume
    launch.src[:] = 1
    k.deterministic = True
    assert not transport_launch._prepare_fast_transport(k, launch, bundle, 0, True).angular
    k.deterministic = False
    assert not transport_launch._prepare_fast_transport(k, launch, bundle, 0, False).angular
    need = budget.transport_scratch(5000, bins, 4, count(32), 15, True, False)
    monkeypatch.setattr(budget, 'available_memory', lambda xp: (64 << 20) + need + 4 * 4 * 16 * 4)
    assert not transport_launch._prepare_fast_transport(k, launch, bundle, 0, True).angular
    monkeypatch.setattr(budget, 'available_memory', lambda xp: 0)
    assert not transport_launch._prepare_fast_transport(k, launch, bundle, 0, True)
    k.backend = 'numpy'
    assert not transport_launch._use_fast_vprod(k, False, 0, 1, False)


@pytest.mark.parametrize('table_query', [False, True], ids=['monitor', 'table'])
@pytest.mark.parametrize('nq', [FastTransport.BATCH - 1, FastTransport.BATCH])
def test_query_policy_across_bundle_sizes(table_query, nq, monkeypatch):
    k = Kernel(L=16, transport=Transport(), device=Device(), mlx=Mlx(), diagnostics=Diagnostics())
    k.budget.device_profile = lambda: ('test', dict(launch_target_seconds=2.5, launch_budget_seconds=30), '')
    monkeypatch.setattr(budget, 'available_memory', lambda xp: 1 << 30)
    k.raw_kernel = lambda *args, **kwargs: None
    hg_bundles = []
    k.fast.prepare_hg_table = lambda launch, layout, entry, bundle, edges: hg_bundles.append(bundle)
    c = dict(h=[0, 1], chi=[0, 1], goff=np.arange(5), g=0.7)
    threshold = FastTransport.select(k.L, k.config(15), False, 2).sh_nodes**2
    # Repack identical one-panel rays across the former HG and SH thresholds.
    for nr in (1, len(c['goff']) - 1, len(c['goff']), threshold - 1, threshold):
        offsets = np.arange(nr + 1, dtype='i8')
        bundle = SimpleNamespace(nq=nq, _fast_vprod_meta=(offsets, offsets * nq))
        launch = _test_launch(executor=k.fast, first=True, phase=2, c=c, W=15, nr=nr, ncell=nr, table_query=table_query,
                                 src=np.ones((4, 4, 15), 'f4'), mode='single', flux_only=False,
                                 ks=False, fast=None, ground_sh_l=0)
        fast = transport_launch._prepare_fast_transport(k, launch, bundle, 2, True)
        assert (fast is not None) == (nq >= FastTransport.BATCH)
        if fast is not None:
            assert fast.angular == table_query
        hg_bundles.clear()
        launch.fast = transport_launch._select_transport_kernels(k, launch, bundle).fast
        assert hg_bundles == ([bundle] if table_query and nq >= FastTransport.BATCH else [])


def test_direct_packed_source_budget(monkeypatch):
    nh, nc, width = 71, 109, 15
    cells = nh * nc
    k = Kernel(L=24, transport=Transport(flags=('STRATO',)), device=Device(), mlx=Mlx(), diagnostics=Diagnostics())
    k.budget.device_profile = lambda: ('test', dict(launch_target_seconds=2.5, launch_budget_seconds=30), '')
    offsets = np.array([0, 1], 'i8')  # One destination still needs the full source grid.
    bundle = SimpleNamespace(_fast_vprod_meta=(offsets, offsets))
    launch = _test_launch(executor=k.fast, c=dict(h=np.arange(nh), chi=np.arange(nc)), W=width,
                             src=np.ones((cells, 4, width), 'f4'), nr=1, mode='fixed',
                             step=1, flux_only=False, ks=False)
    packed = cells * 4 * 16 * 4
    assert packed == 1_981_184
    need = (64 << 20) + budget.transport_scratch(1, 1, cells, k.K, width, True, False) + packed
    monkeypatch.setattr(budget, 'available_memory', lambda xp: need - 1)
    assert not transport_launch._prepare_fast_transport(k, launch, bundle, 0, False)
    monkeypatch.setattr(budget, 'available_memory', lambda xp: need)
    launch.fast = transport_launch._prepare_fast_transport(k, launch, bundle, 0, False)
    assert not launch.fast.angular and launch.fast.resident_bytes == packed
    original = launch.fast
    k.fast.fast_vprod_kernels = lambda *args: {'local_reserve_bytes': 1}
    with pytest.raises(fast_transport.FastResourceError, match='workspace'):
        launch.fast = transport_launch._select_transport_kernels(k, launch, bundle).fast
    assert launch.fast is original and original.kernels is None
    monkeypatch.setattr(budget, 'available_memory', lambda xp: need + 1)
    launch.fast = transport_launch._select_transport_kernels(k, launch, bundle).fast
    assert launch.fast.chunks == [(0, 1)]
    assert launch.fast.kernels == {'local_reserve_bytes': 1}


def test_history_staging():
    for order in (16, 24, 32):
        for w in (1, 15):
            args = [True, True, False, False, order, w, 500, 1 << 28]
            assert _use_gpu_history(*args)
            for i, value in ((0, False), (1, False), (2, True), (5, 7), (7, 0)):
                assert not _use_gpu_history(*args[:i], value, *args[i+1:])
            args[3] = True
            assert _use_gpu_history(*args) == ((order, w) == (24, 15))


def test_compiled_resource_fallbacks_and_cached_capacity(monkeypatch):
    from unittest.mock import create_autospec
    from sosfuse2.solve.transport_program import CompileTarget

    props = dict(sharedMemPerBlock=48 << 10, sharedMemPerBlockOptin=96 << 10,
                 regsPerBlock=65536, maxThreadsPerMultiProcessor=1536, multiProcessorCount=1)
    raw_calls = []
    occupancy = [1]

    class Raw:
        def __init__(self, code, name, options, backend):
            raw_calls.append(name)
            staged = '-DVP_STAGE_PLANE=1' in options
            static = (35904 if staged else 17952) if name == 'sos_vprod_direct' else 0
            self.kernel = SimpleNamespace(ptr=1)
            self.attributes = dict(shared_size_bytes=static, max_threads_per_block=128, num_regs=100,
                                   local_size_bytes=32 if name == 'sos_fast_slim' else 0)

        def compile(self):
            pass

    k = Kernel(L=32, transport=Transport(), device=Device(), mlx=Mlx(), diagnostics=Diagnostics())
    cuda = SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0, getDeviceProperties=lambda _: props),
                           driver=SimpleNamespace(occupancyMaxActiveBlocksPerMultiprocessor=lambda *_: occupancy[0]))
    k.xp = SimpleNamespace(RawKernel=Raw, cuda=cuda)
    monkeypatch.setattr(budget, 'available_memory', lambda xp: 1 << 30)
    assembly = create_autospec(CompileTarget.transport_program, side_effect=CompileTarget.transport_program)
    monkeypatch.setattr(CompileTarget, 'transport_program', assembly)
    spec = FastTransport(32, 15, 'direct')
    def compile_pass():
        return k.fast.fast_vprod_kernels(spec, k.transport_spec(spec.W), k.raw, k.attributes)

    selected = compile_pass()
    assert assembly.call_count == 1  # five entry points, one translation unit
    assert selected['shared_bytes'] == selected['sos_vprod_direct'].max_dynamic_shared_size_bytes == spec.direct_shared
    monkeypatch.setattr(budget, 'available_memory', lambda xp: 10)
    with pytest.raises(fast_transport.FastResourceError, match='sos_fast_slim'):
        compile_pass()
    assert assembly.call_count == 1  # cache hit still checks the current memory budget
    monkeypatch.setattr(budget, 'available_memory', lambda xp: 1 << 30)
    k.raw.clear()
    props['sharedMemPerBlockOptin'] = props['sharedMemPerBlock']
    assert compile_pass()['shared_bytes'] == 0
    assert assembly.call_count == 3  # recompile the first layout and try the smaller variant
    assert raw_calls.count('sos_vprod_direct') == 3
    for prop, value in (('regsPerBlock', 100), ('sharedMemPerBlockOptin', 8192)):
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(props, prop, value)
            k.raw.clear()
            with pytest.raises(fast_transport.FastResourceError):
                compile_pass()
    k.raw.clear()
    occupancy[0] = 0
    with pytest.raises(fast_transport.FastResourceError):
        compile_pass()


@pytest.mark.parametrize('hg_table', [False, True])
def test_shared_program_can_compile_missing_sibling(hg_table):
    from sosfuse2.tests.test_review_fixes import FakeRaw

    cuda = SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0,
                                                   getDeviceProperties=lambda _: dict(sharedMemPerBlock=1 << 20)))
    a, b = (Kernel(
        L=16, transport=Transport(),
        device=Device(), mlx=Mlx(), diagnostics=Diagnostics(),
    ) for _ in range(2))
    a.xp = b.xp = SimpleNamespace(RawKernel=FakeRaw, cuda=cuda)
    b.raw, b.attributes = a.raw, a.attributes
    raw = a.raw_kernel(15, first=True, ray_limit=True, hg_table=hg_table)
    assert ('-DHG_ANGLE_BINS=64' in raw.options) == hg_table
    assert b.raw_kernel(15, first=True, ray_limit=True, hg_table=hg_table) is raw
    assert b.fl_project_kernel(15, hg_table=hg_table).options == raw.options


def test_failure_after_a_chunk_restarts_from_first_cell(monkeypatch):
    k = Kernel(transport=Transport(), device=Device(), mlx=Mlx(), diagnostics=Diagnostics())
    rows = np.arange(4)
    # Inject a failure after writing a partial pass. Check the public return of launch().
    def prepare(kernel, *args, **kwargs):
        return SimpleNamespace(ks=False, flux=np.empty(4), moments=None, query=None, section_buffer=None)

    monkeypatch.setattr(Kernel, '_prepare_launch', prepare)
    monkeypatch.setattr(transport_launch, '_record_transport_clocks', lambda *args: None)
    monkeypatch.setattr(transport_launch, '_select_transport_kernels', lambda kernel, launch, bundle: launch)
    passes = []
    def order(kernel, launch, bundle, fast, table):
        passes.append((fast, table))
        assert len(passes) <= 4, f'unexpected retry loop: {passes}'
        return SimpleNamespace(**vars(launch), fast=SimpleNamespace(angular=table) if fast else None)

    def run(kernel, launch, *args):
        if launch.fast is not None:
            launch.flux[:2] = -99
            raise MemoryError('allocator capacity')
        launch.flux[:] = rows
        return launch

    monkeypatch.setattr(transport_launch, '_prepare_launch_order', order)
    monkeypatch.setattr(transport_launch, '_dispatch_transport', run)
    with pytest.warns(RuntimeWarning, match='allocator capacity'):
        _, result, _ = k.launch(None, None, None)
    np.testing.assert_array_equal(result, rows)
    assert passes == [(True, True), (True, False), (False, False)]
    for status in (2, 701, 700):
        exc = type('CUDADriverError', (RuntimeError,), {'status': status})()
        assert fast_transport.transport_resource_error(exc) == (status != 700)
    assert not fast_transport.transport_resource_error(ValueError())


@pytest.mark.parametrize(('g', 'deterministic', 'boundary', 'expect'), [
    (.8, False, None, True), (-.8, False, None, True), (.8001, False, None, False),
    (.7, True, None, False), (.7, False, np.zeros(1), False),
])
def test_hg_dispatch_on_each_call(g, deterministic, boundary, expect):
    """A finished table selects the kernel that reads it. Otherwise the kernel sums the ground directions."""
    k = Kernel(transport=Transport(), L=16, device=Device(), mlx=Mlx(), diagnostics=Diagnostics())
    k.deterministic = deterministic
    compiled = []
    k.raw_kernel = lambda *args, **kw: compiled.append(kw['hg_table'])
    calls, table = [], None

    def prepare(launch, layout, entry, bundle, edges):
        calls.append(layout.W)
        return table

    k.fast.prepare_hg_table = prepare
    launch = _test_launch(executor=k.fast, first=True, has_boundary=boundary is not None,
                          ks=False, mode='fixed', xp=np, ncell=3, nr=3, W=1, args={},
                             fast=None, ground_sh_l=0, c={'g': g})
    transport_launch._select_transport_kernels(k, launch, None)
    assert bool(calls) == expect
    table = [np.empty(1)], np.zeros(1, 'u8')
    selected = transport_launch._select_transport_kernels(k, launch, None)
    assert compiled == [False, expect]
    assert (selected.hg_pages is not None) == expect


def test_fixed_table_ranges_and_indivisible_work():
    k = Kernel(transport=Transport(), device=Device(), mlx=Mlx(), diagnostics=Diagnostics())
    profile = dict(launch_budget_seconds=10, launch_target_seconds=1, launch_cells_fixed=2, launch_cells_initial=32)
    k.budget.device_profile = lambda: ('test', profile, '')
    assert list(k.budget.table_ranges('table', 1, 6, np.arange(7))) == [(1, 3), (3, 5), (5, 6)]
    rate = 100
    assert launch_budget.bounded_end(np.array([0, 40, 70, 150, 200]), 0, 4, 1, rate, profile) == 2
    assert launch_budget.bounded_end(np.array([0, 600, 900]), 0, 2, 1, rate, profile) == 1
    with pytest.raises(RuntimeError, match='E_LAUNCH_BUDGET'):
        launch_budget.bounded_end(np.array([0, 801]), 0, 1, 1, rate, profile)

    k.budget.predict_seconds = lambda *args: .5
    work = np.array([0, 80, 160, 600, 900])
    assert launch_budget.bounded_end(work, 0, 4, 1, rate, profile, budget=k.budget, kind='warm') == 3
    k.budget.predict_seconds = lambda *args: 1.01
    assert launch_budget.bounded_end(work, 0, 4, 1, rate, profile, budget=k.budget, kind='warm') == 1


def test_zero_source_reduction_is_split_and_stops_early():
    k = Kernel(transport=Transport(), device=Device(), mlx=Mlx(), diagnostics=Diagnostics())
    profile = dict(launch_budget_seconds=30, launch_target_seconds=2.5, launch_cells_fixed=2, launch_cells_initial=32)
    k.xp = SimpleNamespace(zeros=np.zeros)
    k.budget.device_profile = lambda: ('test', profile, '')
    ranges = []

    def scan(grid, block, args, shared):
        n, source, result = args
        assert grid[0] * block[0] >= n == source.size
        result[0] |= bool(np.any(source))
    k.visitor_plans.module = lambda: SimpleNamespace(get_function=lambda name: scan)

    def timed(name, func, grid, block, args, shared, units, work, start, end):
        ranges.append((start, end))
        func(grid, block, args, shared)

    k.budget.timed_launch = timed
    source = np.zeros((5, 3, 1), 'f4')
    assert k.fast.source_is_zero(source)
    assert ranges == [(0, 2), (2, 4), (4, 5)]
    ranges.clear()
    source[2, 1] = 1.e-30
    assert not k.fast.source_is_zero(source)
    assert ranges == [(0, 2), (2, 4)]

@pytest.mark.parametrize(('physical', 'groups', 'width'), [(1, 1, 1), (1, 2, 15), (7, 1, 15), (14, 3, 15), (15, 1, 15)])
def test_partial_spectral_chunk_keeps_last_lane_and_uses_same_layout(physical, groups, width, monkeypatch, tmp_path):
    from sosfuse2.jobs import run_chunks
    from sosfuse2.atmosphere import density

    waves = np.linspace(400, 700, physical, dtype='f4')
    from sosfuse2.solve.solver_settings import SolverSettings

    inputs = SimpleNamespace(settings=SolverSettings(), name='chunk', state={}, external_optics={}, prepare=tmp_path, cfg={})
    args = SimpleNamespace(backend='numpy', block_size=128, geometry_cache=None)
    job = run_chunks.ChunkJob(args, inputs, grid=None, waves=[None] * (groups - 1) + [waves], held=None,
                              persistent=False, trace=None)
    created = []
    def create(path, cfg, wavelengths, *args, **kw):
        created.append(wavelengths)
        return SimpleNamespace(kernel=SimpleNamespace(xp=np, profile_n=161, split=SimpleNamespace())), SimpleNamespace()

    monkeypatch.setattr(run_chunks, 'create_configured', create)
    events = []
    monkeypatch.setattr(run_chunks, 'phase', lambda *args, **kw: events.append((args, kw)))
    monkeypatch.setattr(density, 'evidence', lambda *args: {})
    monkeypatch.setattr(density, 'chunk_metadata', lambda *args: None)
    chunk, _ = run_chunks._ready_chunk(job, groups - 1, None, None, None)
    assert chunk.count == physical
    record, = [kw for args, kw in events if args == ('chunk', 'attach_cache')]
    assert (record['chunk'], record['result']) == (groups - 1, 'disabled')
    rows, = created
    assert len(rows) == width
    np.testing.assert_array_equal(rows[:physical], waves)
    np.testing.assert_equal(rows[physical:], np.repeat(waves[-1], width - physical))
    for order in (16, 24, 32):
        cfg = resolve_config((), W=len(rows))
        layout = FastTransport.select(order, cfg, False, 0)
        assert layout == FastTransport.select(order, resolve_config((), W=width), False, 0)
        field = np.broadcast_to(rows, (2, 10 + count(order), width))
        sidecar = sh_sidecar.sh_aux_waves(field, layout)
        np.testing.assert_array_equal(sidecar[..., :width], field[:, 10:])
        assert not sidecar[..., width:].any()
