"""Drive production kernels through Kernel.launch with host threads in place of CuPy.

Each path runs two chunks, so the second chunk must account for its
absolute offset. The fast paths include a partial block with idle warps.
"""

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sosfuse2.atmosphere.stratosphere import source_size
from sosfuse2.backends import numpy_polarization, numpy_reference
from sosfuse2.backends.sh_layout import FastTransport, count, pack_planes, pack_waves
from sosfuse2.backends.transport_settings import Device, Transport
from sosfuse2.checks import reference_checks, testkit
from sosfuse2.foundation import paths, spin2
from sosfuse2.solve import bundle_columns, bundle_queries, endpoint_cells, fast_transport, ksplit_plan, ray_bundle
from sosfuse2.solve.solver_settings import SolverSettings
from sosfuse2.solve.transport_program import CompileTarget, TransportProgram
from sosfuse2.tests import cuda_host
from sosfuse2.tests.solver_fixture import serial as serial
from sosfuse2.tests.solver_fixture import polarize, small_solver


@dataclass(frozen=True)
class Case:
    first: bool
    phase: int
    threads: int
    path: str = 'fused'
    polarized: bool = False
    waves: int = 15
    order: int = 16
    top_km: int = 80
    strato: bool = True
    two_layer: bool = False
    chunked: bool = True
    repeats: int = 1  # copies of the three polarized rays of a cell


CASES = {
    'first_moments': Case(True, 0, 64),
    'first_query': Case(True, 2, 32),
    'warm_moments': Case(False, 0, 64),
    'general_query': Case(False, 2, 64),
    'angular_moments': Case(False, 0, 128, path='angular'),
    'angular_query': Case(False, 2, 128, path='angular'),
    'warm_query': Case(False, 2, 128, path='direct'),
    'direct_moments': Case(False, 0, 128, path='direct'),
    'polarized_first_moments': Case(True, 0, 64, polarized=True, repeats=3),  # nine rays: fl_project reuses its tile of eight
    'polarized_first_moments_whole': Case(True, 0, 64, polarized=True, waves=1, order=24, chunked=False),
    'polarized_first_query': Case(True, 2, 32, polarized=True, top_km=200),
    'polarized_warm_moments': Case(False, 0, 64, polarized=True, two_layer=True),
    'polarized_warm_moments_1': Case(False, 0, 64, polarized=True, waves=1, order=32, top_km=200),
    'polarized_warm_query': Case(False, 2, 32, polarized=True, order=24, strato=False),
}


def _compile(folder, spec, shared, layout=None):
    source, options = spec.inputs(layout=layout)
    (folder / 'kernel.cu').write_text(source.replace('extern __shared__ ', 'extern '))
    library = cuda_host.compile_warp_library(
        testkit.require_tool('clang++'), folder, 'fused_host', folder / 'fused.so',
        f'-DHOST_BYTES={shared}', *(opt for opt in options if opt.startswith('-D')),
    )
    return cuda_host.bind_launch(library)


def _entry(execute, name, launches):
    def run(grid, block, args, shared_mem=0):
        if name == 'query_owners':
            assert shared_mem == args[-1].nbytes
        if name in ('vp_count', 'vp_scatter'):
            assert shared_mem <= 128 * 4  # capacity of the arrays in cuda_plan.h
        cuda_host.launch(execute, name, grid, block, args)
        launches.append((name, grid, block))

    return run


def _check_visitors(tmp_path, mode):
    """Cross a tile boundary, reuse each visiting ray and zero a whole inactive cell."""
    rng = np.random.default_rng(173)
    visits, order, waves = 35, 16, 15
    modes = count(order)
    source = rng.normal(size=(2, modes, waves)).astype('f4')
    basis = rng.normal(size=(visits, modes)).astype('f4')
    rays = np.r_[rng.permutation(visits), 0].astype('i4')
    blocks = np.array([[0, 0, visits], [1, visits, visits + 1]], 'i4')
    # Each live visitor writes nine records (one full group of eight and a tail).
    starts = np.arange(visits + 2, dtype='i4') * 9
    slots = rng.permutation(starts[-1]).astype('i4')
    points = np.zeros((len(slots) // 4, 2), 'i4')
    cosine = rng.uniform(-1, 1, len(points)).astype('f4')
    points[:, 1] = cosine.view('i4')
    output = np.full((len(slots), 16), np.nan, 'f4')
    target = CompileTarget(order, ('STRATO',))
    if mode == 'split':
        name = 'sos_vprod'
        spec = TransportProgram.select(target, waves, variant='prod')
        run = _compile(tmp_path, spec, 0)
        plane = pack_planes((source,), order, np, paired=True)
    else:
        name = 'sos_vprod_direct'
        layout = FastTransport(order, waves, 'direct', strato=True, stage_plane=mode == 'staged')
        (tmp_path / 'visitor_plan.cu').write_text(ksplit_plan.VPROD_PLAN_SRC)
        run = _compile(tmp_path, TransportProgram.select(target, waves), layout.direct_shared, layout)
        plane = pack_waves(source, layout, np)
    air, aerosol, extra = np.ones(2, 'f4'), np.array([1, 0], 'f4'), np.zeros(2, 'f4')
    args = (blocks, starts, rays, slots, points, basis, plane, air, aerosol)
    tail = (np.int32(2), np.int32(1), output)
    args += (extra, *tail) if mode == 'split' else (*tail, extra)
    cuda_host.launch(run, name, (2,), (128,), args)

    # Independent FP64 sum over (degree, order) for each record.
    live = slots[:starts[visits]]
    m = np.concatenate([np.arange(degree + 1) for degree in range(order + 1)])
    angle = np.arccos(cosine[live // 4].astype('f8'))
    weights = np.repeat(basis[rays[:visits]], 9, axis=0) * np.cos(angle[:, None] * m)
    expected = weights @ source[0]
    np.testing.assert_allclose(output[live, :waves], expected, rtol=1e-5, atol=1e-5 * np.abs(expected).max())
    assert (output[slots[len(live):]] == 0).all()
    assert (output[:, waves] == 0).all()


def _host_launches(folder, kernel, case, cells):
    launches = []

    def raw_kernel(width, first, phase, boundary, hg_table=False, **options):
        spec = kernel.transport_spec(width, first, phase, boundary, hg_table=hg_table, **options)
        shared = kernel.shared_bytes(width, phase, first, boundary=boundary, **options)
        execute = _compile(folder, spec, shared)
        kernel.fl_project_kernel = lambda *a, **kw: _entry(execute, 'fl_project', launches)
        return _entry(execute, 'sos_fused', launches)

    def kernels(layout, spec, raw_cache, attributes):
        assert layout.role == case.path
        query = spec.phase == 2
        shared = 0
        if layout.role == 'direct' and not query:
            (folder / 'visitor_plan.cu').write_text(ksplit_plan.VPROD_PLAN_SRC)
            shared = layout.direct_shared
        if layout.role == 'angular' and query:
            shared = ((cells + 31) // 32) * 4  # query_owners, one bit per source row
        execute = _compile(folder, spec, shared, layout)

        def plan_entry(name):
            return _entry(execute, name, [])

        kernel.visitor_plans._vprod_plan_mod = SimpleNamespace(get_function=plan_entry)
        names = fast_transport._fast_entries(layout, query=query, layered=False)
        entries = {name: _entry(execute, name, launches) for name in names}
        entries.update(local_reserve_bytes=0, shared_bytes=shared)
        return entries

    def launch(kind, program, grid, block, args, shared, *work):
        program(grid, block, args, shared_mem=shared)
        return 0.

    if case.path != 'fused':
        kernel.backend = 'cupy'
        kernel.fast.fast_vprod_kernels = kernels
    kernel.raw_kernel = raw_kernel
    kernel.budget.timed_launch = launch
    return launches


def _check_direct(launches, phase):
    calls = iter(launches)
    for rays, blocks in ((6, 2), (3, 1)):
        assert next(calls) == ('vp_c0cp_chunk', (blocks,), (128,))
        if phase == 2:
            assert next(calls) == ('sh_query_ray', (rays, 4), (128,))
        else:
            assert next(calls) == ('sos_vprod_y', (blocks,), (128,))
            name, grid, block = next(calls)
            assert name == 'sos_vprod_direct' and grid[0] > 0 and block == (128,)
        assert next(calls) == ('sos_fast_slim', (blocks,), (128,))
        if phase == 0:
            name, grid, block = next(calls)
            assert name == 'sos_slim_proj' and grid[0] == rays // 3 and block == (128,)
    assert not list(calls), launches


def _check_stages(launches, case):
    phase = case.phase
    if case.path == 'angular':
        names = [name for name, _, _ in launches]
        assert 'sh_direction_table' in names
        if phase == 2:
            assert names[0] == 'query_owners'
            assert names[-2:] == ['sos_fast_slim'] * 2
        else:
            assert names[-4:] == ['sos_fast_slim', 'sh_project'] * 2
    elif case.path == 'direct':
        _check_direct(launches, phase)
    elif case.first and phase == 0 and case.chunked:
        # Two bounded queues share a radiance array. Projection reads the
        # whole array in two launches with different cell offsets.
        assert launches == [
            ('sos_fused', (3, 1), (case.threads,)),
            ('sos_fused', (3, 1), (case.threads,)),
            ('fl_project', (2,), (256,)),
            ('fl_project', (1,), (256,)),
        ]
    else:
        assert all(block == (case.threads,) and grid[1] == 1 for _, grid, block in launches)
        chunks = [grid[0] for _, grid, _ in launches]
        if not case.chunked:
            assert chunks == [3], launches
            return
        if case.polarized:
            # A wide warm cell runs as two blocks.
            parts = 1 if case.first or case.waves == 1 else 2
            assert chunks == [2 * parts, parts], launches
            return
        assert chunks == ([2, 1] if case.first else [4, 2]), launches


def mirrored_pair(cell, repeats):
    """A ray in the solar plane, a ray far outside it and its mirror image, where U changes sign."""
    side = abs(cell['dloc'][:, 1])
    outside = np.flatnonzero((side > .3) & (side < .9) & (cell['dloc'][:, 2] > 0))[0]
    group = bundle_queries.subset(cell, [0, outside, outside] * repeats)
    for name in ('d', 'dloc'):
        group[name][2::3, 1] *= -1  # y is the normal of the solar plane in both frames
    return group


def _check(folder, case):
    first, phase = case.first, case.phase
    waves = np.linspace(450., 650., case.waves) if case.polarized or not first else None
    dense = case.path == 'angular' and phase == 0
    directions = (2, 4) if dense or case.polarized else (1, 2)
    profile = 'split' if case.path != 'fused' else 'mac'
    settings = SolverSettings(
        device=Device(profile=profile, cells=2 if case.chunked else 0), transport=Transport(ksplit=0))
    state, context = small_solver(
        folder / 'geo', T=case.top_km, wavelengths=waves, L=case.order, directions=directions,
        two_layer=case.two_layer, settings=settings)
    if case.polarized:
        polarize(state, strato=case.strato)
    kernel = state.kernel
    kernel.block_size = case.threads
    geometry = endpoint_cells.TransientGeometry(state, context)
    groups = []
    for i in (6, 12, 14):
        # Span ground and sky. At order 16 the planner needs at least
        # 54 rays per cell to reuse directions in a warm moment pass.
        cell = geometry.cell(i)
        index = np.linspace(0, len(cell['d']) - 1, 55, dtype=int) if dense else [0, 1, -1]
        groups.append(mirrored_pair(cell, case.repeats) if case.polarized else bundle_queries.subset(cell, index))
    bundle = ray_bundle.Bundle(groups)
    bundle_columns.prepare_bundle(kernel, kernel.setup(state, bundle.nq), bundle)
    if case.polarized and first:
        # Direct sunlight has no U about the solar axis and ground light very little. Moments of an uneven ground do.
        # Cells without ground light stay dark.
        moments = kernel.setup(state, bundle.nq)['pol_ground']
        moments *= np.random.default_rng(8).normal(0, 300, moments.shape).astype('f4')
    bundle.host_coordinates = bundle.arrays
    bundle.arrays = ray_bundle.device_geometry(bundle.arrays)

    def phase_table(coefficients, width):
        flags = cuda_host.defines(width, kernel.config(width).defines, (1, 0, 0))
        native = cuda_host.compile_scalar_library(folder, 'strato_order', *flags)
        return cuda_host.build_phase_lut(native, coefficients.reshape(-1, width))

    launches = _host_launches(folder, kernel, case, state.geo.ns)
    rng = np.random.default_rng(42)
    field = rng.normal(0., 1e-4, (state.geo.ns, source_size(state), state.W)).astype('f4')
    field[:, :3] += np.float32(.05)
    if case.polarized and not first:
        # E and B light of the size of the scalar light, so a lost row or sign shows.
        rows = (2 if case.strato else 1) * spin2.MODE_COUNT
        field[:, -rows:] = rng.normal(0., .02, (state.geo.ns, rows, state.W))
    boundary = (rng.random((len(state.geo.chi), state.W)) * .01).astype('f4')
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr('sosfuse2.solve.transport_constants.strato_lut_device', lambda ctx, coeff, w: phase_table(coeff, w))
        if case.path != 'fused' or case.polarized:
            patch.setattr('sosfuse2.backends.vram_budget.available_memory', lambda xp: 512 << 20)
        if case.polarized:
            kernel.backend = 'cupy'  # the choice between the fast and the general kernel
        moments, flux, query = kernel.launch(bundle, state, field, first, phase, boundary, table_query=case.path == 'angular')
    _check_stages(launches, case)

    kernel.backend = 'numpy'
    constants = kernel.setup(state, bundle.nq)
    rays = [numpy_reference.transport(g, constants, field, first, boundary) for g in groups]
    if case.polarized:
        ray = numpy_polarization.RayPolarization(groups[0])
        u = np.einsum('nwk,nk->nw', rays[0], ray.recovery()[1]) / rays[0][..., :3].sum(-1)
        assert np.all(abs(u[1]) > 1e-3) and np.all(u[1] * u[2] < 0), u
    if phase == 2 and case.polarized:
        # A component of a polarized ray can vanish. Its scale is the intensity of the ray.
        want = np.concatenate(rays)
        assert np.all(abs(query - want) <= 1e-4 * want[..., :3].sum(-1, keepdims=True))
        return
    if phase == 2:
        np.testing.assert_allclose(query, np.concatenate(rays), rtol=1e-3, atol=0, equal_nan=False)
        return

    # Opposite rays can cancel in a single harmonic. Compare all coefficients
    # together, per wavelength as in the reference checks, keeping cells separate.
    for i, (group, light) in enumerate(zip(groups, rays, strict=True)):
        tensor, ground = numpy_reference.project(group, light, constants)
        error = reference_checks.l2_by_wavelength(moments[i], tensor)
        assert np.all(error <= 1e-5), (i, error)
        if case.polarized and i == 0:  # the sunlit cell; E and B moments of the others are near zero in first light
            error = reference_checks.l2_by_wavelength(moments[i][-21:], tensor[-21:])
            assert np.any(tensor[-21:]) and np.all(error <= 1e-3), error
        np.testing.assert_allclose(flux[i], ground, rtol=1e-3, atol=0, equal_nan=False)


@pytest.mark.parametrize('case', [*CASES, 'split', 'staged', 'global'])
def test_fused_cells(tmp_path, case):
    testkit.require_tool('clang++')
    # Keep a bad pointer or a divergent barrier in the bounded child process.
    result = subprocess.run(
        paths.module_command('tests.test_fused_host', tmp_path, case), env=paths.child_env(),
        capture_output=True, text=True, check=False, timeout=(2 * cuda_host.WARP_COMPILE_TIMEOUT + 60) * (CASES[case].repeats if case in CASES else 1),
    )
    assert result.returncode == 0, f'{case} host exit {result.returncode}\n{result.stdout}{result.stderr}'


if __name__ == '__main__':
    folder, name = Path(sys.argv[1]), sys.argv[2]
    if name in CASES:
        _check(folder, CASES[name])
    else:
        _check_visitors(folder, name)
