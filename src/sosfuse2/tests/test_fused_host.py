"""Drive production kernels through Kernel.launch with host threads in place of CuPy.

Each path runs two chunks, so the second chunk must account for its
absolute offset. The fast paths include a partial block with idle warps.
"""

from sosfuse2.solve import bundle_queries
from sosfuse2.solve import endpoint_cells
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sosfuse2.atmosphere.stratosphere import source_size
from sosfuse2.backends import numpy_reference
from sosfuse2.checks import reference_checks, testkit
from sosfuse2.foundation import paths
from sosfuse2.solve import bundle_columns, fast_transport, ksplit_plan, ray_bundle
from sosfuse2.tests import cuda_host
from sosfuse2.tests.solver_fixture import serial as serial
from sosfuse2.tests.solver_fixture import small_solver


@dataclass(frozen=True)
class Case:
    first: bool
    phase: int
    threads: int
    path: str = 'fused'


CASES = {
    'first_moments': Case(True, 0, 64),
    'first_query': Case(True, 2, 32),
    'warm_moments': Case(False, 0, 64),
    'angular_moments': Case(False, 0, 128, path='angular'),
    'angular_query': Case(False, 2, 128, path='angular'),
    'warm_query': Case(False, 2, 128, path='direct'),
    'direct_moments': Case(False, 0, 128, path='direct'),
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


def _host_launches(folder, kernel, case, cells):
    launches = []

    def raw_kernel(width, first, phase, boundary, **options):
        spec = kernel.transport_spec(width, first, phase, boundary, **options)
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
    elif case.first and phase == 0:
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
        assert chunks == ([2, 1] if case.first else [4, 2]), launches


def _check(folder, case):
    first, phase = case.first, case.phase
    waves = None if first else np.linspace(450., 650., 15)
    dense = case.path == 'angular' and phase == 0
    directions = (2, 4) if dense else (1, 2)
    state, context = small_solver(folder / 'geo', T=80, wavelengths=waves, directions=directions)
    kernel = state.kernel
    kernel.block_size = case.threads
    geometry = endpoint_cells.TransientGeometry(state, context)
    groups = []
    for i in (6, 12, 14):
        # Span ground and sky. At order 16 the planner needs at least
        # 54 rays per cell to reuse directions in a warm moment pass.
        cell = geometry.cell(i)
        index = np.linspace(0, len(cell['d']) - 1, 55, dtype=int) if dense else [0, 1, -1]
        groups.append(bundle_queries.subset(cell, index))
    bundle = ray_bundle.Bundle(groups, geometry_workers=None)
    bundle_columns.prepare_bundle(kernel, kernel.setup(state, bundle.nq), bundle)
    bundle.host_coordinates = bundle.arrays
    bundle.arrays = ray_bundle.device_geometry(bundle.arrays, geometry_workers=None)

    def phase_table(coefficients, width):
        flags = cuda_host.defines(width, kernel.config(width).defines, (1, 0, 0))
        native = cuda_host.compile_scalar_library(folder, 'strato_order', *flags)
        return cuda_host.build_phase_lut(native, coefficients.reshape(-1, width))

    launches = _host_launches(folder, kernel, case, state.geo.ns)
    rng = np.random.default_rng(42)
    field = rng.normal(0., 1e-4, (state.geo.ns, source_size(state), state.W)).astype('f4')
    field[:, :3] += np.float32(.05)
    boundary = (rng.random((len(state.geo.chi), state.W)) * .01).astype('f4')
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr('sosfuse2.solve.transport_constants.strato_lut_device', lambda ctx, coeff, w: phase_table(coeff, w))
        if case.path != 'fused':
            patch.setattr('sosfuse2.backends.vram_budget.available_memory', lambda xp: 512 << 20)
        moments, flux, query = kernel.launch(bundle, state, field, first, phase, boundary, table_query=case.path == 'angular')
    _check_stages(launches, case)

    kernel.backend = 'numpy'
    constants = kernel.setup(state, bundle.nq)
    rays = [numpy_reference.transport(g, constants, field, first, boundary) for g in groups]
    if phase == 2:
        np.testing.assert_allclose(query, np.concatenate(rays), rtol=1e-3, atol=0, equal_nan=False)
        return

    # Opposite rays can cancel in a single harmonic. Compare all coefficients
    # together, per wavelength as in the reference checks, keeping cells separate.
    for i, (group, light) in enumerate(zip(groups, rays, strict=True)):
        tensor, ground = numpy_reference.project(group, light, constants)
        error = reference_checks.l2_by_wavelength(moments[i], tensor)
        assert np.all(error <= 1e-5), (i, error)
        np.testing.assert_allclose(flux[i], ground, rtol=1e-3, atol=0, equal_nan=False)


@pytest.mark.parametrize('case', CASES)
def test_fused_cells(tmp_path, monkeypatch, case):
    testkit.require_tool('clang++')
    for name in ('KERNEL_FLAGS', 'KSPLIT_VERIFY', 'FASTMATH', 'FMAD', 'DETERMINISTIC', 'GROUND_SH_L'):
        monkeypatch.delenv('SOSFUSE2_' + name, raising=False)
    monkeypatch.setenv('SOSFUSE2_LAUNCH_CELLS', '2')
    monkeypatch.setenv('SOSFUSE2_KSPLIT', '0')
    # The split profile's first probe spans both cells even without timing data.
    monkeypatch.setenv('SOSFUSE2_DEVICE_PROFILE', 'split' if CASES[case].path != 'fused' else 'mac')
    # Keep a bad pointer or a divergent barrier in the bounded child process.
    result = subprocess.run(
        paths.module_command('tests.test_fused_host', tmp_path, case), env=paths.child_env(),
        capture_output=True, text=True, timeout=2 * cuda_host.WARP_COMPILE_TIMEOUT + 60,
    )
    assert result.returncode == 0, f'{case} host exit {result.returncode}\n{result.stdout}{result.stderr}'


if __name__ == '__main__':
    _check(Path(sys.argv[1]), CASES[sys.argv[2]])
