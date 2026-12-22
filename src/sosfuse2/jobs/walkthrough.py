"""Follow one small state through create_configured, Solver.solve and make_table.

The reduced NumPy example shares command defaults, cell preparation and
table axes with jobs/run_state.py. It runs offline without packing an
archive. tests/test_walkthrough.py compares its table with the production
run for the same state. Use --write to regenerate docs/WALKTHROUGH.md.
"""

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __name__ == '__main__':
    sys.dont_write_bytecode = True
from sosfuse2.foundation import paths
from sosfuse2.foundation.atomic_io import atomic_output, write_text as write_document
from sosfuse2.jobs import run_options
from sosfuse2.foundation.host_limits import THREAD_ENV as THREAD_VARIABLES

STATE_ID = 'walkthrough'
EXAMPLE_SCOPE = (
    'This example shows the program flow with O4 absorption and the stratospheric aerosol layer disabled. '
    'It does not test the accuracy of the default atmosphere.'
)
# Set before NumPy is imported; inherited SOSFUSE2_* and STRATO_ATTACH_CACHE are removed first. Two threads = the
# run_state --threads default; one worker for each of the four preparation pools.
EXAMPLE_ENVIRONMENT = dict(
    {name: str(run_options.DEFAULT_THREADS) for name in THREAD_VARIABLES},
    SOSFUSE2_OFFLINE='1',
    SOSFUSE2_COLUMN_WORKERS='1',
    SOSFUSE2_SUN_WORKERS='1',
    SOSFUSE2_GROUND_WORKERS='1',
    SOSFUSE2_GEOMETRY_WORKERS='1',
)

# Static map: read from the code, not traced. (step, what happens, 'file:function' pointers, boundary shown above or None)
STEPS = (
    ('input', 'Read the example state.', ('jobs/walkthrough.py:example_state', 'jobs/run_options.py:prepare'), 'input'),
    (
        'state',
        'Fill in the component amounts the state leaves out (NO2 column, O4 switch).',
        ('atmosphere/components.py:canonical_state',),
        'input',
    ),
    (
        'grid',
        'Choose the small calculation grid and the view directions.',
        ('solve/configuration.py:settings_for', 'solve/configuration.py:resolve_settings'),
        'input',
    ),
    ('assembly start', 'Create the per-state engine context and solver.', ('solve/engine.py:create',), None),
    (
        'density',
        'Build the height profiles of air, ozone and the minor absorbers.',
        ('atmosphere/density_profiles.py:build',),
        None,
    ),
    (
        'sun path',
        'Prepare the table of slant columns towards the sun.',
        ('rays/shell_segments.py:SunGeometry', 'precompute/host_cache.py:sun_geometry'),
        None,
    ),
    (
        'optical coefficients',
        'Turn wavelength and amounts into extinction and scattering coefficients.',
        ('atmosphere/extinction.py:coefficients',),
        None,
    ),
    (
        'assembly done',
        'Attach density, aerosol and layer data to the solver.',
        ('solve/build.py:create_configured',),
        1,
    ),
    (
        'cells',
        'Register the endpoint cache and build the rays for every cell.',
        (
            'jobs/geometry_lease.py:register_geometry',
            'solve/ray_geometry_cpu.py:prepare_cache',
            'solve/ray_geometry.py:filled_transient',
            'solve/endpoint_cells.py:TransientGeometry.cell',
        ),
        1,
    ),
    ('segments', 'Cut each ray at the spherical shell boundaries.', ('rays/shell_segments.py:boundaries',), None),
    (
        'columns',
        'Integrate the component columns along each ray and pack the rays.',
        ('rays/ray_columns.py:integrate', 'solve/endpoint_cells.py:pack'),
        None,
    ),
    (
        'solve start',
        'Start the fixed-point iteration from a zero source field.',
        ('solve/source_iteration.py:Solver.solve',),
        2,
    ),
    (
        'first scattering',
        'Single scattering of direct sunlight (computed once, by the first apply).',
        ('solve/source_iteration.py:Solver.initialize',),
        None,
    ),
    (
        'apply',
        'One update of the source: ground reflection, then atmospheric scattering.',
        ('solve/source_iteration.py:Solver.apply',),
        None,
    ),
    ('transport', 'NumPy transport along the rays of one cell.', ('backends/numpy_reference.py:transport',), None),
    (
        'convergence',
        'Mix the next source (Anderson); stop when the observer and source changes are within the tolerance.',
        (
            'solve/source_iteration.py:Solver.boxes',
            'solve/anderson.py:AndersonHistory.update',
            'solve/source_iteration.py:Solver.solve',
        ),
        2,
    ),
    (
        'radiance table',
        'Turn the converged source into radiance for every view direction.',
        ('outputs/radiance_table.py:make_table',),
        3,
    ),
    ('summary', 'Write this page from the observed record.', ('jobs/walkthrough.py:render',), None),
)
# Production paths the example does not run: (what, pointers, why).
NOT_RUN = (
    (
        'full grids and the grid rules',
        ('solve/configuration.py:refined_heights', 'solve/configuration.py:refined_chi'),
        'the reduced grid is fixed; the same grid without --reduced is refused with E_SETTINGS_GRID',
    ),
    (
        'CUDA transport',
        ('backends/kernel/transport.cu', 'solve/source_solver.py:Kernel.launch'),
        'the NumPy backend is used',
    ),
    (
        'endpoint residency on the device',
        ('solve/ray_geometry.py:TwoLayerGeometry.prepare',),
        'the endpoint cache is built but the reduced solve reads its rays from TransientGeometry; nothing is uploaded',
    ),
    (
        'parallel preparation with more than one worker',
        (
            'precompute/sun_parallel.py',
            'precompute/column_parallel.py',
            'precompute/ground_parallel.py',
            'solve/ray_geometry_parallel.py',
        ),
        'every preparation pool is pinned to one worker and takes its serial path',
    ),
    ('KSPLIT split launches', ('solve/ksplit.py', 'backends/flags.py:ksplit_setting'), 'CUDA only'),
    ('stratospheric aerosol layer', ('atmosphere/stratosphere.py:attach',), 'disabled in the example state'),
    (
        'O4 absorption',
        ('asset_tools/prepare_minor_absorbers.py',),
        'O4 is off, so the run needs no prepared O4 asset (the empty work root has none)',
    ),
    (
        'tropospheric Mie phase and two-layer aerosol',
        ('atmosphere/tropo_mie.py:attach', 'atmosphere/tropo_profile.py:engine_hooks'),
        'the example state has neither; aerosol scattering is Henyey-Greenstein with an exponential profile',
    ),
    ('spectral bands and wavelength chunks', ('atmosphere/spectral.py:block',), 'one wavelength, 550 nm'),
    (
        'signature, archive and verification',
        ('jobs/run_metadata.py:signed_record', 'outputs/pack_state.py:pack_state', 'outputs/product_archive.py:verify_pack'),
        'the table is saved as table.npz without a production signature, archive or verification',
    ),
    ('queue and persistent service', ('jobs/pipeline.py', 'jobs/pipeline_execution.py'), 'one state in one process'),
)


def example_state():
    """clear_34 of assets/states_v2.json with O4 off and the stratospheric layer disabled."""
    from sosfuse2.solve.configuration import read_states

    state = next(s for s in read_states(paths.ASSETS / 'states_v2.json', True) if s['id'] == 'clear_34')
    state = copy.deepcopy(state)
    state.update(id=STATE_ID, description='clear_34 parameters, O4 off, stratosphere disabled')
    from sosfuse2.atmosphere.density import LEGACY

    state['density'] = dict(LEGACY)
    state['parameters']['o4'] = False
    state['stratosphere'] = dict(status='disabled')
    return state


def example_environment(root, base=None):
    """The process environment of the example: `base` (os.environ) without SOSFUSE2_* and STRATO_ATTACH_CACHE, plus
    EXAMPLE_ENVIRONMENT and SOSFUSE2_WORK_ROOT=root, so every cache the code finds through paths.work_root() is new."""
    env = {
        k: v
        for k, v in (os.environ if base is None else base).items()
        if not k.startswith('SOSFUSE2_') and k != 'STRATO_ATTACH_CACHE'
    }
    env.update(EXAMPLE_ENVIRONMENT, SOSFUSE2_WORK_ROOT=str(root))
    return env


def run_example(root):
    """Run with a private work root and set the BLAS variables before NumPy loads."""
    root = Path(root).resolve()
    env = paths.child_env(example_environment(root))
    code = """from pathlib import Path
import json, sys
from sosfuse2.jobs.walkthrough import _run_example

record = _run_example(Path(sys.argv[1]))
Path(sys.argv[2]).write_text(json.dumps(record))
"""
    with tempfile.TemporaryDirectory() as folder:
        result = Path(folder) / 'record.json'
        subprocess.run([sys.executable, '-B', '-c', code, root, result], env=env, check=True)
        return json.loads(result.read_text())


def _example_options(root, environ):
    """Read the runner's defaults with the same two changes as the reduced NumPy command."""
    from sosfuse2.jobs import run_state

    parser = run_state.build_parser()
    args = parser.parse_args(
        [
            '--work-root',
            str(root),
            '--id',
            STATE_ID,
            '--reduced',
            '--backend',
            'numpy',
            '--keep-geometry',
        ]
    )
    return run_options.prepare(args, parser, environ)


def _check_example_path(s):
    import numpy as np

    off = dict(
        cuda=s.kernel.xp is not np,
        stratosphere=getattr(s, 'strato', None) is not None,
        tropo_mie=getattr(s, 'tropo', None) is not None,
        two_layer_aerosol=getattr(s, 'aerosol_profile', None) is not None,
    )
    if any(off.values()):
        raise RuntimeError('E_WALKTHROUGH_PATH: the example reached a path its page lists as not run: %r' % off)


def _run_example(root):
    from sosfuse2.solve.solver_settings import SolverSettings
    from sosfuse2.atmosphere.components import production_only
    from sosfuse2.jobs.geometry_lease import register_geometry, release_geometry
    from sosfuse2.jobs.run_inputs import create_configured
    from sosfuse2.solve import configuration, ray_geometry
    from sosfuse2.solve.ray_geometry_cpu import prepare_cache
    from sosfuse2.solve.source_iteration import Solver
    from sosfuse2.outputs.radiance_table import interleaved_source, make_table, restored_axes, table_arrays
    import numpy as np

    production_only()
    args, environ = _example_options(root, dict(os.environ))
    settings = SolverSettings.from_environment(environ)
    os.environ['SOSFUSE2_STATE_ID'] = STATE_ID
    state = configuration.effective_state(example_state(), args)
    cfg = configuration.resolve_settings(configuration.settings_for(args, transport=settings.transport, environ=environ), state)
    wl, hs, el, az = restored_axes(cfg)
    seconds = {}
    start = time.monotonic()
    s, scope = create_configured(
        root / 'tmp' / STATE_ID / 'prepare_0',
        cfg,
        wl,
        args.backend,
        state,
        args.block_size,
        geometry_cache=args.geometry_cache,
        settings=settings,
    )
    seconds['create_configured'] = time.monotonic() - start
    _check_example_path(s)

    start = time.monotonic()
    leased = register_geometry(s, scope, args.geometry_cache, args.geometry_layers)
    success = False
    try:
        prepare_cache(leased, args.geometry_cache)
        geometry = ray_geometry.filled_transient(s, scope)
        seconds['cells'] = time.monotonic() - start

        start = time.monotonic()
        solver = Solver(s, geometry, fixed_boxes=args.fixed_boxes)
        field, stats = solver.solve(args.max_eval, cfg['anderson_tol'])
        s.kernel.sync()
        host = s.kernel.host(field)
        seconds['Solver.solve'] = time.monotonic() - start

        s.ms = interleaved_source(host)
        start = time.monotonic()
        table, _ = make_table(s, host, hs, el, az, args.group, args.batch)
        table = table[..., : len(wl)]
        seconds['make_table'] = time.monotonic() - start
        if not np.isfinite(table).all():
            raise RuntimeError('E_TABLE_FINITE')
        success = True
    finally:
        release_geometry(args.geometry_cache, leased.cache, success, args.keep_geometry)

    arrays = table_arrays(table, wl, hs, el, az)
    with atomic_output(root / 'table.npz') as stream:
        np.savez(stream, **arrays)
    return _observations(state, cfg, s, geometry, stats, host.shape, arrays, seconds)


def _observations(state, cfg, s, geometry, stats, source_shape, arrays, seconds):
    from sosfuse2.atmosphere.components import canonical_state
    import numpy as np

    table = arrays['radiance']
    amounts = canonical_state(state)['parameters']
    last = stats['history'][-1]
    return dict(
        state=state,
        amounts=dict(no2_du=amounts['no2_du'], o4=amounts['o4']),
        settings=cfg,
        assembled=dict(
            wavelengths_nm=[float(w) for w in s.wl],
            heights_km=[float(x) for x in s.geo.h],
            solar_zenith_deg=[round(float(x), 6) for x in np.rad2deg(s.geo.chi)],
            cells=int(s.geo.ns),
            quadrature=dict(s.geo.cfg),
            L=int(s.kernel.L),
            K=int(s.kernel.K),
        ),
        geometry={k: int(geometry.stats[k]) for k in ('cells', 'rays', 'samples')},
        solved=dict(
            source_shape=list(source_shape),
            evaluations=int(stats['evaluations']),
            tolerance=stats['tolerance'],
            converged=stats['converged'],
            observer_change=max(last['observer_relative']),
            source_change=max(last['source_relative']),
        ),
        table=dict(
            shape=list(table.shape),
            finite=True,
            minimum=float(table.min()),
            maximum=float(table.max()),
            solar_elevation_deg=arrays['solar_elevation_deg'].tolist(),
            view_elevation_deg=arrays['view_elevation_deg'].tolist(),
            relative_azimuth_deg=arrays['relative_azimuth_deg'].tolist(),
            sunward=table[:, :, 0, 0].tolist(),
        ),
        seconds=seconds,
    )


def _pointer(ref):
    return '`%s`' % ref.replace(':', ': ')


def _input_lines(record):
    amounts = record['amounts']
    workers = '`, `'.join(k for k in EXAMPLE_ENVIRONMENT if k.endswith('_WORKERS'))
    return [
        '## Input (observed)',
        '',
        f'State `{STATE_ID}` uses the parameters of `clear_34` in `assets/states_v2.json` with O4 and the '
        'stratospheric layer disabled. '
        f"`atmosphere/components.py: canonical_state` resolves NO2 to {amounts['no2_du']:.4g} DU "
        f"and turns O4 {'on' if amounts['o4'] else 'off'}.",
        'The example uses exp8/triangle/keep to run without downloads. The default is usstd76/usstd76/usstd.',
        '',
        '```json',
        json.dumps(record['state'], indent=1),
        '```',
        '',
        'The runner selects the settings with `solve/configuration.py: settings_for` and `--reduced`, '
        'then applies `resolve_settings`.',
        '',
        '```json',
        json.dumps(record['settings'], indent=1),
        '```',
        '',
        'The command starts in an empty work root with `SOSFUSE2_OFFLINE=1`, one worker for each preparation pool '
        f'(`{workers}`) and the BLAS/OpenMP thread variables pinned. Other `SOSFUSE2_*` variables are removed.',
        '',
    ]


def _boundary_lines(record):
    assembled = record['assembled']
    solved = record['solved']
    table = record['table']
    quadrature = assembled['quadrature']

    def numbers(values):
        return ', '.join(f'{v:.4g}' for v in values)

    return [
        '## Three boundaries (observed)',
        '',
        '`jobs/walkthrough.py: run_example` uses the reduced NumPy path. The state runner and this example share '
        'the command defaults, cell preparation, solver and table axes. Only the state runner packs a run archive.',
        '',
        '| # | call | what came out |',
        '|---|---|---|',
        '| 1 | `solve/build.py: create_configured`, then the cell fill | '
        f"NumPy backend, {len(assembled['wavelengths_nm'])} wavelength ({numbers(assembled['wavelengths_nm'])} nm). "
        f"Heights {numbers(assembled['heights_km'])} km, {len(assembled['solar_zenith_deg'])} solar zenith nodes "
        f"({numbers(assembled['solar_zenith_deg'])} deg), {assembled['cells']} cells. "
        f"Quadrature nmu {quadrature['nmu']}, nphi {quadrature['nphi']}, path_n {quadrature['path_n']}. "
        f"SH order L {assembled['L']} ({assembled['K']} scalar coefficients), "
        f"{record['geometry']['rays']} rays in the cells |",
        '| 2 | `solve/source_iteration.py: Solver.solve` | '
        f"Source field shape {tuple(solved['source_shape'])} (cell, source slot, wavelength). "
        f"{solved['evaluations']} evaluations, tolerance {solved['tolerance']:.4g}, "
        f"converged {'yes' if all(solved['converged']) else 'no'}. "
        f"Last observer change {solved['observer_change']:.2e}, last source change {solved['source_change']:.2e} |",
        '| 3 | `outputs/radiance_table.py: make_table` | '
        f"Table shape {tuple(table['shape'])} (solar elevation, view elevation, relative azimuth, wavelength). "
        f"All values finite, minimum {table['minimum']:.4g}, maximum {table['maximum']:.4g} W m^-2 sr^-1 nm^-1 |",
        '',
        'The table below shows radiance in the azimuth column nearest the sun '
        f"(relative azimuth {table['relative_azimuth_deg'][0]:.4g} deg), in W m^-2 sr^-1 nm^-1. "
        'The tests compare the complete table with `jobs/run_state.py` at rtol 1e-3.',
        '',
        '| solar elevation | ' + ' | '.join(f'view {e:.4g} deg' for e in table['view_elevation_deg']) + ' |',
        '|---|' + '---|' * len(table['view_elevation_deg']),
        *(
            f'| {angle:.4g} deg | ' + ' | '.join(f'{value:.4e}' for value in row) + ' |'
            for angle, row in zip(table['solar_elevation_deg'], table['sunward'], strict=True)
        ),
        '',
    ]


def _map_lines():
    shown = {'input': 'input', 1: '1', 2: '2', 3: '3', None: ''}
    return [
        '## Static map of the code',
        '',
        'Inside the boundaries, in the order the code reaches them. The last column names the boundary above where the '
        'outcome is shown.',
        '',
        '| # | step | what happens | where | shown |',
        '|---|---|---|---|---|',
        *(
            '| %d | %s | %s | %s | %s |' % (i, step, what, '<br>'.join(_pointer(r) for r in refs), shown[seen])
            for i, (step, what, refs, seen) in enumerate(STEPS, 1)
        ),
        '',
        '## Production paths this example does not run',
        '',
        'Each pointer names the function or module where the path starts. Several functions return at '
        'once because the path is off (stratosphere, troposphere, spectral block, KSPLIT setting, one-worker pools).',
        '',
        *('- %s (%s): %s.' % (what, ', '.join(_pointer(r) for r in refs), why) for what, refs, why in NOT_RUN),
        '',
        '## Regenerate',
        '',
        '```',
        'python -m sosfuse2 walkthrough --write',
        '```',
    ]


def render(record):
    """Render the observed inputs and outputs alongside the static source map."""
    lines = [
        '# Walkthrough: one state from input to radiance table',
        '',
        EXAMPLE_SCOPE,
        '',
        'Regenerate this page with `python -m sosfuse2 walkthrough --write`. The *observed* sections come from '
        'running the calculation. The *static map* lists the corresponding source files and functions.',
        '',
        *_input_lines(record),
        *_boundary_lines(record),
        *_map_lines(),
    ]
    return '\n'.join(lines) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument(
        '--write',
        nargs='?',
        const=Path('docs/WALKTHROUGH.md'),
        type=Path,
        metavar='PATH',
        help='also write the page (default docs/WALKTHROUGH.md under the current directory)',
    )
    p.add_argument(
        '--work-root',
        type=Path,
        help='empty folder to run in and keep, with table.npz (default: a temporary folder, removed after)',
    )
    a = p.parse_args(argv)
    if a.write is not None:
        target = a.write.resolve()
        if not target.parent.is_dir() or target.is_relative_to(paths.PKG):
            p.error('E_WALKTHROUGH_TARGET: %s needs an existing folder outside the installed package' % a.write)
    if a.work_root is not None and a.work_root.exists() and any(a.work_root.iterdir()):
        p.error('E_WALKTHROUGH_WORK_ROOT: --work-root must be empty or absent')
    root = Path(tempfile.mkdtemp(prefix='sosfuse2-walkthrough-')) if a.work_root is None else a.work_root
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        print(EXAMPLE_SCOPE, flush=True)
        record = run_example(root)
    finally:
        if a.work_root is None:
            shutil.rmtree(root, ignore_errors=True)
    text = render(record)
    print(text, end='', flush=True)
    if a.write is not None:
        write_document(a.write, text)
        print('wrote', a.write)
    parts = ', '.join('%s %.1f' % kv for kv in record['seconds'].items())
    print('walkthrough seconds %.1f (%s)' % (time.monotonic() - started, parts), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
