"""Host checks and the pipeline runner seam. CPU only, no CUDA.

Run: python -B -m sosfuse2.tests.test_r17_port
1 column_cache job first-use comparison: miss, same-job hit, new-job hit and a poisoned payload all return
  the direct bytes.
2 preview reuse: the repack of one attempt renders no previews; packed products are unchanged.
3 nphi: full settings default to 16, and reduced grids generate more rays at 64 than at 32.
4 kernel.cu production configurations preprocess; r17 flags remain reachable and parse.
5 pipeline.py --persistent --workers auto --gpu-active auto hands the real runner parser its work-root,
  geometry-cache, keep-geometry and column-cache arguments and the r17 environment.
7 stage1 wiring: cuda S2 NVRTC options/keys, env 0 override, separate memo, fl_project options.
"""

from sosfuse2.solve.solver_settings import SolverSettings
from sosfuse2.backends.transport_settings import Device, Diagnostics, Mlx, Transport
from sosfuse2.solve import endpoint_cells
from sosfuse2.solve.bundle_columns import end_columns
from sosfuse2.foundation import paths
import itertools
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from sosfuse2.checks.numerical_checks import assert_equivalent

HERE = paths.PKG  # the package directory (kernel, configs, assets)
from sosfuse2.precompute import column_cache
from sosfuse2.solve import source_solver
from sosfuse2.foundation import paths
from sosfuse2.atmosphere import stratosphere


def phase_events(text):
    out = []
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get('phase') == 'column_cache':
            out.append(event)
    return out


class ColumnCacheFirstUse(unittest.TestCase):
    """The bytes the solver receives, not only the cache bookkeeping."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='r17-colcache-'))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        from sosfuse2.checks.testkit import sun_scope

        self.old = sun_scope()
        rng = np.random.default_rng(23)
        d = rng.normal(size=(200, 3))
        d /= np.linalg.norm(d, axis=1)[:, None]
        self.arrays = dict(
            starts=np.array([[0, 0, 6371.1], [0, 0, 6381.0], [0, 0, 6401.0]]),
            dirs=d,
            cell_off=np.array([0, 70, 120, 200], dtype='i8'),
        )
        self.c = dict(strato_profile=stratosphere.profile_config({}), strato_old=self.old)

    def columns(self, job, cache=True):
        """Fresh Bundle each call (its memo would otherwise answer); the production method end to end."""
        bundle = SimpleNamespace(rays=200, cells=3, arrays=dict(self.arrays))
        from sosfuse2.atmosphere.column_settings import ColumnSettings
        from sosfuse2.precompute.preparation_settings import Preparation

        root = str(self.tmp / 'columns') if cache else None
        preparation = Preparation(column_workers=1, column_cache=root, table_cache=root, job_root=self.tmp / job if job else None)
        self.old.columns = ColumnSettings(strato_walk='nodes')
        self.old.table_cache = preparation.table_cache
        self.c.update(columns=self.old.columns, preparation=preparation)
        stdout = io.StringIO()
        with (
            contextlib.redirect_stdout(stdout),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter('always')
            out = end_columns(SimpleNamespace(host=np.asarray, xp=np), bundle, self.c, 'strato')
        events = phase_events(stdout.getvalue())
        self.assertEqual(len(events), 1, stdout.getvalue())
        return np.asarray(out), events[0], [str(w.message) for w in caught]

    def test_final_bytes_hit_miss_mismatch(self):
        with patch.dict(os.environ, {}, clear=False):
            for k in ('SOSFUSE2_COLUMN_CACHE', 'SOSFUSE2_COLUMN_CACHE_JOB'):
                os.environ.pop(k, None)
            direct, event, _ = self.columns(None, cache=False)
            self.assertEqual((event['result'], event['verify']), ('disabled', None))
            same = lambda a: assert_equivalent(a, direct)
            # Miss: publish, reload and compare once in job A.
            out, event, _ = self.columns('jobA')
            same(out)
            self.assertEqual((event['result'], event['verify'], event['reason']), ('miss', 'reload_compare', None))
            key = event['key']
            files = list((self.tmp / 'columns').glob(key + '*.npy'))
            self.assertEqual(len(files), 1)
            # Same job: marker says match, no second calculation.
            with patch.object(column_cache, 'direct', wraps=column_cache.direct) as built:
                out, event, _ = self.columns('jobA')
            same(out)
            self.assertEqual((event['result'], event['verify']), ('hit', 'compare_skip'))
            self.assertEqual(built.call_count, 0)
            # New job: one direct comparison.
            out, event, _ = self.columns('jobB')
            same(out)
            self.assertEqual((event['result'], event['verify'], event['reason']), ('hit', 'first_compare', None))
            # Poisoned payload with a consistent checksum: the direct bytes win, the job disables it.
            poisoned = np.load(files[0]) * np.float32(1.001)
            np.save(files[0], poisoned, allow_pickle=False)
            files[0].with_suffix('.sha256').write_text(hashlib.sha256(files[0].read_bytes()).hexdigest())
            out, event, messages = self.columns('jobC')
            same(out)
            self.assertEqual(
                (event['result'], event['verify'], event['reason']),
                ('invalid', 'first_compare', 'E_COLUMN_CACHE_MISMATCH'),
            )
            self.assertTrue(any('E_COLUMN_CACHE_MISMATCH' in m for m in messages))
            out, event, _ = self.columns('jobC')
            same(out)
            self.assertEqual(
                (event['result'], event['verify'], event['reason']), ('disabled', 'disabled', 'E_COLUMN_CACHE_MISMATCH')
            )
            # Job A's match marker belongs to the old payload SHA only.
            out, event, _ = self.columns('jobA')
            same(out)
            self.assertEqual((event['result'], event['verify']), ('invalid', 'first_compare'))
            # Without a job the previous production behaviour stays: the file is trusted as before.
            out, event, _ = self.columns(None)
            self.assertEqual(out.tobytes(), poisoned.tobytes())
            self.assertEqual((event['result'], event['verify']), ('hit', None))
            # Markers stay in the job folders, never in the shared cache folder.
            self.assertEqual(
                sorted(p.parent.parent.name for p in self.tmp.glob('*/.column_cache_checks/*.json')),
                ['jobA', 'jobA', 'jobB', 'jobC'],
            )
            self.assertFalse(list((self.tmp / 'columns').glob('*.json')))


class PreviewReuse(unittest.TestCase):
    def test_repack_renders_once_same_products(self):
        spec = importlib.util.spec_from_file_location('r17_pack_state', paths.PKG / 'outputs/pack_state.py')
        pm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pm)
        tmp = Path(tempfile.mkdtemp(prefix='r17-preview-'))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        rng = np.random.default_rng(3)
        table = dict(
            radiance=rng.uniform(0.1, 1.0, (2, 4, 6, 1)).astype('f4'),
            wavelength_nm=np.array([550.0], 'f4'),
            solar_elevation_deg=np.array([-3.0, -6.0], 'f4'),
        )
        results = {}
        for label, reuse in (('before', False), ('after', True)):
            out = tmp / label / 'state'
            out.mkdir(parents=True)
            np.savez(out / 'table.npz', **table)
            from sosfuse2.atmosphere.components import physics, optics_state

            (out / 'meta.json').write_text(
                json.dumps(dict(complete=True, record_format='v4', physics=physics(), optics_state=optics_state({})))
            )
            with patch.object(pm, 'previews', wraps=pm.previews) as rendered:
                pm.pack_state(out, tmp / label / 'pack', 'gzip')
                pm.pack_state(out, tmp / label / 'pack', 'gzip', reuse_previews=reuse)  # jobs.run_state repack
            members = {}
            with tarfile.open(tmp / label / 'pack' / 'state.tar.gz') as tar:
                for m in tar.getmembers():
                    members[m.name] = tar.extractfile(m).read()
            meta = json.loads(members.pop('meta.json'))
            meta.pop('peak_rss_bytes')
            results[label] = (rendered.call_count, members, meta)
        self.assertEqual((results['before'][0], results['after'][0]), (2, 1))
        self.assertEqual(sorted(results['after'][1]), ['preview_m03.png', 'preview_m06.png', 'table.npz'])
        self.assertEqual(results['before'][1:], results['after'][1:])
        with self.assertRaisesRegex(TypeError, 'positional'):
            pm.pack_state(out, tmp / 'x', 'gzip', None, True)  # keyword-only: no silent positional reuse


class Nphi(unittest.TestCase):
    def test_full_default_16_and_reduced_64_generates_more_rays_than_32(self):
        from sosfuse2.jobs import run_state as rv
        from sosfuse2.asset_tools.strato_states import build

        # The full engine grid starts with 64 azimuths. The grid hook in solve/build.py uses the configured nphi.
        from sosfuse2.solve.engine import preset_grid
        self.assertEqual(preset_grid('full')[2:], (12, 64, 12))
        tmp = Path(tempfile.mkdtemp(prefix='r17-nphi-'))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith('SOSFUSE2_')}
        # This test clears tuning flags, but still needs its isolated synthetic O4 cache.
        env['SOSFUSE2_WORK_ROOT'] = str(paths.work_root())
        env['SOSFUSE2_OFFLINE'] = '1'
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(rv.settings_for(SimpleNamespace(reduced=False, settings_json=None))['nphi'], 16)
            explicit = tmp / 'phi64.json'
            explicit.write_text(json.dumps(dict(nphi=64)))
            self.assertEqual(rv.settings_for(SimpleNamespace(reduced=False, settings_json=explicit))['nphi'], 64)
            rays = {}
            for nphi in (32, 64):
                path = tmp / f'reduced{nphi}.json'
                path.write_text(json.dumps(dict(nphi=nphi)))
                cfg = rv.settings_for(SimpleNamespace(reduced=True, settings_json=path))
                s, scope = rv.create_configured(
                    tmp / f'prepare{nphi}', cfg, np.array([550.0]), 'numpy', build()['states'][1]
                )
                g = endpoint_cells.TransientGeometry(s, scope)
                g.cell(0)
                self.assertEqual(s.geo.cfg['nphi'], nphi)
                rays[nphi] = g.stats['rays']
        self.assertGreater(rays[64], rays[32])
        self.assertGreater(rays[32], 0)


# Production flag sets: C3 (+automatic STRATO), C3_nostrato,
# C3 with the automatic TROPO_MIE/AEROSOL_2L, and none.
SPECS = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0), (1, 2, 0), (0, 2, 0))  # precompile.py SPECS


def flag_sets():
    c3 = json.loads((HERE / 'backends/configs/C3.json').read_text())['kernel_flags']
    off = json.loads((HERE / 'backends/configs/C3_nostrato.json').read_text())['kernel_flags']
    return dict(
        c3=c3 + ['STRATO'],
        c3_nostrato=off,
        c3_tropo=c3 + ['STRATO', 'TROPO_MIE', 'AEROSOL_2L'],
        none=[],
    )


def cases():
    from sosfuse2.backends.flags import resolve_config

    for name, flags in flag_sets().items():
        for W in (1, 15):
            effective = resolve_config(flags, W=W).defines
            for spec in SPECS:
                base = (
                    [f'-DFW={W}']
                    + [f'-D{f}' for f in effective]
                    + [f'-DK_FIRST={spec[0]}', f'-DK_PHASE={spec[1]}', f'-DK_BOUNDARY={spec[2]}']
                )
                yield f'{name}/W{W}/{spec}', base
                if spec == (1, 0, 0):
                    yield f'{name}/W{W}/{spec}/raylimit', base + ['-DLAUNCH_RAY_LIMIT']


def token_digest(kernel, jobs=8):
    from concurrent.futures import ThreadPoolExecutor

    def one(case):
        label, defines = case
        text = subprocess.check_output(
            ['clang++', '-E', '-P', '-x', 'c++', *defines, str(kernel)], text=True, stderr=subprocess.PIPE
        )
        return label, hashlib.sha256('\n'.join(re.findall(r'\w+|[^\s]', text)).encode()).hexdigest()

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = dict(pool.map(one, list(cases())))
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(), rows


@unittest.skipIf(shutil.which('clang++') is None, 'clang++ required for lexical preprocessing')
class KernelFlagsParse(unittest.TestCase):
    def test_production_and_new_flags_parse(self):
        from sosfuse2.checks import testkit

        stub = Path(tempfile.mkdtemp(prefix='r17-stub-'))
        self.addCleanup(shutil.rmtree, stub, ignore_errors=True)
        kernel = testkit.write_kernel(stub)
        _, rows = token_digest(kernel)
        self.assertEqual(len(rows), 56)  # four physical sets x FW1/FW15 x six roles + ray-limit
        # Host C++ must declare every CUDA builtin visible during template
        # parsing, including methods discarded by a selected transport policy.
        from sosfuse2.tests.cuda_host import STUB

        (stub / 'stub.h').write_text(STUB)
        failures = []
        for label, base in cases():
            plain = subprocess.check_output(
                ['clang++', '-E', '-P', '-x', 'c++', *base, str(kernel)], text=True
            )
            fast = subprocess.check_output(
                ['clang++', '-E', '-P', '-x', 'c++', *base, '-DSOSFUSE2_FASTMATH',
                 str(kernel)], text=True
            )
            self.assertNotEqual(fast, plain, label)
            for mode in ([], ['-DSOSFUSE2_FASTMATH']):
                result = subprocess.run(
                    [
                        'clang++', '-std=c++17', '-ffp-contract=off', '-fsyntax-only',
                        '-x', 'c++', '-include', str(stub / 'stub.h'),
                        *base, *mode, str(kernel),
                    ],
                    capture_output=True,
                    text=True,
                )
                if result.returncode:
                    failures.append((label, mode, result.stderr))
        self.assertEqual(failures, [], failures)


class FakeRawKernel:
    """Records what source_solver.Kernel hands NVRTC; compiles nothing."""

    made = []

    def __init__(self, code, name, options=(), backend=None):
        self.code, self.name, self.options, self.backend = code, name, tuple(options), backend
        self.attributes = dict(num_regs=0)
        FakeRawKernel.made.append(self)

    def compile(self):
        pass


class Stage1Wiring(unittest.TestCase):
    """Default CUDA profile S2 (FMAD+FASTMATH) -> NVRTC options and stage1 keys, env 0 override,
    separate memo entries, identical fl_project options. Fake RawKernel; no CUDA."""

    def kernel(self, profile_name, **overrides):
        flags = sorted(set(json.loads((HERE / 'backends/configs/C3.json').read_text())['kernel_flags']) | {'STRATO'})
        k = source_solver.Kernel(
            1, backend='numpy', block_size=256, device=Device(profile=profile_name),
            transport=Transport(flags=tuple(flags), **overrides),
            mlx=Mlx(), diagnostics=Diagnostics(),
        )
        props = dict(sharedMemPerBlockOptin=1 << 20, sharedMemPerBlock=49152, multiProcessorCount=68)
        k.xp = SimpleNamespace(
            RawKernel=FakeRawKernel,
            cuda=SimpleNamespace(
                runtime=SimpleNamespace(getDevice=lambda: 0, getDeviceProperties=lambda device: props)
            ),
        )
        return k

    def test_cuda_s2_options_keys_override_fl_project(self):
        exact = ('--fmad=false', '--prec-div=true', '--prec-sqrt=true')
        s2 = ('--fmad=true', '--prec-div=false', '--prec-sqrt=false')
        grid = lambda k: (('PROFILE_N', k.profile_n), ('TOP_KM', 80.0), ('PROFILE_STEP', k.profile_step_km),
                          ('AIR_END_KM', 80.0), ('LOWER_END_KM', 80.0))
        base = lambda k: (
            tuple(k.flags), 15, 15, 0, 0, 0, ('L', k.L), *grid(k),
            ('-DFAST_WAVE_STRIDE=16', '-DFAST_BATCH=12', '-DFAST_WARM'),
        )
        # split profile: the exact pre-r17 options and key.
        split = self.kernel('split')
        raw_split = split.raw_kernel(15, 0, 0, 0)
        self.assertEqual(raw_split.options[1:4], exact)
        self.assertEqual([o for o in raw_split.options if o.startswith('-DSOSFUSE2_')], ['-DSOSFUSE2_DETERMINISTIC=0'])
        self.assertEqual(list(split.raw), [base(split)])
        # cuda profile, env unset: S2 from backends/configs/devices.json stage1_defaults.
        cuda = self.kernel('cuda')
        raw_s2 = cuda.raw_kernel(15, 0, 0, 0)
        self.assertEqual(raw_s2.options[1:4], s2)
        self.assertIn('-DSOSFUSE2_FASTMATH', raw_s2.options)
        self.assertNotIn('-DSOSFUSE2_FMAD', raw_s2.options)  # FMAD is the --fmad option only
        self.assertEqual(set(raw_s2.options) - set(raw_split.options), set(s2) | {'-DSOSFUSE2_FASTMATH'})
        attrs = cuda.attributes[str(15)]
        self.assertEqual((attrs['implicit_fma'], attrs['stage1']), (True, ['FMAD', 'FASTMATH']))
        # Explicit 0 overrides the profile: exact options, the plain key, a separate memo entry.
        off = self.kernel('cuda', fmad=False, fastmath=False)
        off.raw, off.attributes = cuda.raw, cuda.attributes
        raw_off = off.raw_kernel(15, 0, 0, 0)
        self.assertEqual(cuda.attributes['15']['stage1'], [])
        self.assertFalse(cuda.attributes['15']['implicit_fma'])
        self.assertEqual(raw_off.options, raw_split.options)
        self.assertEqual(set(cuda.raw), {(base(cuda), ('FMAD', 'FASTMATH')), base(cuda)})
        self.assertIsNot(cuda.raw[base(cuda)], cuda.raw[(base(cuda), ('FMAD', 'FASTMATH'))])
        count = len(FakeRawKernel.made)
        self.assertIs(cuda.raw_kernel(15, 0, 0, 0), raw_s2)
        self.assertEqual(len(FakeRawKernel.made), count)
        self.assertIs(cuda.attributes['15'], attrs)
        # fl_project: the ray-range first-light key and exactly its options, for S2 and for the override.
        # The layout defines are part of the key, so the programs with and without the angular table stay apart.
        for (kernel, stage1), table in itertools.product(((cuda, ('FMAD', 'FASTMATH')), (off, ())), (False, True)):
            first = kernel.raw_kernel(15, 1, 0, 0, ray_limit=True, hg_table=table)
            project = kernel.fl_project_kernel(15, 0, hg_table=table)
            fast_first = ('-DFAST_WAVE_STRIDE=16', '-DFAST_BATCH=12', '-DFAST_FIRST')
            fast_first += ('-DHG_ANGLE_BINS=64', '-DFAST_THREADS=128') if table else ()
            key = (tuple(cuda.flags), 15, 15, 1, 0, 0, ('L', cuda.L), *grid(cuda), fast_first, 'LAUNCH_RAY_LIMIT')
            key = (key, stage1) if stage1 else key
            self.assertIs(cuda.raw[key], first)
            self.assertIs(cuda.raw[key + ('fl_project',)], project)
            self.assertEqual((project.name, project.options, project.code), ('fl_project', first.options, first.code))
            self.assertIn('-DLAUNCH_RAY_LIMIT', first.options)
            self.assertEqual(first.options[1:4], s2 if stage1 else exact)

        with self.assertRaisesRegex(ValueError, 'E_STAGE1_FLAG'):
            SolverSettings.from_environment({'SOSFUSE2_FASTMATH': 'on'}).transport


RECORDER = '''import json, os, sys
from pathlib import Path
sys.path.insert(0, {src!r})
from sosfuse2.jobs import run_state as rv
def record(a, environ):
    keys = ('SOSFUSE2_COLUMN_CACHE', 'SOSFUSE2_COLUMN_CACHE_JOB', 'SOSFUSE2_STATE_ID', 'SOSFUSE2_FMAD',
            'SOSFUSE2_STRATO_HOST_COMPONENT_RADIUS', 'SOSFUSE2_STRATO_ASYNC', 'SOSFUSE2_COLUMN_WORKERS')
    doc = dict(argv=sys.argv[1:], work_root=str(a.work_root), geometry_cache=str(a.geometry_cache),
               keep_geometry=a.keep_geometry, column_cache=str(a.column_cache), env={{k: environ.get(k) for k in keys}},
               fmad=a.solver.transport.fmad, column_workers=a.solver.preparation.column_workers,
               sources=json.loads(os.environ['SOS_RUN_SOURCES'])['sources'],
               persistent=bool(os.environ.get('SOS_PERSISTENT_ROOT')), persistent_key=bool(os.environ.get('SOS_PERSISTENT_KEY')))
    (Path(os.environ['R17_SEAM_OUT'])/(a.id+'.json')).write_text(json.dumps(doc))
rv.run = record
rv.main()
'''


class PipelineRunnerSeam(unittest.TestCase):
    def test_persistent_auto_passes_runner_arguments(self):
        from sosfuse2.asset_tools.strato_states import build
        from sosfuse2.checks import testkit

        with testkit.socket_root('sos-persistent-'):  # length probe: the pipeline binds <TMPDIR>/sos-persistent-*/socket
            pass

        tmp = Path(tempfile.mkdtemp(prefix='r17-seam-')).resolve()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        states = []
        for i in range(2):
            s = copy.deepcopy(build()['states'][1])
            s['id'] = f'R{i}'
            states.append(s)
        (tmp / 'states.json').write_text(json.dumps(dict(states=states)))
        (tmp / 'runner.py').write_text(RECORDER.format(src=str(paths.SRC)))
        (tmp / 'calls').mkdir()
        env = paths.child_env(
            {k: v for k, v in os.environ.items() if not k.startswith(('SOSFUSE2_', 'SOS_PERSISTENT', 'STRATO_ATTACH'))}
        )
        env.update(
            R17_SEAM_OUT=str(tmp / 'calls'),
            SOSFUSE2_FMAD='1',
            SOSFUSE2_STRATO_HOST_COMPONENT_RADIUS='0',
            PYTHONDONTWRITEBYTECODE='1',
        )
        work, geometry, columns = tmp / 'work', tmp / 'geometry', tmp / 'columns'
        cmd = [
            *paths.module_command('jobs.pipeline'),
            '--states',
            str(tmp / 'states.json'),
            '--ids',
            'R0,R1',
            '--work-root',
            str(work),
            '--geometry-cache',
            str(geometry),
            '--column-cache',
            str(columns),
            '--keep-geometry',
            '--persistent',
            '--workers',
            'auto',
            '--gpu-active',
            'auto',
            '--backend',
            'numpy',
            '--reduced',
            '--gpu-lock',
            str(tmp / 'gpu.lock'),
            '--runner',
            str(tmp / 'runner.py'),
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
        summary = json.loads((work / 'pipeline_summary.json').read_text())
        self.assertEqual(proc.returncode, 0, (proc.stdout[-2000:], proc.stderr[-2000:], summary))
        self.assertTrue(summary['persistent'] and summary['complete'])
        for i in range(2):
            doc = json.loads((tmp / 'calls' / f'R{i}.json').read_text())
            argv = doc['argv']
            # pipeline.py: --threads 1, the column pool keeps cpu_budget() // states prepared at once (pipeline.prep_workers).
            from sosfuse2.jobs.queue_capacity import cpu_budget

            columns_expected = max(1, cpu_budget() // summary['workers'])
            for flag, value in (('--work-root', work), ('--geometry-cache', geometry), ('--column-cache', columns)):
                self.assertEqual(argv[argv.index(flag) + 1], str(value.resolve()), flag)
            self.assertIn('--keep-geometry', argv)
            self.assertEqual(
                (doc['work_root'], doc['geometry_cache'], doc['keep_geometry'], doc['column_cache']),
                (str(work.resolve()), str(geometry.resolve()), True, str(columns.resolve())),
            )
            self.assertEqual(
                doc['env'],
                dict(
                    SOSFUSE2_COLUMN_CACHE=str(columns.resolve()),
                    SOSFUSE2_COLUMN_CACHE_JOB=str(work.resolve()),
                    SOSFUSE2_STATE_ID=f'R{i}',
                    SOSFUSE2_FMAD=None,
                    SOSFUSE2_STRATO_HOST_COMPONENT_RADIUS='0',
                    SOSFUSE2_STRATO_ASYNC=None,
                    SOSFUSE2_COLUMN_WORKERS=None,
                ),
            )
            self.assertEqual((doc['fmad'], doc['column_workers']), (True, columns_expected))
            self.assertEqual([doc['sources'][k] for k in ('fmad', 'column_workers', 'threads', 'group')],
                             ['environment', 'derived', 'default', 'default'])
            self.assertTrue(doc['persistent'] and doc['persistent_key'])


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--print-main-digest':
        # Maintenance: digest of a given kernel.cu (e.g. a previously assembled source).
        print(token_digest(Path(sys.argv[2]))[0])
        raise SystemExit(0)
    unittest.main(verbosity=2)
