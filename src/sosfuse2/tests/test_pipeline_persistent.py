"""Five integration cases; PERSISTENT_TEST_BACKEND and PERSISTENT_TEST_DEADLINE select execution.
Run with a NumPy/Pillow Python: python -B -m sosfuse2.tests.test_pipeline_persistent
"""

from sosfuse2.solve.solver_settings import SolverSettings
from sosfuse2.foundation import paths, run_file
import copy
import json
import os
import signal
import shutil
import subprocess
import sys
import time
import unittest

HERE = paths.PKG  # the package directory (kernel, configs, assets)
if __name__ == '__main__':
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[key] = '1'
import numpy as np
from sosfuse2.checks.numerical_checks import assert_equivalent
from sosfuse2.checks import testkit
from sosfuse2.asset_tools.strato_states import build
from sosfuse2.jobs.queue_capacity import cpu_budget

TAUS = (0.003, 0.004, 0.005, 0.006)
BACKEND = os.environ.get('PERSISTENT_TEST_BACKEND', 'numpy')


def child_environment():
    if BACKEND not in ('numpy', 'cupy'):
        raise ValueError('E_TEST_BACKEND')
    env = paths.child_env()  # child pipelines import sosfuse2 in-tree too
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        env[key] = '1'
    return env


def execution_values(**extra):
    """The values of the caller (PERSISTENT_TEST_EXECUTION, a run file) with the kernels of C3 on CUDA."""
    values = dict(run_file.load(os.environ.get('PERSISTENT_TEST_EXECUTION')).execution)
    if BACKEND == 'cupy':
        config = json.loads((HERE / 'backends/configs/C3.json').read_text())
        values.update(kernel_flags=config['kernel_flags'], block_size=config['block_size'])
    return dict(values, **extra)


def interleave_env():
    """Allow multiple states to run for the scheduler interleaving check when GPU memory is limited."""
    from sosfuse2.backends import device_profile


    device = device_profile.smi_device_name(os.environ.get('CUDA_VISIBLE_DEVICES')) if BACKEND == 'cupy' else None
    if device is None and BACKEND == 'cupy':
        import cupy

        device = device_profile.cuda_device_name(cupy)
    name = device_profile.select(device, SolverSettings.resolve(execution_values(), os.environ).device)[0]
    return {'ksplit': 0} if name == 'split' else {}


def settings_args(path, extra):
    """C3 kernels are specialized for 15 wavelengths; the reduced default has one."""
    grid = dict(wavelengths=15, wavelengths_nm=(360 + (np.arange(15) + 0.5) * 470 / 15).tolist())
    document = dict(run_file=1, settings=grid if BACKEND == 'cupy' else {}, execution=execution_values(**extra))
    path.write_text(json.dumps(document))
    return ['--settings-json', str(path)]


def convergence(stats):
    chunks = stats if isinstance(stats, list) else [stats]
    assert chunks
    for chunk in chunks:
        assert chunk['converged'] and all(chunk['converged'])
    return [(chunk['tolerance'], chunk['converged']) for chunk in chunks]


def test_cuda_single_ray_and_service_bundle(tmp_path):
    import pytest

    cp = pytest.importorskip('cupy', reason='CuPy is unavailable')
    if not cp.is_available():
        pytest.skip('CUDA device is unavailable')

    from sosfuse2.backends.sh_layout import source_size
    from sosfuse2.jobs import pipeline_payload, pipeline_tables
    from sosfuse2.outputs import radiance_table as rt
    from sosfuse2.solve.bundle_queries import evaluate_query
    from sosfuse2.solve.source_solver import Kernel
    from sosfuse2.tests.solver_fixture import small_solver

    s, _ = small_solver(tmp_path, wavelengths=np.linspace(450., 650., 15), settings=SolverSettings())
    # One direction per solar elevation makes batch=1 a sequence of single-ray launches.
    hs = np.linspace(-6., 2., len(s.goff))
    el, az = [32.], [47.]
    prepared = pipeline_tables.prepare_tables(s, hs, el, az, group=32, batch=len(hs))
    host = s.kernel
    s.kernel = Kernel(1, host.height, host.g, 'cupy', transport=host.transport_settings, L=host.L, domain=host.domain,
                      device=host.device_settings, mlx=host.mlx, diagnostics=host.diagnostics)
    pipeline_payload.install_constants(s.kernel, s, {nq: c for (_, nq), c in host.constants.items()})
    source = np.zeros((s.geo.ns, source_size(s), s.W), 'f4')
    source[:, :3] = .01
    source[:, 10] = .03
    source[:, 10 + s.kernel.K - 1] = .001
    field = cp.asarray(source)
    s.export_first_order = True
    single, _ = rt.make_table(s, source, hs, el, az, group=1, batch=1, log=lambda _: None)
    first = s.first_order_table.copy()
    service = pipeline_tables.replay_tables(s, prepared, pipeline_tables.evaluate_tables(s, field, prepared, paired=True))
    assert np.any(first > 0) and np.any(single > first)
    assert_equivalent(s.first_order_table, first, rtol=1e-5)
    assert_equivalent(service, single, rtol=1e-5)

    batch, = prepared['batches']
    bundle = pipeline_payload.promote_bundle(batch['bundle'], cp)
    monitor = evaluate_query(s, batch['flat'], field, False, 32, bundle, table_query=False)
    interleaved = np.zeros((*source.shape[:2], 2 * s.W), 'f4')
    interleaved[..., ::2] = source
    for raw, values in zip(batch['flat'], monitor, strict=True):
        reference = s.kernel.transport(raw, s, interleaved)[:, :, 0].astype('f4')
        assert_equivalent(values, reference, rtol=1e-5)


def test_field_reserve_reaches_chunk_metadata(tmp_path):
    from sosfuse2.atmosphere import density

    with testkit.socket_root('sos-persistent-'):
        pass
    density.asset_path()
    env = paths.child_env()
    env.update(SOSFUSE2_FIELD_RESERVE='18', SOSFUSE2_FIELD_RESERVE_MIN='1')
    args = ['--states', paths.ASSETS / 'states_v1_usstd.json', '--ids', 'clear_01']
    args += ['--work-root', tmp_path, '--gpu-lock', tmp_path / 'gpu.lock']
    args += ['--backend', 'numpy', '--reduced', '--persistent', '--gpu-active', '1', '--workers', '1']
    cmd = paths.module_command('jobs.pipeline', *args)
    with subprocess.Popen(cmd, env=env) as proc:
        try:
            code = proc.wait(timeout=float(os.environ.get('PERSISTENT_TEST_DEADLINE', '2400')))
        except BaseException:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise
    if code:
        raise subprocess.CalledProcessError(code, cmd)
    events = PersistentTests.events(next((tmp_path / 'logs').glob('*/GPU_SERVICE.log')))
    (acquired,) = [e for e in events if e['id'] == 'clear_01' and e['phase'] == 'gpu_acquired']
    (timing,) = json.loads((tmp_path / 'out/clear_01/meta.json').read_text())['timings']
    assert timing['field_reserve'] == acquired['field_reserve']
    assert timing['field_reserve']['reason'] == 'requested_fits'
    assert timing['field_reserve']['effective'] == 18


class PersistentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with testkit.socket_root('sos-persistent-'):  # length probe: the pipeline binds <TMPDIR>/sos-persistent-*/socket
            pass
        cls.root = testkit.scratch('persistent-tests')
        if os.environ.get('SOSFUSE2_KEEP_TEST_OUTPUT') != '1':  # runs even if setUpClass fails later
            cls.addClassCleanup(shutil.rmtree, cls.root, ignore_errors=True)
        cls.states = cls.root / 'states.json'
        states = []
        for i in range(4):
            s = copy.deepcopy(build()['states'][1])
            s['id'] = 'P' + str(i)
            s['parameters']['stratosphere_tau550'] = TAUS[i]
            states.append(s)
        from sosfuse2.atmosphere import density

        density.build(states[0])  # a missing IPRT input stops here as E_IPRT_OFFLINE, not as a queue child's exit code
        cls.states.write_text(json.dumps(dict(states=states)))
        cls.run_queue('baseline', 4, persistent=False)
        cls.run_queue('pair', 2)

    @classmethod
    def command(cls, label, count, persistent=True, extra=None):
        return [
            *paths.module_command('jobs.pipeline'),
            '--states',
            str(cls.states),
            '--ids',
            ','.join('P' + str(i) for i in range(count)),
            '--work-root',
            str(cls.root / label),
            # never more workers than the host's CPU budget: a 2-core CI runner refuses 4 (E_PIPELINE_CPU_BUDGET)
            '--workers',
            str(min(count, cpu_budget())),
            '--threads',
            '1',
            '--backend',
            BACKEND,
            '--reduced',
            '--geometry-cache',
            str(cls.root / 'geometry'),
            '--gpu-lock',
            str(cls.root / 'gpu.lock'),
            *settings_args(cls.root / f'{label}.run.json', extra or {}),
            *(['--group', '1', '--batch', '1'] if BACKEND == 'cupy' and not persistent else []),
            *(['--persistent', '--gpu-active', '2'] if persistent else []),
        ]

    @classmethod
    def service_events(cls, label):
        logs = sorted((cls.root / label / 'logs').glob('*/GPU_SERVICE.log'))
        return cls.events(logs[-1]) if logs else []

    @classmethod
    def run_queue(cls, label, count, persistent=True, extra=None, *, kill=False, expect_failure=False,
                  delay=0, fail=None):
        command = cls.command(label, count, persistent, extra)
        if delay or fail:
            runner = cls.root / f'{label}.py'
            runner.write_text(f'''import time
from sosfuse2.jobs import pipeline_execution, run_state

prepare = pipeline_execution._prepare_observer

def prepare_observer(s, geometry, options):
    if options.id == {fail!r}:
        raise RuntimeError('E_PERSISTENT_PREPARE_INJECTED')
    prepared, observe = prepare(s, geometry, options)
    def replay(values):
        time.sleep({float(delay)!r})
        return observe(values)
    return prepared, replay

pipeline_execution._prepare_observer = prepare_observer
if __name__ == '__main__':
    run_state.main()
''')
            command.extend(['--runner', str(runner)])
        env = child_environment()
        start = time.monotonic()
        with (cls.root / (label + '.log')).open('w') as log:
            proc = subprocess.Popen(
                command,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                if kill:
                    while time.monotonic() - start < 50:
                        events = cls.service_events(label)
                        hit = next((e for e in events if e['phase'] == 'gpu_piece_start'), None)
                        if hit:
                            os.kill(hit['pid'], signal.SIGKILL)
                            break
                        if proc.poll() is not None:
                            raise AssertionError('service ended before death injection')
                        time.sleep(0.05)
                    else:
                        raise AssertionError('no GPU work before death injection deadline')
                code = proc.wait(
                    timeout=max(
                        0.01, float(os.environ.get('PERSISTENT_TEST_DEADLINE', '2400')) - (time.monotonic() - start)
                    )
                )
            except BaseException:
                # Controller TERM cleans its independently grouped children/service.
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise
        path = cls.root / label / 'pipeline_summary.json'
        if not path.is_file():
            # Keep the reason: the scratch root is removed by the class cleanup, so report the exit code and the log tail.
            tail = (cls.root / (label + '.log')).read_text(errors='replace').splitlines()[-60:]
            raise AssertionError(
                f'{label}: queue exited with code {code} and wrote no pipeline_summary.json; log tail:\n'
                + '\n'.join(tail)
            )
        summary = json.loads(path.read_text())
        if code and not expect_failure:
            # The summary carries only E_PERSISTENT_STATE. Surface the service's
            # actual failure before class cleanup removes the per-state logs.
            errors = [
                (e.get('id'), e.get('phase'), e['reason'], e.get('detail'))
                for e in cls.service_events(label) if 'reason' in e
            ]
            raise AssertionError((label, code, errors[-8:], summary, str(cls.root)))
        return code, summary

    @staticmethod
    def events(path):
        result = []
        for line in path.read_text(errors='replace').splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and event.get('event') == 'PHASE':
                result.append(event)
        return result

    def arrays(self, label, i):
        root = self.root / label
        with (
            np.load(root / 'out' / f'P{i}' / 'table.npz') as table,
            np.load(root / 'tmp' / f'P{i}' / 'source.npz') as source,
        ):
            return table['radiance'], source['source']

    def equal_state(self, label, i, base='baseline'):
        for actual, expected in zip(self.arrays(label, i), self.arrays(base, i)):
            self.assertEqual((actual.shape, actual.dtype), (expected.shape, expected.dtype))
            assert_equivalent(actual, expected, rtol=1e-5)
        actual = json.loads((self.root / label / 'out' / f'P{i}' / 'meta.json').read_text())
        expected = json.loads((self.root / base / 'out' / f'P{i}' / 'meta.json').read_text())
        self.assertEqual(convergence(actual['source_solve']), convergence(expected['source_solve']))

    def test_1_parity(self):
        for i in range(2):
            self.equal_state('pair', i)

    def test_2_no_state_mixing(self):
        self.assertNotEqual(self.arrays('baseline', 0)[0].tobytes(), self.arrays('baseline', 1)[0].tobytes())
        for i in range(2):
            assert_equivalent(self.arrays('pair', i)[0], self.arrays('baseline', i)[0], rtol=1e-5)
            self.assertNotEqual(self.arrays('pair', i)[0].tobytes(), self.arrays('baseline', 1 - i)[0].tobytes())

    def test_3_prepare_failure(self):
        code, summary = self.run_queue(
            'prepare-failure', 2, fail='P0', expect_failure=True
        )
        self.assertNotEqual(code, 0)
        rows = {r['id']: r for r in summary['states']}
        self.assertEqual(rows['P0']['status'], 'failed')
        self.assertTrue(rows['P0']['reason'].startswith('E_'))
        self.assertEqual(rows['P1']['status'], 'succeeded')

    def test_4_service_death(self):
        code, summary = self.run_queue(
            'death', 4, kill=True, delay=0.1, expect_failure=True
        )
        self.assertNotEqual(code, 0)
        self.assertTrue(all(r['status'] == 'failed' and r['reason'].startswith('E_') for r in summary['states']))

    def test_5_interleaving(self):
        kernel = interleave_env()
        # Arrays are compared at rtol=1e-5 with a sequential run of the same kernel: KSPLIT=0 and the default KSPLIT=3 differ by ULPs
        # (max rel 7.6e-7).
        base = 'baseline'
        if kernel:
            base = 'baseline_ksplit0'
            self.run_queue(base, 4, persistent=False, extra=kernel)
        self.run_queue(
            'interleaved',
            4,
            delay=os.environ.get('PERSISTENT_TEST_OBSERVER_DELAY', '0.02'),
            extra=kernel,
        )
        for i in range(4):
            self.equal_state('interleaved', i, base)
        events = self.service_events('interleaved')
        pieces = [
            e['id']
            for e in events
            if e['phase'] == 'gpu_piece_start' and e['kind'] in ('first_light', 'sos_iteration', 'table_transport')
        ]
        runs = [s for i, s in enumerate(pieces) if i == 0 or s != pieces[i - 1]]
        self.assertGreater(len(runs), len(set(runs)), 'no return to a previous state')
        if testkit.sky_sos_root() is not None:  # Optional timeline check.
            trace = testkit.sky_sos_optional(
                'scripts', 'sosfuse2_dev', 'pipeline_trace.py'
            )  # Skip if the renderer is absent.
            if trace is not None:
                subprocess.run([sys.executable, '-B', str(trace), str(self.root / 'interleaved')], check=True, timeout=10)
                self.assertTrue((self.root / 'interleaved/timeline.html').is_file())
                print('TIMELINE', self.root / 'interleaved/timeline.html', flush=True)


if __name__ == '__main__':
    unittest.main(verbosity=2, failfast=True)
