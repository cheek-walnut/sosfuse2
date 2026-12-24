"""plan_queue.py against the keys the calculator actually used, and pipeline.py --plan.  CPU only, no CUDA.

Ground truth consists of PHASE events from full-grid runs, together with state and column cache files.
The packed geometry cache and run logs are supplied through SOSFUSE2_TEST_DATA_ROOT or SOSFUSE2_SKY_SOS_ROOT;
the corresponding tests skip when those inputs are absent.

Run with python -B -m pytest -q --pyargs sosfuse2.tests.test_plan_queue
"""

import json
import os
from pathlib import Path
import sys
import unittest

from sosfuse2.solve.solver_settings import SolverSettings
from sosfuse2.foundation import paths, run_file
from sosfuse2.precompute.preparation_settings import Preparation
from sosfuse2.jobs import (
    pipeline_options, plan_commands, plan_queue, plan_report, plan_survey, queue_capacity, queue_inputs, queue_schedule,
)
from sosfuse2.checks import testkit


# Historical full keys are retained on the left; the corresponding source-hash keys are on the right.
COLUMN_KEY_UPDATES = {
    '0b87806d026a4452932b3090886f2fe573a60c29335e638716ae9db4edaade7d': '4d4c67b36f8fccb5ed2eee7a5385aa8e9cb2f42ddb3ea04424cbbb8db1294b91',
    '142edbdacf805123bfff331038d2d7d57e70768d7aa1bb2f5112c22f8ab0663e': 'ae7b42a663f9b9bdf5a30f45fa6ec59f2a4dbe64c3db75eae05c787aba34ad5e',
    '4cbb1fa3fc496f714779ff3da86496a1169e68e3ff152fa0a8590758c349c717': '627ade302b54598075b3a4464492fba2cd2ca2ce3f73a402f4c4d1729931eca1',
    '11d2ea963319dd73b102f68dbb4fb1f672433718b3d63e4c188c2f1f118a995d': 'e4ba847421232453e5fae48b6f30f3b908a45efb1d389ad7b35029ed34dbe3f7',
    'beaef6d7348325485812b2c03766680af224a989366d6dceb9df9ca1d9c94020': 'ff44247a77f1115595bb832fe66249a72e9656b92b85952379f1d6f2f7ccc553',
    'b2bdf15dce7ed85f2aad75aebf52f353cf65299e3201494bf71620eb4e7d35f8': '62858e595ed75be0f77adf04d04e43940e3e0717f390b71d049e15de213df9e2',
}

def probe_context():
    from types import SimpleNamespace
    from sosfuse2.atmosphere.column_settings import ColumnSettings
    from sosfuse2.precompute.preparation_settings import Preparation

    return SimpleNamespace(columns=ColumnSettings(), preparation=Preparation())


# The fields of a small plan that the pipeline reads beside its inputs and GPU lists.
PLAN = dict(version=queue_inputs.PLAN_VERSION, resources=dict(workers=1, pools=dict.fromkeys(run_file.POOLS, 1)))
SURVEY = dict(settings_sha256=run_file.settings_sha({}), column_method='table-v1', sun_method='gl', host_cache=True,
              polarization_model='depolarizing')


# The logged runs used nr20/nphi64; replay that grid with the current geometry identity.
def geometry_signature():
    from types import SimpleNamespace
    from sosfuse2.foundation.top import Domain
    from sosfuse2.precompute.endpoint_identity import identity
    from sosfuse2.rays.shell_segments import grids
    from sosfuse2.solve.configuration import refined_chi

    h, chi = grids(1)
    geo = SimpleNamespace(h=h, chi=refined_chi(chi, .5, None), cfg=dict(nmu=12, nphi=64, path_n=12))
    return 'endpoints_' + identity(SimpleNamespace(geo=geo, ctx=probe_context(), kernel=SimpleNamespace(domain=Domain())))[1]

LUT2 = paths.FIXTURES / 'states_lutv2_strato_usstd.json'
_SKY = testkit.sky_sos_root()
def data_root():
    candidates = [Path(os.environ['SOSFUSE2_TEST_DATA_ROOT'])] if os.environ.get('SOSFUSE2_TEST_DATA_ROOT') else []
    if _SKY is not None:
        candidates += [_SKY] + ([_SKY.parents[1]] if _SKY.parent.name == '.worktrees' else [])
    for root in candidates:
        manifest = root / '.sosfuse2-test-inputs.json'
        if not manifest.is_file():
            continue
        config = json.loads(manifest.read_text()).get('plan_queue')
        if config:
            inputs = {k: root / config[k] for k in ('geometry_cache', 'run_logs', 'cache_root')}
            if not (inputs['geometry_cache'] / geometry_signature() / 'packed/dirs.bin').is_file() or not inputs['run_logs'].is_dir():
                continue
            inputs['cost_profile'] = config['cost_profile']
            if _SKY is not None and config.get('secondary_states') and config.get('secondary_logs'):
                states = _SKY / config['secondary_states']
                logs = root / config['secondary_logs']
                if states.is_file() and logs.is_dir():
                    inputs.update(secondary_states=states, secondary_logs=logs)
            return inputs
    return None


DATA = data_root()
PURPLE = DATA.get('secondary_states') if DATA else None


def logged(paths):
    """state id -> {'main','ground': key prefix, 'lock': attach lock} from the calculator's PHASE events."""
    out = {}
    for path in paths:
        with path.open(errors='replace') as f:
            lines = f.readlines()
        for line in lines:
            i = line.find('{"event"')
            if i < 0:
                continue
            try:
                e = json.loads(line[i:])
            except ValueError:
                continue
            row = out.setdefault(e.get('id'), {})
            if e.get('phase') == 'column_cache' and e.get('kind') == 'strato' and e['rays'] in (9586008, 404496):
                row.setdefault('main' if e['rays'] == 9586008 else 'ground', set()).add(e['key'])
            if e.get('phase') == 'attach_cache' and e.get('lock'):
                row.setdefault('lock', set()).add(e['lock'])
    return {k: v for k, v in out.items() if v}


def run_plan(out, states, **extra):
    a = plan_queue.parser().parse_args(
        ['--states', str(states), '--geometry-cache', str(DATA['geometry_cache']), '--out', str(out)]
        + sum((['--' + k.replace('_', '-'), str(v)] for k, v in extra.items()), [])
    )
    environ = {k: v for k, v in os.environ.items() if k != 'CUDA_VISIBLE_DEVICES'}
    return plan_queue.plan_queue(a, environ)


@unittest.skipIf(DATA is None, 'packed full-grid geometry cache and run logs not found (set SOSFUSE2_TEST_DATA_ROOT)')
class PlanQueueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = testkit.scratch('plan-tests')
        phi64 = cls.root / 'nphi64.json'
        phi64.write_text(json.dumps(dict(nr=20, h_refine="none", nphi=64)))
        cls.lut2 = run_plan(
            cls.root / 'lut2.json',
            LUT2,
            cache_root=DATA['cache_root'],
            cost_profile=DATA['cost_profile'],
            settings_json=phi64,
        )
        cls.cold = run_plan(
            cls.root / 'cold.json',
            LUT2,
            column_cache=cls.root / 'empty_col',
            attach_cache=cls.root / 'empty_att',
            gpus=2,
            workers_per_gpu=2,
            column_workers=2,
            cost_profile=DATA['cost_profile'],
            settings_json=phi64,
        )
        if PURPLE is not None:
            cls.purple = run_plan(
                cls.root / 'purple.json',
                PURPLE,
                column_cache=cls.root / 'empty_col',
                attach_cache=cls.root / 'empty_att',
                settings_json=phi64,
            )
            cls.strato_on = run_plan(
                cls.root / 'strato_on.json',
                PURPLE,
                column_cache=cls.root / 'empty_col',
                attach_cache=cls.root / 'empty_att',
                stratosphere='on',
                settings_json=phi64,
            )

    def keys(self, plan, state_id):
        row = next(r for r in plan['states'] if r['id'] == state_id)
        items = {
            plan['items'][i]['bundle']: plan['items'][i]['key']
            for i in row['items']
            if plan['items'][i]['kind'] == 'column'
        }
        return row, items

    def check_keys_match_calculator(self, plan, logs):
        for geom in plan['geometry']:
            if not geom['complete']:
                self.fail(f'E_TEST_PLAN_GEOMETRY: build the complete cache for {geom["signature"]} in {geom["folder"]}')
        checks = 0
        truth = logged(logs)
        ids = {r['id'] for r in plan['states']}
        if 'COLUMN_CACHE' not in ids:
            truth.pop('COLUMN_CACHE', None)  # The column cache also logs work without a state ID.
        self.assertTrue(truth and set(truth) <= ids)
        for state_id, seen in truth.items():
            row, keys = self.keys(plan, state_id)
            for bundle in ('main', 'ground'):
                if bundle in seen:
                    expected = {old[:16]: new[:16] for old, new in COLUMN_KEY_UPDATES.items()}
                    self.assertEqual({expected[k] for k in seen[bundle]}, {keys[bundle][:16]}, (state_id, bundle))
                    checks += 1
            if 'lock' in seen:
                self.assertEqual(seen['lock'], {row['attach_lock']}, state_id)
                checks += 1
        return checks

    def test_keys_and_groups_match_calculator(self):
        logs = sorted((DATA['run_logs']).glob('*/logs/*.log'))
        self.assertGreater(self.check_keys_match_calculator(self.lut2, logs), 0)
        # Existing historical files remain intact; the new source generation is initially cold.
        columns = [it for it in self.lut2['items'].values() if it['kind'] == 'column']
        self.assertEqual(len(columns), 4)
        old_by_new = {new: old for old, new in COLUMN_KEY_UPDATES.items()}
        for it in columns:
            self.assertFalse(it['hit'])
            self.assertEqual(Path(it['file']).name, it['key'] + '.npy')
            self.assertTrue(Path(it['file']).with_name(old_by_new[it['key']] + '.npy').is_file())
        # Groups: one column group and one attach lock per stratosphere profile; stratosphere-off states in none.
        groups = {grp['label']: set(grp['states']) for grp in self.lut2['groups']['column']}
        rows = {r['id']: r for r in self.lut2['states']}
        self.assertEqual(
            groups,
            {
                'center 21 sigma 3': {i for i in rows if i.startswith('dual_')},
                'center 22 sigma 5': {i for i in rows if i.startswith('B22s5_')},
            },
        )
        self.assertEqual(
            {frozenset(g['states']) for g in self.lut2['groups']['attach']}, set(map(frozenset, groups.values()))
        )
        self.assertTrue(
            all(
                not any(self.lut2['items'][i]['kind'] in ('column', 'attach') for i in rows[i]['items'])
                for i in rows
                if i.startswith('off_')
            )
        )

    def test_purple_keys_and_groups_match_calculator(self):
        if PURPLE is None:
            self.skipTest('research state file is not configured')
        lut2_logs = sorted((DATA['run_logs']).glob('*/logs/*.log'))
        purple_logs = sorted((DATA['secondary_logs']).glob('*/run.raw.log'))
        checks = self.check_keys_match_calculator(self.lut2, lut2_logs)
        checks += self.check_keys_match_calculator(self.purple, purple_logs)
        self.assertGreaterEqual(checks, 40)
        self.assertEqual(
            [set(g['states']) for g in self.purple['groups']['column']],
            [{r['id'] for r in self.purple['states'] if r['id'].startswith('L19s3_')}],
        )

    def test_order_and_pipeline_plan(self):
        plan = self.cold
        rows = {r['id']: r for r in plan['states']}
        reps = [r for r in plan['states'] if r['role'] == 'representative']
        column_owners = {it['owner'] for it in plan['items'].values() if it['kind'] == 'column'}
        self.assertEqual(len(column_owners), 2)  # one per profile
        self.assertTrue(column_owners <= {r['id'] for r in reps})
        firsts = [g['ids'][0] for g in plan['gpus']]
        self.assertEqual(set(firsts), column_owners)  # spread: one representative leads each GPU
        for g in plan['gpus']:
            roles = [rows[i]['role'] for i in g['ids']]
            self.assertEqual(roles, sorted(roles, key=['representative', 'warm', 'member'].index))
            for i in g['ids']:
                self.assertTrue(set(rows[i]['waits_for']) <= {r['id'] for r in reps})
        self.assertEqual(sorted(i for g in plan['gpus'] for i in g['ids']), sorted(rows))
        # Commands carry the planned states per GPU and column workers; the cold wall divides the column items.
        self.assertEqual((plan['resources']['workers'], plan['resources']['column_workers']), (2, 2))
        self.assertTrue(all(' --workers 2 ' in g['command'] and ' --threads 2 ' in g['command'] for g in plan['gpus']))
        self.assertTrue(
            all(
                r['cold_seconds'] < r['cold_cpu_seconds']
                for r in reps
                if any(
                    plan['items'][i]['kind'] == 'column' and plan['items'][i]['owner'] == r['id'] for i in r['items']
                )
            )
        )
        # pipeline.py --plan resolves one GPU list in order.
        path = self.root / 'cold.json'
        resolve = lambda *extra, plan_path=path, states=LUT2: queue_inputs.resolve_plan(
            pipeline_options.parser().parse_args(
                [
                    '--states',
                    str(states),
                    '--plan',
                    str(plan_path),
                    '--settings-json',
                    str(self.root / 'nphi64.json'),
                    *extra,
                ]
            )
        )
        for g in plan['gpus']:
            self.assertEqual(resolve('--plan-gpu', str(g['gpu'])).ids, ','.join(g['ids']))
        # Refused: a changed states file, --ids with --plan, an unknown GPU list.
        changed = self.root / 'changed.json'
        changed.write_text(LUT2.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'E_PIPELINE_PLAN_STALE'):
            resolve(states=changed)
        with self.assertRaisesRegex(ValueError, 'E_PIPELINE_PLAN: --ids'):
            resolve('--ids', 'dual_st0p01_aod0p15')
        with self.assertRaisesRegex(ValueError, 'E_PIPELINE_PLAN'):
            resolve('--plan-gpu', '5')
        # Refused: run arguments that change keys or groups.
        settings = self.root / 'settings.json'
        settings.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'E_PIPELINE_PLAN_STALE: .*settings_sha256'):
            resolve('--settings-json', str(settings))
        with self.assertRaisesRegex(ValueError, 'E_PIPELINE_PLAN_STALE: .*density_profile'):
            resolve('--density-profile', 'exp8')
        # Refused: GPU lists that repeat or lose a planned state.
        for name, edit in (
            ('duplicate', lambda d: d['gpus'][0]['ids'].append(d['gpus'][1]['ids'][0])),
            ('dropped', lambda d: d['gpus'][1]['ids'].pop()),
        ):
            doc = json.loads(path.read_text())
            edit(doc)
            bad = self.root / (name + '.json')
            bad.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, 'E_PIPELINE_PLAN: GPU lists'):
                resolve(plan_path=bad)

    def test_purple_stratosphere_plan_requires_matching_arguments(self):
        if PURPLE is None:
            self.skipTest('research state file is not configured')
        on = self.root / 'strato_on.json'

        def resolve(*extra):
            args = pipeline_options.parser().parse_args(
                ['--states', str(PURPLE), '--plan', str(on), '--settings-json', str(self.root / 'nphi64.json'), *extra]
            )
            return queue_inputs.resolve_plan(pipeline_options.read_settings(args, {}))

        self.assertTrue(resolve('--stratosphere', 'on').ids)
        with self.assertRaisesRegex(
            ValueError, 'E_PIPELINE_PLAN_STALE: run arguments differ from the plan: stratosphere'
        ):
            resolve()


def test_calculator_log_with_unassigned_column_work(tmp_path):
    """A cache event without a state ID must leave the named state's lock check intact."""
    log = tmp_path / 'run.log'
    events = [
        dict(event='PHASE', phase='column_cache', kind='strato', rays=404496, key='sample', id='COLUMN_CACHE'),
        dict(event='PHASE', phase='attach_cache', lock='state-lock', id='sample'),
    ]
    log.write_text('\n'.join(json.dumps(event) for event in events))
    plan = dict(geometry=[], states=[dict(id='sample', attach_lock='state-lock', items=[])])
    assert PlanQueueTests().check_keys_match_calculator(plan, [log]) == 1


def test_plan_setup_without_research_states(tmp_path, monkeypatch):
    import pytest
    from types import SimpleNamespace

    module = sys.modules[__name__]
    calls = []
    monkeypatch.setattr(module, 'DATA', dict(cache_root=tmp_path, cost_profile='split'))
    monkeypatch.setattr(module, 'PURPLE', None)
    monkeypatch.setattr(testkit, 'scratch', lambda prefix: tmp_path)
    monkeypatch.setattr(module, 'run_plan', lambda output, states, **kwargs: calls.append(states) or {})
    probe = SimpleNamespace()
    PlanQueueTests.setUpClass.__func__(probe)
    assert calls == [LUT2, LUT2]
    for method in ('test_purple_keys_and_groups_match_calculator', 'test_purple_stratosphere_plan_requires_matching_arguments'):
        test = PlanQueueTests(method)
        with pytest.raises(unittest.SkipTest, match='research state file is not configured'):
            getattr(test, method)()

    purple = tmp_path / 'states_night.json'
    monkeypatch.setattr(module, 'PURPLE', purple)
    calls.clear()
    PlanQueueTests.setUpClass.__func__(SimpleNamespace())
    assert calls == [LUT2, LUT2, purple, purple]


def test_missing_geometry_cache_is_reported(tmp_path, monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from sosfuse2.solve.ray_geometry import normal_state

    state = normal_state()
    state['runnable'] = True
    states = tmp_path / 'states.json'
    states.write_text(json.dumps(dict(states=[state])))
    cache = tmp_path / 'empty_geometry'

    # Historical fixtures above intentionally use nr20/nphi64 cached endpoints. This separate
    # test keeps real empty-cache detection/planning, replacing only expensive optical preparation.
    def probe(state, cfg, geometry_cache, folder, settings):
        assert cfg['nr'] == 44
        geo = SimpleNamespace(
            h=np.arange(cfg['nr'], dtype=float),
            chi=np.linspace(0, np.pi, cfg['nchi']),
            cfg={k: cfg[k] for k in ('nmu', 'nphi', 'path_n')},
            ns=cfg['nr'] * cfg['nchi'],
        )
        s = SimpleNamespace(geo=geo, kernel=SimpleNamespace(height=1.2), fuse_state=state)
        s.ctx = probe_context()
        return SimpleNamespace(s=s, scope=s.ctx, records=[], old=None)

    monkeypatch.setattr(plan_survey, 'probe', probe)
    args = plan_queue.parser().parse_args(
        ['--states', str(states), '--geometry-cache', str(cache), '--out', str(tmp_path / 'plan.json')]
    )
    plan = plan_queue.plan_queue(args, {})
    assert len(plan['geometry']) == 1 and plan['geometry'][0]['complete'] is False
    missing = [item for item in plan['items'].values() if item['kind'] == 'geometry']
    assert len(missing) == 1 and missing[0]['hit'] is False
    assert plan['states'][0]['missing'] == ['geometry:' + plan['geometry'][0]['signature']]
    assert not cache.exists()  # Planning reports the work; it never builds the cache.


def test_resources_counts_every_gpu_against_the_cpu_budget(monkeypatch):
    import pytest
    from types import SimpleNamespace

    monkeypatch.setattr(queue_capacity, 'cpu_budget', lambda: 8)

    def resources(gpus, workers, threads):
        settings = SolverSettings(preparation=Preparation(column_workers=threads))
        return plan_commands.resources(SimpleNamespace(gpus=gpus, workers_per_gpu=workers), 8, {}, settings)

    with pytest.raises(ValueError, match=r'E_PLAN_CPU_BUDGET: 2 GPUs x 4 workers x 2 column workers = 16 exceeds .* 8'):
        resources(2, 4, 2)
    assert resources(2, 2, 2)['column_workers'] == 2  # 2 x 2 x 2 = 8 is the budget itself
    assert resources(1, 4, 2)['workers'] == 4
    with pytest.raises(ValueError, match='E_PLAN_CPU_BUDGET'):
        resources(1, 5, 2)  # one GPU: the check is the old one
    auto = plan_commands.resources(SimpleNamespace(gpus=2, workers_per_gpu=None), 8, {}, SolverSettings())
    assert 2 * auto['workers'] * auto['column_workers'] <= 8  # the automatic choice never trips its own check


def test_resources_warns_and_uses_the_pipeline_budget_when_the_cpu_probe_fails(monkeypatch):
    import pytest
    from types import SimpleNamespace
    from sosfuse2.foundation import available_cpus

    monkeypatch.setattr(queue_capacity, 'cpu_budget', lambda: 8)

    def failing():
        raise OSError('no cpu list')

    monkeypatch.setattr(available_cpus, 'cores', failing)
    with pytest.warns(RuntimeWarning, match=r'^W_PLAN_CPU_PROBE: OSError$'):
        found = plan_commands.resources(SimpleNamespace(gpus=1, workers_per_gpu=None), 4, {}, SolverSettings())
    assert found['cores'] == 8  # the pipeline budget itself, not a smaller stand-in
    assert found['workers'] * found['column_workers'] <= 8


def test_commands_give_each_gpu_of_a_plan_its_own_per_user_lock(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)

    a = SimpleNamespace(
        work_root=tmp_path / 'work', states=tmp_path / 'states.json', geometry_cache=tmp_path / 'geometry',
        geometry_layers=1, settings_json=None, stratosphere=None, density_profile=None, ozone_profile=None,
        rayleigh_column=None, execution=run_file.Execution(),
    )
    res = dict(workers=2, column_workers=2)
    pair = [dict(gpu=0, ids=['a']), dict(gpu=1, ids=['b'])]
    plan_commands.commands(a, pair, None, None, tmp_path / 'plan.json', res, {})
    locks = []
    for g in pair:
        words = g['command'].split()
        lock = words[words.index('--gpu-lock') + 1]
        assert lock == str(pipeline_options.default_gpu_lock(g['gpu'])) and f'CUDA_VISIBLE_DEVICES={g["gpu"]}' in words
        locks.append(lock)
    assert locks[0] != locks[1]
    single = [dict(gpu=0, ids=['a'])]
    plan_commands.commands(a, single, None, None, tmp_path / 'plan.json', res, {})
    assert '--gpu-lock' not in single[0]['command'] and 'CUDA_VISIBLE_DEVICES' not in single[0]['command']
    assert locks[0] == str(pipeline_options.default_gpu_lock(''))
    assert '--keep-geometry' in single[0]['command']


def test_queues_of_a_multi_gpu_plan_share_the_preparation_pools(tmp_path, monkeypatch):
    """Each GPU's pipeline divides the host by its own states only, so the plan holds the share of all queues."""
    monkeypatch.setattr(plan_commands, 'default_workers', lambda: 8)
    a = plan_queue.parser().parse_args(
        ['--states', 'states.json', '--geometry-cache', 'geo', '--out', str(tmp_path / 'plan.json')]
    )

    def pools(lists, **values):
        a.execution = run_file.Execution(values)
        res = dict(workers=2, column_workers=1)
        plan_commands.commands(a, lists, None, None, a.out, res, {})
        assert not any(name in g['command'] for g in lists if g['ids'] for name in run_file.VARIABLES.values())
        return [res['pools'][name] for name in run_file.POOLS]

    pair = [dict(gpu=0, ids=['a', 'b']), dict(gpu=1, ids=['c', 'd'])]
    assert pools(pair) == [1, 2, 2, 2]  # 2 queues x 2 states x 2 = 8
    assert pools([dict(gpu=0, ids=['a']), dict(gpu=1, ids=[])]) == [1, 4, 4, 4]
    assert pools(pair, sun_workers=5) == [1, 5, 2, 2]


def test_visible_device_mapping(tmp_path, monkeypatch):
    import pytest
    import shlex

    a = plan_queue.parser().parse_args(
        ['--states', 'states.json', '--geometry-cache', 'geo', '--out', str(tmp_path / 'plan.json')]
    )
    a.execution = run_file.Execution()
    res = dict(workers=1, column_workers=1)
    for first, second in [('2', '3'), ('GPU-1234', 'GPU-5678')]:
        environ = {'CUDA_VISIBLE_DEVICES': f'{first},{second}'}
        rows = [dict(gpu=0, ids=['a']), dict(gpu=1, ids=['b'])]
        plan_commands.commands(a, rows, None, None, a.out, res, environ)
        for row, device in zip(rows, (first, second)):
            args = shlex.split(row['command'])
            assert f'CUDA_VISIBLE_DEVICES={device}' in args
            assert args[args.index('--gpu-lock') + 1] == str(pipeline_options.default_gpu_lock(device))
        options = pipeline_options.parser().parse_args([])
        assert pipeline_options._queue_paths(options, environ).gpu_lock == pipeline_options.default_gpu_lock(first).resolve()
        single = [dict(gpu=0, ids=['a'])]
        plan_commands.commands(a, single, None, None, a.out, res, environ)
        assert f'CUDA_VISIBLE_DEVICES={first}' in shlex.split(single[0]['command'])
    with pytest.raises(ValueError, match='E_PLAN_ARGUMENTS'):
        plan_commands.commands(a, rows, None, None, a.out, res, {'CUDA_VISIBLE_DEVICES': '2'})


def test_idle_gpu_and_geometry_retention(tmp_path):
    a = plan_queue.parser().parse_args(
        ['--states', 'states.json', '--geometry-cache', 'geo', '--out', str(tmp_path / 'plan.json'),
         '--geometry-layers', '1']
    )
    a.execution = run_file.Execution()
    res = dict(workers=1, column_workers=1)
    idle = [dict(gpu=0, ids=['a']), dict(gpu=1, ids=[])]
    plan_commands.commands(a, idle, None, None, a.out, res, {})
    assert 'command' not in idle[1]
    assert '--keep-geometry' in idle[0]['command']


def test_planner_records_the_ground_keys_the_producer_asks_for(tmp_path, monkeypatch):
    import numpy as np
    import pytest
    from sosfuse2.atmosphere import density
    from sosfuse2.solve import ray_geometry
    from sosfuse2.precompute import host_cache

    s, scope, _ = ray_geometry.create(tmp_path, settings=SolverSettings.from_environment(os.environ))
    optics = density.build(dict(density=dict(density_profile='usstd76', ozone_profile='usstd76', rayleigh_column='keep')))
    real_cached = host_cache.cached

    class Stop(Exception):
        pass

    def produced(method):
        asked = []

        def capture(folder, key, build, compressed=False):
            asked.append((str(folder), key['kind'], host_cache.digest(key)))
            if len(asked) == 1:
                return dict(loc=np.zeros((0, 3)), candidate=np.zeros(0, bool))
            raise Stop

        monkeypatch.setattr(host_cache, 'cached', capture)
        with pytest.raises(Stop):
            host_cache.prepare_ground(s, scope, optics, method)
        monkeypatch.setattr(host_cache, 'cached', real_cached)
        return asked

    def planned(method):
        records = []
        with plan_survey.recording(records):
            host_cache.prepare_ground(s, scope, optics, method)
        return [(r['folder'], r['kind'], r['token']) for r in records]

    for method in ('gl', 'exact'):
        assert planned(method) == produced(method)
    gl, exact = planned('gl'), planned('exact')
    assert gl[0][2] != exact[0][2] and gl[1][2] == exact[1][2]  # ground keys on sun_method, the aerosol column does not


def test_ground_aerosol_record_has_unknown_cost_without_packed_geometry(tmp_path, monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from sosfuse2.atmosphere import density
    from sosfuse2.solve.ray_geometry import normal_state

    state = normal_state()
    state['runnable'] = True
    states = tmp_path / 'states.json'
    states.write_text(json.dumps(dict(states=[state])))
    optics = density.build(dict(density=dict(density_profile='usstd76', ozone_profile='usstd76', rayleigh_column='keep')))
    token = 'a' * 64

    def probe(state, cfg, geometry_cache, folder, settings):
        geo = SimpleNamespace(
            h=np.arange(cfg['nr'], dtype=float),
            chi=np.linspace(0, np.pi, cfg['nchi']),
            cfg={k: cfg[k] for k in ('nmu', 'nphi', 'path_n')},
            ns=cfg['nr'] * cfg['nchi'],
        )
        s = SimpleNamespace(
            geo=geo, kernel=SimpleNamespace(height=1.2, profile_n=1), fuse_state=state, density_optics=optics
        )
        records = [
            dict(kind='ground_aerosol01', token=token, folder=str(tmp_path / 'host')),
            dict(kind='ground', token='b' * 64, folder=str(tmp_path / 'host')),
        ]
        s.ctx = probe_context()
        return SimpleNamespace(s=s, scope=s.ctx, records=records, old=None)

    monkeypatch.setattr(plan_survey, 'probe', probe)
    args = plan_queue.parser().parse_args(
        ['--states', str(states), '--geometry-cache', str(tmp_path / 'empty_geometry'), '--out', str(tmp_path / 'plan.json')]
    )
    plan = plan_queue.plan_queue(args, {})
    item = plan['items']['host:' + token]
    assert item['kind'] == 'host_ground_aerosol01' and item['hit'] is False
    assert item['cost_seconds'] is None and item['file'] == str(tmp_path / 'host' / (token + '.hcache'))
    from sosfuse2.atmosphere import stratosphere

    monkeypatch.setattr(stratosphere, '_geometry_key', lambda *_: 'c' * 24)
    active = dict(state, id='active', stratosphere=dict(status='enabled'))
    active['parameters'] = dict(state.get('parameters', {}), stratosphere_tau550=0.1)
    states.write_text(json.dumps(dict(states=[state, active])))
    args.gpus = 3
    monkeypatch.setattr(queue_capacity, 'cpu_budget', lambda: 8)  # three GPUs need more than a two-CPU host
    plan = plan_queue.plan_queue(args, {})
    for key in (token, 'b' * 64):
        assert plan['items']['host:' + key]['states'] == [state['id']]
    assert 'GPU 2 order' not in plan_report.summary(plan)


def test_cost_profile_default_split_and_former_name(tmp_path):
    import pytest

    base = ['--states', str(tmp_path / 's.json'), '--geometry-cache', str(tmp_path / 'g'), '--out', str(tmp_path / 'p.json')]
    default = plan_queue.parser().parse_args(base)
    assert default.cost_profile == 'split'
    assert plan_queue.parser().parse_args(base + ['--cost-profile', 'cuda']).cost_profile == 'cuda'
    with pytest.raises(SystemExit) as exc:
        plan_queue.parser().parse_args(base + ['--cost-profile', 'retired-profile'])
    assert exc.value.code == 2


def test_data_root_uses_current_geometry_signature(tmp_path, monkeypatch):
    from sosfuse2.tests import test_plan_queue as module

    root = tmp_path
    geometry = root / 'geometry' / module.geometry_signature() / 'packed'
    geometry.mkdir(parents=True)
    (geometry / 'dirs.bin').touch()
    (root / 'logs').mkdir()
    (root / '.sosfuse2-test-inputs.json').write_text(json.dumps(dict(plan_queue=dict(
        geometry_cache='geometry', run_logs='logs', cache_root='cache', cost_profile='split'))))
    monkeypatch.setenv('SOSFUSE2_TEST_DATA_ROOT', str(root))
    monkeypatch.setattr(module, '_SKY', None)
    assert module.data_root()['geometry_cache'] == root / 'geometry'


def test_plan_with_two_lists_for_one_gpu_is_refused(tmp_path):
    """Only the last list of a repeated GPU number would run, so the states of the other would be left out."""
    import hashlib

    import pytest

    states, path = tmp_path / 'states.json', tmp_path / 'plan.json'
    states.write_text(json.dumps(dict(states=[dict(id=i, runnable=True) for i in 'ab'])))
    args = pipeline_options.parser().parse_args(['--states', str(states), '--plan', str(path), '--plan-gpu', '0'])
    options = ('stratosphere', 'density_profile', 'ozone_profile', 'rayleigh_column')
    inputs = dict(SURVEY, states_sha256=hashlib.sha256(states.read_bytes()).hexdigest(), geometry_layers=args.geometry_layers,
                  options={k: getattr(args, k) for k in options}, ids=['a', 'b'])

    def resolve(second):
        path.write_text(json.dumps(dict(PLAN, inputs=inputs, gpus=[dict(gpu=0, ids=['a']), dict(gpu=second, ids=['b'])])))
        args.ids = None
        return queue_inputs.resolve_plan(pipeline_options.read_settings(args, {})).ids

    assert resolve(1) == 'a'
    with pytest.raises(ValueError, match='E_PIPELINE_PLAN: GPU lists'):
        resolve(0)


def test_plan_checks_the_complete_assignment_before_returning_one_queue(tmp_path, subtests):
    """Only a boolean ids_explicit can allow a subset. An ID list must preserve whole IDs."""
    import hashlib

    import pytest

    states, plan = tmp_path / 'states.json', tmp_path / 'plan.json'
    states.write_text(json.dumps(dict(states=[dict(id=name, runnable=True) for name in ('a', 'b')])))
    inputs = dict(SURVEY, states_sha256=hashlib.sha256(states.read_bytes()).hexdigest(), geometry_layers=2, ids=['a', 'b'])
    args = pipeline_options.parser().parse_args(['--states', str(states), '--plan', str(plan)])

    def resolve(metadata, *rows):
        plan.write_text(json.dumps(dict(PLAN, inputs=metadata, gpus=rows)))
        args.ids = None
        return queue_inputs.resolve_plan(pipeline_options.read_settings(args, {})).ids

    full = dict(gpu=0, ids=['b', 'a'])
    first, second = dict(gpu=0, ids=['a']), dict(gpu=1, ids=['b'])
    subset = dict(inputs, ids=['a'])
    assert resolve(inputs, full, dict(gpu=1, ids=[])) == 'b,a'
    assert resolve(dict(subset, ids_explicit=True), first) == 'a'
    for metadata, rows in (
        (inputs, [dict(full, ids='ba')]),
        (inputs, [dict(full, ids=['a', ['b']])]),
        (inputs, [dict(full, gpu=False)]),
        (inputs, [first, dict(second, ids='b')]),
        (inputs, [first, dict(second, gpu=-1)]),
        (inputs, [first, first]),
        (dict(inputs, ids=['a', 'a', 'b']), [full]),
        (dict(subset, ids_explicit='false'), [first]),
        (subset, [first]),
        (dict(inputs, options=None), [full]),
        ([], [full]),
    ):
        with subtests.test(metadata=metadata, rows=rows):
            with pytest.raises(ValueError, match='^E_PIPELINE_PLAN:'):
                resolve(metadata, *rows)
            assert args.ids is None


def test_partial_cost_override_and_free_items(tmp_path):
    """--costs may name one of the two state times, and an item that costs nothing still gets a state that builds it."""
    from types import SimpleNamespace

    path = tmp_path / 'costs.json'
    path.write_text(json.dumps(dict(state_seconds=dict(strato=2.0))))
    costs = queue_schedule.cost_profile(SimpleNamespace(cost_profile='mac', costs=path))
    assert costs['state_seconds'] == dict(strato=2.0, off=1.0)
    for seconds in ([1.0, 0.0], [0.0, 0.0]):
        items = {i: dict(hit=False, cost_seconds=s, kind='column') for i, s in zip('xy', seconds)}
        rows = [dict(id='a', items=['x'], strato=None), dict(id='b', items=['y'], strato=None)]
        lists = queue_schedule.order(rows, items, costs, 1, 1, 1.0)
        assert [items[i]['owner'] for i in 'xy'] == ['a', 'b']
        assert [r['role'] for r in rows] == ['representative'] * 2 and lists


def test_costs_distinguish_missing_measurements_from_invalid_values(tmp_path, subtests):
    from types import SimpleNamespace
    import pytest

    path = tmp_path / 'costs.json'
    args = SimpleNamespace(cost_profile='mac', costs=path)
    path.write_text(json.dumps(dict(state_seconds=dict(off=0), attach_miss_seconds=None)))
    costs = queue_schedule.cost_profile(args)
    assert costs['state_seconds'] == dict(strato=1.0, off=0)
    assert costs['attach_miss_seconds'] is None
    assert costs['sources']['override'] == str(path)
    for field, value in (
        ('state_seconds', None),
        ('state_seconds', dict(strato=-1)),
        ('state_seconds', dict(other=1.0)),
        ('sources', 'not an object'),
        ('host_ground_seconds', float('nan')),
        ('host_sun02_seconds', True),
        ('attach_miss_seconds', '20'),
        ('geometry_build_seconds', 10**400),
        ('strato_column_seconds_per_ray', []),
    ):
        with subtests.test(field=field, value=value):
            path.write_text(json.dumps({field: value}))
            with pytest.raises(ValueError, match=f'^E_PLAN_COSTS: {field}'):
                queue_schedule.cost_profile(args)


def test_bad_costs_stop_before_any_probe(tmp_path, monkeypatch, capsys):
    import pytest

    costs, out = tmp_path / 'costs.json', tmp_path / 'plan.json'
    costs.write_text('{"state_seconds":{"off":-20}}')
    out.write_text('previous plan')
    monkeypatch.setattr(plan_survey, 'probe', lambda *args: pytest.fail('started a probe'))
    with pytest.raises(SystemExit) as exc:
        plan_queue.main([
            '--states', str(paths.ASSETS / 'states_v2.json'), '--ids', 'clear_34',
            '--geometry-cache', str(tmp_path / 'geo'), '--workers-per-gpu', '1', '--column-workers', '1',
            '--costs', str(costs), '--out', str(out),
        ])
    assert exc.value.code == 2
    assert 'E_PLAN_COSTS: state_seconds.off' in capsys.readouterr().err
    assert out.read_text() == 'previous plan' and not (tmp_path / 'geo').exists()


def test_order_keeps_ties_and_charges_only_builders():
    costs = dict(state_seconds=dict(strato=1.0, off=1.0))
    items = {
        'unknown': dict(kind='attach', hit=False, cost_seconds=None),
        'known': dict(kind='column', hit=False, cost_seconds=1.0),
        'free': dict(kind='column', hit=False, cost_seconds=0.0),
        'hit': dict(kind='column', hit=True, cost_seconds=40.0),
    }
    # z and b tie in scheduling weight. z is the first of three states using the same missing file.
    dependencies = [('z', 'unknown'), ('b', 'known'), ('m', 'unknown'), ('a', 'unknown'), ('f', 'free'), ('w', 'hit')]
    rows = [dict(id=name, items=[item], strato=None) for name, item in dependencies]
    queues = queue_schedule.order(rows, items, costs, 2, 3, 2.0)
    assert [it['owner'] for it in items.values()] == ['z', 'b', 'f', None]
    assert [r['cold_seconds'] for r in rows] == [0, 0.5, 0, 0, 0, 0]
    assert rows[1]['cold_cpu_seconds'] == 1.0
    assert [q['ids'] for q in queues] == [['b', 'w', 'a'], ['z', 'f', 'm']]
    assert [q['expected_waits'] for q in queues] == [
        [dict(id='a', waits_for=['z'])], [dict(id='m', waits_for=['z'])]
    ]


def test_plan_binds_the_inputs_used_before_a_probe(tmp_path, monkeypatch):
    """A change during a long probe cannot make an old plan pass the pipeline's freshness check."""
    import hashlib
    from types import SimpleNamespace

    import pytest
    from sosfuse2.solve.ray_geometry import normal_state

    states, parent, settings, out = (tmp_path / (s + '.json') for s in ('states', 'parent', 'settings', 'plan'))
    state = dict(normal_state(), runnable=True)
    parent.write_text(json.dumps(dict(states=[dict(state, id='shadowed'), dict(state, id='p')])))
    states.write_text(json.dumps(dict(parent=parent.name, states=[dict(state, id='shadowed', runnable=False), state])))
    settings.write_text('{}')
    original = {path: path.read_bytes() for path in (states, parent, settings)}

    def probe(state, cfg, cache, folder, solver_settings):
        for path, raw in original.items():
            path.write_bytes(raw + b'\n')
        return SimpleNamespace(s=SimpleNamespace(kernel=SimpleNamespace(height=1.2)), scope=probe_context(), records=[])

    def geometry(*args):
        return dict(complete=False, signature='missing', folder=tmp_path, bundles={})

    monkeypatch.setattr(plan_survey, 'probe', probe)
    monkeypatch.setattr(plan_survey, 'geometry_layer', geometry)
    args = ['--states', str(states), '--settings-json', str(settings), '--geometry-cache', str(tmp_path / 'geo')]
    plan = plan_queue.plan_queue(plan_queue.parser().parse_args([*args, '--out', str(out)]), {})
    assert plan['inputs']['ids'] == [state['id'], 'p']
    assert [row['probe'] for row in plan['states']] == [0, 0]
    assert plan['items']['geometry:missing']['states'] == [state['id'], 'p']

    def resolve():
        return queue_inputs.resolve_plan(
            pipeline_options.read_settings(pipeline_options.parser().parse_args([*args, '--plan', str(out)]), {})
        )

    assert plan['inputs']['settings_sha256'] == run_file.settings_sha({})
    for name, path in [('states', states), ('parent', parent), ('settings', settings)]:
        if name == 'settings':
            assert resolve().ids  # a new line does not change the settings
            path.write_text('{"L": 24}')
        else:
            assert plan['inputs'][name + '_sha256'] == hashlib.sha256(original[path]).hexdigest()
        with pytest.raises(ValueError, match='^E_PIPELINE_PLAN_STALE: .*' + name):
            resolve()
        path.write_bytes(original[path])
    assert resolve().ids == state['id'] + ',p'


def test_commands_name_the_settings_file_from_any_folder(tmp_path, monkeypatch):
    import shlex

    monkeypatch.chdir(tmp_path)
    a = plan_queue.parser().parse_args(
        ['--states', 'states.json', '--geometry-cache', 'geo', '--out', 'plan.json', '--settings-json', 'grid.json']
    )
    a.execution = run_file.Execution()
    row = [dict(gpu=0, ids=['a'])]
    plan_commands.commands(a, row, None, None, a.out, dict(workers=1, column_workers=1), {})
    words = shlex.split(row[0]['command'])
    assert words[words.index('--settings-json') + 1] == str((tmp_path / 'grid.json').resolve())


def test_column_hit_needs_a_matching_checksum(tmp_path):
    import hashlib

    path = tmp_path / 'key.npy'
    assert not plan_survey.column_stored(path)
    path.write_bytes(b'column')
    assert not plan_survey.column_stored(path)
    path.with_suffix('.sha256').write_text(hashlib.sha256(b'column').hexdigest())
    assert plan_survey.column_stored(path)
    path.chmod(0)
    if os.geteuid():  # root reads it anyway
        assert not plan_survey.column_stored(path)
    path.chmod(0o600)
    path.with_suffix('.sha256').write_text(hashlib.sha256(b'column').hexdigest() + '\n')
    assert not plan_survey.column_stored(path)  # the run compares the text as it is
    path.with_suffix('.sha256').write_text(hashlib.sha256(b'column').hexdigest())
    path.write_bytes(b'colum_')  # replaced without its checksum
    assert not plan_survey.column_stored(path)


def test_states_with_another_phase_function_are_probed_apart():
    from sosfuse2.precompute.host_cache import aerosol_identity
    from types import SimpleNamespace

    plain = dict(id='a', parameters=dict(aod550=0.1))
    mie = dict(plain, id='b', troposphere_phase=dict(status='enabled'))
    key = [aerosol_identity(SimpleNamespace(fuse_state=s)) for s in (plain, mie)]
    assert key[0] != key[1] and plan_survey.probe_class(plain) != plan_survey.probe_class(mie)
    assert plan_survey.probe_class(plain) == plan_survey.probe_class(dict(plain, id='c', parameters=dict(aod550=0.2)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
