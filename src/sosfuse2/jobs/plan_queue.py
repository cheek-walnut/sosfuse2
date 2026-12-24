#!/usr/bin/env python3
"""Cache-aware queue planner for the C3 SOS calculator: CPU only, never imports CuPy, writes no cache.

For every state it computes, with the calculator's own functions, the cold CPU work a queue would do and whether a
cache already holds it:
  column   column_cache.cache_key(s.kernel, bundle, c, 'strato') of the main and ground bundles that
           bundle_columns.end_columns integrates (rays from the packed geometry cache, read by
           ray_bundle.packed_bundles; c = the stratosphere profile and `old`);
  attach   attach_cache.attach_lock_name(state) (the group lock) and stratosphere._geometry_key (the file);
  host     the host_cache keys sun02 / ground / endpoint02 of density states, captured from the calculator's own
           corrected_sun / prepare_ground / endpoint_columns with the cache I/O replaced by a recorder;
  aerosol  the per-scale-height aerosol column file of the two-layer geometry.
The state-dependent pieces come from one probe per class (parameters except aod550/stratosphere_tau550/albedo,
density options): build.create_configured with the stratosphere switched off (attach returns before its
ground geometry) and the host-cache ground step skipped.  The table bundles (about 4,000 of 10 million rays per
state) are not keyed here.

Platform: the attach and sun02 keys hash floating-point arrays computed on the host (sun columns).  macOS and Linux bytes
differ (26,378 of 32,481 solar-grid entries, max_rel 2.7e-15), so their hit prediction is valid only when
the planner runs on the queue's own host.  Column, ground, endpoint02 and aerosol keys hash cached geometry bytes,
profile reprs and sources, and match across hosts (keys recorded on two Linux GPU hosts reproduced on macOS, test_plan_queue.py).

Order: representatives of the missing items first, spread over GPUs and workers, then states with nothing to
compute, then the remaining members of missing groups (they hit once their representative has published).  With
several GPUs the states are split by estimated seconds (cost profile below).  pipeline.py --plan <plan> --plan-gpu k
runs GPU k's list in that order.

  python -B -m sosfuse2.jobs.plan_queue --states STATES.json --geometry-cache GEOMETRY_CACHE --cache-root CACHES \
      --gpus 2 --workers-per-gpu 3 --out plan.json
"""

import argparse
from collections.abc import Mapping
import os
import platform
import sys
import time
from pathlib import Path

from sosfuse2.foundation import run_file
from sosfuse2.foundation.atomic_io import write_json, write_text
from sosfuse2.jobs.plan_commands import commands, resources
from sosfuse2.jobs.plan_report import summary
from sosfuse2.jobs.plan_survey import collect
from sosfuse2.jobs.queue_inputs import PLAN_VERSION, SURVEY_VALUES, add_queue_profiles, planning_states, profile_options
from sosfuse2.jobs.queue_schedule import COST_PROFILES, cold_costs, order


def parser():
    p = argparse.ArgumentParser(
        prog='python -m sosfuse2 plan_queue', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument('--states', type=Path, required=True, help='states file of the queue')
    p.add_argument('--ids', help='comma list in queue order (default: every runnable state in file order)')
    p.add_argument(
        '--geometry-cache',
        type=Path,
        required=True,
        help='geometry cache folder of the queue (pipeline --geometry-cache)',
    )
    p.add_argument('--cache-root', type=Path, help='deployment cache root holding column_cache/ and attach_cache/')
    p.add_argument(
        '--column-cache',
        type=Path,
        help='default <cache-root>/column_cache, else <geometry-cache>/column_cache (pipeline.py)',
    )
    p.add_argument(
        '--attach-cache',
        type=Path,
        help='default <cache-root>/attach_cache, else STRATO_ATTACH_CACHE, else <geometry-cache>/attach_cache',
    )
    # The next six are the queue's own options (pipeline has the same ones): give the planner what the queue will get.
    p.add_argument('--settings-json', type=Path, help='run file or settings JSON the queue gives to every state')
    p.add_argument(
        '--geometry-layers',
        type=int,
        choices=(1, 2),
        default=2,
        help='2 (default): common endpoint layer + per-height aerosol column',
    )
    add_queue_profiles(p)
    p.add_argument('--gpus', type=int, default=1, help='GPUs the states are split over (default 1)')
    p.add_argument(
        '--workers-per-gpu',
        type=int,
        help='states prepared at once per GPU (pipeline --workers); default from '
        'pipeline.auto_workers on this host, shared over --gpus',
    )
    p.add_argument(
        '--column-workers',
        type=int,
        help='column worker processes per state (pipeline --threads); default from '
        'the cores left per concurrent state, 1 on non-Linux hosts and under 48 GB RAM',
    )
    p.add_argument(
        '--cost-profile',
        choices=sorted(COST_PROFILES),
        default='split',
        help='measured seconds per cold item used for the estimates (COST_PROFILES; default split)',
    )
    p.add_argument(
        '--costs',
        type=Path,
        help='JSON cost overrides in finite nonnegative seconds. Use null for unmeasured cold items.',
    )
    p.add_argument('--work-root', type=Path, help='work root for the printed commands (default <out dir>/work)')
    p.add_argument('--scratch', type=Path, help='probe folder (default: a temporary folder, removed)')
    p.add_argument('--out', type=Path, required=True, help='plan JSON; the summary goes to <out>.txt and stdout')
    return p


def _cache_roots(a, environ: Mapping[str, str]):
    root = a.cache_root or a.geometry_cache
    columns = a.column_cache or root / 'column_cache'
    if a.attach_cache is not None:
        return columns, a.attach_cache
    if a.cache_root:
        return columns, root / 'attach_cache'
    env = environ.get('STRATO_ATTACH_CACHE', '').strip()
    if env.lower() == 'off':
        return columns, None
    return columns, Path(env) if env else root / 'attach_cache'


def _groups(rows, items):
    groups = dict(column=[], attach=[])
    seen = {}
    for r in rows:
        col = tuple(i for i in r['items'] if items[i]['kind'] == 'column')
        if col:
            seen.setdefault(col, []).append(r['id'])
    for col, ids_ in seen.items():
        prof = items[col[0]]['profile']
        owners = [items[i]['owner'] for i in col if items[i]['owner']]
        groups['column'].append(
            dict(
                label='center %g sigma %g' % (prof['center'], prof['sigma']),
                items=list(col),
                states=ids_,
                hit=all(items[i]['hit'] for i in col),
                representative=owners[0] if owners else None,
            )
        )
    for it in items.values():
        if it['kind'] == 'attach':
            groups['attach'].append(
                dict(
                    lock=it['lock'],
                    key=it['key'],
                    hit=it['hit'],
                    lock_done=it['lock_done'],
                    states=it['states'],
                    representative=it['owner'],
                )
            )
    return groups


def _inputs(a, ids, files, columns, attach_root, settings):
    return dict(
        states=str(a.states.resolve()),
        states_sha256=files['states_sha256'],
        parent=files['parent'],
        parent_sha256=files['parent_sha256'],
        ids=ids,
        ids_explicit=bool(a.ids),
        reduced=False,
        settings_json=str(a.settings_json) if a.settings_json else None,
        settings_sha256=files['settings_sha256'],
        geometry_cache=str(a.geometry_cache.resolve()),
        geometry_layers=a.geometry_layers,
        column_cache=str(Path(columns).resolve()),
        attach_cache=str(attach_root.resolve()) if attach_root is not None else 'off',
        **{name: settings.execution_value(name) for name in SURVEY_VALUES},
        options=profile_options(a),
    )


def _state_record(row):
    fields = (
        'id',
        'role',
        'strato',
        'attach_lock',
        'scale_height_km',
        'density',
        'items',
        'missing',
        'waits_for',
        'cold_cpu_seconds',
        'cold_seconds',
        'est_seconds',
        'est_basis',
        'probe',
    )
    return {key: row[key] for key in fields}


def plan_queue(a, environ: Mapping[str, str] | None = None):
    import numpy as np

    from ..backends.flags_env import read_execution
    from ..solve.solver_settings import SolverSettings

    environ = dict(os.environ if environ is None else environ)
    if a.gpus < 1 or (a.workers_per_gpu is not None and a.workers_per_gpu < 1):
        raise ValueError('E_PLAN_ARGUMENTS: positive --gpus and --workers-per-gpu required')
    if a.column_workers is not None:
        if a.column_workers < 1:
            raise ValueError('E_PLAN_ARGUMENTS: positive --column-workers required')
    columns, attach_root = _cache_roots(a, environ)
    environ['SOSFUSE2_COLUMN_CACHE'] = str(columns)
    environ['STRATO_ATTACH_CACHE'] = str(attach_root) if attach_root is not None else ''
    a = argparse.Namespace(**vars(a))
    a.run_file = getattr(a, 'run_file', None) or run_file.load(a.settings_json)
    a.execution = read_execution(a, environ)
    if a.column_workers is not None:
        a.execution.set('column_workers', a.column_workers, 'option')
    settings = SolverSettings.resolve(a.execution.values, environ)
    cfg, ids, states, files = planning_states(a, settings)
    res = resources(a, len(ids), environ, settings)
    workers = res['workers']
    started = time.monotonic()
    rows, items, probes, geometry, costs = collect(a, cfg, states, columns, attach_root, settings)
    inputs = _inputs(a, ids, files, columns, attach_root, settings)
    lists = order(rows, items, costs, a.gpus, workers, res['column_speedup'])
    groups = _groups(rows, items)
    cold = cold_costs(items, res['column_speedup'])
    plan = dict(
        version=PLAN_VERSION,
        tool='sosfuse2.jobs.plan_queue',
        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        planning_seconds=time.monotonic() - started,
        host=dict(platform=platform.platform(), machine=platform.machine(), numpy=np.__version__),
        inputs=inputs,
        workers_per_gpu=workers,
        resources=res,
        geometry=[
            dict(
                signature=sig,
                folder=str(g['folder']),
                complete=g['complete'],
                rays={k: int(b.rays) for k, b in g['bundles'].items()},
            )
            for sig, g in geometry.items()
        ],
        probes=[dict(index=k, seconds=p.seconds, host_records=p.records) for k, p in enumerate(probes.values())],
        cost_profile=dict(
            name=a.cost_profile, values={k: v for k, v in costs.items() if k != 'sources'}, sources=costs['sources']
        ),
        items=items,
        groups=groups,
        states=[_state_record(row) for row in rows],
        gpus=lists,
        cold_cpu_seconds=cold,
        notes=[
            'attach and sun02 hits are valid only on this host (floating-point keys); run the planner on the queue host',
            'table bundles (about 0.04 % of the stratosphere rays per state) are not keyed',
            'cold_cpu_seconds are serial; cold_seconds divide column and endpoint02 items by the measured speed-up '
            'of the column workers (SPEEDUP, jobs/queue_schedule.py)',
        ],
    )
    commands(a, lists, columns, attach_root, a.out, res, environ)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    text = summary(plan)
    write_json(a.out, plan, indent=1)
    write_text(a.out.with_suffix(a.out.suffix + '.txt'), text)
    print(text, end='', flush=True)
    return plan


def main(argv=None):
    command = parser()
    args = run_file.parse_args(command, sys.argv[1:] if argv is None else argv)
    try:
        plan_queue(args)
    except ValueError as exc:
        if not str(exc).startswith('E_PLAN_'):
            raise
        command.error(str(exc))
    return 0


if __name__ == '__main__':
    sys.exit(main())
