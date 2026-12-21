#!/usr/bin/env python3
"""Cache-aware queue planner for the C3 SOS calculator: CPU only, never imports CuPy, writes no cache.

For every state it computes, with the calculator's own functions, the cold CPU work a queue would do and whether a
cache already holds it:
  column   column_cache.cache_key(s.kernel, bundle, c, 'strato') of the main and ground bundles that
           source_solver.Kernel.strato_end_columns integrates (rays from the packed geometry cache, installed by the
           calculator's ray_geometry.ResidentGeometry.install/prefix; c = the stratosphere profile and `old`);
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
import contextlib
import copy
import json
import os
import platform
import shlex
import sys
import tempfile
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

from sosfuse2.foundation import paths
from sosfuse2.foundation.atomic_io import write_json, write_text
from sosfuse2.foundation.content_identity import raw_sha
from sosfuse2.jobs.queue_inputs import PLAN_VERSION, planning_states, profile_options
from sosfuse2.jobs.queue_schedule import COST_PROFILES, FULL_MAIN_RAYS, cold_costs, cost_profile, order, speedup
from sosfuse2.jobs.run_options import QUEUE_OPTIONS, add_queue_profiles


def resources(a, n_states):
    """States per GPU (W) and column workers per state (T) for the commands, each with its basis.
    The planner runs on the queue host, so the cores read here are the queue's."""
    from sosfuse2.jobs import pipeline
    from sosfuse2.foundation.host_limits import small_host

    budget = pipeline.cpu_budget()
    try:
        from sosfuse2.foundation import available_cpus

        cores = min(budget, available_cpus.cores()[0])
    except Exception as exc:  # noqa: BLE001 - Use the pipeline budget if the optional host probe fails.
        warnings.warn(f'W_PLAN_CPU_PROBE: {type(exc).__name__}', RuntimeWarning, stacklevel=2)
        cores = budget
    per_gpu = -(-n_states // a.gpus)
    if a.workers_per_gpu is not None:
        workers, wbasis = a.workers_per_gpu, '--workers-per-gpu'
    else:
        auto = pipeline.auto_workers(per_gpu, 1, 'cupy', True)
        workers = max(1, min(auto, (cores - pipeline.CORES_LEFT_FREE) // a.gpus)) if a.gpus > 1 else auto
        wbasis = 'pipeline.auto_workers(%d states, threads 1, cupy, persistent) = %d' % (per_gpu, auto) + (
            ''
            if a.gpus == 1
            else ', at most (%d cores - %d free) // %d GPUs' % (cores, pipeline.CORES_LEFT_FREE, a.gpus)
        )
    if a.column_workers is not None:
        threads, tbasis = a.column_workers, '--column-workers'
    elif small_host():
        threads, tbasis = (
            1,
            (
                'small host (host_limits.small_host: non-Linux or under 48 GB RAM): the split slot PSS budget '
                '(backends/configs/devices.json slot_pss_gb) does not count column worker processes'
            ),
        )
    else:
        threads = max(1, (cores - pipeline.CORES_LEFT_FREE) // (a.gpus * workers))
        tbasis = (
            '(%d cores - %d free) // (%d GPUs x %d states): every concurrent state may run a cold build at once'
            % (cores, pipeline.CORES_LEFT_FREE, a.gpus, workers)
        )
    # Every GPU's command starts its own W states with T column workers each (see commands()), so the requested parallelism
    # is G x W x T. The command sets the column pool size explicitly.
    if a.gpus * workers * threads > budget:
        raise ValueError(
            'E_PLAN_CPU_BUDGET: %d GPUs x %d workers x %d column workers = %d exceeds this host (pipeline.cpu_budget %d)'
            % (a.gpus, workers, threads, a.gpus * workers * threads, budget)
        )
    return dict(
        cores=cores,
        workers=workers,
        workers_basis=wbasis,
        column_workers=threads,
        column_workers_basis=tbasis,
        column_speedup=speedup(threads),
    )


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
    p.add_argument('--settings-json', type=Path, help='settings JSON the queue gives to every state')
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


# ---- probe: the calculator's own solver constructor, minus the cold work ---------------------------------------


class _Skip(Exception):
    """Not a host_cache.CacheUnavailable, so no uncached fallback runs."""


@contextlib.contextmanager
def recording(records):
    """host_cache.cached records (kind, token, folder) instead of reading or writing; sun02 is computed in memory
    (its corrected sun columns enter the attach key), ground and endpoint02 are skipped.  prepare_ground asks for
    'ground_aerosol01' right after 'ground', so that record is added here with the key the producer builds."""
    from sosfuse2.precompute import host_cache

    cached, ground = host_cache.cached, host_cache.prepare_ground
    asked = {}

    def record(folder, key, build, compressed=False):
        records.append(dict(kind=key['kind'], token=host_cache.digest(key), folder=str(folder)))
        if key['kind'] == 'sun02':
            return build()
        if key['kind'] == 'ground':
            asked.update(folder=folder, key=key)
        raise _Skip(key['kind'])

    def skip_ground(s, scope, optics, method=None):  # method: density.attach's sun_method (③ 0(b))
        asked.clear()
        try:
            return ground(s, scope, optics, method)
        except _Skip:
            if asked:
                # host_cache.prepare_ground copies the ground key before it adds sun_method, then adds the aerosol identity.
                key = dict(asked['key'])
                key.pop('sun_method', None)
                key.update(kind='ground_aerosol01', aerosol=host_cache.aerosol_identity(s))
                records.append(dict(kind='ground_aerosol01', token=host_cache.digest(key), folder=str(asked['folder'])))
            return None

    host_cache.cached, host_cache.prepare_ground = record, skip_ground
    try:
        yield
    finally:
        host_cache.cached, host_cache.prepare_ground = cached, ground


def probe_class(state):
    params = {
        k: v for k, v in state.get('parameters', {}).items() if k not in ('aod550', 'stratosphere_tau550', 'albedo')
    }
    from sosfuse2.atmosphere.density import options, build, profile_identity, profile_step_km
    from sosfuse2.atmosphere.tropo_profile import LEGACY_BLOCKS, config, canonical

    key = dict(params=params, density=options(state))
    # ②b: states with different PROFILE tables/grids must not share one probe (host sun/endpoint/ground records).
    # Ordinary states (no step, no external table) keep their old class key.
    raw = state.get('density', {})
    if isinstance(raw, dict) and ('profile_step_km' in raw or 'external_profile' in raw):
        optics = build(state)
        key['profile'] = dict(
            step_km=profile_step_km(state), identity=None if optics is None else profile_identity(optics)['sha256']
        )
    profile = config(state)
    if profile is not None:
        key['aerosol_profile'] = canonical(
            profile
        )  # two-layer shape depends on aod550 too (absent block: key unchanged)
    # The ground aerosol key of a run holds these blocks (host_cache.aerosol_identity).
    blocks = {k: state[k] for k in LEGACY_BLOCKS if state.get(k) is not None}
    if blocks:
        key['blocks'] = blocks
    return json.dumps(key, sort_keys=True, default=str)


def probe(state, cfg, geometry_cache, folder):
    import numpy as np
    from sosfuse2.solve.build import create_configured
    from sosfuse2.solve.configuration import kernel_wavelengths, resolve_settings, wavelength_chunks

    cfg = resolve_settings(cfg, state)  # A′: per-state spectral block (the shared cfg is not changed)
    geo_state = copy.deepcopy(state)
    layer = geo_state.get('stratosphere')
    if isinstance(layer, dict):
        layer['status'] = 'disabled'  # stratosphere.tau_of -> 0: attach() returns before _ground_geometry
    chunks = wavelength_chunks(np.asarray(cfg['wavelengths_nm']))
    chunk = kernel_wavelengths(chunks[0], single_chunk=len(chunks) == 1)
    records = []
    with recording(records):
        s, scope = create_configured(
            folder, cfg, chunk, 'numpy', geo_state, 128, geometry_cache=geometry_cache, share_sun_geometry=False
        )
    return SimpleNamespace(s=s, scope=scope, records=records, old=scope.b.sh.old)


def geometry_layer(s, root, layers, kernel):
    """Endpoint folder of this grid and, if its packed cache is complete, the calculator's main and ground bundles."""
    from sosfuse2.solve import ray_geometry as gm
    from sosfuse2.solve.ray_geometry_cpu import geometry_class
    from sosfuse2.solve.ray_bundle import packed_bundles

    signature = geometry_class(layers).cache_identity(s)[1]
    folder = Path(root) / ('endpoints_' + signature)
    out = dict(signature=signature, folder=folder, complete=False, bundles={}, host=None)
    packed = gm.PackedCache(folder / 'packed')
    if not packed.complete() or (layers == 2 and not (folder / 'source_height.json').is_file()):
        return out
    host, records = packed.open()
    if len(records) != s.geo.ns:
        return out
    state = SimpleNamespace(kernel=kernel, geo=s.geo)
    main, ground, _ = packed_bundles(state, host)
    out.update(complete=True, host=host, bundles=dict(main=main, ground=ground))
    return out


def endpoint_record(s, host, folder, signature):
    from sosfuse2.precompute import host_cache

    records = []
    with recording(records):
        try:
            host_cache.endpoint_columns(s, host, s.density_optics, folder, signature)
        except _Skip:
            pass
    return records[0]


def column_stored(path):
    """The run would load the column at `path`: it is readable and its checksum file holds exactly its digest
    (precompute/column_cache.py). Otherwise the run builds it again."""
    try:
        return raw_sha(path) == path.with_suffix('.sha256').read_text()
    except (OSError, ValueError):
        return False


def _density_record(solver):
    from sosfuse2.atmosphere.density import profile_identity

    optics = getattr(solver, 'density_optics', None)
    if optics is None:
        return None
    return dict(
        mask=int(optics['mask']),
        asset_sha256=optics['meta'].get('asset_sha256'),
        profile_identity=profile_identity(optics)['sha256'],
        profile_n=int(solver.kernel.profile_n),
    )


class _WorkItems:
    """Probe once per optical class. Several states can depend on one cache item."""

    def __init__(self, a, cfg, columns, attach_root):
        from sosfuse2.precompute import host_cache
        from sosfuse2.solve.source_solver import Kernel

        self.args = a
        self.cfg = cfg
        self.columns = columns
        self.attach_root = attach_root
        self.costs = cost_profile(a)
        self.kernel = Kernel(backend='numpy')
        self.host_enabled = host_cache.enabled()
        self.items = {}
        self.probes = {}
        self.geometry = {}

    def _add(self, row, iid, **fields):
        if iid not in self.items:
            self.items[iid] = dict(fields, states=[])
        row['items'].append(iid)
        self.items[iid]['states'].append(row['id'])

    def _rate(self, name, rays):
        rate = self.costs[name]
        return None if rate is None or rays is None else rate * rays

    def _probe(self, state, scratch):
        started = time.monotonic()
        key = probe_class(state)
        if key in self.probes:
            return self.probes[key]

        index = len(self.probes)
        a = self.args
        p = probe(state, self.cfg, a.geometry_cache, scratch / f'probe_{index}')
        g = geometry_layer(p.s, a.geometry_cache, a.geometry_layers, self.kernel)
        p.index = index
        p.geometry = g
        p.seconds = time.monotonic() - started
        if (
            getattr(p.s, 'density_optics', None) is not None
            and self.host_enabled
            and a.geometry_layers == 2
            and g['complete']
        ):
            p.records.append(endpoint_record(p.s, g['host'], g['folder'], g['signature']))
        self.probes[key] = p
        self.geometry[g['signature']] = g
        return p

    def for_state(self, state, scratch):
        from sosfuse2.atmosphere.stratosphere import profile_config, tau_of
        from sosfuse2.precompute.attach_cache import attach_lock_name

        p = self._probe(state, scratch)
        g = p.geometry
        row = dict(
            id=state['id'],
            probe=p.index,
            strato=None,
            attach_lock=attach_lock_name(state),
            scale_height_km=float(p.s.kernel.height),
            density=_density_record(p.s),
            items=[],
        )
        if not g['complete']:
            self._add(
                row,
                'geometry:' + g['signature'],
                kind='geometry',
                key=g['signature'],
                file=str(g['folder'] / 'packed'),
                hit=False,
                cost_seconds=self.costs['geometry_build_seconds'],
                platform_dependent=False,
            )
        if tau_of(state) > 0:
            profile = profile_config(state)
            row['strato'] = {k: profile[k] for k in ('center', 'sigma', 'norm')}
            self._columns(row, p, profile)
            self._attach(row, p, state, profile)
        if row['density'] is not None and self.host_enabled:
            self._host_items(row, p)
        if self.args.geometry_layers == 2 and g['complete']:
            self._aerosol(row, state, p.s.kernel.height, g)
        return row

    def _columns(self, row, p, profile):
        from sosfuse2.precompute import column_cache

        g = p.geometry
        if not g['complete']:
            # Without the bundles the keys are unknown. Charge one estimate per profile.
            iid = 'column:unknown:%s:%r,%r' % (g['signature'], profile['center'], profile['sigma'])
            self._add(
                row,
                iid,
                kind='column',
                bundle='main+ground',
                key=None,
                rays=None,
                file=None,
                hit=False,
                cost_seconds=self._rate('strato_column_seconds_per_ray', FULL_MAIN_RAYS),
                platform_dependent=False,
                profile=row['strato'],
            )
            return

        config = dict(strato_old=p.old, strato_profile=profile)
        for name in ('main', 'ground'):
            bundle = g['bundles'][name]
            key = column_cache.cache_key(p.s.kernel, bundle, config, 'strato')
            path = Path(self.columns) / (key + '.npy') if self.columns else None
            self._add(
                row,
                'column:' + key,
                kind='column',
                bundle=name,
                key=key,
                rays=int(bundle.rays),
                file=str(path),
                hit=path is not None and column_stored(path),
                cost_seconds=self._rate('strato_column_seconds_per_ray', bundle.rays),
                platform_dependent=False,
                profile=row['strato'],
            )

    def _attach(self, row, p, state, profile):
        from sosfuse2.atmosphere.stratosphere import _geometry_key

        # The probe can represent several states. The key needs this state's
        # parameters, excluding stratosphere.ATTACH_OPTICS_PARAMS.
        p.s.fuse_state = state
        key = _geometry_key(p.s, p.scope, profile)
        root = self.attach_root
        path = root / f'attach_geometry_{key}.npz' if root is not None else None
        iid = 'attach:' + key if path is not None else 'attach:off:' + state['id']
        self._add(
            row,
            iid,
            kind='attach',
            key=key,
            lock=row['attach_lock'],
            file=str(path) if path is not None else None,
            hit=path is not None and path.is_file(),
            lock_done=root is not None and (root / (str(row['attach_lock']) + '.done')).is_file(),
            cost_seconds=self.costs['attach_miss_seconds'],
            platform_dependent=True,
        )

    def _host_items(self, row, p):
        for rec in p.records:
            kind = rec['kind']
            if row['strato'] is not None and kind in ('ground', 'ground_aerosol01'):
                continue
            if kind == 'sun02':
                cost = self.costs['host_sun02_seconds']
            elif kind == 'ground':
                cost = self.costs['host_ground_seconds']
            elif kind == 'ground_aerosol01':
                cost = None  # The producer uses candidate rays only. No measurement yet.
            else:
                cost = self._rate('density_column_seconds_per_ray', p.geometry['bundles']['main'].rays)
            path = Path(rec['folder']) / (rec['token'] + '.hcache')
            self._add(
                row,
                'host:' + rec['token'],
                kind='host_' + kind,
                key=rec['token'],
                file=str(path),
                hit=path.is_file(),
                cost_seconds=cost,
                platform_dependent=kind == 'sun02',
            )

    def _aerosol(self, row, state, height, g):
        from sosfuse2.atmosphere import tropo_profile
        from sosfuse2.solve.ray_geometry import TwoLayerGeometry
        from sosfuse2.solve.ray_geometry_cpu import read_column

        # Aerosol shape can depend on aod550, which is omitted from the ordinary probe key.
        own = SimpleNamespace(aerosol_profile=tropo_profile.build(state))
        tag = float(height).hex()
        if own.aerosol_profile is not None:
            tag = row['aerosol_profile'] = own.aerosol_profile['tag']
        iid = 'aerosol:%s:%s' % (g['signature'], tag)
        if iid in self.items:
            self._add(row, iid)
            return

        column = TwoLayerGeometry.column_path(SimpleNamespace(cache=g['folder'], s=own), height)
        try:
            source = json.loads((g['folder'] / 'source_height.json').read_text())['height']
        except (OSError, ValueError, KeyError):
            source = None
        same = tropo_profile.same_source(own, source, height)
        self._add(
            row,
            iid,
            kind='aerosol',
            key=column.name,
            file=str(column),
            hit=same or read_column(column, len(g['host']['dirs'])) is not None,
            cost_seconds=self.costs['aerosol_column_seconds'],
            platform_dependent=False,
        )


def collect(a, cfg, states, columns, attach_root):
    """Per-state dependencies, keyed cache items, probes, geometry and unit costs."""
    work = _WorkItems(a, cfg, columns, attach_root)
    with contextlib.ExitStack() as stack:
        scratch = a.scratch
        if scratch is None:
            tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix='plan-queue-', ignore_cleanup_errors=True))
            scratch = Path(tmp)
        rows = [work.for_state(state, scratch) for state in states]
    return rows, work.items, work.probes, work.geometry, work.costs


def commands(a, lists, columns, attach_root, out, res):
    from sosfuse2.jobs import pipeline

    work = (a.work_root or out.parent / 'work').resolve()
    base = [
        *paths.module_command('jobs.pipeline'),
        '--states',
        str(a.states.resolve()),
        '--plan',
        str(out.resolve()),
        '--geometry-cache',
        str(a.geometry_cache.resolve()),
        '--persistent',
        '--backend',
        'cupy',  # the plan is a full-grid CUDA queue; not left to --backend auto
        '--geometry-layers',
        str(a.geometry_layers),
    ]
    if a.geometry_layers == 1:
        base.append('--keep-geometry')
    if columns:
        base += ['--column-cache', str(Path(columns).resolve())]
    for key in ('settings_json', *QUEUE_OPTIONS):
        if getattr(a, key) is not None:
            value = getattr(a, key)
            base += ['--' + key.replace('_', '-'), str(value.resolve() if key == 'settings_json' else value)]
    # Both fixed: with --threads T the pipeline's own auto_workers would divide the whole host by T for every GPU.
    base += ['--workers', str(res['workers']), '--threads', str(res['column_workers'])]
    env = {'SOSFUSE2_COLUMN_WORKERS': str(res['column_workers'])}
    env['STRATO_ATTACH_CACHE'] = str(attach_root.resolve()) if attach_root is not None else 'off'
    queues = sum(bool(g['ids']) for g in lists)
    if queues > 1:
        # Left unset, these pools would divide the whole host inside every GPU's queue. A value the caller exported is kept.
        _, _, pools = pipeline.prep_workers(queues * res['workers'], 1, pipeline.default_workers(), os.environ)
        pools.pop('SOSFUSE2_COLUMN_WORKERS', None)  # set above
        env.update(pools)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    devices = [d.strip() for d in visible.split(',')] if visible is not None else None
    for g in lists:
        if not g['ids']:
            continue
        index = g['gpu']
        if devices is not None and (index >= len(devices) or devices[index] in ('', '-1')):
            raise ValueError('E_PLAN_ARGUMENTS: insufficient devices in CUDA_VISIBLE_DEVICES')
        device = devices[index] if devices is not None else str(index)
        cmd = base + [
            '--plan-gpu',
            str(g['gpu']),
            '--work-root',
            str(work / (f'gpu{g["gpu"]}' if len(lists) > 1 else 'queue')),
        ]
        extra = dict(env)
        if len(lists) > 1:
            cmd += ['--gpu-lock', str(pipeline.default_gpu_lock(device))]
        if len(lists) > 1 or devices is not None:
            extra['CUDA_VISIBLE_DEVICES'] = device
        g['command'] = ' '.join([f'{k}={shlex.quote(v)}' for k, v in extra.items()] + [shlex.quote(x) for x in cmd])


def summary(plan):
    rows = {r['id']: r for r in plan['states']}
    items = plan['items']
    lines = []
    inp = plan['inputs']
    geo = plan['geometry']
    lines.append(
        f"QUEUE PLAN  {inp['states']}  states={len(rows)}  gpus={len(plan['gpus'])}  workers/gpu={plan['workers_per_gpu']}"
        f"  column workers={plan['resources']['column_workers']}"
        f"  cost profile={plan['cost_profile']['name']}  host={plan['host']['machine']}"
    )
    for g in geo:
        lines.append(
            f"geometry endpoints_{g['signature']}: "
            + (
                f"complete (main {g['rays']['main']:,} rays, ground {g['rays']['ground']:,})"
                if g['complete']
                else 'NOT built (cold geometry; column keys unknown)'
            )
        )

    def fmt(value):
        return 'unmeasured' if value is None else f'{value:.1f} s'

    lines.append('COLUMN GROUPS (stratosphere columns, column_cache)')
    for grp in plan['groups']['column']:
        lines.append(
            f"  {grp['label']:<26} states={len(grp['states']):<3} "
            + '  '.join(
                f"{items[i]['bundle']} {str(items[i]['key'])[:16]} {'hit' if items[i]['hit'] else 'MISS'} {fmt(items[i]['cost_seconds'])}"
                for i in grp['items']
            )
            + f"  rep={grp['representative']}"
        )
    lines.append('ATTACH GROUPS (lock = attach_lock_name, file = _geometry_key; platform-dependent)')
    for grp in plan['groups']['attach']:
        lines.append(
            f"  {grp['lock']}  key {grp['key'][:16]}  {'hit' if grp['hit'] else 'MISS'}  lock_done={grp['lock_done']}"
            f"  states={len(grp['states'])}  rep={grp['representative']}"
        )
    other = [(i, it) for i, it in items.items() if it['kind'] not in ('column', 'attach')]
    if other:
        lines.append('HOST / AEROSOL / GEOMETRY ITEMS')
        for i, it in other:
            lines.append(
                f"  {it['kind']:<16} {str(it['key'])[:24]:<24} {'hit' if it['hit'] else 'MISS'}  {fmt(it['cost_seconds'])}"
                f"  states={len(it['states'])}  rep={it.get('owner')}"
            )
    for g in plan['gpus']:
        if not g['ids']:
            continue
        lines.append(
            f"GPU {g['gpu']} order (est {g['est_seconds']:.0f} s; first wave = first {plan['workers_per_gpu']}):"
        )
        for k, i in enumerate(g['ids']):
            row = rows[i]
            tag = row['role']
            if tag == 'representative':
                tag += f" cold {row['cold_seconds']:.1f} s wall ({row['cold_cpu_seconds']:.1f} s serial)"
            if row['waits_for']:
                tag += f" after {','.join(row['waits_for'])}"
            lines.append(f"  {k + 1:>3}. {i:<36} {tag}")
        for w in g['expected_waits']:
            lines.append(
                f"  ! {w['id']} starts in the first wave and waits on {','.join(w['waits_for'])} (no warm state to run instead)"
            )
        lines.append('  ' + g['command'])
    cold = plan['cold_cpu_seconds']
    lines.append(
        f"cold CPU (missing items once each, serial, profile {plan['cost_profile']['name']}): {cold['total_known']:.1f} s known"
        + (f" + {len(cold['unmeasured_items'])} unmeasured item(s)" if cold['unmeasured_items'] else '')
        + '  by kind: '
        + ', '.join(f'{k} {v:.1f} s' for k, v in cold['by_kind'].items())
        + f"\n  with {plan['resources']['column_workers']} column worker(s) (speed-up {plan['resources']['column_speedup']:.2f}"
        f" on column/endpoint02): {cold['wall_known_with_column_workers']:.1f} s wall if one state did all of it"
        f"\n  workers: {plan['resources']['workers_basis']}\n  column workers: {plan['resources']['column_workers_basis']}"
    )
    return '\n'.join(lines) + '\n'


def _cache_roots(a):
    root = a.cache_root or a.geometry_cache
    columns = a.column_cache or root / 'column_cache'
    if a.attach_cache is not None:
        return columns, a.attach_cache
    if a.cache_root:
        return columns, root / 'attach_cache'
    env = os.environ.get('STRATO_ATTACH_CACHE', '').strip()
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


def _inputs(a, ids, files, columns, attach_root):
    from sosfuse2.precompute import host_cache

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
        host_cache_enabled=host_cache.enabled(),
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


def plan_queue(a):
    import numpy as np

    if a.gpus < 1 or (a.workers_per_gpu is not None and a.workers_per_gpu < 1):
        raise ValueError('E_PLAN_ARGUMENTS: positive --gpus and --workers-per-gpu required')
    cfg, ids, states, files = planning_states(a)
    columns, attach_root = _cache_roots(a)
    if a.column_workers is not None and a.column_workers < 1:
        raise ValueError('E_PLAN_ARGUMENTS: positive --column-workers required')
    res = resources(a, len(ids))
    workers = res['workers']
    inputs = _inputs(a, ids, files, columns, attach_root)
    started = time.monotonic()
    rows, items, probes, geometry, costs = collect(a, cfg, states, columns, attach_root)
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
    commands(a, lists, columns, attach_root, a.out, res)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    text = summary(plan)
    write_json(a.out, plan, indent=1)
    write_text(a.out.with_suffix(a.out.suffix + '.txt'), text)
    print(text, end='', flush=True)
    return plan


def main(argv=None):
    command = parser()
    args = command.parse_args(argv)
    try:
        plan_queue(args)
    except ValueError as exc:
        if not str(exc).startswith('E_PLAN_'):
            raise
        command.error(str(exc))
    return 0


if __name__ == '__main__':
    sys.exit(main())
