"""Survey of the work a queue would do: the cache items each state needs and whether a cache already holds them.

One probe per optical class builds the calculator's own solver with the cold work left out, and the item keys come
from the calculator's own functions. No cache is written.
"""

import contextlib
import copy
import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from ..foundation.content_identity import raw_sha
from .queue_schedule import FULL_MAIN_RAYS, cost_profile


class _Skip(Exception):
    """Not a host_cache.CacheUnavailable, so no uncached fallback runs."""


@contextlib.contextmanager
def recording(records):
    """host_cache.cached records (kind, token, folder) instead of reading or writing; sun02 is computed in memory
    (its corrected sun columns enter the attach key), ground and endpoint02 are skipped.  prepare_ground asks for
    'ground_aerosol01' right after 'ground', so that record is added here with the key the producer builds."""
    from ..precompute import host_cache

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
    from ..atmosphere.density import options, build, profile_identity, profile_step_km
    from ..atmosphere.tropo_profile import LEGACY_BLOCKS, config, canonical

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
    from ..solve.build import create_configured
    from ..solve.configuration import kernel_wavelengths, resolve_settings, wavelength_chunks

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
    from ..solve import ray_geometry as gm
    from ..solve.ray_geometry_cpu import geometry_class
    from ..solve.ray_bundle import packed_bundles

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
    from ..precompute import host_cache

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
    from ..atmosphere.density import profile_identity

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
        from ..precompute import host_cache
        from ..solve.source_solver import Kernel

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
        """What probe() returned for the class of this state, with its index, geometry and seconds."""
        started = time.monotonic()
        key = probe_class(state)
        if key in self.probes:
            return self.probes[key]

        index = len(self.probes)
        a = self.args
        p = probe(state, self.cfg, a.geometry_cache, scratch / f'probe_{index}')
        g = geometry_layer(p.s, a.geometry_cache, a.geometry_layers, self.kernel)
        seconds = time.monotonic() - started
        records = list(p.records)
        if (
            getattr(p.s, 'density_optics', None) is not None
            and self.host_enabled
            and a.geometry_layers == 2
            and g['complete']
        ):
            records.append(endpoint_record(p.s, g['host'], g['folder'], g['signature']))
        found = SimpleNamespace(**{**vars(p), 'index': index, 'geometry': g, 'seconds': seconds, 'records': records})
        self.probes[key] = found
        self.geometry[g['signature']] = g
        return found

    def for_state(self, state, scratch):
        from ..atmosphere.stratosphere import profile_config, tau_of
        from ..precompute.attach_cache import attach_lock_name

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
        from ..precompute import column_cache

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
        from ..atmosphere.stratosphere import _geometry_key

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
        from ..atmosphere import tropo_profile
        from ..solve.ray_geometry import TwoLayerGeometry
        from ..solve.ray_geometry_cpu import read_column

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
