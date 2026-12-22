"""Exact accepted angular/path quadrature, compact ray endpoints, no samples.

Small transient packs serve both backends and are independent of the choice
of production geometry residency. All mutable paths are under the caller's cache folder (the work root by default).
"""

import hashlib
import os
import json
import shutil
import time
from functools import partial
from pathlib import Path

import numpy as np

from ..backends.flags import MOMENTS
from ..atmosphere import tropo_profile
from ..atmosphere.components import MOLECULAR_COLUMNS
from ..foundation import content_identity as source_identity, dependencies, paths
from ..foundation.atomic_io import write_json
from ..foundation.timers import stage
from ..foundation.top import Domain
from ..precompute import endpoint_identity
from . import aerosol_column_store as store, source_solver
from .bundle_columns import density_key
from .endpoint_cells import EndpointCells, PackedCache, TransientGeometry, pack
from .source_solver import load_engine
from .ray_bundle import packed_bundles


def normal_state():
    return next(s for s in json.loads((paths.ASSETS / 'states_v1.json').read_text())['states'] if s['id'] == 'normal')


def create(output, grid='selftest', wavelengths=(550.0,), backend='numpy', block_size=128, state=None, *, settings=None):
    with stage('solver_create'):
        return _create(output, grid, wavelengths, backend, block_size, state, settings)


def _create(output, grid, wavelengths, backend, block_size, state, settings):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    engine = load_engine()
    if state is None:
        state = normal_state()

    from ..atmosphere.density import profile_step_km, kernel_kwargs

    if settings is None:
        from .solver_settings import SolverSettings

        settings = SolverSettings.from_environment(os.environ)
    kw = kernel_kwargs(profile_step_km(state))  # Kernel compiles the state's PROFILE node count (none at 0.5).
    s, scope, grid_settings = engine.create(
        state,
        output,
        grid,
        4,
        wavelengths,
        prepare_ground=False,
        settings=settings,
        kernel_factory=partial(
            source_solver.Kernel, backend=backend, block_size=block_size, **kw,
            transport=settings.transport, device=settings.device, mlx=settings.mlx, diagnostics=settings.diagnostics,
        ),
        aerosol=tropo_profile.engine_hooks(state),
    )
    scope.attach_profiles(s, state)
    s.geo.pack = lambda p, d, n: pack(p, d, n, s, scope, ground=False)
    return s, scope, grid_settings


def filled_transient(s, scope):
    """Prepare every reduced-grid cell before timing source iteration."""
    geometry = TransientGeometry(s, scope)
    for i in range(s.geo.ns):
        geometry.cell(i)
    return geometry


def publish_json(path, record):
    """Compact completion and source-height records retain their original formatting."""
    write_json(path, record, indent=None)


def identity(s, version):
    """Identify legacy cells (v1), packed arrays (v2) or a shared layer (v3 and the current pipeline)."""
    if version == endpoint_identity.SIGNATURE_VERSION:
        return endpoint_identity.identity(s)

    upstream = [paths.PKG / name for name in endpoint_identity.UPSTREAM]
    files = {paths.rel(p): source_identity.file_sha(p) for p in upstream}
    if version == 1:
        # The legacy geometry source is optional. If unavailable, use a sentinel
        # so no legacy folder matches and the cells are generated instead.
        root = paths.sky_sos_root()
        code_file = (root / 'scripts/sosfuse/geometry.py') if root is not None else None
        files['sosfuse/geometry.py'] = (
            source_identity.file_sha(code_file) if code_file is not None and code_file.is_file() else 'unavailable'
        )
    else:
        for name in dependencies.files('packed_geometry'):
            path = paths.PKG / name
            files[paths.rel(path)] = source_identity.file_sha(path)

    content = dict(
        domain=getattr(s.kernel, 'domain', Domain()).identity(),
        h=s.geo.h.tolist(),
        chi=s.geo.chi.tolist(),
        cfg=s.geo.cfg,
        height=s.kernel.height,
        version=version,
        files=files,
    )
    from ..atmosphere.slant_columns import identity as column_identity

    content['column_method'] = column_identity(s.ctx.b.sh.old.columns.main_method)
    from ..atmosphere.slant_columns import molecular

    content['minor_profiles'] = [molecular(None, k) for k in (2, 3)]
    if version == 3:
        del content['height']
        content['layer'] = 'common: all endpoint arrays; end_col[:,1] replaced per scale height'
    profile = tropo_profile.of(s)
    # Two-layer aerosol: v1/v2 caches hold this state's end_col[:,1], so the profile joins their identity (absent = unchanged).
    if profile is not None and version != 3:
        content['aerosol_profile'] = profile['canonical']
    return content, hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:20]


def aerosol_column(arrays, height, chunk=50_000, profile=None, domain=Domain(), *, workers, method, table_cache):
    """end_columns[:,1] from cached endpoints, operation-identical to
    the total column calculation used by pack() (the integrate(...) call in this module).

    Same segment endpoints (the CSR keeps every diff>0 interval, and a dropped
    zero-width interval never has diff>1e-8), same per-segment expressions and
    the same (A,24,3) reduction shape, so every per-ray sum sees the same
    operands in the same order.  It skips probe.boundaries/sort (endpoints are
    cached), the unused prefix/cumsum/tau of geometry_segments and the Rayleigh/
    ozone columns.  Rays are grouped in chunks (all operations are per ray), run
    on `workers` threads (NumPy releases the GIL).  Returns f4.
    profile: None = exp(-max(h,0)/height) (historical expression); else the two-layer callable of
    tropo_profile.column_function, the same function used by the engine profiles.
    """
    from ..atmosphere import slant_columns as ct

    if method != 'gl24':
        spec = ct.descriptor('exp', height=float(height)) if profile is None else profile.descriptor()
        spec = ct.lower_descriptor(spec, domain)
        dirs = arrays['dirs']
        co = arrays['cell_off']
        starts = arrays['starts']
        out = np.empty(len(dirs), 'f4')
        for lo in range(0, len(dirs), 32768):
            hi = min(lo + 32768, len(dirs))
            owner = np.searchsorted(co, np.arange(lo, hi), side='right') - 1
            end = arrays['edges'][arrays['edge_off'][lo + 1 : hi + 1].astype('i8') - 1]
            out[lo:hi] = ct.column(spec, starts[owner], dirs[lo:hi], end, method=method, table_cache=table_cache)
        return out
    from concurrent.futures import ThreadPoolExecutor

    R = 6371.0
    H = float(height)
    cell_off = np.asarray(arrays['cell_off'], 'i8')
    starts = np.asarray(arrays['starts'])
    dirs = np.asarray(arrays['dirs'])
    edge_off = np.asarray(arrays['edge_off']).astype('i8')
    edges = np.asarray(arrays['edges'])
    x, w = np.polynomial.legendre.leggauss(24)
    u, wu = (x + 1) / 2, w / 2  # Map the Gauss-Legendre nodes and weights to [0, 1].
    rays = len(dirs)
    out = np.empty(rays, 'f4')
    owner = np.repeat(np.arange(len(starts)), np.diff(cell_off))

    def run(lo):
        hi = min(rays, lo + chunk)
        counts = edge_off[lo + 1 : hi + 1] - edge_off[lo:hi]
        m = int(counts.max())
        E = edges[edge_off[lo:hi, None] + np.minimum(np.arange(m)[None, :], counts[:, None] - 1)]
        p = starts[owner[lo:hi]]
        d = np.ascontiguousarray(dirs[lo:hi])
        acc = np.zeros(hi - lo)
        for k in range(m - 1):
            active = np.flatnonzero(E[:, k + 1] - E[:, k] > 1e-8)
            if not len(active):
                continue
            a, b = E[active, k, None], E[active, k + 1, None]
            pa, da = p[active], d[active]
            ra = np.sum((pa + a * da) ** 2, -1)
            rb = np.sum((pa + b * da) ** 2, -1)
            lower = (ra <= rb)[:, None]
            t = np.where(lower, a + (b - a) * u * u, b - (b - a) * (1 - u) ** 2)
            ds = np.where(lower, 2 * (b - a) * u * wu, 2 * (b - a) * (1 - u) * wu)
            q = pa[:, None, :] + t[..., None] * da[:, None, :]
            r = np.sqrt(np.sum(q * q, -1))
            # profiles(h)*ds[...,None] restricted to column 1; columns 0/2 are 0.
            z = np.zeros(r.shape + (3,))
            h = r - R
            aerosol = np.exp(-np.maximum(h, 0) / H) if profile is None else profile(h)
            if domain.top_km > domain.lower_end:
                aerosol = np.where(h > domain.lower_end, 0, aerosol)
            z[..., 1] = aerosol * ds
            acc[active] += np.sum(z, axis=1)[:, 1]
        out[lo:hi] = acc.astype('f4')

    with ThreadPoolExecutor(max(1, int(workers))) as pool:
        list(pool.map(run, range(0, rays, chunk)))
    return out


def aerosol_column_pack_route(arrays, old):
    """Timing/cross-check only: the pack() route, old.total_columns per cell."""
    cell_off = np.asarray(arrays['cell_off'], 'i8')
    starts = np.asarray(arrays['starts'])
    dirs = np.asarray(arrays['dirs'])
    out = np.empty(len(dirs), 'f4')
    for i in range(len(starts)):
        lo, hi = cell_off[i : i + 2]
        d = np.ascontiguousarray(dirs[lo:hi], 'f8')
        p = np.broadcast_to(starts[i], d.shape).copy()
        out[lo:hi] = old.total_columns(p, d, 24)[:, 1].astype('f4')
    return out


class ResidentGeometry(EndpointCells):
    """Endpoint-resident option (~0.87 GB), explicitly selected.

    The device arrays come from one PackedCache (few contiguous files). If
    a compatible v1 per-cell cache (endpoints_<v1 signature>/cell_*)
    exists it is read (never written) and converted; otherwise cells are
    generated.  Device input remains resident for every wavelength/iteration.
    """

    _version = 2

    @classmethod
    def cache_identity(cls, s):
        return identity(s, cls._version)

    def __init__(self, s, scope, cache, *, prepare_on_host=False):
        if s.kernel.xp is np and not prepare_on_host:
            raise ValueError('E_RESIDENT_BACKEND: production residency requires CUDA')
        content, signature = self.cache_identity(s)
        legacy_content, legacy = identity(s, 1)
        self.root = Path(cache)
        self.cache = self.root / ('endpoints_' + signature)
        self.cache.mkdir(parents=True, exist_ok=True)
        folder = self.find_legacy(legacy, legacy_content, s.geo.ns)
        super().__init__(s, scope, folder)
        write_json(self.cache / 'identity.json', content)
        self.stats.update(
            scope='endpoint-resident option, no samples',
            signature=signature,
            legacy_signature=legacy,
            build_seconds=0.0,
            upload_seconds=0.0,
            load_seconds=0.0,
        )
        self._host_offsets = None

    def find_legacy(self, legacy, content, cells):
        return self.root / ('endpoints_' + legacy)

    def packed(self):
        return PackedCache(self.cache / 'packed', workers=self.scope.preparation.geometry_workers)

    def write_cells(self, write, workers, ncell, progress):
        """Compute this geometry's cells in the worker pool. PackedCache.build calls it for cached_cell."""
        from .ray_geometry_parallel import build_cells

        return build_cells(write, workers, ncell, self.cached_cell, progress)

    def build_packed(self):
        """CPU-only: build (or resume) the packed cache; no device access."""
        packed = self.packed()
        if packed.complete():
            return False
        if shutil.disk_usage(self.cache).free < 2 * 1024**3:
            raise RuntimeError('E_DISK_LOW: need ~0.9 GB packed cache plus 1 GiB reserve')
        started = time.perf_counter()
        last = [started]

        def progress(i):
            if time.perf_counter() - last[0] >= 30:
                print(
                    f'SOSFUSE GEOMETRY cell={i}/{self.s.geo.ns} seconds={time.perf_counter() - started:.1f}', flush=True
                )
                last[0] = time.perf_counter()

        with stage('geometry_cache_build'):
            packed.build(self.s.geo.ns, self.cached_cell, progress)
        self.stats['build_seconds'] = time.perf_counter() - started
        return True

    def host_arrays(self):
        self.build_packed()
        started = time.perf_counter()
        cells, self._joint_cells = self._joint_cells, {}
        if len(cells) == self.s.geo.ns:
            self._joint = {
                k: np.concatenate([cells[i][k] for i in range(self.s.geo.ns)])
                for k in ('density', 'strato')
                if all(k in cells[i] for i in range(self.s.geo.ns))
            }
        with stage('geometry_cache_load'):
            host, records = self.packed().open()
        if len(records) != self.s.geo.ns:
            raise RuntimeError('E_PACKED_CELLS: cache cell count differs from grid')
        self.stats['load_seconds'] = time.perf_counter() - started
        return host, records

    def install(self, host, records, replace=None):
        """Upload host arrays (replace: dict of host arrays overriding fields)."""
        self.bundle, self.ground_bundle, self._host_offsets = packed_bundles(
            self.s,
            host,
            replace=replace,
            stats=self.stats,
        )
        self.stats.update(
            cells=self.bundle.cells,
            rays=self.bundle.rays,
            samples=sum(m['samples'] for m in records),
            compact_bytes=self.bundle.bytes,
        )

    def prepare(self):
        if self.bundle is not None:
            return
        host, records = self.host_arrays()
        self.install(host, records)

    def prefix(self, rays):
        if self.bundle is None:
            self.prepare()
        layered = 'layers' in (getattr(self.s, 'density_optics', None) or {})
        return self.bundle.prefix(self.s.kernel, self._host_offsets, rays, layered=layered)

    def evaluate(self, s, field, first=False, phase=MOMENTS, ground_only=False, boundary=None, timed=False):
        self.prepare()
        bundle = self.ground_bundle if ground_only else self.bundle
        moment, flux, _ = s.kernel.launch(bundle, s, field, first, phase, boundary, timed)
        return moment, flux


class TwoLayerGeometry(ResidentGeometry):
    """COMMON endpoint layer (no scale height in its signature) +
    per-height aerosol column end_col[:,1].

    The common layer is any complete packed build; it may be converted from a compatible v1
    cache of ANY scale height (identity equal except height).  The aerosol column
    of the current height is loaded from the profile-specific column file or recomputed by
    aerosol_column() and stored.  The device end_col is the composite (rays,5)
    contiguous array, so kernel.cu's boundary attenuation reads this state's column.
    """

    _version = 3

    def find_legacy(self, legacy, mine, cells):
        """A v1 folder for another scale height can supply the common layer."""
        shared = {k: v for k, v in mine.items() if k not in ('height', 'aerosol_profile')}
        found = []
        for path in sorted(self.root.glob('endpoints_*/identity.json')):
            try:
                other = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(other, dict) or other.get('version') != 1 or 'height' not in other:
                continue
            if {k: v for k, v in other.items() if k != 'height'} != shared:
                continue
            if (path.parent / f'cell_{cells - 1:05d}' / 'complete.json').exists():
                found.append((other['height'] != mine['height'], path.parent, other['height']))
        if not found:
            return self.root / ('endpoints_' + legacy)
        found.sort(key=lambda f: (f[0], str(f[1])))
        self.legacy_height = found[0][2]
        return found[0][1]

    def column_path(self, height):
        name = tropo_profile.column_name(getattr(self, 's', None), height)
        return self.cache / 'aerosol' / f'{name}.f4'

    def recompute_column(self, host, height):
        old = self.scope.b.sh.old
        return aerosol_column(
            host, height, profile=tropo_profile.column_function(self.s), domain=self.s.kernel.domain,
            workers=self.scope.threads, method=old.columns.main_method, table_cache=old.table_cache,
        )

    def build_packed(self):
        journal = self.cache / 'packed' / 'journal.jsonl'
        resumed = not self.packed().complete() and journal.exists() and journal.stat().st_size > 0
        built = super().build_packed()
        source = self.cache / 'source_height.json'
        if built and resumed:
            publish_json(source, dict(height=None))
        elif built or not source.exists():
            # Height that produced the common end_col[:,1], only if one source built
            # every cell in this process (all legacy or all generated); else unknown.
            read = self.stats.get('legacy_cells_read', 0)
            h = None
            if built and read == self.s.geo.ns:
                h = getattr(self, 'legacy_height', None)
            elif built and read == 0:
                h = (
                    self.s.kernel.height if tropo_profile.of(self.s) is None else None
                )  # a two-layer build is no scale height's column
            publish_json(source, dict(height=h))
        return built

    def prepare(self):
        if self.bundle is not None:
            return
        host, records = self.host_arrays()
        height = self.s.kernel.height
        started = time.perf_counter()
        column, how, source = load_or_build_column(self, host)
        end_col = np.array(host['end_col'])
        end_col[:, 1] = column
        self.stats.update(
            aerosol_height=height,
            aerosol_column=how,
            aerosol_column_seconds=time.perf_counter() - started,
            common_source_height=source,
        )
        if tropo_profile.of(self.s) is not None:
            self.stats['aerosol_profile'] = tropo_profile.of(self.s)['tag']
        from ..precompute import host_cache

        optics = getattr(self.s, 'density_optics', None)
        if self.scope.preparation.host_cache and optics is not None:
            end_col[:, MOLECULAR_COLUMNS] = host_cache.endpoint_columns(
                self.s,
                host,
                optics,
                self.cache,
                self.stats['signature'],
                prepared=getattr(self, '_joint', {}).get('density'),
            )
        self.install(host, records, dict(end_col=end_col))
        joint = self.__dict__.pop('_joint', {})
        if 'strato' in joint:
            for bundle in (self.bundle, self.ground_bundle):
                bundle.prepared_strato = joint['strato'][: bundle.rays]
        if self.scope.preparation.host_cache and optics is not None:
            # Installed bytes already include the density correction. Prefixes
            # share those exact bytes, including the current state's col1.
            key = density_key(optics, self.scope.b.sh.old.columns)
            self.bundle.density_columns = {key: self.bundle.arrays['end_col']}
            self.ground_bundle.density_columns = {key: self.ground_bundle.arrays['end_col']}


class EndpointTwoLayerGeometry(TwoLayerGeometry):
    """Use the shared endpoint identity for the pipeline and its planner."""

    _version = endpoint_identity.SIGNATURE_VERSION


def load_or_build_column(geometry, host=None):
    """Return the checked values, how they were obtained and the original source height."""
    result = resolve_column(geometry, host)
    return result.values, result.method, result.source_height


def resolve_column(geometry, host=None):
    """Read one snapshot. After a miss, retry under the shared per-height writer lock."""
    import fcntl
    from ..atmosphere.tropo_profile import same_source
    from ..foundation.timers import stage

    height = geometry.s.kernel.height
    preparing_on_cpu = host is None
    path = geometry.column_path(height)
    rays = store.packed_ray_count(geometry) if host is None else len(host['dirs'])
    known_size = rays is not None
    if rays is None:
        host, _ = geometry.host_arrays()
        rays = len(host['dirs'])
    source = json.loads((geometry.cache / 'source_height.json').read_text())['height']
    with stage('aerosol_column_load'):
        column = store.read_column(path, rays)
    if column is not None:
        return store.Column(column, 'cached', source, ready=known_size)
    path.parent.mkdir(exist_ok=True)
    with path.with_suffix('.f4.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        column = store.read_column(path, rays)
        if column is not None:
            return store.Column(column, 'cached', source, ready=False)
        if host is None:
            host, _ = geometry.host_arrays()
        started = time.monotonic()
        if same_source(geometry.s, source, height):
            column = np.array(host['end_col'][:, 1])
            how = 'common layer (same height)'
        else:
            with stage('aerosol_column_compute'):
                column = geometry.recompute_column(host, height)
            how = 'computed'
        column = store.write_column(path, column, len(host['dirs']))
        if preparing_on_cpu:
            print(f'CPU_AEROSOL_COLUMN height={height} how={how} seconds={time.monotonic() - started:.2f}', flush=True)
        return store.Column(column, how, source, ready=False)
