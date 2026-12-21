"""Exact accepted angular/path quadrature, compact ray endpoints, no samples.

Small transient packs serve both backends and are independent of the choice
of production geometry residency. All mutable paths are under the caller's cache folder (the work root by default).
"""

import hashlib
import json
import os
import shutil
import time
from functools import partial
from pathlib import Path

import numpy as np

from ..backends.flags import GROUND_FLUX, MOMENTS
from ..atmosphere import tropo_profile
from ..atmosphere.components import MOLECULAR_COLUMNS
from ..backends import numpy_reference
from ..foundation import content_identity as source_identity, dependencies, paths
from ..foundation.atomic_io import write_json
from ..foundation.timers import stage
from ..foundation.top import Domain
from ..precompute import endpoint_identity
from ..precompute.packed_cache import DTYPES as DTYPES, FIELDS as FIELDS, TRAIL as TRAIL, SerialPackedCache
from ..rays.shell_segments import incoming_rays
from . import source_solver
from .bundle_columns import density_key
from .source_solver import Kernel as Kernel, load_engine

# Existing imports of the bundle and its device helpers continue to work here.
from .ray_bundle import (
    Bundle,
    _csr_loop as _csr_loop,
    _csr_vector as _csr_vector,
    device_geometry as device_geometry,
    device_paths as device_paths,
    layer_paths as layer_paths,
    packed_bundles,
    shadow_interval as shadow_interval,
    upload_geometry as upload_geometry,
)


def normal_state():
    return next(s for s in json.loads((paths.ASSETS / 'states_v1.json').read_text())['states'] if s['id'] == 'normal')


def pack(p, d, n, s, scope, weights=None, ground=True):
    p = np.broadcast_to(p, d.shape).copy()
    d = np.ascontiguousarray(d, 'f8')
    old = scope.b.sh.old
    edges = old.probe.boundaries(p, d)
    end = edges[:, -1]
    dot = np.sum(p * d, -1)
    pp = np.sum(p * p, -1)
    more = []
    for height in getattr(old, 'domain', Domain()).extra_shells:
        disc = dot * dot - pp + (6371.0 + height) ** 2
        for sign in (-1, 1):
            rr = -dot + sign * np.sqrt(np.maximum(disc, 0))
            more.append(np.where((disc > 0) & (rr > 0) & (rr < end), rr, end))
    edges = np.sort(np.column_stack([edges, *more]), axis=-1)
    qa = p[:, None, :] + edges[:, :-1, None] * d[:, None, :]
    qb = p[:, None, :] + edges[:, 1:, None] * d[:, None, :]
    lower = np.sum(qa * qa, axis=-1) <= np.sum(qb * qb, axis=-1)
    B = scope.basis_at(p)
    qe = p + end[:, None] * d
    re = np.linalg.norm(qe, axis=-1)
    ch = np.arccos(np.clip(qe[:, 2] / re, -1, 1))
    j = np.clip(np.searchsorted(s.geo.chi, ch, side='right') - 1, 0, len(s.geo.chi) - 2)
    f = np.clip((ch - s.geo.chi[j]) / (s.geo.chi[j + 1] - s.geo.chi[j]), 0, 1)
    joint = {}
    if ground:
        from ..rays.ray_columns import integrate, replace

        optics = getattr(s, 'density_optics', None)
        profile = getattr(s, 'strato', {}).get('profile')
        col, corrected, strato = integrate(
            p, d, old, 24, legacy=True, optics=optics, profile=profile, edges=edges, main=True
        )
        # Numerically equivalent to old.total_columns(p,d,24) at rtol 1e-3, plus independent sidecars.
        if optics is not None:
            joint['density'] = replace(col, corrected, optics)[:, MOLECULAR_COLUMNS].astype('f4')
        if strato is not None:
            joint['strato'] = strato.astype('f4')
    else:
        col = np.zeros((len(d), 5), 'f8')
    return dict(
        p=p,
        d=d,
        edges=edges,
        lower=lower,
        target=B,
        dloc=np.einsum('nij,ni->nj', B, d),
        weight=np.ones(len(d), 'f8') if weights is None else weights,
        end_index=j.astype('i4'),
        end_fraction=f,
        end_columns=col,
        hits_ground=re < 6371.0 + 1e-5,
        nq=n,
        **({'curved_view': True} if not ground and getattr(s, 'observer_refraction', False) else {}),
        **({'_joint': joint} if joint else {}),
    )


def create(output, grid='selftest', wavelengths=(550.0,), backend='numpy', block_size=128, state=None):
    with stage('solver_create'):
        return _create(output, grid, wavelengths, backend, block_size, state)


def _create(output, grid, wavelengths, backend, block_size, state):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    engine = load_engine()
    if state is None:
        state = normal_state()

    from ..atmosphere.density import profile_step_km, kernel_kwargs

    kw = kernel_kwargs(profile_step_km(state))  # Kernel compiles the state's PROFILE node count (none at 0.5).
    s, scope, settings = engine.create(
        state,
        output,
        grid,
        4,
        wavelengths,
        prepare_ground=False,
        kernel_factory=partial(source_solver.Kernel, backend=backend, block_size=block_size, **kw),
        aerosol=tropo_profile.engine_hooks(state),
    )
    scope.attach_profiles(s, state)
    s.geo.pack = lambda p, d, n: pack(p, d, n, s, scope, ground=False)
    return s, scope, settings


def subset(g, index):
    return {k: v[index] if isinstance(v, np.ndarray) else v for k, v in g.items()}


class TransientGeometry:
    """Small reference/selftest geometry; never enables a full production cache."""

    def __init__(self, s, scope):
        self.s = s
        self.scope = scope
        self.groups = {}
        self.bundle = None
        self.ground_bundle = None
        self.stats = dict(cells=0, rays=0, samples=0, compact_bytes=0, scope='transient reduced validation geometry')

    def cell(self, cell):
        if cell not in self.groups:
            with stage('geometry_cell_build'):
                s = self.s
                b = self.scope.b
                ih, ic = divmod(cell, len(s.geo.chi))
                r = 6371.0 + s.geo.h[ih]
                ch = s.geo.chi[ic]
                loc, w = b.legacy.incoming(r, ch, s.geo.cfg['nmu'], s.geo.cfg['nphi'], 4.0, True)
                p, d = incoming_rays(b.sh.old.probe.frame, r, ch, loc)
                g = pack(p, d, s.geo.cfg['path_n'], s, self.scope, w)
                self.groups[cell] = g
                self.stats['cells'] += 1
                self.stats['rays'] += len(d)
                self.stats['samples'] += int((np.diff(g['edges'], axis=1) > 1e-8).sum()) * g['nq']
        return self.groups[cell]

    def evaluate(self, s, field, first=False, phase=MOMENTS, ground_only=False, boundary=None, timed=False):
        xp = s.kernel.xp
        count = len(s.geo.chi) if ground_only else s.geo.ns
        if xp is not np:
            attr = 'ground_bundle' if ground_only else 'bundle'
            bundle = getattr(self, attr)
            if bundle is None:
                bundle = Bundle([self.cell(i) for i in range(count)], xp, refraction=hasattr(s, 'solar_beams'))
                setattr(self, attr, bundle)
                self.stats['compact_bytes'] = max(self.stats['compact_bytes'], bundle.bytes)
            moment, flux, _ = s.kernel.launch(bundle, s, field, first, phase, boundary, timed)
            return moment, flux
        from ..backends import mlx_backend

        if mlx_backend.enabled():
            result = mlx_backend.evaluate(self, s, field, first, phase, ground_only, boundary)
            if result is not None:
                return result
        moments = np.zeros((count, 4 + s.kernel.K, s.W), 'f8')
        flux = np.empty((count, s.W), 'f8')
        for i in range(count):
            g = self.cell(i)
            c = s.kernel.setup(s, g['nq'])
            with stage('launch_first' if first else 'launch_ground' if phase == GROUND_FLUX else 'launch_warm'):
                value, Y = numpy_reference.transport(g, c, field, first, boundary, s.kernel.metrics, return_basis=True)
                moments[i], flux[i] = numpy_reference.project(g, value, c, Y, ground_only=phase == GROUND_FLUX)
        return moments, flux


def filled_transient(s, scope):
    """Prepare every reduced-grid cell before timing source iteration."""
    geometry = TransientGeometry(s, scope)
    for i in range(s.geo.ns):
        geometry.cell(i)
    return geometry


def publish_json(path, record):
    """Compact completion and source-height records retain their original formatting."""
    write_json(path, record, indent=None)


class PackedCache(SerialPackedCache):
    """A packed writer with a worker setting bound to this cache instance."""

    def __init__(self, folder, *, workers=None):
        super().__init__(folder)
        from .ray_geometry_parallel import worker_setting

        self._workers = worker_setting() if workers is None else workers

    def build(self, ncell, cell_arrays, progress=None):
        from .ray_geometry_parallel import build_cells

        return build_cells(super().build, self._workers, ncell, cell_arrays, progress)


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

    content['column_method'] = column_identity()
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


def aerosol_column(arrays, height, chunk=50_000, workers=None, profile=None, domain=Domain()):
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

    if ct.method() != 'gl24':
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
            out[lo:hi] = ct.column(spec, starts[owner], dirs[lo:hi], end)
        return out
    from concurrent.futures import ThreadPoolExecutor

    if workers is None:
        try:
            workers = int(os.environ.get('OMP_NUM_THREADS', '4'))
        except ValueError:
            workers = 4  # an OMP_NUM_THREADS such as '4,2' or '' is not a worker count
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


class EndpointCells(TransientGeometry):
    """Read v1 cells or compute their arrays. No output directory or device is needed by workers."""

    def __init__(self, s, scope, legacy):
        super().__init__(s, scope)
        self.legacy = legacy
        self._joint_cells = {}
        self.stats['legacy_cells_read'] = 0

    def cached_cell(self, i):
        """Original v1 cell: read from the legacy folder if complete, else generate (not stored)."""
        folder = self.legacy / f'cell_{i:05d}'
        marker = folder / 'complete.json'
        if marker.exists():
            with stage('geometry_legacy_read'):
                meta = json.loads(marker.read_text())
                arrays = {
                    name: np.load(folder / (name + '.npy'), mmap_mode='r', allow_pickle=False) for name in meta['keys']
                }
            self.stats['legacy_cells_read'] += 1
            return arrays, meta
        g = self.cell(i)
        bundle = Bundle([g], np)
        self._joint_cells[i] = g.get('_joint', {})
        meta = dict(
            keys=list(bundle.arrays),
            rays=bundle.rays,
            edges=len(bundle.arrays['edges']),
            bytes=bundle.bytes,
            samples=int((np.diff(g['edges'], axis=1) > 1e-8).sum()) * g['nq'],
            nq=bundle.nq,
        )
        self.groups.clear()
        return bundle.arrays, meta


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
        return PackedCache(self.cache / 'packed')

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
        return aerosol_column(host, height, profile=tropo_profile.column_function(self.s), domain=self.s.kernel.domain)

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
        from .ray_geometry_cpu import load_or_build_column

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
        if host_cache.enabled() and optics is not None:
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
        if host_cache.enabled() and optics is not None:
            # Installed bytes already include the density correction. Prefixes
            # share those exact bytes, including the current state's col1.
            key = density_key(optics)
            self.bundle.density_columns = {key: self.bundle.arrays['end_col']}
            self.ground_bundle.density_columns = {key: self.ground_bundle.arrays['end_col']}


class EndpointTwoLayerGeometry(TwoLayerGeometry):
    """Use the shared endpoint identity for the pipeline and its planner."""

    _version = endpoint_identity.SIGNATURE_VERSION
