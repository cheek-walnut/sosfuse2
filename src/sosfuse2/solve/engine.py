"""CPU reference engine with an explicit context for each state."""

import collections
import ctypes
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import types
import warnings
from collections.abc import Mapping
from functools import cache, partial
from pathlib import Path

import numpy as np

from ..foundation import dependencies, paths
from ..foundation.top import NORMALIZATION_TOP_KM, Domain
from ..rays import (
    shell_segments,
    incoming_quadrature,
    incoming_rings,
    zenith_interpolation,
)
from ..atmosphere import extinction
from . import engine_core
from ..foundation import content_identity as source_identity
from ..atmosphere.tropo_profile import ExponentialProfile

ROOT = paths.PKG  # package sources and assets
R, Z = shell_segments.R, shell_segments.Z
OBS = 0.1
SOURCE_FILES = list(dependencies.files('engine_source'))
SPECTRA = ROOT / 'assets/spectra.json'


def cell_folder(cache, h, chi, cfg, domain=None):
    """Reuse cells only for the code, layout and grid that wrote them.

    Native transport requires 18-float point rows. Optics stay the caller's, with one folder per state.
    """
    from sosfuse2.atmosphere import components, density_profiles

    files = fingerprint()
    files.update(
        {
            paths.rel(ROOT / name): source_identity.file_sha(ROOT / name)
            for name in dependencies.files('cell_extra')
        }
    )
    key = dict(
        domain=(domain or Domain()).identity(),
        version=2,
        components=list(components.COMPONENTS),
        no2_asset_sha256=density_profiles.no2_asset()[2],
        files=files,
        h=np.asarray(h, float).tolist(),
        chi=np.asarray(chi, float).tolist(),
        cfg=cfg,
    )
    out = cache / 'blocks' / hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:20]
    out.mkdir(parents=True, exist_ok=True)
    return out


def peak():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (1 if sys.platform == 'darwin' else 1024)


def fingerprint():
    """Package-relative keys ('sosfuse2/rays/shell_segments.py') of everything the accepted CPU engine reads or compiles."""
    files = [ROOT / name for name in (*SOURCE_FILES, *dependencies.files('engine_extra'))]
    return {paths.rel(p): source_identity.file_sha(p) for p in files}


@cache
def _native_cpu():
    """Identify the CPU for -march=native. An incomplete probe limits reuse to this process."""
    machine = os.uname().machine
    try:
        if sys.platform == 'darwin':
            info = subprocess.check_output(
                ['sysctl', 'machdep.cpu.brand_string', 'hw.optional'], text=True, stderr=subprocess.DEVNULL
            )
            model, _, flags = info.partition('\n')
            model = model.partition(':')[2].strip()
            features = flags.splitlines()
        else:
            info = Path('/proc/cpuinfo').read_text()
            fields = [line.split(':', 1) for line in info.splitlines() if ':' in line]
            model = sorted({v.strip() for k, v in fields if k.strip() in ('model name', 'CPU part', 'CPU implementer') and v.strip()})
            features = {v.strip() for k, v in fields if k.strip() in ('flags', 'Features') and v.strip()}
        if model and features:
            return json.dumps([sys.platform, machine, model, sorted(features)]).encode()
    except (OSError, subprocess.CalledProcessError):
        pass
    return machine.encode() + os.urandom(16)


def compile_kernel(threads=2, force=False):
    source = paths.PKG / dependencies.NATIVE_SOURCE
    digest = hashlib.sha256(source.read_bytes() + str(threads).encode() + b'\0' + _native_cpu()).hexdigest()
    target = paths.work_root() / 'build' / f'kernel_t{threads}_{digest[:12]}.so'
    target.parent.mkdir(parents=True, exist_ok=True)
    stamp = target.with_suffix('.json')
    if not force and target.exists():
        try:
            stored = json.loads(stamp.read_text())
        except (OSError, ValueError):
            stored = None
        if isinstance(stored, dict) and stored.get('source_hash') == digest:
            return target
    compiler = shutil.which('g++') or shutil.which('clang++')
    if not compiler:
        raise RuntimeError(
            'E_COMPILER_MISSING: integrated full_transport has no NumPy fallback; install g++ or clang++'
        )
    tmp = target.with_suffix(f'.{os.getpid()}.tmp')
    args = [
        compiler,
        '-std=c++17',
        '-O3',
        '-march=native',
        '-fPIC',
        '-shared',
        '-pthread',
        f'-DRIG_THREADS={threads}',
        str(source),
        '-o',
        str(tmp),
    ]
    try:
        subprocess.run(args, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError('E_COMPILE_FAILED: no integrated NumPy fallback exists; compilation is required') from e
    os.replace(tmp, target)
    fd, name = tempfile.mkstemp(dir=stamp.parent, prefix=stamp.name + '.')
    stamp_tmp = Path(name)
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(json.dumps(dict(source_hash=digest, command=args)) + '\n')
        os.replace(stamp_tmp, stamp)
    finally:
        stamp_tmp.unlink(missing_ok=True)
    return target


class Kernel:
    # The mark of the native CPU transport: create() refuses homogeneous shells by it, so the class of another copy
    # of this module (source_solver.load_engine), which is not this class, is refused as well.
    native_cpu = True
    # Two-layer aerosol (tropo_profile): the parameter vector follows the per-wavelength aerosol scattering coefficients and
    # the native transport reads it only when it is handed aerosol_height < 0 (backends/native/sh_cpu.cpp). None = exponential profile.
    aerosol_vector = None

    def __init__(self, threads, height, g):
        self.lib = ctypes.CDLL(str(compile_kernel(threads)))
        self.lib.basis.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        self.lib.full_transport.argtypes = (
            [ctypes.c_int] * 7 + [ctypes.c_void_p] * 20 + [ctypes.c_double] * 3 + [ctypes.c_void_p]
        )
        self.height, self.g = height, g

    def basis(self, dirs, L):
        dirs = np.ascontiguousarray(dirs, 'f8')
        out = np.empty((len(dirs), (L + 1) * (L + 2) // 2))
        self.lib.basis(len(dirs), L, dirs.ctypes.data, out.ctypes.data)
        return out

    def transport(self, z, s, field, first=False):
        if self.aerosol_vector is None:
            asca, height = s.asca, self.height
        else:
            asca, height = np.r_[s.asca, self.aerosol_vector], -1.0
        out = np.empty((len(z['nu']), s.W, 2, 4))
        arrays = [
            s.active,
            z['off'],
            z['base'],
            z['lit'],
            z['point'],
            z['nu'],
            z['target'],
            z['dloc'],
            field,
            s.ext,
            asca,
            s.geo.chi,
            s.hr,
            s.ha,
            s.geo.poly,
            s.geo.left,
            s.goff,
            s.gdir,
            s.gval,
            s.gm,
        ]
        arrays = [np.ascontiguousarray(x) for x in arrays]
        self.lib.full_transport(
            len(out),
            s.W,
            len(s.geo.chi),
            s.geo.ns,
            s.mode,
            int(first),
            0,
            *[x.ctypes.data for x in arrays],
            s.delta,
            height,
            self.g,
            out.ctypes.data,
        )
        return out


class SunGeometryBinder:
    """Bind only the aerosol inputs (profile, scale height, descriptor) while retaining the table identity helpers."""

    def __init__(self, aerosol, aerosol_height, descriptor, domain=None):
        self.aerosol = aerosol
        self.aerosol_height = aerosol_height
        self.descriptor = descriptor
        self.domain = domain or Domain()

    def __call__(self, scale, folder):
        return shell_segments.SunGeometry(
            scale, folder, aerosol=self.aerosol, aerosol_height=self.aerosol_height, descriptor=self.descriptor, domain=self.domain
        )

    def identity(self, scale):
        return shell_segments.SunGeometry.identity(scale, self.aerosol_height, self.descriptor, self.domain)

    stored_identity = staticmethod(shell_segments.SunGeometry.stored_identity)


class EngineContext(Mapping):
    """Per-state bindings; read-only scope indexing is retained for one release."""

    _keys = ('b', 'Solver', 'basis_at', 'pack', 'C', 'AER_PROFILE', 'AER_HEIGHT', 'AER_G', 'R', 'Z')
    R = R
    basis_at = staticmethod(engine_core.basis_at)

    def attach_profiles(self, solver, state, *, refract_ground=False):
        """Prepare ground radiance once, with the last profile that changes the optical depth."""
        from ..atmosphere import density, stratosphere, tropo_profile

        solver.fuse_state = state
        tropo_profile.attach(solver)
        # Defer only this solver's initial ground arrays, not subsequent solvers on this context.
        self.prepare_ground = True
        density.attach(solver, self, defer_ground=refract_ground or stratosphere.tau_of(state) > 0)
        stratosphere.attach(solver, self, defer_ground=refract_ground)

    def prepare_cached_profile(self, solver, optics, method, defer_ground):
        """Install the cached solar and ground columns when host preparation succeeds."""
        from ..precompute import host_cache

        if not self.preparation.host_cache:
            return False
        try:
            solver.geo.sun.col = host_cache.corrected_sun(solver, optics, method, self.preparation.sun_workers)
            if not defer_ground:
                host_cache.prepare_ground(solver, self, optics, method=method)
        except host_cache.CacheUnavailable:
            return False
        return True

    def strato_ground_cells(self, solver, profile, suncol, method):
        from ..precompute.ground_parallel import cells

        return cells(solver, self, 'strato', getattr(solver, 'density_optics', None), profile, suncol, method=method)

    def __init__(self, b, height, g, profile, prepare_ground, domain, *,
                 preparation, threads, anderson_history, export_moment):
        self.preparation = preparation
        self.threads = threads
        self.anderson_history = anderson_history
        self.export_moment = export_moment
        self.domain = domain or Domain()
        self.Z = self.domain.top_km
        self.b = b
        self.C = 3 / (16 * np.pi)
        self.AER_HEIGHT, self.AER_G, self.AER_PROFILE = height, g, profile
        self.prepare_ground = prepare_ground

    def Solver(self, g, kernel, wavelengths, mode=0, delta=0.03):
        return engine_core.Solver(self, g, kernel, wavelengths, mode, delta)

    def pack(self, p, d, h, ch, sun, n):
        return engine_core.pack(self, p, d, h, ch, sun, n)

    @staticmethod
    def _deprecated():
        warnings.warn(
            "sosfuse2 engine scope indexing is deprecated: use the context attributes (scope.b, scope.Solver, …)",
            DeprecationWarning,
            stacklevel=3,  # the caller of the mapping method
        )

    def __bool__(self):
        return True  # a scope is always truthy; len() would warn

    def __getitem__(self, key):
        self._deprecated()
        if key not in self._keys:
            raise KeyError(key)
        return getattr(self, key)

    def __iter__(self):
        self._deprecated()
        return iter(self._keys)

    def __len__(self):
        self._deprecated()
        return len(self._keys)

    def __contains__(self, key):
        self._deprecated()
        return key in self._keys

    def get(self, key, default=None):
        self._deprecated()
        return getattr(self, key) if key in self._keys else default

    def keys(self):
        self._deprecated()
        return collections.abc.KeysView(self)

    def items(self):
        self._deprecated()
        return collections.abc.ItemsView(self)

    def values(self):
        self._deprecated()
        return collections.abc.ValuesView(self)

    def _readonly(self, *args, **kwargs):
        raise TypeError('E_ENGINE_SCOPE_READONLY: use context attributes')

    __setitem__ = __delitem__ = pop = popitem = update = clear = setdefault = _readonly


class Geometry:
    build = engine_core.build

    def __init__(self, ctx, state_id, h, ch, cache, cfg, sun, mode):
        self.ctx = ctx
        self.domain = ctx.domain
        nmu, nphi, path_n = cfg["nmu"], cfg["nphi"], cfg["path_n"]
        self.name = state_id
        self.h, self.chi = h, ch
        self.ns = len(h) * len(ch)
        self.folder = cache
        self.cache = cell_folder(cache, h, ch, dict(nmu=nmu, nphi=nphi, path_n=path_n), ctx.domain)
        self.cfg = dict(nmu=nmu, nphi=nphi, path_n=path_n)
        self.compact = False
        self.poly, self.left = zenith_interpolation.chi_poly(ch)
        self.sun = sun
        self.query_n = 24 if mode == 'full' else 6
        self.monitor_n = self.query_n  # iteration monitors keep this order when a setting changes query_n
        self.ram = collections.OrderedDict()
        self.ram_bytes = 0
        self.ram_limit = 64 * 1024**2
        self.meta = dict(
            cells=self.ns,
            nr=len(h),
            nchi=len(ch),
            incoming_rays=0,
            points=0,
            geometry_seconds=0.0,
            first_seconds=0.0,
            fold_seconds=0.0,
            compression_seconds=0.0,
            io_seconds=0.0,
            largest_block_bytes=0,
            largest_basis_bytes=0,
            solid_angle_max_relative=0.0,
            cache_bytes=0,
        )

    def pack(self, p, d, n):
        return self.ctx.pack(p, d, self.h, self.chi, self.sun, n)

    def cell(self, i, s):
        if i in self.ram:
            z = self.ram.pop(i)
            self.ram[i] = z
            return z
        path = self.cache / f'cell_{i:05d}.npz'
        if path.exists():
            with np.load(path) as f:
                z = {k: f[k] for k in f.files}
        else:
            z = self.build(i, s)
            if shutil.disk_usage(self.folder).free < 1_000_000_000:
                raise RuntimeError('E_DISK_LOW: <1 GB free; checkpoint retained')
            tmp = path.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez_compressed(f, **z)
            os.replace(tmp, path)
        size = sum(v.nbytes for v in z.values())
        while self.ram and self.ram_bytes + size > self.ram_limit:
            _, v = self.ram.popitem(last=False)
            self.ram_bytes -= sum(q.nbytes for q in v.values())
        if size <= self.ram_limit:
            self.ram[i] = z
            self.ram_bytes += size
        return z


def _medium(state, domain, obs, spec, aerosol, columns, table_cache):
    """Bind the geometry routines and wavelength data to one atmospheric profile."""
    from ..atmosphere import components, density, minor_absorbers
    from ..rays import ray_columns

    params = state['parameters']
    H = params['scale_height_km']
    spectral = json.loads(SPECTRA.read_text()) if spec is None else spec
    profile = ExponentialProfile(H, clamp=True) if aerosol is None else aerosol.profile
    descriptor = (
        dict(kind='exp', height=float(H))
        if aerosol is None
        else dict(kind='two_layer', vector=np.asarray(aerosol.vector).tolist())
    )
    descriptor.update(domain=domain.identity(), end_km=domain.lower_end)
    probe = types.SimpleNamespace(
        gl=shell_segments.gl, frame=shell_segments.frame, boundaries=partial(shell_segments.boundaries, domain=domain)
    )
    medium = types.SimpleNamespace(
        columns=columns,
        table_cache=table_cache,
        R=R,
        Z=domain.top_km,
        domain=domain,
        OBS=obs,
        SPEC=spectral,
        AER_PROFILE=profile,
        AER_HEIGHT=H,
        probe=probe,
        grids=shell_segments.grids,
        profiles=partial(shell_segments.profiles, profile, domain=domain),
        geometry_segments=partial(shell_segments.geometry_segments, profile, domain=domain),
        total_columns=partial(shell_segments.total_columns, profile, domain=domain),
        coefficients=partial(extinction.coefficients, spectral),
        SunGeometry=SunGeometryBinder(profile, H, descriptor, domain),
        aerosol_descriptor=descriptor,
    )
    # Associate the optional scalar integral with this particular geometry binding.
    # Serialized geometry-only workers and replacement providers need only the iterator.
    medium._strato_quadrature = (medium.geometry_segments, ray_columns.strato_columns)
    optical = density.build(state, domain)
    amounts = components.optics_state(state, optical)
    if not components.reference_active() and 'no2' not in spectral:
        spectral.update(minor_absorbers.representative(None, spectral['wavelength_nm'], o4=amounts['o4']))
    column = H * (-np.expm1(-NORMALIZATION_TOP_KM / H)) if aerosol is None else aerosol.column
    medium.NORMAL = dict(
        aer=params['aod550'] / column,
        ssa=params['ssa'],
        ang=params['angstrom'],
        g=params['g'],
        albedo=params['albedo'],
        ozone_DU=params['ozone_du'],
        **amounts,
        no2_H_f_km=optical['meta']['no2']['H_f_km'],
    )
    return medium


def _context(medium, aerosol, prepare_ground, preparation, threads, anderson_history, export_moment):
    """Keep the CPU engine's nested bindings local to this state."""
    domain = medium.domain
    height = medium.AER_HEIGHT
    sh = types.SimpleNamespace(
        old=medium,
        NORMAL=medium.NORMAL,
        OBS=medium.OBS,
        incoming=incoming_quadrature.incoming,
        spatial_lookup=partial(incoming_quadrature.spatial_lookup, top_km=domain.top_km)
    )
    legacy = types.SimpleNamespace(
        ring_edges=incoming_rings.ring_edges, incoming=partial(incoming_rings.incoming, domain=domain)
    )
    b = types.SimpleNamespace(
        sh=sh,
        R=R,
        legacy=legacy,
        peak=peak,
        DIRS=[
            ('sun', 2, 0),
            ('sun', 10, 0),
            ('sun', 30, 0),
            ('anti', 10, 180),
            ('anti', 30, 180),
            ('side', 10, 90),
            ('zenith', 89, 0),
        ],
        HS=(2, -3, -6, -9, -12) + ((-15,) if domain.top_km > NORMALIZATION_TOP_KM else ()),
        HS_RECORD=(-18,) if domain.top_km > NORMALIZATION_TOP_KM else (),
    )
    # Cell heights sample the profile directly. Ray segments clamp heights below the surface.
    profile = ExponentialProfile(height, clamp=False) if aerosol is None else aerosol.profile
    return EngineContext(
        b, height, medium.NORMAL['g'], profile, prepare_ground, domain, preparation=preparation,
        threads=threads, anderson_history=anderson_history, export_moment=export_moment,
    )


def create(
    state,
    cache,
    mode,
    threads,
    wavelength=550.0,
    *,
    observer_km=None,
    kernel_factory=None,
    grid=None,
    spec=None,
    sun_geometry=None,
    prepare_ground=True,
    aerosol=None,
    domain=None,
    settings=None,
):
    """Create a solver, its private context, and the selected settings.

    wavelength accepts a scalar or one nonempty sequence in nm. Construct the entire
    block together so that ground preparation sees only the requested wavelengths.

    Keyword-only hooks provide the state inputs used by the imported solver modules:
      observer_km     observer height in km (module OBS when None); read by the column, sky and settings records.
      kernel_factory  callable(threads, H, g) -> transport kernel; the native Kernel above when None.
      grid            callable(mode, h, chi, nmu, nphi, path_n) -> same tuple, applied after the mode's grid is chosen and
                      before Geometry captures it (production refines h/chi and takes the counts from its settings).
      spec            the spectral table dict (assets/spectra.json when None). create() completes it in place (NO2 defaults),
                      so pass a fresh dict per call.
      sun_geometry    callable(old, cache, H) -> sun geometry; old.SunGeometry(1, cache) when None.
      prepare_ground  False defers ground preparation for solvers created through this context. Set
                      context.prepare_ground to True to prepare subsequent solvers, or call solver.prepare_ground().
      aerosol         None (exponential profile) or a namespace with profile(h), column (aod normalisation), folder(cache)
                      (sun-cache folder per profile) and vector (two-layer parameters for the native kernel): tropo_profile.engine_hooks."""
    from ..atmosphere import density

    wavelengths = np.array(wavelength, dtype=float, ndmin=1, copy=True)
    if wavelengths.ndim != 1 or not wavelengths.size:
        raise ValueError('E_WAVELENGTHS: expected a scalar or a nonempty 1D wavelength block')
    if (kernel_factory is None or getattr(kernel_factory, 'native_cpu', False)) and density.layers(state) is not None:
        raise ValueError('E_LAYERS_BACKEND: the native CPU kernel does not read homogeneous shells')
    domain = domain or Domain(step_km=density.profile_step_km(state))
    obs = OBS if observer_km is None else observer_km
    if settings is None:
        from .solver_settings import SolverSettings

        settings = SolverSettings.from_environment(paths.child_env())
    medium = _medium(state, domain, obs, spec, aerosol, settings.columns, settings.preparation.table_cache)
    ctx = _context(
        medium, aerosol, prepare_ground, settings.preparation, threads,
        settings.anderson_history, settings.diagnostics.export_moment,
    )
    H = ctx.AER_HEIGHT
    h, ch, nmu, nphi, path_n = preset_grid(mode)
    if grid is not None:
        h, ch, nmu, nphi, path_n = grid(mode, h, ch, nmu, nphi, path_n)
    sun_cache = cache if aerosol is None or aerosol.folder is None else aerosol.folder(cache)

    kernel = (Kernel if kernel_factory is None else kernel_factory)(threads, H, ctx.AER_G)
    if getattr(kernel, 'native_cpu', False) and density.layers(state) is not None:  # a factory that returns the native kernel
        raise ValueError('E_LAYERS_BACKEND: the native CPU kernel does not read homogeneous shells')
    if (
        aerosol is not None and aerosol.vector is not None and isinstance(kernel, Kernel)
    ):  # only the native kernel takes the vector; source_solver.Kernel reads the profile in setup()
        kernel.aerosol_vector = np.ascontiguousarray(aerosol.vector, 'f8')
    cache.mkdir(parents=True, exist_ok=True)
    sun = medium.SunGeometry(1, sun_cache) if sun_geometry is None else sun_geometry(medium, sun_cache, H)
    geo = Geometry(ctx, state["id"], h, ch, cache, dict(nmu=nmu, nphi=nphi, path_n=path_n), sun, mode)
    solver = ctx.Solver(geo, kernel, wavelengths, 1, 0.03)
    solver.active[1::2] = 0
    return (
        solver,
        ctx,
        _settings_record(mode, h, ch, nmu, nphi, path_n, obs),
    )


def preset_grid(mode):
    """Heights (km), solar zenith nodes (rad) and (nmu, nphi, path_n) of a grid mode before any refinement hook."""
    if mode == 'full':
        h, ch = shell_segments.grids(1)
        return h, ch, 12, 64, 12
    if mode == 'reduced':
        fullh, fullch = shell_segments.grids(1)
        degrees = np.rad2deg(fullch)
        ch = np.deg2rad(np.unique(np.r_[degrees[(degrees < 85) | (degrees > 110)], np.arange(85, 111, 1)]))
        return fullh[[0, 2, 4, 6, 8, 10, 12, 14, 17, -1]], ch, 2, 4, 6
    h = shell_segments.small_heights()
    ch = np.deg2rad([0.0, 60.0, 85.0, 90.0, 93.0, 96.0, 105.0, 110.0, 140.0, 180.0])
    return h, ch, 1, 2, 4


def _settings_record(mode, h, ch, nmu, nphi, path_n, observer_km):
    return dict(
        nr=len(h),
        chi_step_deg=0.5 if mode == 'full' else 1 if mode == 'reduced' else None,
        nchi=len(ch),
        nmu=nmu,
        nphi=nphi,
        path_n=path_n,
        L=32,
        interpolation='log',
        observer_km=observer_km,
    )


def preset_settings(mode):
    """Settings record of an unrefined grid mode at the default observer: the grid outputs.radiance_table.build_solver
    rebuilds for a source it classifies as legacy."""
    return _settings_record(mode, *preset_grid(mode), OBS)
