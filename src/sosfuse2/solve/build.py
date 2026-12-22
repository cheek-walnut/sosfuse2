"""Assemble a solver, its per-state engine context and geometry callbacks."""

from functools import partial
import os
from pathlib import Path

from ..foundation.available_cpus import omp_threads
from .solver_settings import SolverSettings
from .configuration import (
    check_layer_backend, check_polarization, check_refraction_backend, configured_grid, execution_domain,
)

# Solar column table resolution multiplier. 4 = production (measured:
# scale 1 gives -2.38 % first order at -10 deg AOD .6, scale 4 +0.20 %); 1 = the accepted engine table.
SUN_SCALE = 4


def _spectral_table(cfg, state, wavelengths):
    """Validate before creating a solver, even for a one-wavelength geometry probe."""
    from ..atmosphere import spectral
    from ..atmosphere.components import check_current

    block = cfg.get('spectral')
    spectral.check_state(block, state)
    if block is None:
        return None
    check_current(block.get('physics'), what='solver spectral block')
    # Keep the representative values of the original bins when solving a subset.
    # Each call needs a fresh table because engine.create supplies defaults in place.
    bins = cfg['wavelengths_nm']
    if any(float(w) not in bins for w in wavelengths):
        raise ValueError('E_SPECTRAL_MISMATCH: solver wavelengths outside the settings')
    return spectral.spec_table(block, bins, state)


def _sun_geometry(scale, shared, preparation):
    """The host cache includes height and scale in the solar geometry key."""
    from ..precompute import host_cache

    if not preparation.host_cache and scale == 1:
        return None
    return lambda medium, cache, height: host_cache.sun_geometry(
        medium, scale, cache, height, preparation.sun_workers, shared=shared
    )


def create_configured(
    output, cfg, wavelengths, backend, state, block_size=128, geometry_cache=None, *,
    share_sun_geometry=True, sun_scale=SUN_SCALE, settings: SolverSettings | None = None,
):
    """Build one solver and context for a block of wavelengths in nm.

    The host sequence is read-only and may have any stride. The geometry hook uses
    heights in km and solar zenith angles in radians. Its quadrature counts come
    from the settings for both self-test and full-size grids. block_size is the number of
    CUDA threads per block; settings.block_size is for commands and is not read here.
    """
    from ..atmosphere import aerosol_polarization, density, tropo_mie, tropo_profile
    from . import endpoint_cells as gm
    from .source_solver import Kernel, load_engine

    if settings is None:
        settings = SolverSettings.from_environment(os.environ)
    else:
        from ..backends.flags import resolve_config

        recorded = cfg.get('kernel') or {}
        flags = recorded.get('flags', ()) if isinstance(recorded, dict) else None
        ground = recorded.get('ground_sh', {}) if isinstance(recorded, dict) else None
        flags = tuple(sorted(flags)) if isinstance(flags, (list, tuple)) else None
        ground_sh = ground.get('order', 0) if isinstance(ground, dict) else None
        if flags != resolve_config(settings.transport.flags).flags or ground_sh != settings.transport.ground_sh:
            raise ValueError("E_KERNEL_FLAGS: settings.transport disagrees with cfg['kernel']")
    check_refraction_backend(cfg, backend, settings.transport, settings.mlx, persistent=False)
    check_layer_backend(cfg, backend, state, settings.transport, settings.mlx, persistent=False)
    check_polarization(cfg, backend, state, settings.transport, settings.mlx, persistent=False)
    domain = execution_domain(cfg, state)
    spec = _spectral_table(cfg, state, wavelengths)
    kernel_factory = partial(
        Kernel, backend=backend, block_size=block_size, L=cfg['L'], domain=domain,
        transport=settings.transport, device=settings.device, mlx=settings.mlx, diagnostics=settings.diagnostics,
        **density.kernel_kwargs(density.profile_step_km(state)),
    )
    engine = load_engine()
    output.mkdir(parents=True, exist_ok=True)
    s, scope, _ = engine.create(
        state,
        output,
        'selftest' if cfg['nr'] == 4 else 'full',
        omp_threads(),
        wavelengths,
        observer_km=cfg['observer_km'],
        kernel_factory=kernel_factory,
        grid=partial(configured_grid, cfg, domain),
        spec=spec,
        sun_geometry=_sun_geometry(sun_scale, geometry_cache if share_sun_geometry else None, settings.preparation),
        settings=settings,
        prepare_ground=False,
        aerosol=tropo_profile.engine_hooks(state),
        domain=domain,
    )
    s.levels = s.levels[: s.kernel.K]
    s.af = s.af[: s.kernel.K]
    s.export_first_order = cfg.get('export_first_order', False)
    if 'query_n' in cfg:
        # Final observer queries only: the monitors of the iteration keep geo.monitor_n.
        s.geo.query_n = cfg['query_n']
    if geometry_cache is not None:
        s.host_cache_root = Path(geometry_cache)

    refract_ground = bool(cfg.get('solar_refraction')) and state.get('parameters', {}).get('albedo', 0) > 0
    scope.attach_profiles(s, state, refract_ground=refract_ground)
    tropo_mie.attach(s)
    aerosol_polarization.attach(s, cfg)
    if cfg.get('solar_refraction'):
        from ..rays.solar_refraction import build as build_beams
        from ..precompute.ground_parallel import prepare_refracted_ground

        s.solar_beams = build_beams(s)
        s.observer_refraction = cfg.get('observer_refraction', False)
        prepare_refracted_ground(s, scope)
    s.geo.pack = lambda p, d, n: gm.pack(p, d, n, s, scope, ground=False)
    return s, scope
