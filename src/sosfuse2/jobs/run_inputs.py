"""The resolved inputs of one run: state, settings, signature and folders, and the solver built from them."""

from dataclasses import dataclass, field, replace
from pathlib import Path

from ..atmosphere.components import external_optics_manifest, optics_state
from ..foundation import run_file
from ..solve import build, configuration
from ..solve.build import SUN_SCALE
from ..solve.solver_settings import SolverSettings
from .run_metadata import signed_record


def create_configured(
    output, cfg, wavelengths, backend, state, block_size=128, geometry_cache=None, *,
    share_sun_geometry=True, settings: SolverSettings | None = None,
):
    """Build a state solver using the runner's current solar column resolution."""
    return build.create_configured(
        output,
        cfg,
        wavelengths,
        backend,
        state,
        block_size,
        geometry_cache,
        share_sun_geometry=share_sun_geometry,
        sun_scale=SUN_SCALE,
        settings=settings,
    )


def create_cached(state, create, settings, *, report=None):
    from ..precompute import attach_cache

    def assemble(folder):
        preparation = replace(settings.preparation, attach_cache=folder)
        solver, scope = create(settings=replace(settings, preparation=preparation))
        scope.preparation = settings.preparation
        return solver, scope

    return attach_cache.cached(state, assemble, settings.preparation.attach_cache, report=report)


@dataclass(frozen=True)
class RunInputs:
    """Everything a run knows before it takes the output lock. Later stages read it and never add to it."""

    name: str
    state: dict
    cfg: dict
    settings: SolverSettings
    optics: dict
    derived: dict | None  # the record of a table at extra elevations, None for a solve
    numerical_environment: dict
    run_inputs: dict
    signature: str
    hashes: dict
    external_optics: dict
    out: Path
    prepare: Path
    gpu: str | None
    service_root: Path | None
    service_key: str | None = field(repr=False)

    @property
    def meta_path(self):
        return self.out / 'meta.json'


def _preflight_device(state, device, flags, gpu):
    # Refuse a first light the device profile cannot split, before any geometry or CPU preparation (split profile, C2 8.6 s).
    from ..backends.device_profile import select, smi_device_name, first_light_split_error
    from ..atmosphere.stratosphere import tau_of

    pname, profile, _ = select(smi_device_name(gpu), device)
    err = first_light_split_error(flags, tau_of(state) > 0, pname, profile)
    if err:
        raise RuntimeError(err)


def resolve_inputs(a, environ, *, reuse_source=False):
    """Resolve and sign a job once, before taking the output lock or starting any work."""
    settings = a.solver
    root = environ.get('SOS_PERSISTENT_ROOT')
    queued = root and getattr(a, 'gpu_lock', None) and not reuse_source
    if queued and settings.diagnostics.export_moment:
        raise RuntimeError(
            'E_EXPORT_MOMENT_PERSISTENT: SOSFUSE2_EXPORT_MOMENT=1 is not supported by the persistent queue; run without --persistent'
        )
    state, cfg = configuration.state_settings(a, persistent=bool(root), settings=settings)
    derived = configuration.extra_record(cfg, a.extra_elevations, a.source_out_name) if reuse_source else None
    scope = 'query' if reuse_source else 'solve-and-query'
    numerical_environment = configuration.numerical_record(scope, environ, settings.columns)
    if not reuse_source and a.backend == 'cupy':
        _preflight_device(state, settings.device, settings.transport.flags, environ.get('CUDA_VISIBLE_DEVICES'))
    signature, hashes = signed_record(state, cfg, a.backend, a.reduced, a.polarization_model, derived)
    name = a.out_name or a.id
    return RunInputs(
        name=name,
        gpu=environ.get('CUDA_VISIBLE_DEVICES'),
        service_root=Path(root) if root else None,
        service_key=environ['SOS_PERSISTENT_KEY'] if queued else None,
        state=state,
        cfg=cfg,
        settings=settings,
        optics=optics_state(state),
        derived=derived,
        numerical_environment=numerical_environment,
        run_inputs=run_file.record(environ, a.execution, settings, a),
        signature=signature,
        hashes=hashes,
        external_optics=external_optics_manifest(hashes),
        out=a.work_root / 'out' / name,
        prepare=a.work_root / 'tmp' / name,
    )
